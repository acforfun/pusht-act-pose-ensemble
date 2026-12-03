"""Fine-tune ACT with a matched control, adding only RGB-derived T-block state."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
STATE = "observation.state"


def runtime(args):
    sys.path.insert(0, str(args.deps.resolve()))
    sys.path.insert(0, str(args.project.resolve()))
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("PYNPUT_BACKEND", "dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extend_state(policy, checkpoint, extra_count):
    import numpy as np
    import torch
    from safetensors.numpy import load_file
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    for name in ("encoder_robot_state_input_proj", "vae_encoder_robot_state_input_proj"):
        old = getattr(policy.model, name)
        new = torch.nn.Linear(old.in_features + extra_count, old.out_features,
                              device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :old.in_features].copy_(old.weight)
            new.bias.copy_(old.bias)
        setattr(policy.model, name, new)

    config = policy.config
    config.input_features[STATE].shape = (config.input_features[STATE].shape[0] + extra_count,)
    source = checkpoint / "pretrained_model" / "policy_preprocessor_step_3_normalizer_processor.safetensors"
    stats = defaultdict(dict)
    for key, values in load_file(source).items():
        feature, statistic = key.rsplit(".", 1)
        stats[feature][statistic] = values
    # Features are already scaled and angles are sine/cosine in [-1, 1].
    for name, fill in (("mean", 0), ("std", 1), ("min", -2), ("max", 2)):
        values = stats[STATE][name]
        stats[STATE][name] = np.concatenate((values, np.full(extra_count, fill, dtype=values.dtype)))
    return make_act_pre_post_processors(config, dict(stats))


def validate_actions(policy, pre, post, data, poses, batch_size):
    import torch

    policy.eval()
    raw_error, count = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            indices = torch.arange(start, min(start + batch_size, len(data)))
            raw = data.batch(indices, poses)
            predictions = post(policy.predict_action_chunk(pre(raw))).cpu()
            mask = ~raw["action_is_pad"].unsqueeze(-1)
            raw_error += ((predictions - raw["action"]).abs() * mask).sum().item()
            count += mask.sum().item() * raw["action"].shape[-1]
    return raw_error / count


def train_group(args, name, train, validation, train_poses, validation_poses, sample_indices):
    import torch
    from act_sim.evaluate import load_policy

    policy, pre, post = load_policy(args.checkpoint, args.device)
    policy.config.n_action_steps = 1
    policy.config.temporal_ensemble_coeff = 0.02
    policy.config.push_to_hub = False
    if train_poses is not None:
        pre, post = extend_state(policy, args.checkpoint, train_poses.shape[-1])

    heads, other = [], []
    for name_param, parameter in policy.named_parameters():
        target = heads if "robot_state_input_proj" in name_param else other
        target.append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": other, "lr": args.lr},
        {"params": heads, "lr": args.state_lr},
    ], weight_decay=1e-4)
    before = validate_actions(policy, pre, post, validation, validation_poses, args.batch_size)
    print(f"{name} initial offline validation action MAE: {before:.3f}", flush=True)
    torch.manual_seed(args.seed)
    policy.train()
    started = perf_counter()
    loss_window = []
    history = []
    for step, indices in enumerate(sample_indices, 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(pre(train.batch(indices, train_poses)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        loss_window.append(loss.detach().item())
        if step % 200 == 0 or step == args.steps:
            average = sum(loss_window) / len(loss_window)
            rate = step / (perf_counter() - started)
            history.append({"step": step, "mean_training_loss": average})
            loss_window.clear()
            print(f"{name} {step}/{args.steps} loss={average:.4f}, {rate:.1f} steps/s", flush=True)

    after = validate_actions(policy, pre, post, validation, validation_poses, args.batch_size)
    bundle = args.output / name / "pretrained_model"
    policy.save_pretrained(bundle)
    pre.save_pretrained(bundle)
    post.save_pretrained(bundle)
    save_json(bundle.parent / "训练指标.json", {"group": name, "steps": args.steps,
              "initial_offline_mae": before, "final_offline_mae": after, "training_history": history})
    print(f"{name} final offline validation action MAE: {after:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent / "baseline/project")
    parser.add_argument("--deps", type=Path, default=HERE.parent / "deps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--state-lr", type=float, default=5e-5)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("Training steps and batch size must be positive")
    runtime(args)
    os.environ.setdefault("HF_DATASETS_CACHE", str(args.output.resolve().parent / ".dataset-cache"))

    import torch
    from lerobot.datasets import lerobot_dataset  # establish LeRobot imports before loading Windows PyAV
    from cached_data import Demonstrations
    from pose import FEATURE_NAMES

    args.checkpoint = args.project / "runs/pusht-act/checkpoints/036000"
    splits = args.project / "data/pusht-split"
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "训练配置.json", {"checkpoint": str(args.checkpoint), "splits": str(splits),
              "steps": args.steps, "batch_size": args.batch_size, "seed": args.seed,
              "lr": args.lr, "state_projection_lr": args.state_lr, "chunk_size": 10,
              "temporal_ensemble_coeff": 0.02, "appended_state_features": FEATURE_NAMES})

    train = Demonstrations(splits / "train", 10)
    train.verify(splits / "train", 10)
    validation = Demonstrations(splits / "val", 10)
    train_poses = train.poses()
    validation_poses = validation.poses()
    poses_summary = {
        "training_detected": int(train_poses[:, -1].sum()), "training_frames": len(train_poses),
        "validation_detected": int(validation_poses[:, -1].sum()), "validation_frames": len(validation_poses),
    }
    save_json(args.output / "数据位姿检测.json", poses_summary)
    sample_indices = torch.randint(len(train), (args.steps, args.batch_size),
                                   generator=torch.Generator().manual_seed(args.seed))
    train_group(args, "pose_act", train, validation, train_poses, validation_poses, sample_indices)
    train_group(args, "matched_act", train, validation, None, None, sample_indices)


if __name__ == "__main__":
    main()
