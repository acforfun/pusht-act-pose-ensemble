"""Single-device ACT training with validation and resumable checkpoints."""

import json
import time
from itertools import cycle, islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import check_dataset, load_dataset, save_json
from .envs import ACTION


def torch_device(device):
    import torch

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check nvidia-smi and GPU device access, or use --device cpu for smoke tests.")
        x = torch.ones(8, device=device)
        (x @ x).item()
    return torch.device(device)


def validation_mae(policy, pre, loader):
    import torch

    policy.eval()
    error = 0.0
    count = 0
    with torch.inference_mode():
        for raw in loader:
            batch = pre(raw)
            prediction = policy.predict_action_chunk(batch)
            mask = ~batch["action_is_pad"].unsqueeze(-1)
            error += ((prediction - batch[ACTION]).abs() * mask).sum().item()
            count += mask.sum().item() * prediction.shape[-1]
    return error / count


def save_checkpoint(run, step, policy, pre, post, optimizer):
    from lerobot.utils.train_utils import save_training_state

    directory = run / "checkpoints"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{step:06d}"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=directory) as work:
        checkpoint = Path(work) / destination.name
        model_dir = checkpoint / "pretrained_model"
        policy.save_pretrained(model_dir)
        pre.save_pretrained(model_dir)
        post.save_pretrained(model_dir)
        save_training_state(checkpoint, step, optimizer)
        checkpoint.rename(destination)


def monitored_checkpoints(run, start_step):
    history = []
    for path in sorted((run / "metrics").glob("*.json")):
        if not path.stem.isdigit() or int(path.stem) > start_step:
            continue
        metrics = json.loads(path.read_text())
        if "train_probe_inference_mae" in metrics:
            history.append(metrics)
    return history


def overfit_status(history):
    validation_key = "validation_inference_mae"
    train_key = "train_probe_inference_mae"
    best = min(history, key=lambda metrics: (metrics[validation_key], metrics["step"]))
    recent = history[-2:]
    detected = len(recent) == 2 and all(
        metrics["step"] > best["step"]
        and metrics[validation_key] >= best[validation_key] * 1.03
        and metrics[train_key] <= best[train_key] * 0.97
        for metrics in recent
    )
    return {
        "detected": detected,
        "best": best,
        "latest": history[-1],
        "validation_relative_increase": 0.03,
        "train_relative_decrease": 0.03,
        "consecutive_checkpoints": 2,
        "train_probe_frames": 1024,
    }


def train(args):
    import torch
    from torch.utils.data import DataLoader

    monitor = getattr(args, "stop_on_overfit", False)
    if monitor and args.overfit:
        raise ValueError("Overfit monitoring requires separate training and validation sets")
    device = torch_device(args.device)
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.train_utils import load_training_state

    manifest = json.loads((args.splits / "split.json").read_text())
    if manifest["task"] != args.task:
        raise ValueError("Dataset split belongs to a different task")
    provenance_path = args.splits / "source.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else None
    fps = manifest["fps"]
    recipe = {
        "task": args.task, "split": manifest, "source": provenance,
        "device": args.device, "batch_size": args.batch_size,
        "seed": 42 if args.task == "pusht" else 43,
        "lr": 1e-5, "chunk_size": fps, "execution_steps": max(1, round(fps / 2)),
        "overfit": args.overfit, "pretrained_backbone": not args.no_pretrained_backbone,
    }
    recipe_path = args.output / "recipe.json"
    if args.resume:
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Resume requires the original training recipe")
        if args.resume.resolve().parent != (args.output / "checkpoints").resolve():
            raise ValueError("Resume checkpoint must belong to the output run")
    elif args.output.exists():
        raise FileExistsError(args.output)
    repo_id = manifest["repo_id"]
    train_data = load_dataset(args.splits / "train", f"{repo_id}_train", fps, fps)
    val_data = load_dataset(args.splits / "val", f"{repo_id}_val", fps, fps)
    check_dataset(train_data, fps)
    check_dataset(val_data, fps)
    set_seed(recipe["seed"])
    start_step = 0
    if args.resume:
        from .evaluate import load_policy

        policy, pre, post = load_policy(args.resume, args.device)
    else:
        features = dataset_to_policy_features(train_data.features)
        config = ACTConfig(
            device=args.device,
            input_features={key: value for key, value in features.items() if key.startswith("observation.")},
            output_features={ACTION: features[ACTION]},
            chunk_size=recipe["chunk_size"],
            n_action_steps=recipe["execution_steps"],
            optimizer_lr=recipe["lr"],
            optimizer_lr_backbone=recipe["lr"],
            pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if recipe["pretrained_backbone"] else None,
            push_to_hub=False,
        )
        policy = ACTPolicy(config).to(device)
        pre, post = make_act_pre_post_processors(config, train_data.meta.stats)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=recipe["lr"], weight_decay=1e-4)
    if args.resume:
        start_step, optimizer, _ = load_training_state(args.resume, optimizer, None)
        if int(args.resume.name) != start_step:
            raise ValueError("Checkpoint directory and saved training step disagree")
    if start_step >= args.steps:
        raise ValueError("--steps must exceed the saved step")
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
        save_json(recipe_path, recipe)
    batch_size = args.batch_size
    # Fixed-seed sampling keeps the same future minibatches when extending a run.
    sampler_rng = torch.Generator().manual_seed(recipe["seed"])
    sample_count = args.steps * batch_size
    if args.overfit:
        val_data = train_data
        validation_samples = list(range(min(batch_size, len(train_data))))
        indices = list(islice(cycle(validation_samples), sample_count))
    else:
        validation_samples = None
        indices = torch.randint(len(train_data), (sample_count,), generator=sampler_rng).tolist()
    worker_rng = torch.Generator().manual_seed(recipe["seed"] + 1)
    training_loader = DataLoader(
        train_data,
        sampler=indices[start_step * batch_size :],
        batch_size=batch_size,
        num_workers=args.workers,
        generator=worker_rng,
    )
    validation_loader = DataLoader(
        val_data, sampler=validation_samples, batch_size=batch_size, num_workers=args.workers,
        generator=torch.Generator().manual_seed(recipe["seed"] + 2),
    )
    if monitor:
        probe = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(1234))
        probe_loader = DataLoader(
            train_data, sampler=probe[:1024].tolist(), batch_size=batch_size, num_workers=args.workers,
            generator=torch.Generator().manual_seed(recipe["seed"] + 3),
        )
        history = monitored_checkpoints(args.output, start_step)

    if args.overfit and start_step == 0:
        print({"step": 0, "overfit_inference_mae": validation_mae(policy, pre, validation_loader)}, flush=True)
    policy.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    warmup = min(25, (args.steps - start_step) // 5)
    started = time.perf_counter()
    measured_from = start_step
    for step, raw in enumerate(training_loader, start_step + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(pre(raw))
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step == start_step + warmup:
            started = time.perf_counter()
            measured_from = step
        if step % 50 == 0 or step == args.steps:
            print({"step": step, "train_loss": loss.item()}, flush=True)
        if step % args.checkpoint_every == 0 or step == args.steps:
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            validation_error = validation_mae(policy, pre, validation_loader)
            error_key = "overfit_inference_mae" if args.overfit else "validation_inference_mae"
            metrics = {
                "step": step, "train_loss": loss.item(),
                "optimization_steps_per_second": (step - measured_from) / seconds,
                "peak_cuda_allocated_bytes": peak,
                error_key: validation_error,
            }
            if monitor:
                metrics["train_probe_inference_mae"] = validation_mae(policy, pre, probe_loader)
            save_checkpoint(args.output, step, policy, pre, post, optimizer)
            save_json(args.output / "metrics" / f"{step:06d}.json", metrics)
            print(metrics, flush=True)
            if monitor:
                history.append(metrics)
                status = overfit_status(history)
                save_json(args.output / "overfit-status.json", status)
                if status["detected"]:
                    print({"event": "overfit_detected", "step": step, "best_step": status["best"]["step"]}, flush=True)
                    break
            policy.train()
            started = time.perf_counter()
            measured_from = step
