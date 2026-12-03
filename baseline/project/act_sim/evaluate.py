"""Deterministic closed-loop evaluation and checkpoint selection."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import save_json
from .envs import IMAGE, STATE, make_env

TARGETS = {"lift": 0.80, "pusht": 0.60}
VALIDATION_SEEDS = range(1000, 1020)
TEST_SEEDS = range(2000, 2050)


def write_video(path, frames, fps):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def load_policy(checkpoint, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    directory = str(checkpoint / "pretrained_model")
    config = PreTrainedConfig.from_pretrained(directory)
    if not isinstance(config, ACTConfig):
        raise ValueError(f"Expected an ACT checkpoint under {directory}")
    config.device = device
    # Checkpoints contain the backbone weights and load without downloading ImageNet weights.
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(directory, config=config, strict=True)
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=directory,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def model_actor(checkpoint, device):
    import torch

    policy, pre, post = load_policy(checkpoint, device)

    def act(observation):
        inputs = {
            IMAGE: torch.from_numpy(observation[IMAGE]).permute(2, 0, 1).float().div_(255),
            STATE: torch.from_numpy(observation[STATE]),
        }
        with torch.inference_mode():
            return post(policy.select_action(pre(inputs))).squeeze(0).cpu().numpy()

    return act, policy.reset


def evaluate(task, lift_metadata, output, seeds, checkpoint=None, device="cpu", video=True):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary) / "evaluation"
        work.mkdir()
        summary = rollout(task, lift_metadata, work, seeds, checkpoint, device, video)
        work.rename(output)
    return summary


def rollout(task, lift_metadata, output, seeds, checkpoint, device, video):
    env = make_env(task, lift_metadata)
    started = time.perf_counter()
    episodes = []
    saved_video = set()
    try:
        if checkpoint is not None:
            actor, reset_actor = model_actor(checkpoint, device)
        for seed in seeds:
            observation = env.reset(seed)
            rng = np.random.default_rng(seed)
            if checkpoint is not None:
                reset_actor()
            frames = [observation[IMAGE]] if video and len(saved_video) < 2 else None
            total_reward = 0.0
            maximum_coverage = None
            success = False
            truncated = False
            info = {}
            for step in range(1, env.horizon + 1):
                action = actor(observation) if checkpoint is not None else rng.uniform(env.low, env.high)
                if action.shape != env.low.shape or not np.isfinite(action).all():
                    raise ValueError(f"Invalid model action at seed {seed}, step {step}")
                action = np.clip(action, env.low, env.high).astype(np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                success = bool(info.get("is_success", terminated))
                total_reward += reward
                if "coverage" in info:
                    maximum_coverage = max(maximum_coverage or 0.0, float(info["coverage"]))
                if frames is not None:
                    frames.append(observation[IMAGE])
                if terminated or truncated:
                    break
            episode = {
                "seed": seed, "steps": step, "success": success,
                "truncated": truncated, "return": total_reward,
            }
            if maximum_coverage is not None:
                episode.update(max_coverage=maximum_coverage, final_coverage=float(info["coverage"]))
            if frames is not None and success not in saved_video:
                label = "success" if success else "failure"
                path = output / f"{label}_{seed}.mp4"
                write_video(path, frames, env.fps)
                episode["video"] = path.name
                saved_video.add(success)
            episodes.append(episode)
            print(episode, flush=True)
    finally:
        env.close()
    summary = {
        "task": task,
        "policy": str(checkpoint.resolve()) if checkpoint is not None else "uniform_random",
        "success_rate": sum(episode["success"] for episode in episodes) / len(episodes),
        "seconds": time.perf_counter() - started,
        "episodes": episodes,
    }
    if task == "pusht":
        for key in ("max_coverage", "final_coverage"):
            summary[f"mean_{key}"] = float(np.mean([episode[key] for episode in episodes]))
    save_json(output / "metrics.json", summary)
    return summary


def select(task, lift_metadata, run, output, device):
    import json

    output.mkdir(parents=True, exist_ok=True)
    candidates = []
    for checkpoint in sorted((run / "checkpoints").glob("[0-9]*")):
        if not (checkpoint / "pretrained_model/model.safetensors").is_file():
            continue
        directory = output / checkpoint.name
        metrics = directory / "metrics.json"
        if metrics.is_file():
            summary = json.loads(metrics.read_text())
            actual_seeds = [episode["seed"] for episode in summary["episodes"]]
            if (summary["policy"] != str(checkpoint.resolve()) or summary["task"] != task
                    or actual_seeds != list(VALIDATION_SEEDS)):
                raise ValueError(f"Evaluation output belongs to another run: {directory}")
        else:
            summary = evaluate(task, lift_metadata, directory, VALIDATION_SEEDS, checkpoint, device, video=False)
        candidates.append((summary["success_rate"], int(checkpoint.name), checkpoint))
    if not candidates:
        raise FileNotFoundError(f"No checkpoints under {run}")
    rate, step, checkpoint = max(candidates, key=lambda entry: (entry[0], -entry[1]))
    result = {"task": task, "checkpoint": str(checkpoint.resolve()), "step": step,
              "validation_success_rate": rate, "target": TARGETS[task]}
    save_json(output / "selected.json", result)
    return result
