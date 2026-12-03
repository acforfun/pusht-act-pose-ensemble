"""Run the published LeRobot Diffusion Policy on the project's PushT simulator."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
REPOSITORY = "lerobot/diffusion_pusht"
REVISION = "046fc281b07dcb97b191aaf3d48b457347f3dabe"
MODEL_SHA256 = "42bddc7d0fe1ef928d708c207a2c9bb8ab7166c2d2b28d3c6abb955e18fb7594"
IMAGE = "observation.image"
STATE = "observation.state"


def verify_model(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError(f"The SHA-256 digest of {path} does not match the published checkpoint")


def configure_runtime(args):
    if args.deps.is_dir():
        sys.path.insert(0, str(args.deps.resolve()))
    sys.path.insert(0, str(args.project.resolve()))
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("PYNPUT_BACKEND", "dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def evaluate_batch(make_env, seeds, actor, pre, post, torch_seed, pending_videos):
    import numpy as np
    import torch

    envs = [make_env() for _ in seeds]
    try:
        observations = [env.reset(seed) for env, seed in zip(envs, seeds)]
        frames = [[obs[IMAGE]] for obs in observations] if pending_videos else None
        episodes = [{"seed": seed, "return": 0.0, "max_coverage": 0.0} for seed in seeds]
        active = list(range(len(seeds)))
        torch.manual_seed(torch_seed)
        for step in range(1, envs[0].horizon + 1):
            if step % 80 == 0:
                print(f"Seeds {seeds.start}–{seeds.stop - 1}, step {step}, {len(active)} episodes active", flush=True)
            images = torch.from_numpy(np.stack([obs[IMAGE] for obs in observations]))
            states = torch.from_numpy(np.stack([obs[STATE] for obs in observations]))
            batch = {IMAGE: images.permute(0, 3, 1, 2).float().div_(255), STATE: states}
            actions = post(actor(pre(batch))).cpu().numpy()
            if actions.shape != (len(seeds), 2) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action batch at step {step}")
            remaining = []
            for index in active:
                env = envs[index]
                action = np.clip(actions[index], env.low, env.high).astype(np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                observations[index] = observation
                coverage = float(info["coverage"])
                row = episodes[index]
                row.update(steps=step, success=bool(info.get("is_success", terminated)),
                           truncated=truncated, final_coverage=coverage,
                           max_coverage=max(row["max_coverage"], coverage))
                row["return"] += reward
                if frames is not None:
                    frames[index].append(observation[IMAGE])
                if not (terminated or truncated):
                    remaining.append(index)
            if not remaining:
                break
            active = remaining
        return episodes, frames, envs[0].fps
    finally:
        for env in envs:
            env.close()


def run(args):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from act_sim.envs import PushT
    from act_sim.evaluate import write_video

    verify_model(args.weights / "model.safetensors")
    config = PreTrainedConfig.from_pretrained(str(args.weights))
    config.device = args.device
    policy = DiffusionPolicy.from_pretrained(str(args.weights), config=config, strict=True).eval()
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(args.weights),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    print(f"Official {REPOSITORY}@{REVISION} loaded on {args.device}. "
          f"{policy.diffusion.num_inference_steps} denoising steps, {config.n_action_steps} executed actions per plan.",
          flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    episodes = []
    pending_videos = {True, False}
    started = perf_counter()
    end = args.first_seed + args.episodes
    with torch.inference_mode():
        for start in range(args.first_seed, end, args.batch_size):
            seeds = range(start, min(start + args.batch_size, end))
            policy.reset()
            rows, frames, fps = evaluate_batch(PushT, seeds, policy.select_action, pre, post,
                                                args.model_seed + start, pending_videos)
            for index, row in enumerate(rows):
                success = row["success"]
                if success in pending_videos:
                    prefix = "success" if success else "failure"
                    filename = f"{prefix}_{row['seed']}.mp4"
                    write_video(args.output / filename, frames[index], fps)
                    row["video"] = filename
                    pending_videos.remove(success)
                print(f"seed={row['seed']} success={success} steps={row['steps']} "
                      f"max={row['max_coverage']:.2%} final={row['final_coverage']:.2%}", flush=True)
            episodes.extend(rows)

    result = {
        "task": "pusht",
        "checkpoint_repo": REPOSITORY,
        "revision": REVISION,
        "model_sha256": MODEL_SHA256,
        "device": args.device,
        "batch_size": args.batch_size,
        "model_seed_offset": args.model_seed,
        "n_obs_steps": config.n_obs_steps,
        "horizon": config.horizon,
        "n_action_steps": config.n_action_steps,
        "noise_scheduler": config.noise_scheduler_type,
        "denoising_steps": policy.diffusion.num_inference_steps,
        "success_count": sum(row["success"] for row in episodes),
        "episode_count": len(episodes),
        "success_rate": mean(row["success"] for row in episodes),
        "mean_max_coverage": mean(row["max_coverage"] for row in episodes),
        "mean_final_coverage": mean(row["final_coverage"] for row in episodes),
        "seconds": round(perf_counter() - started, 2),
        "episodes": episodes,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['success_count']}/{result['episode_count']} successes, "
          f"max={result['mean_max_coverage']:.2%}, final={result['mean_final_coverage']:.2%}, "
          f"{result['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent / "baseline/project")
    parser.add_argument("--deps", type=Path, default=HERE.parent / "deps")
    parser.add_argument("--weights", type=Path, default=HERE / "weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--model-seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.episodes, args.batch_size) < 1:
        parser.error("Episode count and batch size must be positive")
    configure_runtime(args)
    run(args)


if __name__ == "__main__":
    main()
