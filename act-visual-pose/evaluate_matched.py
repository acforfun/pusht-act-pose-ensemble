"""Run standard PushT rollouts for the RGB-pose ACT and both controls."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

from train_matched import HERE, runtime, save_json


IMAGE = "observation.image"
STATE = "observation.state"


def rollout_batch(seeds, mode, actor, pre, post, make_env, video_pending):
    import numpy as np
    import torch
    from pose import pose_features

    envs = [make_env() for _ in seeds]
    try:
        observations = [env.reset(seed) for env, seed in zip(envs, seeds)]
        active = list(range(len(seeds)))
        frames = [[obs[IMAGE]] for obs in observations] if video_pending else None
        episodes = [{"seed": seed, "return": 0.0, "max_coverage": 0.0} for seed in seeds]
        if mode == "pose_act":
            for row in episodes:
                row["pose_detected_steps"] = 0

        def state_for(obs):
            if mode == "pose_act":
                return np.concatenate((obs[STATE], pose_features(obs[IMAGE])))
            return obs[STATE]

        states = [state_for(obs) for obs in observations]
        for step in range(1, envs[0].horizon + 1):
            image = torch.from_numpy(np.stack([obs[IMAGE] for obs in observations]))
            batch = {IMAGE: image.permute(0, 3, 1, 2).float().div_(255),
                     STATE: torch.from_numpy(np.stack(states))}
            actions = post(actor(pre(batch))).cpu().numpy()
            if actions.shape != (len(seeds), 2) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action batch at step {step}")
            remaining = []
            for index in active:
                env = envs[index]
                action = np.clip(actions[index], env.low, env.high).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                observations[index] = obs
                if frames is not None:
                    frames[index].append(obs[IMAGE])
                row = episodes[index]
                if mode == "pose_act":
                    row["pose_detected_steps"] += int(states[index][-1])
                coverage = float(info["coverage"])
                row.update(steps=step, success=bool(info.get("is_success", terminated)), truncated=truncated,
                           max_coverage=max(row["max_coverage"], coverage), final_coverage=coverage)
                row["return"] += reward
                if not (terminated or truncated):
                    states[index] = state_for(obs)
                    remaining.append(index)
            if not remaining:
                break
            active = remaining
        return episodes, frames, envs[0].fps
    finally:
        for env in envs:
            env.close()


def evaluate(args, name, checkpoint):
    import torch
    from act_sim.envs import PushT
    from act_sim.evaluate import load_policy, write_video
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

    model, pre, post = load_policy(checkpoint, args.device)
    model.eval()
    expected_shape = (7,) if name == "pose_act" else (2,)
    if tuple(model.config.input_features[STATE].shape) != expected_shape:
        raise ValueError(f"Unexpected state shape for {name}")
    ensemble = ACTTemporalEnsembler(0.02, model.config.chunk_size)

    def actor(batch):
        return ensemble.update(model.predict_action_chunk(batch))

    directory = args.output / name
    directory.mkdir()
    episodes = []
    videos_pending = {True, False}
    started = perf_counter()
    end = args.first_seed + args.episodes
    with torch.inference_mode():
        for start in range(args.first_seed, end, args.batch_size):
            model.reset()
            ensemble.reset()
            seeds = range(start, min(start + args.batch_size, end))
            rows, frames, fps = rollout_batch(seeds, name, actor, pre, post, PushT, videos_pending)
            for index, row in enumerate(rows):
                success = row["success"]
                if success in videos_pending:
                    prefix = "success" if success else "failure"
                    filename = f"{prefix}_{row['seed']}.mp4"
                    write_video(directory / filename, frames[index], fps)
                    row["video"] = filename
                    videos_pending.remove(success)
            episodes.extend(rows)
            print(f"{name}: completed {len(episodes)}/{args.episodes} rollouts", flush=True)

    result = {"group": name, "state_dims": expected_shape[0], "batch_size": args.batch_size,
              "n_action_steps": 1, "temporal_ensemble_coeff": 0.02,
              "episode_count": len(episodes), "success_count": sum(row["success"] for row in episodes),
              "mean_max_coverage": mean(row["max_coverage"] for row in episodes),
              "mean_final_coverage": mean(row["final_coverage"] for row in episodes),
              "seconds": round(perf_counter() - started, 2), "episodes": episodes}
    if name == "pose_act":
        result["pose_detection_rate"] = (sum(row["pose_detected_steps"] for row in episodes)
                                         / sum(row["steps"] for row in episodes))
    save_json(directory / "metrics.json", result)
    print(f"{name}: {result['success_count']}/{len(episodes)}, max={result['mean_max_coverage']:.2%}, "
          f"final={result['mean_final_coverage']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent / "baseline/project")
    parser.add_argument("--deps", type=Path, default=HERE.parent / "deps")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=6000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.batch_size, args.episodes) < 1:
        parser.error("Episode count and batch size must be positive")
    runtime(args)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = {
        "pose_act": args.models / "pose_act",
        "matched_act": args.models / "matched_act",
        "original_act": args.project / "runs/pusht-act/checkpoints/036000",
    }
    for name, checkpoint in checkpoints.items():
        evaluate(args, name, checkpoint)


if __name__ == "__main__":
    main()
