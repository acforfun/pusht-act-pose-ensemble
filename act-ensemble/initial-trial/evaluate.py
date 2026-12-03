"""Evaluate PushT policies with fixed seeds and compare ACT ensemble rules."""

import argparse
import os
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

PACKAGE = Path(__file__).resolve().parent
dependencies = Path(os.environ.get("PUSHT_DEPS", PACKAGE / "deps"))
if dependencies.is_dir():
    sys.path.insert(0, str(dependencies))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("PYNPUT_BACKEND", "dummy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch


IMAGE = "observation.image"
STATE = "observation.state"


@dataclass(frozen=True)
class EnsembleSetting:
    coefficient: float = 0.01
    window: int | None = None
    consensus: bool = False


SETTINGS = {
    "reference": EnsembleSetting(),
    "uniform": EnsembleSetting(coefficient=0.0),
    "older-005": EnsembleSetting(coefficient=0.05),
    "older-015": EnsembleSetting(coefficient=0.15),
    "newer-010": EnsembleSetting(coefficient=-0.10),
    "consensus": EnsembleSetting(consensus=True),
    "consensus-6": EnsembleSetting(window=6, consensus=True),
    "recent-4": EnsembleSetting(window=4),
}


class TemporalEnsemble:
    """Combine the forecasts aligned to the current environment step."""

    def __init__(self, setting):
        self.setting = setting
        self.history = deque()

    def reset(self):
        self.history.clear()

    def update(self, chunk):
        window = min(self.setting.window or chunk.shape[1], chunk.shape[1])
        if len(self.history) == window:
            self.history.popleft()
        self.history.append(chunk)

        count = len(self.history)
        aligned = torch.stack([part[:, count - index - 1] for index, part in enumerate(self.history)], dim=1)
        weights = torch.exp(-self.setting.coefficient * torch.arange(count, device=chunk.device))
        if self.setting.consensus and count >= 3:
            # A majority of similar forecasts limits averages between conflicting motion plans.
            # The anchor is the forecast with the tightest majority neighborhood.
            distances = torch.cdist(aligned, aligned)
            neighbor_count = count // 2 + 1
            closest_dists, closest_indices = distances.topk(neighbor_count, dim=-1, largest=False)
            anchors = closest_dists.mean(dim=-1).argmin(dim=-1)
            neighbors = closest_indices[torch.arange(chunk.shape[0], device=chunk.device), anchors]
            aligned = torch.gather(aligned, 1, neighbors[..., None].expand(-1, -1, chunk.shape[-1]))
            weights = weights[neighbors]
        weights = weights.unsqueeze(-1)
        return (aligned * weights).sum(dim=1) / weights.sum(dim=-2)


def stack_observations(observations):
    images = torch.from_numpy(np.stack([observation[IMAGE] for observation in observations]))
    states = torch.from_numpy(np.stack([observation[STATE] for observation in observations]))
    return {IMAGE: images.permute(0, 3, 1, 2).float().div_(255), STATE: states}


def rollout_batch(make_env, seeds, actor, pre, post):
    envs = [make_env() for _ in seeds]
    try:
        observations = [env.reset(seed) for env, seed in zip(envs, seeds)]
        episodes = [dict(seed=seed, steps=0, success=False, truncated=False, **{"return": 0.0},
                         max_coverage=0.0, final_coverage=0.0) for seed in seeds]
        active = list(range(len(seeds)))
        for step in range(1, envs[0].horizon + 1):
            actions = post(actor(pre(stack_observations(observations)))).cpu().numpy()
            if actions.shape != (len(seeds), 2) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action batch at step {step}")
            remaining = []
            for index in active:
                env = envs[index]
                action = np.clip(actions[index], env.low, env.high).astype(np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                observations[index] = observation
                coverage = float(info["coverage"])
                episode = episodes[index]
                episode.update(steps=step, success=bool(info.get("is_success", terminated)),
                               truncated=truncated, max_coverage=max(episode["max_coverage"], coverage),
                               final_coverage=coverage)
                episode["return"] += reward
                if not (terminated or truncated):
                    remaining.append(index)
            if not remaining:
                break
            active = remaining
        return episodes
    finally:
        for env in envs:
            env.close()


def save_result(directory, name, rows, seconds, **metadata):
    result = {
        "method": name,
        **metadata,
        "episodes": rows,
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "mean_max_coverage": float(np.mean([row["max_coverage"] for row in rows])),
        "mean_final_coverage": float(np.mean([row["final_coverage"] for row in rows])),
        "seconds": round(seconds, 2),
    }
    print(f"{name}: {sum(row['success'] for row in rows)}/{len(rows)}, "
          f"max={result['mean_max_coverage']:.2%}, final={result['mean_final_coverage']:.2%}, "
          f"{seconds:.1f}s", flush=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def evaluate_act(args, make_env):
    from act_sim.evaluate import load_policy
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

    checkpoint = args.checkpoint or args.project / "runs/pusht-act/checkpoints/036000"
    policy, pre, post = load_policy(checkpoint, args.device)
    for name in args.methods:
        ensemble = (
            ACTTemporalEnsembler(0.01, policy.config.chunk_size)
            if name == "reference"
            else TemporalEnsemble(SETTINGS[name])
        )
        started = perf_counter()
        rows = []
        for begin in range(0, len(args.seeds), args.batch_size):
            ensemble.reset()
            policy.reset()
            current_seeds = args.seeds[begin:begin + args.batch_size]

            def actor(observation):
                return ensemble.update(policy.predict_action_chunk(observation))

            rows.extend(rollout_batch(make_env, current_seeds, actor, pre, post))
        save_result(args.output, name, rows, perf_counter() - started, checkpoint=str(checkpoint),
                    batch_size=args.batch_size, setting=vars(SETTINGS[name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path,
                        default=PACKAGE.parent.parent / "baseline/project")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--methods", nargs="+", choices=SETTINGS, default=["reference", "older-015"])
    args = parser.parse_args()
    if args.episodes < 1 or args.batch_size < 1:
        parser.error("--episodes and --batch-size must be positive")
    args.seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    sys.path.insert(0, str(args.project.resolve()))
    from act_sim.envs import PushT

    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        evaluate_act(args, PushT)


if __name__ == "__main__":
    main()
