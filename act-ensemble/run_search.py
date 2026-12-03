"""Compare LeRobot ACT temporal-ensemble coefficients on independent PushT seeds."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
DEFAULT_COEFFICIENTS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15)
BASELINE = 0.01
IMAGE = "observation.image"
STATE = "observation.state"


def configure_runtime(dependencies):
    if dependencies:
        if not dependencies.is_dir():
            raise FileNotFoundError(dependencies)
        sys.path.insert(0, str(dependencies.resolve()))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("PYNPUT_BACKEND", "dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.dont_write_bytecode = True


def rollout_batch(make_env, seeds, act, pre, post):
    import numpy as np
    import torch

    envs = [make_env() for _ in seeds]
    try:
        observations = [env.reset(seed) for env, seed in zip(envs, seeds)]
        episodes = [{"seed": seed, "return": 0.0, "max_coverage": 0.0} for seed in seeds]
        active = list(range(len(seeds)))
        for step in range(1, envs[0].horizon + 1):
            images = torch.from_numpy(np.stack([obs[IMAGE] for obs in observations]))
            states = torch.from_numpy(np.stack([obs[STATE] for obs in observations]))
            batch = {IMAGE: images.permute(0, 3, 1, 2).float().div_(255), STATE: states}
            actions = post(act(pre(batch))).cpu().numpy()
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
                row.update(
                    steps=step,
                    success=bool(info.get("is_success", terminated)),
                    truncated=truncated,
                    max_coverage=max(row["max_coverage"], coverage),
                    final_coverage=coverage,
                )
                row["return"] += reward
                if not (terminated or truncated):
                    remaining.append(index)
            if not remaining:
                break
            active = remaining
        return episodes
    finally:
        for env in envs:
            env.close()


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_coefficient(args, model, make_env, coefficient, first_seed, count, phase):
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

    policy, pre, post = model
    directory = args.output / f"coef_{coefficient:.3f}"
    directory.mkdir(exist_ok=True)
    config = {
        "temporal_ensemble_coeff": coefficient,
        "n_action_steps": 1,
        "chunk_size": policy.config.chunk_size,
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "batch_size": args.batch_size,
    }
    write_json(directory / "配置.json", config)
    started = perf_counter()
    rows = []
    ensemble = ACTTemporalEnsembler(coefficient, policy.config.chunk_size)

    def act(batch):
        return ensemble.update(policy.predict_action_chunk(batch))

    end = first_seed + count
    for start in range(first_seed, end, args.batch_size):
        ensemble.reset()
        policy.reset()
        seeds = range(start, min(start + args.batch_size, end))
        rows.extend(rollout_batch(make_env, seeds, act, pre, post))

    result = {
        **config,
        "phase": phase,
        "seed_start": first_seed,
        "seed_end": end - 1,
        "episode_count": len(rows),
        "success_count": sum(row["success"] for row in rows),
        "mean_max_coverage": mean(row["max_coverage"] for row in rows),
        "mean_final_coverage": mean(row["final_coverage"] for row in rows),
        "seconds": round(perf_counter() - started, 2),
        "episodes": rows,
    }
    filename = "验证结果.json" if phase == "validation" else "独立测试结果.json"
    write_json(directory / filename, result)
    print(f"{phase} {coefficient:.3f}: {result['success_count']}/{len(rows)} "
          f"max={result['mean_max_coverage']:.2%} final={result['mean_final_coverage']:.2%} "
          f"({result['seconds']:.1f}s)", flush=True)
    return result


def result_score(result):
    return result["success_count"], result["mean_final_coverage"], result["mean_max_coverage"]


def write_summary(output, validation, independent, challenger):
    def table(rows, phase):
        count = rows[0]["episode_count"]
        seeds = f"{rows[0]['seed_start']}–{rows[0]['seed_end']}"
        lines = [f"## {phase}（种子 {seeds}，每组 {count} 回合）", "",
                 "| 时间集成系数 | 成功回合 | 平均最高覆盖率 | 平均最终覆盖率 |",
                 "| ---: | ---: | ---: | ---: |"]
        for r in sorted(rows, key=lambda r: r["temporal_ensemble_coeff"]):
            lines.append(f"| {r['temporal_ensemble_coeff']:.3f} | {r['success_count']}/{count} | "
                         f"{r['mean_max_coverage']:.2%} | {r['mean_final_coverage']:.2%} |")
        return lines

    best = max(validation, key=result_score)["temporal_ensemble_coeff"]
    baseline, tested = independent
    if result_score(tested) > result_score(baseline):
        preferred = f"独立测试按上述指标排序，`{challenger:.3f}` 在本轮排在基线 `0.010` 前面。"
    else:
        preferred = f"独立测试支持保留基线 `0.010`。"
    delta_final = 100 * (tested["mean_final_coverage"] - baseline["mean_final_coverage"])
    delta_peak = 100 * (tested["mean_max_coverage"] - baseline["mean_max_coverage"])
    content = [
        "# PushT 时间集成系数优化结果", "",
        "所有方案使用同一个 36,000 步 ACT 检查点，每执行一步重新预测。",
        "排名依次比较成功数、平均最终覆盖率、平均最高覆盖率。", "",
        *table(validation, "验证"), "",
        f"验证集第一名为 `{best:.3f}`，送入独立测试的候选值为 `{challenger:.3f}`。", "",
        *table(independent, "独立测试"), "", preferred,
        f"候选值相对基线的平均最高覆盖率变化为 **{delta_peak:+.2f} 个百分点**，"
        f"平均最终覆盖率变化为 **{delta_final:+.2f} 个百分点**。", "",
    ]
    (output / "结果汇总.md").write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent / "baseline/project")
    parser.add_argument("--deps", type=Path, default=HERE.parent / "deps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--validation-start", type=int, default=4000)
    parser.add_argument("--validation-episodes", type=int, default=50)
    parser.add_argument("--test-start", type=int, default=5000)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--coefficients", type=float, nargs="+", default=DEFAULT_COEFFICIENTS)
    args = parser.parse_args()
    if min(args.batch_size, args.validation_episodes, args.test_episodes) < 1:
        parser.error("Batch size and episode counts must be positive")
    names = [f"{c:.3f}" for c in args.coefficients]
    if len(set(names)) != len(names) or any(not math.isfinite(c) for c in args.coefficients):
        parser.error("Coefficients must be finite and distinct to three decimal places")
    if BASELINE not in args.coefficients or len(args.coefficients) < 2:
        parser.error("Include the 0.01 baseline and at least one other coefficient")
    validation_seeds = range(args.validation_start, args.validation_start + args.validation_episodes)
    test_seeds = range(args.test_start, args.test_start + args.test_episodes)
    if set(validation_seeds).intersection(test_seeds):
        parser.error("Validation and test seeds must be disjoint")

    configure_runtime(args.deps)
    sys.path.insert(0, str(args.project.resolve()))
    import torch
    from act_sim.envs import PushT
    from act_sim.evaluate import load_policy

    args.checkpoint = (args.checkpoint or args.project / "runs/pusht-act/checkpoints/036000").resolve()
    model = load_policy(args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        validation = [run_coefficient(args, model, PushT, c, args.validation_start,
                                      args.validation_episodes, "validation") for c in args.coefficients]
        challenger = max((r for r in validation if r["temporal_ensemble_coeff"] != BASELINE),
                         key=result_score)["temporal_ensemble_coeff"]
        print(f"Independent test: {BASELINE:.3f} vs {challenger:.3f}", flush=True)
        independent = [run_coefficient(args, model, PushT, c, args.test_start,
                                       args.test_episodes, "test") for c in (BASELINE, challenger)]
    write_summary(args.output, validation, independent, challenger)


if __name__ == "__main__":
    main()
