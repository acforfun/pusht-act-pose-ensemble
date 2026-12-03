"""Audit image pose accuracy with simulator state used only as an evaluation label."""

import argparse
from pathlib import Path

from train_matched import HERE, runtime, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent / "baseline/project")
    parser.add_argument("--deps", type=Path, default=HERE.parent / "deps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime(args)

    import numpy as np
    from act_sim.envs import PushT
    from pose import CENTROID_OFFSET, estimate_pose

    env = PushT()
    errors = []
    seeds = range(100, 300)
    try:
        for seed in seeds:
            frame = env.reset(seed)["observation.image"]
            prediction = estimate_pose(frame)
            if prediction is None:
                continue
            center, axis = prediction
            block = env.env.unwrapped.block
            true_center = np.array(block.local_to_world((0, CENTROID_OFFSET))) / 512
            true_axis = np.array([-np.sin(block.angle), np.cos(block.angle)])
            errors.append((float(np.linalg.norm(center - true_center) * 96),
                           float(np.rad2deg(np.arccos(np.clip(axis @ true_axis, -1, 1))))))
    finally:
        env.close()
    median = np.quantile(errors, 0.5, axis=0)
    p95 = np.quantile(errors, 0.95, axis=0)
    result = {"frames": len(seeds), "detected": len(errors), "median_center_error_px": median[0],
              "p95_center_error_px": p95[0], "median_angle_error_deg": median[1], "p95_angle_error_deg": p95[1]}
    save_json(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
