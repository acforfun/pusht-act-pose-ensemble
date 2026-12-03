"""Command-line entry point for the Lift and PushT ACT project."""

import argparse
import json
import sys
from pathlib import Path

from .data import download_lift, prepare_lift, prepare_pusht, replay_lift, split_data
from .evaluate import TEST_SEEDS, VALIDATION_SEEDS, evaluate, select
from .train import torch_device, train

TASKS = ("lift", "pusht")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def add_evaluation_options(parser):
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--lift-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("diagnose", help="Check PyTorch CUDA with a GPU tensor operation")
    download = commands.add_parser("download-lift", help="Download the public Lift PH HDF5")
    download.add_argument("hdf5", type=Path)
    replay = commands.add_parser("replay-lift", help="Replay recorded actions starting from saved state")
    replay.add_argument("hdf5", type=Path)
    replay.add_argument("--count", type=positive, default=3)
    replay.add_argument("--video", type=Path)
    lift = commands.add_parser("prepare-lift", help="Render Lift RGB and export LeRobot v3.0")
    lift.add_argument("hdf5", type=Path)
    lift.add_argument("dataset", type=Path)
    pusht = commands.add_parser("prepare-pusht", help="Download and validate the pinned PushT dataset")
    pusht.add_argument("dataset", type=Path)
    split = commands.add_parser("split", help="Create deterministic train and validation datasets")
    split.add_argument("task", choices=TASKS)
    split.add_argument("dataset", type=Path)
    split.add_argument("output", type=Path)
    training = commands.add_parser("train", help="Train a visual ACT policy")
    training.add_argument("task", choices=TASKS)
    training.add_argument("--splits", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    training.add_argument("--batch-size", type=positive, default=8)
    training.add_argument("--workers", type=int, default=4)
    training.add_argument("--steps", type=positive, default=20000)
    training.add_argument("--checkpoint-every", type=positive, default=5000)
    training.add_argument("--resume", type=Path, help="Resume from the numbered checkpoint directory")
    training.add_argument("--overfit", action="store_true", help="Repeat a single minibatch")
    training.add_argument("--stop-on-overfit", action="store_true", help="Monitor train and validation action MAE and stop on persistent divergence")
    training.add_argument("--no-pretrained-backbone", action="store_true")
    eval_parser = commands.add_parser("eval", help="Run closed-loop evaluation or a random baseline")
    add_evaluation_options(eval_parser)
    actor = eval_parser.add_mutually_exclusive_group(required=True)
    actor.add_argument("--checkpoint", type=Path)
    actor.add_argument("--random", action="store_true")
    eval_parser.add_argument("--seed-set", choices=("test", "validation"), default="test")
    eval_parser.add_argument("--episodes", type=positive, help="Limit the seed set for smoke tests")
    eval_parser.add_argument("--no-video", action="store_true")
    selection = commands.add_parser("select", help="Evaluate and select a checkpoint on validation seeds")
    add_evaluation_options(selection)
    selection.add_argument("--run", type=Path, required=True)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "diagnose":
        import torch

        print(json.dumps({
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "visible_cuda_devices": torch.cuda.device_count(),
            "nvidia_device_nodes": sorted(str(path) for path in Path("/dev").glob("nvidia*")),
        }, indent=2), flush=True)
        torch_device("cuda")
        print(torch.cuda.get_device_name(0))
    elif args.command == "download-lift":
        download_lift(args.hdf5)
    elif args.command == "replay-lift":
        results = replay_lift(args.hdf5, args.count, args.video)
        print(json.dumps(results, indent=2))
        return 0 if all(result["success"] for result in results) else 1
    elif args.command == "prepare-lift":
        prepare_lift(args.hdf5, args.dataset)
    elif args.command == "prepare-pusht":
        prepare_pusht(args.dataset)
    elif args.command == "split":
        split_data(args.task, args.dataset, args.output)
    elif args.command == "train":
        if args.workers < 0:
            parser.error("--workers must be nonnegative")
        train(args)
    elif args.command == "eval":
        if args.checkpoint is not None:
            torch_device(args.device)
        seeds = TEST_SEEDS if args.seed_set == "test" else VALIDATION_SEEDS
        if args.episodes is not None:
            seeds = seeds[:args.episodes]
        summary = evaluate(
            args.task, args.lift_metadata, args.output, seeds,
            args.checkpoint, args.device, video=not args.no_video,
        )
        print(json.dumps({key: value for key, value in summary.items() if key != "episodes"}, indent=2))
    elif args.command == "select":
        torch_device(args.device)
        print(json.dumps(select(args.task, args.lift_metadata, args.run, args.output, args.device), indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
