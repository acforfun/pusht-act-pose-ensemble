"""Acquire public data, replay Lift actions, and prepare trajectory-level splits."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from .envs import ACTION, IMAGE, STATE, Lift, read_lift_metadata

PUSHT_REPO = "lerobot/pusht"
PUSHT_REVISION = "7628202a2180972f291ba1bc6723834921e72c19"
LIFT_REPO = "local/lift_ph"
LIFT_URL = "https://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/demo_v141.hdf5"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_lift(path):
    import h5py
    from shutil import copyfileobj

    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        download = Path(temporary) / path.name
        try:
            with urlopen(LIFT_URL, timeout=60) as response, download.open("wb") as target:
                copyfileobj(response, target)
        except URLError as error:
            raise RuntimeError(f"Could not download Lift PH from {LIFT_URL}: {error.reason}") from error
        with h5py.File(download, "r") as demos:
            read_lift_metadata(demos)
            if len(demos["data"]) != 200:
                raise ValueError("Expected 200 Lift PH demonstrations")
        download.rename(path)


def load_dataset(root, repo_id, chunk=None, fps=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not (root / "meta/info.json").is_file():
        raise FileNotFoundError(f"Missing v3.0 dataset metadata under {root}")
    timestamps = {ACTION: [step / fps for step in range(chunk)]} if chunk else None
    return LeRobotDataset(
        repo_id, root=root, delta_timestamps=timestamps, video_backend="pyav"
    )


def prepare_pusht(root):
    from huggingface_hub import snapshot_download

    snapshot_download(
        PUSHT_REPO,
        repo_type="dataset",
        revision=PUSHT_REVISION,
        local_dir=root,
        allow_patterns=["meta/**", "data/**", "videos/**"],
    )
    data = load_dataset(root, PUSHT_REPO, chunk=10, fps=10)
    if (data.num_episodes, data.num_frames, data.fps) != (206, 25650, 10):
        raise ValueError("Unexpected PushT dataset counts or frame rate")
    check_dataset(data, 10)
    save_json(root / "source.json", {"repo_id": PUSHT_REPO, "revision": PUSHT_REVISION})


def demo_names(group):
    return sorted(group, key=lambda key: int(key.rsplit("_", 1)[1]))


def bounded_actions(actions, env):
    if actions.ndim != 2 or actions.shape[1:] != env.low.shape or not len(actions):
        raise ValueError(f"Actions {actions.shape} do not match simulator {env.low.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Demo contains nonfinite actions")
    # robosuite clips normalized control commands internally. Train on the effective command.
    clipped = np.clip(actions, env.low, env.high)
    return clipped, int(np.count_nonzero(np.any(abs(actions - clipped) > 1e-5, axis=1)))


def replay_lift(path, count=3, video=None):
    import h5py

    results = []
    with h5py.File(path, "r") as file:
        group = file["data"]
        names = demo_names(group)[:count]
        if not names:
            raise ValueError("No Lift demonstrations found")
        horizon = max(len(group[name]["actions"]) for name in names)
        env = Lift(read_lift_metadata(file), camera=video is not None, replay_horizon=horizon)
        try:
            for index, name in enumerate(names):
                demo = group[name]
                actions, clipped_steps = bounded_actions(demo["actions"][:], env)
                env.restore_episode(demo)
                frames = [env.observe()[IMAGE]] if video is not None and index == 0 else None
                first_success = None
                for step, action in enumerate(actions, 1):
                    _, success, _, _ = env.advance(action)
                    if frames is not None:
                        frames.append(env.observe()[IMAGE])
                    if success:
                        first_success = step
                        break
                if frames is not None:
                    from .evaluate import write_video

                    write_video(video, frames, env.fps)
                results.append({
                    "demo": name, "success": first_success is not None,
                    "first_success_step": first_success, "clipped_action_steps": clipped_steps,
                })
        finally:
            env.close()
    return results


def prepare_lift(path, root):
    import h5py
    import robosuite
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if root.exists():
        raise FileExistsError(root)
    results = replay_lift(path)
    if len(results) < 3 or not all(result["success"] for result in results):
        raise RuntimeError(f"Lift action replay failed: {results}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as file, TemporaryDirectory(dir=root.parent) as temporary:
        group = file["data"]
        metadata = read_lift_metadata(file)
        env = Lift(metadata)
        output = Path(temporary) / "dataset"
        try:
            names = demo_names(group)
            env.restore_episode(group[names[0]])
            obs = env.observe()
            data = LeRobotDataset.create(
                LIFT_REPO,
                fps=env.fps,
                root=output,
                robot_type="panda",
                features={
                    IMAGE: {"dtype": "image", "shape": obs[IMAGE].shape, "names": ["height", "width", "channel"]},
                    STATE: {"dtype": "float32", "shape": obs[STATE].shape, "names": None},
                    ACTION: {"dtype": "float32", "shape": env.low.shape, "names": None},
                },
                use_videos=False,
            )
            total_clipped = 0
            for name in names:
                demo = group[name]
                actions, clipped_steps = bounded_actions(demo["actions"][:], env)
                total_clipped += clipped_steps
                if len(actions) != len(demo["states"]):
                    raise ValueError(f"State/action length mismatch: {name}")
                env.restore_episode(demo)
                for state, action in zip(demo["states"], actions):
                    env.restore_state(state)
                    data.add_frame(
                        {**env.observe(), ACTION: action.astype(np.float32), "task": "Lift the cube"}
                    )
                data.save_episode()
                print(f"Converted {name} ({len(actions)} frames)", flush=True)
            data.finalize()
            check_dataset(load_dataset(output, LIFT_REPO, chunk=env.fps, fps=env.fps), env.fps)
        finally:
            env.close()
        save_json(output / "lift_env.json", metadata)
        save_json(
            output / "source.json",
            {"source": path.name, "sha256": fingerprint(path), "robosuite": robosuite.__version__,
             "replay": results, "clipped_action_steps": total_clipped},
        )
        output.rename(root)


def episode_split(count, seed=42):
    if count < 2:
        raise ValueError("At least two complete trajectories are required")
    shuffled = np.random.default_rng(seed).permutation(count).tolist()
    validation_count = max(1, round(count * 0.1))
    return {"train": sorted(shuffled[validation_count:]), "val": sorted(shuffled[:validation_count])}


def split_data(task, source, output):
    from lerobot.datasets.dataset_tools import split_dataset

    if output.exists():
        raise FileExistsError(output)
    repo = PUSHT_REPO if task == "pusht" else LIFT_REPO
    data = load_dataset(source, repo)
    splits = episode_split(data.num_episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        split_dataset(data, splits, output_dir=temporary)
        manifest = {"task": task, "repo_id": repo, "fps": data.fps, "episodes": splits}
        save_json(Path(temporary) / "split.json", manifest)
        provenance = source / "source.json"
        if provenance.is_file():
            save_json(Path(temporary) / "source.json", json.loads(provenance.read_text()))
        Path(temporary).rename(output)


def check_dataset(data, chunk):
    first = data[0]
    last_index = int(data.meta.episodes[0]["dataset_to_index"]) - 1
    last = data[last_index]
    if tuple(first[IMAGE].shape) != (3, 96, 96) or not ((first[IMAGE] >= 0) & (first[IMAGE] <= 1)).all():
        raise ValueError("Expected 96x96 RGB scaled to [0, 1]")
    if first[ACTION].ndim != 2 or first[ACTION].shape[0] != chunk or first[STATE].ndim != 1:
        raise ValueError("Unexpected ACT action chunk or state shape")
    if last["action_is_pad"][0] or not last["action_is_pad"][1:].all():
        raise ValueError("Action timestamps crossed an episode boundary")
    if not (last[ACTION][1:] == last[ACTION][0]).all():
        raise ValueError("Action padding should repeat the last available action")
