"""In-memory, timestamp-aligned reader for the packaged PushT demonstration split."""

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from pose import pose_features

IMAGE = "observation.image"
STATE = "observation.state"
ACTION = "action"


def only_file(root, pattern):
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one file at {root / pattern}, found {len(matches)}")
    return matches[0]


class Demonstrations:
    def __init__(self, root, chunk_size):
        video_key = f"videos/{IMAGE}"
        columns = ["index", "episode_index", "timestamp", STATE, ACTION]
        rows = pq.read_table(only_file(root, "data/*/*.parquet"), columns=columns)
        rows = rows.sort_by("index")
        if not np.array_equal(rows["index"].to_numpy(), np.arange(len(rows))):
            raise ValueError("Expected contiguous observation indices")
        episode_column = rows["episode_index"].to_numpy()
        metadata = pq.read_table(only_file(root, "meta/episodes/*/*.parquet")).to_pylist()
        ends = np.empty(len(rows), dtype=np.int64)
        expected_ts = np.empty(len(rows), dtype=np.float64)
        timestamps = rows["timestamp"].to_numpy()
        for episode in metadata:
            start = episode["dataset_from_index"]
            end = episode["dataset_to_index"]
            if (episode[f"{video_key}/chunk_index"] or episode[f"{video_key}/file_index"]
                    or not np.all(episode_column[start:end] == episode["episode_index"])):
                raise ValueError("Unexpected episode/video layout")
            ends[start:end] = end - 1
            expected_ts[start:end] = timestamps[start:end] + episode[f"{video_key}/from_timestamp"]

        images = np.empty((len(rows), 96, 96, 3), dtype=np.uint8)
        video_ts = []
        video_path = only_file(root, f"{video_key}/*/*.mp4")
        with av.open(str(video_path)) as video:
            for index, frame in enumerate(video.decode(video=0)):
                images[index] = frame.to_ndarray(format="rgb24")
                video_ts.append(frame.time)
        if len(video_ts) != len(rows) or not np.allclose(video_ts, expected_ts, rtol=0, atol=1e-3):
            raise ValueError("Demonstration frame timestamps do not match parquet observations")

        self.images = torch.from_numpy(images).permute(0, 3, 1, 2)
        self.states = torch.tensor(rows[STATE].to_pylist(), dtype=torch.float32)
        action = torch.tensor(rows[ACTION].to_pylist(), dtype=torch.float32)
        targets = np.arange(len(rows))[:, None] + np.arange(chunk_size)
        self.padding = torch.from_numpy(targets > ends[:, None])
        self.actions = action[torch.from_numpy(np.minimum(targets, ends[:, None]))]
        print(f"Loaded and aligned {len(rows)} {root.name} frames from {len(metadata)} episodes", flush=True)

    def __len__(self):
        return len(self.states)

    def batch(self, indices, poses=None):
        state = self.states[indices]
        if poses is not None:
            state = torch.cat((state, poses[indices]), dim=-1)
        return {
            IMAGE: self.images[indices].float().div_(255),
            STATE: state,
            ACTION: self.actions[indices],
            "action_is_pad": self.padding[indices],
        }

    def poses(self):
        features = torch.from_numpy(np.stack([pose_features(frame.numpy()) for frame in self.images.permute(0, 2, 3, 1)]))
        print(f"Detected visual pose in {features[:, -1].sum().item():.0f}/{len(features)} frames", flush=True)
        return features

    def verify(self, root, chunk_size):
        from act_sim.data import load_dataset

        reference = load_dataset(root, "lerobot/pusht_train", chunk_size, 10)
        for index in np.linspace(0, len(self) - 1, 12, dtype=int):
            cached = self.batch([index])
            row = reference[int(index)]
            for key in (IMAGE, STATE, ACTION, "action_is_pad"):
                torch.testing.assert_close(cached[key][0], row[key], rtol=0, atol=0)
        print("12 frames, states, action chunks and padding masks matched LeRobot exactly", flush=True)
