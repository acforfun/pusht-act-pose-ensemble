"""Run the supplied PushT training with an equivalent in-memory video decoder."""

from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import lerobot_dataset

import pusht_improve


original_decode = lerobot_dataset.decode_video_frames
decoded_videos = {}


def get_frames(path):
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        timestamps = np.empty(stream.frames, dtype=np.float32)
        rgb = np.empty((stream.frames, 3, stream.height, stream.width), dtype=np.uint8)
        count = 0
        for index, frame in enumerate(video.decode(stream)):
            timestamps[index] = frame.pts * frame.time_base
            rgb[index] = frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
            count += 1
    if count != len(timestamps) or not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"Cannot index video timestamps for {path}")
    print(f"Cached {count} RGB frames from {path.name}", flush=True)
    return timestamps, rgb


def decode_from_memory(video_path, timestamps, tolerance_s, backend=None):
    path = Path(video_path).resolve()
    if backend != "pyav":
        return original_decode(path, timestamps, tolerance_s, backend)
    if path not in decoded_videos:
        decoded_videos[path] = get_frames(path)
    frame_ts, frames = decoded_videos[path]
    query = np.asarray(timestamps, dtype=np.float32)
    right = np.searchsorted(frame_ts, query).clip(0, len(frame_ts) - 1)
    left = (right - 1).clip(0)
    closest = np.where(abs(frame_ts[left] - query) <= abs(frame_ts[right] - query), left, right)
    if np.any(abs(frame_ts[closest] - query) >= tolerance_s):
        return original_decode(path, timestamps, tolerance_s, backend)
    return torch.from_numpy(frames[closest]).to(torch.float32) / 255


def check_equivalence(train_root):
    dataset = pusht_improve.load_pusht_dataset(train_root, "lerobot/pusht_train", None)
    keys = dataset.meta.video_keys
    if keys != [pusht_improve.IMAGE]:
        raise ValueError(f"Unexpected video keys {keys}")
    for idx in np.linspace(0, len(dataset) - 1, 48, dtype=int):
        lerobot_dataset.decode_video_frames = original_decode
        reference = dataset[int(idx)][pusht_improve.IMAGE]
        lerobot_dataset.decode_video_frames = decode_from_memory
        cached = dataset[int(idx)][pusht_improve.IMAGE]
        torch.testing.assert_close(cached, reference, rtol=0, atol=0)
    print("Verified 48 decoded samples against LeRobot PyAV, pixel for pixel", flush=True)


if __name__ == "__main__":
    args = pusht_improve.build_parser().parse_args()
    check_equivalence(args.splits / "train")
    args.func(args)
