"""Fetch the pinned published checkpoint and its inference processors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from evaluate_diffusion import REPOSITORY, REVISION, verify_model


MODEL_BYTES = 1050861472
ARTIFACTS = {
    "config.json": 1633,
    "model.safetensors": MODEL_BYTES,
    "policy_preprocessor.json": None,
    "policy_postprocessor.json": None,
    "policy_preprocessor_step_3_normalizer_processor.safetensors": 504,
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": 504,
}


def fetch(endpoint, directory, filename, expected_size, model_url=None):
    target = directory / filename
    if target.is_file() and (expected_size is None or target.stat().st_size == expected_size):
        if filename == "model.safetensors":
            verify_model(target)
        return

    partial = directory / f"{filename}{'.mirror' if model_url else ''}.part"
    offset = partial.stat().st_size if partial.exists() else 0
    url = model_url or f"{endpoint.rstrip('/')}/{REPOSITORY}/resolve/{REVISION}/{filename}?download=true"
    headers = {"Range": f"bytes={offset}-"} if offset and offset != expected_size else {}
    if not (offset and offset == expected_size):
        with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            repo_commit = response.headers.get("X-Repo-Commit")
            if repo_commit and repo_commit != REVISION:
                raise ValueError(f"Unexpected revision for {filename}: {repo_commit}")
            append = response.status_code == 206
            if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Unexpected Content-Range for {filename}")
            received = offset if append else 0
            last_update = received
            with partial.open("ab" if append else "wb") as stream:
                for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                    stream.write(block)
                    received += len(block)
                    if received - last_update >= 128 * 1024 * 1024:
                        print(f"{filename} {received:,}/{expected_size:,} bytes", flush=True)
                        last_update = received
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise ValueError(f"Unexpected size for {filename}: {partial.stat().st_size}")
    if filename == "model.safetensors":
        verify_model(partial)
    partial.replace(target)
    print(f"Ready: {filename} ({target.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-url", help="Alternate URL for the same byte-for-byte model")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads = [pool.submit(fetch, args.endpoint, args.directory, name, size,
                                 args.model_url if name == "model.safetensors" else None)
                     for name, size in ARTIFACTS.items()]
        for download in downloads:
            download.result()


if __name__ == "__main__":
    main()
