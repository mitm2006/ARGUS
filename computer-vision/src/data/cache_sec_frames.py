"""Pre-extract 256x256 JPEG-encoded frame sequences for fast 4 GB VRAM training.

Decodes each clip in scvd_inventory.csv (sec_split) once and stores up to
`max_frames` (default 24) evenly spaced frames as JPEG byte buffers in a single
compact .npz per clip under datasets/processed/SCVD/frame_cache/.
This eliminates repeated 720p XVID CPU decoding bottlenecks (~15x speedup).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def cache_single_clip(
    rel_path: str,
    raw_root: Path,
    cache_root: Path,
    target_frames: int = 24,
    resize_to: int = 256,
    jpeg_quality: int = 95,
) -> bool:
    out_path = cache_root / Path(rel_path).with_suffix(".npz")
    if out_path.exists():
        return True

    video_path = raw_root / rel_path
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    frames: list[np.ndarray] = []
    while True:
        ret, bgr = cap.read()
        if not ret or bgr is None:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != resize_to or rgb.shape[1] != resize_to:
            rgb = cv2.resize(rgb, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    cap.release()

    if not frames:
        return False

    if len(frames) > target_frames:
        idxs = [int(round(i)) for i in np.linspace(0, len(frames) - 1, target_frames)]
        frames = [frames[i] for i in idxs]

    encoded: list[bytes] = []
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    for frm in frames:
        # cv2.imencode expects BGR
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frm, cv2.COLOR_RGB2BGR), encode_params)
        if ok:
            encoded.append(buf.tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        jpegs=np.array(encoded, dtype=object),
        num_frames=np.int32(len(encoded)),
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache SCVD sec_split frames for fast training.")
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("datasets/processed/SCVD/scvd_inventory.csv"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("SCVD"))
    parser.add_argument(
        "--cache-root", type=Path, default=Path("datasets/processed/SCVD/frame_cache")
    )
    parser.add_argument("--target-frames", type=int, default=24)
    parser.add_argument("--resize-to", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(args.inventory)
    df = df[(df["status"] == "OK") & (df["subset"] == "sec_split")]
    rel_paths = df["rel_path"].tolist()

    ok_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(
                cache_single_clip,
                rp,
                args.raw_root,
                args.cache_root,
                args.target_frames,
                args.resize_to,
            )
            for rp in rel_paths
        ]
        for fut in tqdm(futures, desc="Caching 256x256 JPEG frames", unit="clip"):
            if fut.result():
                ok_count += 1

    print(f"Cached {ok_count}/{len(rel_paths)} clips to {args.cache_root}")


if __name__ == "__main__":
    main()

