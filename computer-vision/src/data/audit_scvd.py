"""Full integrity audit and metadata inventory for the SCVD dataset.

Scans all .avi clips in SCVD/SCVD_converted and SCVD/SCVD_converted_sec_split,
verifies frame decodability, extracts resolution/FPS/duration, and computes
64-bit difference hashes (dhash) on first, middle, and last decoded frames to
enable leakage-free scene grouping.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

CLASS_MAP: dict[str, int] = {
    "Normal": 0,
    "Violence": 1,
    "Weaponized": 2,
}

SUBSET_MAP: dict[str, str] = {
    "SCVD_converted": "converted",
    "SCVD_converted_sec_split": "sec_split",
}

NATURAL_NUM_RE = re.compile(r"(\d+)")


def natural_sort_key(path: Path) -> list[Any]:
    """Sort paths naturally so Normal2.avi precedes Normal10.avi."""
    parts = NATURAL_NUM_RE.split(path.as_posix())
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def compute_dhash(frame_bgr: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit horizontal difference hash as a 16-char hex string."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def inspect_video(video_path: Path, raw_root: Path) -> dict[str, Any]:
    """Verify video decodability and extract metadata + boundary dhashes."""
    rel_path = video_path.relative_to(raw_root).as_posix()
    parts = rel_path.split("/")
    subset_dir, split_orig, class_name = parts[0], parts[1], parts[2]
    subset = SUBSET_MAP[subset_dir]
    class_id = CLASS_MAP[class_name]
    is_violent = int(class_id in (1, 2))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "rel_path": rel_path,
            "filename": video_path.name,
            "subset": subset,
            "split_orig": split_orig,
            "class_name": class_name,
            "class_id": class_id,
            "is_violent": is_violent,
            "header_frames": 0,
            "readable_frames": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "duration_sec": 0.0,
            "file_bytes": video_path.stat().st_size,
            "first_dhash": "",
            "mid_dhash": "",
            "last_dhash": "",
            "status": "OPEN_FAILED",
        }

    header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    mid_target = max(0, header_frames // 2)
    first_frame: np.ndarray | None = None
    mid_frame: np.ndarray | None = None
    last_frame: np.ndarray | None = None
    readable_frames = 0

    while True:
        ok = cap.grab()
        if not ok:
            break
        if readable_frames == 0:
            ret, frm = cap.retrieve()
            if ret and frm is not None:
                first_frame = frm
                last_frame = frm
        elif readable_frames == mid_target:
            ret, frm = cap.retrieve()
            if ret and frm is not None:
                mid_frame = frm
                last_frame = frm
        readable_frames += 1

    # Retrieve exact last frame via seek if not already decoded at the end
    if readable_frames > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, readable_frames - 1)
        ret, frm = cap.read()
        if ret and frm is not None:
            last_frame = frm
    if mid_frame is None:
        mid_frame = first_frame

    cap.release()

    if readable_frames == 0 or first_frame is None:
        status = "DECODE_FAILED"
        first_dhash = mid_dhash = last_dhash = ""
    else:
        status = "OK"
        first_dhash = compute_dhash(first_frame)
        mid_dhash = compute_dhash(mid_frame) if mid_frame is not None else first_dhash
        last_dhash = compute_dhash(last_frame) if last_frame is not None else first_dhash

    duration_sec = round(readable_frames / fps, 3) if fps > 0 else 0.0

    return {
        "rel_path": rel_path,
        "filename": video_path.name,
        "subset": subset,
        "split_orig": split_orig,
        "class_name": class_name,
        "class_id": class_id,
        "is_violent": is_violent,
        "header_frames": header_frames,
        "readable_frames": readable_frames,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
        "file_bytes": video_path.stat().st_size,
        "first_dhash": first_dhash,
        "mid_dhash": mid_dhash,
        "last_dhash": last_dhash,
        "status": status,
    }


def run_audit(raw_root: Path, output_dir: Path) -> Path:
    """Scan all SCVD .avi files and write scvd_inventory.csv + audit_summary.json."""
    video_files = sorted(raw_root.rglob("*.avi"), key=natural_sort_key)
    if not video_files:
        raise FileNotFoundError(f"No .avi files found under {raw_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for video_path in tqdm(video_files, desc="Auditing SCVD clips", unit="clip"):
        rows.append(inspect_video(video_path, raw_root))

    csv_path = output_dir / "scvd_inventory.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {
        "total_files": len(rows),
        "ok_files": sum(r["status"] == "OK" for r in rows),
        "failed_files": [r["rel_path"] for r in rows if r["status"] != "OK"],
        "header_mismatch_count": sum(
            r["header_frames"] != r["readable_frames"] for r in rows
        ),
        "by_subset_split_class": {},
    }
    for r in rows:
        key = f"{r['subset']}/{r['split_orig']}/{r['class_name']}"
        bucket = summary["by_subset_split_class"].setdefault(
            key, {"count": 0, "min_frames": 10**9, "max_frames": 0, "total_sec": 0.0}
        )
        bucket["count"] += 1
        bucket["min_frames"] = min(bucket["min_frames"], r["readable_frames"])
        bucket["max_frames"] = max(bucket["max_frames"], r["readable_frames"])
        bucket["total_sec"] = round(bucket["total_sec"] + r["duration_sec"], 2)

    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit SCVD dataset integrity.")
    parser.add_argument("--raw-root", type=Path, default=Path("SCVD"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("datasets/processed/SCVD")
    )
    args = parser.parse_args()
    csv_path = run_audit(args.raw_root, args.output_dir)
    print(f"Wrote audit inventory to {csv_path}")


if __name__ == "__main__":
    main()

