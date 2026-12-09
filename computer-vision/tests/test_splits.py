"""Unit tests for SCVD data audit & leakage-free split utilities."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare_splits import assign_scene_groups, build_splits, hamming_hex


def test_hamming_hex_basic() -> None:
    assert hamming_hex("0000000000000000", "0000000000000000") == 0
    assert hamming_hex("0000000000000000", "000000000000000f") == 4
    assert hamming_hex("", "0000000000000000") == 64


def test_scene_grouping_merges_continuous_chunks(tmp_path: Path) -> None:
    rows = []
    # 10 synthetic sequential chunks from 2 distinct scenes across 3 classes
    for cls_id, cname in [(0, "Normal"), (1, "Violence"), (2, "Weaponized")]:
        # Scene A (5 chunks with continuous hashes)
        h_a = f"{(cls_id + 1) * 0x1111111111111111:016x}"
        for k in range(5):
            rows.append(
                {
                    "rel_path": f"SCVD_converted_sec_split/Train/{cname}/{cname}{k:03d}.avi",
                    "filename": f"{cname}{k:03d}.avi",
                    "subset": "sec_split",
                    "split_orig": "Train",
                    "class_name": cname,
                    "class_id": cls_id,
                    "is_violent": int(cls_id > 0),
                    "header_frames": 30,
                    "readable_frames": 30,
                    "fps": 30.0,
                    "width": 1280,
                    "height": 720,
                    "duration_sec": 1.0,
                    "file_bytes": 100000,
                    "first_dhash": h_a,
                    "mid_dhash": h_a,
                    "last_dhash": h_a,
                    "status": "OK",
                }
            )
        # Scene B (5 chunks with maximally different hash)
        h_b = f"{int(h_a, 16) ^ 0x0f0f0f0f0f0f0f0f:016x}"
        for k in range(5, 10):
            rows.append(
                {
                    "rel_path": f"SCVD_converted_sec_split/Train/{cname}/{cname}{k:03d}.avi",
                    "filename": f"{cname}{k:03d}.avi",
                    "subset": "sec_split",
                    "split_orig": "Train",
                    "class_name": cname,
                    "class_id": cls_id,
                    "is_violent": int(cls_id > 0),
                    "header_frames": 30,
                    "readable_frames": 30,
                    "fps": 30.0,
                    "width": 1280,
                    "height": 720,
                    "duration_sec": 1.0,
                    "file_bytes": 100000,
                    "first_dhash": h_b,
                    "mid_dhash": h_b,
                    "last_dhash": h_b,
                    "status": "OK",
                }
            )
        # Test clip
        rows.append(
            {
                "rel_path": f"SCVD_converted_sec_split/Test/{cname}/{cname}-Test001.avi",
                "filename": f"{cname}-Test001.avi",
                "subset": "sec_split",
                "split_orig": "Test",
                "class_name": cname,
                "class_id": cls_id,
                "is_violent": int(cls_id > 0),
                "header_frames": 30,
                "readable_frames": 30,
                "fps": 30.0,
                "width": 1280,
                "height": 720,
                "duration_sec": 1.0,
                "file_bytes": 100000,
                "first_dhash": "aaaaaaaaaaaaaaaa",
                "mid_dhash": "aaaaaaaaaaaaaaaa",
                "last_dhash": "aaaaaaaaaaaaaaaa",
                "status": "OK",
            }
        )

    inv = tmp_path / "inv.csv"
    pd.DataFrame(rows).to_csv(inv, index=False)
    out = tmp_path / "out"
    report = build_splits(inv, out, val_ratio=0.5, seed=42)

    assert report["train_val_group_overlap"] == 0
    train_df = pd.read_csv(out / "train_sec.csv")
    val_df = pd.read_csv(out / "val_sec.csv")
    assert set(train_df["scene_group_id"]).isdisjoint(set(val_df["scene_group_id"]))
    assert len(train_df) > 0 and len(val_df) > 0

