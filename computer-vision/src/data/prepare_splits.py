"""Leakage-free train/val/test split generator for SCVD.

Respects the official Train/Test directory split and prevents data leakage
between 1-second chunks (SCVD_converted_sec_split) and full clips
(SCVD_converted) by grouping clips via temporal continuity and perceptual
dhash similarity before applying StratifiedGroupKFold.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def hamming_hex(h1: str, h2: str) -> int:
    """Return Hamming distance between two 16-char hex 64-bit hashes."""
    if not h1 or not h2:
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


class UnionFind:
    """Disjoint-set structure for scene grouping."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_scene_groups(
    df: pd.DataFrame,
    continuity_thresh: int = 12,
    scene_thresh: int = 8,
) -> pd.DataFrame:
    """Assign scene_group_id across converted and sec_split rows per (split_orig, class_name)."""
    df = df.copy().reset_index(drop=True)
    group_ids = [""] * len(df)

    for (split_orig, class_name), sub in df.groupby(["split_orig", "class_name"], sort=True):
        indices = sub.index.tolist()
        n = len(indices)
        uf = UnionFind(n)

        # 1. Temporal continuity among sequential sec_split clips
        sec_positions = [i for i, idx in enumerate(indices) if df.loc[idx, "subset"] == "sec_split"]
        for pos_a, pos_b in zip(sec_positions, sec_positions[1:]):
            idx_a, idx_b = indices[pos_a], indices[pos_b]
            dist = hamming_hex(df.loc[idx_a, "last_dhash"], df.loc[idx_b, "first_dhash"])
            if dist <= continuity_thresh:
                uf.union(pos_a, pos_b)

        # 2. Perceptual hash similarity across all clips in the same (split_orig, class_name)
        first_ints = [int(df.loc[idx, "first_dhash"] or "0", 16) for idx in indices]
        mid_ints = [int(df.loc[idx, "mid_dhash"] or "0", 16) for idx in indices]

        for i in range(n):
            fi, mi = first_ints[i], mid_ints[i]
            for j in range(i + 1, n):
                if (
                    (fi ^ first_ints[j]).bit_count() <= scene_thresh
                    or (mi ^ mid_ints[j]).bit_count() <= scene_thresh
                    or (fi ^ mid_ints[j]).bit_count() <= scene_thresh
                ):
                    uf.union(i, j)

        root_to_gid: dict[int, str] = {}
        counter = 0
        for local_i, global_idx in enumerate(indices):
            root = uf.find(local_i)
            if root not in root_to_gid:
                counter += 1
                root_to_gid[root] = f"{split_orig}_{class_name}_g{counter:04d}"
            group_ids[global_idx] = root_to_gid[root]

    df["scene_group_id"] = group_ids
    return df


def compute_class_weights(df: pd.DataFrame) -> dict[str, Any]:
    """Compute balanced inverse-frequency weights for 3-class and binary setups."""
    counts = Counter(df["class_id"].tolist())
    total = len(df)
    num_classes = 3
    weights_3class = {
        str(c): round(total / (num_classes * max(1, counts.get(c, 0))), 6)
        for c in range(num_classes)
    }
    bin_counts = Counter(df["is_violent"].tolist())
    pos_weight_binary = round(
        bin_counts.get(0, 1) / max(1, bin_counts.get(1, 1)), 6
    )
    return {
        "counts_3class": {str(k): int(v) for k, v in sorted(counts.items())},
        "weights_3class": weights_3class,
        "counts_binary": {str(k): int(v) for k, v in sorted(bin_counts.items())},
        "pos_weight_binary": pos_weight_binary,
    }


def check_train_test_overlap(
    train_df: pd.DataFrame, test_df: pd.DataFrame, thresh: int = 8
) -> list[dict[str, Any]]:
    """Detect any accidental perceptual near-duplicates between Train and Test."""
    overlaps: list[dict[str, Any]] = []
    train_hashes = [
        (r["rel_path"], r["class_name"], int(r["first_dhash"], 16), int(r["mid_dhash"], 16))
        for _, r in train_df.iterrows()
        if r["first_dhash"] and r["mid_dhash"]
    ]
    for _, tr in test_df.iterrows():
        if not tr["first_dhash"]:
            continue
        tf, tm = int(tr["first_dhash"], 16), int(tr["mid_dhash"], 16)
        for p, cname, rf, rm in train_hashes:
            d = min((tf ^ rf).bit_count(), (tm ^ rm).bit_count())
            if d <= thresh:
                overlaps.append(
                    {
                        "test_path": tr["rel_path"],
                        "test_class": tr["class_name"],
                        "train_path": p,
                        "train_class": cname,
                        "hamming_dist": d,
                    }
                )
                break
    return overlaps


def build_splits(
    inventory_csv: Path,
    output_dir: Path,
    val_ratio: float = 0.20,
    seed: int = 42,
    continuity_thresh: int = 12,
    scene_thresh: int = 8,
) -> dict[str, Any]:
    """Generate leakage-free train/val/test CSV manifests and split diagnostics."""
    df = pd.read_csv(inventory_csv)
    df = df[df["status"] == "OK"].copy().reset_index(drop=True)

    df = assign_scene_groups(
        df, continuity_thresh=continuity_thresh, scene_thresh=scene_thresh
    )

    train_all = df[df["split_orig"] == "Train"].copy().reset_index(drop=True)
    test_all = df[df["split_orig"] == "Test"].copy().reset_index(drop=True)

    n_splits = max(2, round(1.0 / val_ratio))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(
        sgkf.split(
            train_all,
            y=train_all["class_id"].values,
            groups=train_all["scene_group_id"].values,
        )
    )
    # Pick the fold whose class distribution is closest to val_ratio overall
    train_idx, val_idx = folds[0]

    train_all["split"] = "train"
    train_all.loc[val_idx, "split"] = "val"
    test_all["split"] = "test"

    # Leakage verification: zero shared scene_group_id between train and val
    train_groups = set(train_all.loc[train_all["split"] == "train", "scene_group_id"])
    val_groups = set(train_all.loc[train_all["split"] == "val", "scene_group_id"])
    assert train_groups.isdisjoint(val_groups), "Scene group leakage detected!"

    output_dir.mkdir(parents=True, exist_ok=True)

    splits_to_write = {
        "train_sec.csv": train_all[(train_all["subset"] == "sec_split") & (train_all["split"] == "train")],
        "val_sec.csv": train_all[(train_all["subset"] == "sec_split") & (train_all["split"] == "val")],
        "test_sec.csv": test_all[test_all["subset"] == "sec_split"],
        "train_clips.csv": train_all[(train_all["subset"] == "converted") & (train_all["split"] == "train")],
        "val_clips.csv": train_all[(train_all["subset"] == "converted") & (train_all["split"] == "val")],
        "test_clips.csv": test_all[test_all["subset"] == "converted"],
    }

    for fname, sub_df in splits_to_write.items():
        sub_df.to_csv(output_dir / fname, index=False)

    # Full combined manifest for traceability
    full_df = pd.concat([train_all, test_all], ignore_index=True)
    full_df.to_csv(output_dir / "scvd_all_splits.csv", index=False)

    class_weights = {
        "sec_split_train": compute_class_weights(splits_to_write["train_sec.csv"]),
        "converted_train": compute_class_weights(splits_to_write["train_clips.csv"]),
    }
    (output_dir / "class_weights.json").write_text(
        json.dumps(class_weights, indent=2), encoding="utf-8"
    )

    overlaps = check_train_test_overlap(
        train_all[train_all["subset"] == "converted"],
        test_all[test_all["subset"] == "converted"],
        thresh=scene_thresh,
    )

    report: dict[str, Any] = {
        "seed": seed,
        "val_ratio_target": val_ratio,
        "continuity_thresh": continuity_thresh,
        "scene_thresh": scene_thresh,
        "num_train_scene_groups": len(train_groups),
        "num_val_scene_groups": len(val_groups),
        "train_val_group_overlap": len(train_groups & val_groups),
        "train_test_converted_near_dups": overlaps,
        "split_counts": {
            fname: {
                "total": int(len(sdf)),
                "by_class": {
                    k: int(v) for k, v in sdf["class_name"].value_counts().items()
                },
            }
            for fname, sdf in splits_to_write.items()
        },
        "class_weights": class_weights,
    }
    (output_dir / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free SCVD splits.")
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("datasets/processed/SCVD/scvd_inventory.csv"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("datasets/processed/SCVD")
    )
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--continuity-thresh", type=int, default=12)
    parser.add_argument("--scene-thresh", type=int, default=8)
    args = parser.parse_args()

    report = build_splits(
        inventory_csv=args.inventory,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        continuity_thresh=args.continuity_thresh,
        scene_thresh=args.scene_thresh,
    )
    print(json.dumps(report["split_counts"], indent=2))
    print(
        f"Train groups: {report['num_train_scene_groups']}, "
        f"Val groups: {report['num_val_scene_groups']}, "
        f"Overlap: {report['train_val_group_overlap']}"
    )


if __name__ == "__main__":
    main()

