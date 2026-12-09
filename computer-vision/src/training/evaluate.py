"""Evaluation, sliding-window threshold calibration, and ONNX export for SCVD."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    KINETICS_MEAN,
    KINETICS_STD,
    SCVDClipDataset,
)
from src.models import build_model
from src.training.train import compute_metrics


def load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(arch=ckpt["arch"], num_classes=3, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_sec_test(
    ckpt_path: Path,
    manifest_csv: Path,
    raw_root: Path,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate checkpoint on 1-second clip manifest (e.g., test_sec.csv)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    cache_dir = manifest_csv.parent / "frame_cache"
    ds = SCVDClipDataset(
        manifest_csv=manifest_csv,
        raw_root=raw_root,
        num_frames=int(ckpt["num_frames"]),
        frame_size=int(ckpt["frame_size"]),
        is_train=False,
        layout="CTHW",
        norm_preset=ckpt["norm_preset"],
        cache_root=cache_dir if cache_dir.exists() else None,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for x, y in tqdm(loader, desc=f"Evaluating {manifest_csv.name}"):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_targets.append(y.numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = probs.argmax(axis=1)

    metrics = compute_metrics(targets, probs)
    metrics["confusion_matrix_3class"] = confusion_matrix(targets, preds, labels=[0, 1, 2]).tolist()
    metrics["classification_report"] = classification_report(
        targets, preds, target_names=["Normal", "Violence", "Weaponized"], zero_division=0, output_dict=True
    )
    return metrics


@torch.no_grad()
def score_full_clip_windows(
    model: torch.nn.Module,
    video_path: Path,
    num_frames: int,
    frame_size: int,
    norm_preset: str,
    device: torch.device,
    window_span: int = 30,
    stride: int = 8,
) -> list[np.ndarray]:
    """Run sliding-window inference over an entire full-length .avi clip."""
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != frame_size or rgb.shape[1] != frame_size:
            rgb = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        frames.append(rgb)
    cap.release()

    if not frames:
        return [np.array([1.0, 0.0, 0.0], dtype=np.float32)]

    mean, std = (
        (IMAGENET_MEAN, IMAGENET_STD)
        if norm_preset == "imagenet"
        else (KINETICS_MEAN, KINETICS_STD)
    )
    mean_np = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std_np = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)

    total = len(frames)
    starts = [0] if total <= window_span else list(range(0, total - window_span + 1, stride))
    if total > window_span and starts[-1] != total - window_span:
        starts.append(total - window_span)

    window_probs: list[np.ndarray] = []
    batch_tensors: list[torch.Tensor] = []
    for s in starts:
        end = min(total - 1, s + window_span - 1)
        idxs = [int(round(i)) for i in np.linspace(s, end, num_frames)]
        clip = np.stack([frames[i] for i in idxs], axis=0)
        clip_f = (clip.astype(np.float32) / 255.0 - mean_np) / std_np
        batch_tensors.append(torch.from_numpy(np.ascontiguousarray(clip_f.transpose(3, 0, 1, 2))))

    for i in range(0, len(batch_tensors), 8):
        batch = torch.stack(batch_tensors[i : i + 8], dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        window_probs.extend(probs)
    return window_probs


def apply_temporal_hysteresis(
    window_probs: list[np.ndarray],
    threshold: float = 0.75,
    ema_alpha: float = 0.6,
    confirm_windows: int = 2,
) -> tuple[bool, float]:
    """Simulate real-time EMA + k-consecutive-window trigger on a clip's window scores."""
    ema = 0.0
    streak = 0
    peak = 0.0
    triggered = False
    for idx, p in enumerate(window_probs):
        p_viol = float(p[1] + p[2])
        ema = p_viol if idx == 0 else ema_alpha * p_viol + (1.0 - ema_alpha) * ema
        peak = max(peak, ema)
        if ema >= threshold:
            streak += 1
            if streak >= confirm_windows:
                triggered = True
        else:
            streak = 0
    return triggered, peak


def evaluate_clips_sliding(
    ckpt_path: Path,
    clips_csv: Path,
    raw_root: Path,
    threshold: float = 0.75,
    ema_alpha: float = 0.6,
    confirm_windows: int = 2,
) -> dict[str, Any]:
    """Evaluate full-clip streaming alert detection on val_clips.csv or test_clips.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    df = pd.read_csv(clips_csv)

    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Sliding eval {clips_csv.name}"):
        w_probs = score_full_clip_windows(
            model=model,
            video_path=raw_root / row["rel_path"],
            num_frames=int(ckpt["num_frames"]),
            frame_size=int(ckpt["frame_size"]),
            norm_preset=ckpt["norm_preset"],
            device=device,
        )
        trig, peak = apply_temporal_hysteresis(
            w_probs, threshold=threshold, ema_alpha=ema_alpha, confirm_windows=confirm_windows
        )
        y_true.append(int(row["is_violent"]))
        y_pred.append(int(trig))
        y_score.append(peak)

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true, y_score))
    return {
        "clips": len(df),
        "threshold": threshold,
        "ema_alpha": ema_alpha,
        "confirm_windows": confirm_windows,
        "event_precision": round(float(prec), 4),
        "event_recall": round(float(rec), 4),
        "event_f1": round(float(f1), 4),
        "event_roc_auc": round(auc, 4),
        "confusion_matrix_binary": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def export_onnx(ckpt_path: Path, onnx_path: Path) -> Path:
    """Export trained PyTorch model to ONNX with dynamic batch axis + benchmark."""
    device = torch.device("cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    dummy = torch.randn(1, 3, int(ckpt["num_frames"]), int(ckpt["frame_size"]), int(ckpt["frame_size"]))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["video"],
        output_names=["logits"],
        dynamic_axes={"video": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
    )
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SCVD checkpoint.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--sec-csv", type=Path, default=Path("datasets/processed/SCVD/test_sec.csv"))
    parser.add_argument("--clips-csv", type=Path, default=Path("datasets/processed/SCVD/test_clips.csv"))
    parser.add_argument("--raw-root", type=Path, default=Path("SCVD"))
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--export-onnx", type=Path, default=None)
    args = parser.parse_args()

    sec_metrics = evaluate_sec_test(args.ckpt, args.sec_csv, args.raw_root)
    clip_metrics = evaluate_clips_sliding(
        args.ckpt, args.clips_csv, args.raw_root, threshold=args.threshold
    )
    report = {"sec_eval": sec_metrics, "clip_sliding_eval": clip_metrics}
    out_json = args.ckpt.parent / "eval_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.export_onnx is not None:
        p = export_onnx(args.ckpt, args.export_onnx)
        print(f"Exported ONNX model to {p}")


if __name__ == "__main__":
    main()

