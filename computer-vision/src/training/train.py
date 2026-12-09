"""AMP FP16 training pipeline for 3-class SCVD models on 4 GB VRAM GPUs."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import yaml

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import SCVDClipDataset
from src.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute 3-class and collapsed binary violence metrics."""
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    _, per_class_rec, per_class_f1, _ = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1, 2], zero_division=0
    )

    # Collapsed binary: Normal (0) vs Violent (1 or 2)
    y_bin = (y_true > 0).astype(np.int64)
    p_violent = probs[:, 1] + probs[:, 2]
    pred_bin = (p_violent >= 0.5).astype(np.int64)
    bin_prec, bin_rec, bin_f1, _ = precision_recall_fscore_support(
        y_bin, pred_bin, average="binary", zero_division=0
    )
    try:
        bin_auc = float(roc_auc_score(y_bin, p_violent))
    except ValueError:
        bin_auc = 0.0

    return {
        "acc_3class": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "recall_normal": round(float(per_class_rec[0]), 4),
        "recall_violence": round(float(per_class_rec[1]), 4),
        "recall_weaponized": round(float(per_class_rec[2]), 4),
        "f1_normal": round(float(per_class_f1[0]), 4),
        "f1_violence": round(float(per_class_f1[1]), 4),
        "f1_weaponized": round(float(per_class_f1[2]), 4),
        "bin_precision": round(float(bin_prec), 4),
        "bin_recall": round(float(bin_rec), 4),
        "bin_f1": round(float(bin_f1), 4),
        "bin_roc_auc": round(bin_auc, 4),
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.cpu().numpy())
        total_loss += float(loss.item()) * y.size(0)
        total_samples += y.size(0)

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    metrics = compute_metrics(targets_np, probs_np)
    return total_loss / max(1, total_samples), metrics


def train(
    config_path: Path,
    arch: str,
    epochs_override: int | None = None,
    num_workers: int = 2,
    output_dir: Path | None = None,
) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)

    raw_root = Path(cfg["dataset"]["raw_root"])
    proc_root = Path(cfg["dataset"]["processed_root"])
    num_frames = int(cfg["training"]["num_frames"])
    frame_size = int(cfg["training"]["frame_size"])
    use_amp = bool(cfg["training"]["use_amp"])

    arch_cfg = cfg["training"][arch]
    frame_size = int(arch_cfg.get("frame_size", frame_size))
    batch_size = int(arch_cfg["batch_size"])
    grad_accum = int(arch_cfg["grad_accum_steps"])
    epochs = int(epochs_override or arch_cfg["epochs"])
    lr = float(arch_cfg["lr"])

    cache_dir = proc_root / "frame_cache"
    cache_root = cache_dir if cache_dir.exists() else None

    norm_preset = "imagenet" if arch == "mobilenet_gru" else "kinetics"
    train_ds = SCVDClipDataset(
        manifest_csv=proc_root / "train_sec.csv",
        raw_root=raw_root,
        num_frames=num_frames,
        frame_size=frame_size,
        is_train=True,
        layout="CTHW",
        norm_preset=norm_preset,
        seed=seed,
        cache_root=cache_root,
    )
    val_ds = SCVDClipDataset(
        manifest_csv=proc_root / "val_sec.csv",
        raw_root=raw_root,
        num_frames=num_frames,
        frame_size=frame_size,
        is_train=False,
        layout="CTHW",
        norm_preset=norm_preset,
        seed=seed,
        cache_root=cache_root,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    weights_info = json.loads((proc_root / "class_weights.json").read_text(encoding="utf-8"))
    w_dict = weights_info["sec_split_train"]["weights_3class"]
    class_weights = torch.tensor(
        [float(w_dict["0"]), float(w_dict["1"]), float(w_dict["2"])],
        dtype=torch.float32,
        device=device,
    )

    # Group-balanced + class-balanced sampler so long scenes do not dominate epochs
    group_counts = train_ds.df["scene_group_id"].value_counts().to_dict()
    sample_weights = [
        float(w_dict[str(int(row["class_id"]))]) / (float(group_counts[row["scene_group_id"]]) ** 0.75)
        for _, row in train_ds.df.iterrows()
    ]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=num_workers > 0,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    model = build_model(arch=arch, num_classes=3, pretrained=True).to(device)
    if arch == "mobilenet_gru" and hasattr(model, "features"):
        param_groups = [
            {"params": model.features.parameters(), "lr": lr * 0.25},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("features.")], "lr": lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-3)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    ckpt_dir = output_dir or (Path("computer-vision/checkpoints") / arch)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    best_macro_f1 = -1.0
    no_improve = 0
    patience = 5
    history: list[dict[str, Any]] = []

    print(
        f"Training {arch} on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"| bs={batch_size}x{grad_accum} | cache={cache_root is not None}"
    )
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")
        for step, (x, y) in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Clip MixUp (p=0.5) to disrupt static CCTV background memorization
            use_mixup = random.random() < 0.5 and x.size(0) >= 2
            if use_mixup:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(x.size(0), device=device)
                x_in = lam * x + (1.0 - lam) * x[perm]
            else:
                lam = 1.0
                perm = None
                x_in = x

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                logits = model(x_in)
                if use_mixup and perm is not None:
                    raw_loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
                else:
                    raw_loss = criterion(logits, y)
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(raw_loss.item()) * y.size(0)
            seen += y.size(0)
            pbar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device, use_amp)
        elapsed = round(time.perf_counter() - t0, 1)

        record = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "elapsed_sec": elapsed,
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d} ({elapsed}s) | train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} bin_f1={val_metrics['bin_f1']:.4f} "
            f"bin_auc={val_metrics['bin_roc_auc']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            no_improve = 0
            torch.save(
                {
                    "arch": arch,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "num_frames": num_frames,
                    "frame_size": frame_size,
                    "norm_preset": norm_preset,
                },
                best_path,
            )
        else:
            no_improve += 1

        (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (no val_macro_f1 improvement for {patience} epochs).")
            break

    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SCVD 3-class violence classifier.")
    parser.add_argument("--config", type=Path, default=Path("computer-vision/configs/scvd_3class.yaml"))
    parser.add_argument("--arch", choices=["mobilenet_gru", "r2plus1d_18"], default="mobilenet_gru")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    best = train(
        config_path=args.config,
        arch=args.arch,
        epochs_override=args.epochs,
        num_workers=args.num_workers,
    )
    print(f"Best checkpoint saved to {best}")


if __name__ == "__main__":
    main()

