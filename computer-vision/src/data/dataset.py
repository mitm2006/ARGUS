"""PyTorch Video Dataset for SCVD 3-class and binary violence detection."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


def sample_frame_indices(
    total_frames: int,
    num_frames: int,
    is_train: bool,
    rng: random.Random,
    window_span: int = 36,
) -> list[int]:
    """Sample num_frames indices uniformly, with temporal jitter/cropping in training."""
    if total_frames <= 0:
        return [0] * num_frames

    start = 0
    end = total_frames - 1
    if is_train and total_frames > window_span:
        start = rng.randint(0, total_frames - window_span)
        end = start + window_span - 1

    span = max(1, end - start + 1)
    if span == 1:
        return [start] * num_frames

    edges = np.linspace(start, end, num_frames)
    if is_train and span >= num_frames:
        # Small per-step temporal jitter while preserving order
        step = (end - start) / max(1, num_frames - 1)
        jitter = np.array([rng.uniform(-0.35 * step, 0.35 * step) for _ in range(num_frames)])
        edges = np.clip(edges + jitter, start, end)

    return [int(round(idx)) for idx in edges]


def read_sampled_frames(video_path: Path, indices: list[int], frame_size: int) -> np.ndarray:
    """Read and resize selected frame indices into uint8 array of shape (T, H, W, 3) RGB."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros((len(indices), frame_size, frame_size, 3), dtype=np.uint8)

    unique_targets = sorted(set(indices))
    max_idx = unique_targets[-1]
    decoded: dict[int, np.ndarray] = {}

    cur = 0
    target_ptr = 0
    last_good: np.ndarray | None = None
    while cur <= max_idx and target_ptr < len(unique_targets):
        ok = cap.grab()
        if not ok:
            break
        if cur == unique_targets[target_ptr]:
            ret, bgr = cap.retrieve()
            if ret and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                last_good = rgb
                decoded[cur] = rgb
            elif last_good is not None:
                decoded[cur] = last_good
            target_ptr += 1
        cur += 1

    cap.release()

    fallback = last_good if last_good is not None else np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for idx in indices:
        frm = decoded.get(idx, fallback)
        if frm.shape[0] != frame_size or frm.shape[1] != frame_size:
            frm = cv2.resize(frm, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        frames.append(frm)
    return np.stack(frames, axis=0)


def read_cached_frames(
    cache_path: Path,
    num_frames: int,
    frame_size: int,
    is_train: bool,
    rng: random.Random,
) -> np.ndarray:
    """Load pre-cached 256x256 JPEG sequence from .npz and sample num_frames."""
    with np.load(cache_path, allow_pickle=True) as data:
        jpegs = data["jpegs"]
    total = len(jpegs)
    if total == 0:
        return np.zeros((num_frames, frame_size, frame_size, 3), dtype=np.uint8)

    indices = sample_frame_indices(
        total_frames=total,
        num_frames=num_frames,
        is_train=is_train,
        rng=rng,
        window_span=total,
    )
    frames: list[np.ndarray] = []
    for idx in indices:
        arr = np.frombuffer(jpegs[idx], dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            frm = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        else:
            frm = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if not is_train and (frm.shape[0] != frame_size or frm.shape[1] != frame_size):
                frm = cv2.resize(frm, (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        frames.append(frm)
    return np.stack(frames, axis=0)


def apply_consistent_clip_augmentations(
    clip: np.ndarray,
    rng: random.Random,
    frame_size: int,
) -> np.ndarray:
    """Apply temporally consistent flip, crop/zoom, and photometric jitter to (T, H, W, 3)."""
    t, h, w, _ = clip.shape

    # 1. Random horizontal flip
    if rng.random() < 0.5:
        clip = clip[:, :, ::-1, :]

    # 2. Random spatial crop (zoom 0.65 - 1.0) or resize to frame_size
    if rng.random() < 0.8:
        scale = rng.uniform(0.65, 1.0)
        ch = max(32, int(round(h * scale)))
        cw = max(32, int(round(w * scale)))
        y0 = rng.randint(0, max(0, h - ch))
        x0 = rng.randint(0, max(0, w - cw))
        cropped = np.empty((t, frame_size, frame_size, 3), dtype=np.uint8)
        for i in range(t):
            cropped[i] = cv2.resize(
                clip[i, y0 : y0 + ch, x0 : x0 + cw],
                (frame_size, frame_size),
                interpolation=cv2.INTER_LINEAR,
            )
        clip = cropped
    elif h != frame_size or w != frame_size:
        resized = np.empty((t, frame_size, frame_size, 3), dtype=np.uint8)
        for i in range(t):
            resized[i] = cv2.resize(clip[i], (frame_size, frame_size), interpolation=cv2.INTER_LINEAR)
        clip = resized

    # 3. Brightness & contrast jitter consistent across frames
    if rng.random() < 0.7:
        alpha = rng.uniform(0.80, 1.20)  # contrast
        beta = rng.uniform(-22.0, 22.0)  # brightness
        clip = np.clip(clip.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Random grayscale (reduces color/lighting overfitting on CCTV footage)
    if rng.random() < 0.15:
        gray = np.empty_like(clip)
        for i in range(t):
            g = cv2.cvtColor(clip[i], cv2.COLOR_RGB2GRAY)
            gray[i] = np.stack([g, g, g], axis=-1)
        clip = gray

    # 5. Mild Gaussian blur simulating low-bitrate CCTV compression
    if rng.random() < 0.2:
        ksize = rng.choice([3, 5])
        blurred = np.empty_like(clip)
        for i in range(t):
            blurred[i] = cv2.GaussianBlur(clip[i], (ksize, ksize), sigmaX=0.8)
        clip = blurred

    return clip


class SCVDClipDataset(Dataset):
    """Dataset returning normalized video tensors and 3-class labels for SCVD."""

    def __init__(
        self,
        manifest_csv: Path,
        raw_root: Path,
        num_frames: int = 16,
        frame_size: int = 224,
        is_train: bool = False,
        layout: Literal["TCD", "CTHW"] = "CTHW",
        norm_preset: Literal["imagenet", "kinetics"] = "kinetics",
        seed: int = 42,
        cache_root: Path | None = None,
    ) -> None:
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.raw_root = Path(raw_root)
        self.cache_root = Path(cache_root) if cache_root is not None else None
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.is_train = is_train
        self.layout = layout
        self.rng = random.Random(seed)

        mean, std = (
            (IMAGENET_MEAN, IMAGENET_STD)
            if norm_preset == "imagenet"
            else (KINETICS_MEAN, KINETICS_STD)
        )
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        rel_path = row["rel_path"]
        cache_path = (
            self.cache_root / Path(rel_path).with_suffix(".npz")
            if self.cache_root is not None
            else None
        )

        if cache_path is not None and cache_path.exists():
            clip = read_cached_frames(
                cache_path=cache_path,
                num_frames=self.num_frames,
                frame_size=self.frame_size,
                is_train=self.is_train,
                rng=self.rng,
            )
        else:
            video_path = self.raw_root / rel_path
            total_frames = int(row["readable_frames"])
            indices = sample_frame_indices(
                total_frames=total_frames,
                num_frames=self.num_frames,
                is_train=self.is_train,
                rng=self.rng,
            )
            clip = read_sampled_frames(video_path, indices, self.frame_size)

        if self.is_train:
            clip = apply_consistent_clip_augmentations(clip, self.rng, self.frame_size)

        clip_f = (clip.astype(np.float32) / 255.0 - self.mean) / self.std
        # (T, H, W, C) -> (T, C, H, W) or (C, T, H, W)
        if self.layout == "CTHW":
            tensor = torch.from_numpy(np.ascontiguousarray(clip_f.transpose(3, 0, 1, 2)))
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(clip_f.transpose(0, 3, 1, 2)))
        return tensor, int(row["class_id"])

