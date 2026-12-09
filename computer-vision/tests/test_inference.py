"""Unit tests for real-time temporal hysteresis and cooldown tracker."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.hysteresis import CameraAlertTracker
from src.inference.ring_buffer import CameraRingBuffer
from src.inference.worker import LiveStreamHub


def test_hysteresis_requires_consecutive_windows_and_respects_cooldown() -> None:
    tracker = CameraAlertTracker(
        threshold=0.75, ema_alpha=1.0, confirm_windows=2, cooldown_seconds=10.0
    )

    # Single spike should NOT trigger
    d1 = tracker.update((0.1, 0.8, 0.1), timestamp_sec=1.0)
    assert not d1.triggered

    # Dip resets streak
    d2 = tracker.update((0.8, 0.1, 0.1), timestamp_sec=1.3)
    assert not d2.triggered

    # Two consecutive high windows trigger
    d3 = tracker.update((0.1, 0.3, 0.6), timestamp_sec=2.0)
    assert not d3.triggered
    d4 = tracker.update((0.05, 0.25, 0.70), timestamp_sec=2.3)
    assert d4.triggered
    assert d4.subclass == "weaponized"

    # Inside 10s cooldown should NOT re-trigger
    d5 = tracker.update((0.05, 0.25, 0.70), timestamp_sec=5.0)
    assert not d5.triggered

    # After cooldown expires, sustained violence triggers again
    d6 = tracker.update((0.1, 0.85, 0.05), timestamp_sec=12.5)
    assert d6.triggered
    assert d6.subclass == "violence"


def test_ring_buffer_window_and_mp4_export() -> None:
    rb = CameraRingBuffer(max_seconds=4.0, expected_fps=15.0)
    for i in range(30):
        frame = np.full((120, 160, 3), i * 5, dtype=np.uint8)
        rb.push(frame, timestamp_sec=100.0 + i / 15.0)

    win = rb.get_latest_window(num_frames=16, window_span=15)
    assert win is not None
    clip_rgb, ts = win
    assert clip_rgb.shape == (16, 120, 160, 3)
    assert ts > 101.0

    jpg_bytes, mp4_bytes = rb.export_evidence(start_ts=100.0, end_ts=102.0, fps=15)
    assert jpg_bytes[:2] == b"\xff\xd8"
    assert len(mp4_bytes) > 500
    assert b"ftyp" in mp4_bytes[:64]


def test_live_stream_hub_frame_and_telemetry() -> None:
    hub = LiveStreamHub()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    hub.update_frame("camera01", frame)
    hub.update_telemetry("camera01", {"connected": True, "fps": 30.0, "ema_prob": 0.12})

    item = hub.get_frame("camera01")
    assert item is not None
    assert item[0][:2] == b"\xff\xd8"
    telem = hub.get_all_telemetry()
    assert telem["camera01"]["fps"] == 30.0

