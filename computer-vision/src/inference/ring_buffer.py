"""Thread-safe per-camera frame ring buffer and PyAV MP4 evidence encoder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
import threading
import time
from typing import Optional

import av
import cv2
import numpy as np


@dataclass
class BufferedFrame:
    timestamp_sec: float
    frame_bgr: np.ndarray


class CameraRingBuffer:
    """Bounded circular buffer retaining recent frames for sliding inference and evidence."""

    def __init__(self, max_seconds: float = 10.0, expected_fps: float = 30.0) -> None:
        maxlen = max(30, int(round(max_seconds * expected_fps)))
        self._buf: deque[BufferedFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.expected_fps = expected_fps

    def push(self, frame_bgr: np.ndarray, timestamp_sec: Optional[float] = None) -> None:
        ts = timestamp_sec if timestamp_sec is not None else time.time()
        with self._lock:
            self._buf.append(BufferedFrame(timestamp_sec=ts, frame_bgr=frame_bgr))

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def get_latest_window(
        self, num_frames: int = 16, window_span: int = 30
    ) -> Optional[tuple[np.ndarray, float]]:
        """Sample num_frames uniformly over the latest window_span frames as RGB (T, H, W, 3)."""
        with self._lock:
            if len(self._buf) < window_span:
                return None
            recent = list(self._buf)[-window_span:]

        idxs = [int(round(i)) for i in np.linspace(0, len(recent) - 1, num_frames)]
        rgb_frames = [
            cv2.cvtColor(recent[i].frame_bgr, cv2.COLOR_BGR2RGB) for i in idxs
        ]
        return np.stack(rgb_frames, axis=0), recent[-1].timestamp_sec

    def export_evidence(
        self,
        start_ts: float,
        end_ts: float,
        fps: int = 15,
    ) -> tuple[bytes, bytes]:
        """Encode buffered frames in [start_ts, end_ts] to (keyframe_jpeg, clip_mp4)."""
        with self._lock:
            selected = [
                f.frame_bgr
                for f in self._buf
                if start_ts <= f.timestamp_sec <= end_ts
            ]
            if not selected:
                selected = [f.frame_bgr for f in list(self._buf)[-min(len(self._buf), 90) :]]

        if not selected:
            raise RuntimeError("Ring buffer empty; cannot export evidence.")

        mid_frame = selected[len(selected) // 2]
        ok, jpg_buf = cv2.imencode(".jpg", mid_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("Failed to encode keyframe JPEG.")
        keyframe_bytes = jpg_buf.tobytes()

        # Subsample to target fps (~15 fps) to keep evidence clips compact
        step = max(1, int(round(self.expected_fps / max(1, fps))))
        clip_frames = selected[::step]

        mp4_io = BytesIO()
        h, w = clip_frames[0].shape[:2]
        # Ensure even dimensions for H.264 / yuv420p
        even_w = w - (w % 2)
        even_h = h - (h % 2)

        with av.open(mp4_io, mode="w", format="mp4") as container:
            codec_name = "libx264" if "libx264" in av.codecs_available else "mpeg4"
            stream = container.add_stream(codec_name, rate=fps)
            stream.width = even_w
            stream.height = even_h
            stream.pix_fmt = "yuv420p"

            for bgr in clip_frames:
                if bgr.shape[1] != even_w or bgr.shape[0] != even_h:
                    bgr = bgr[:even_h, :even_w]
                av_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

        return keyframe_bytes, mp4_io.getvalue()

