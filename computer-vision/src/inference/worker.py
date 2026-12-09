"""Multi-camera RTSP violence detection worker with ring-buffer evidence & RabbitMQ."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np
import onnxruntime as ort
import pika
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import requests
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    KINETICS_MEAN,
    KINETICS_STD,
)
from src.inference.hysteresis import CameraAlertTracker
from src.inference.ring_buffer import CameraRingBuffer
from src.training.evaluate import load_checkpoint

FRAMES_INGESTED = Counter("cv_frames_ingested_total", "Frames ingested per camera", ["camera_id"])
ALERTS_TRIGGERED = Counter(
    "cv_alerts_triggered_total", "Confirmed violence alerts", ["camera_id", "subclass"]
)
INFERENCE_LATENCY = Histogram("cv_inference_latency_seconds", "Inference duration")
CAMERA_CONNECTED = Gauge("cv_camera_connected", "Camera connection state (1=up)", ["camera_id"])


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def preprocess_clip(
    clip_rgb: np.ndarray,
    frame_size: int,
    mean_np: np.ndarray,
    std_np: np.ndarray,
) -> np.ndarray:
    """Resize & normalize (T, H, W, 3) RGB uint8 into (1, 3, T, frame_size, frame_size) float32."""
    t = clip_rgb.shape[0]
    resized = np.empty((t, frame_size, frame_size, 3), dtype=np.uint8)
    for i in range(t):
        if clip_rgb.shape[1] != frame_size or clip_rgb.shape[2] != frame_size:
            resized[i] = cv2.resize(
                clip_rgb[i], (frame_size, frame_size), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized[i] = clip_rgb[i]
    norm = (resized.astype(np.float32) / 255.0 - mean_np) / std_np
    return np.ascontiguousarray(norm.transpose(3, 0, 1, 2)[None, ...])


class ONNXVideoClassifier:
    """Thread-safe ONNX Runtime inference wrapper for 3-class SCVD models."""

    def __init__(
        self,
        onnx_path: Path,
        frame_size: int = 112,
        norm_preset: str = "kinetics",
    ) -> None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        selected = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=selected)
        self.input_name = self.session.get_inputs()[0].name
        self.frame_size = frame_size
        mean, std = (
            (IMAGENET_MEAN, IMAGENET_STD)
            if norm_preset == "imagenet"
            else (KINETICS_MEAN, KINETICS_STD)
        )
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)
        self._lock = threading.Lock()

    def predict(self, clip_rgb: np.ndarray) -> tuple[float, float, float]:
        inp = preprocess_clip(clip_rgb, self.frame_size, self.mean, self.std)
        t0 = time.perf_counter()
        with self._lock:
            logits = self.session.run(None, {self.input_name: inp})[0]
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        probs = softmax(logits[0])
        return float(probs[0]), float(probs[1]), float(probs[2])


class PyTorchVideoClassifier:
    """Thread-safe PyTorch CUDA AMP FP16 inference wrapper for 3-class SCVD checkpoints."""

    def __init__(self, ckpt_path: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_checkpoint(ckpt_path, self.device)
        self.frame_size = int(ckpt["frame_size"])
        mean, std = (
            (IMAGENET_MEAN, IMAGENET_STD)
            if ckpt["norm_preset"] == "imagenet"
            else (KINETICS_MEAN, KINETICS_STD)
        )
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)
        self._lock = threading.Lock()

    @torch.no_grad()
    def predict(self, clip_rgb: np.ndarray) -> tuple[float, float, float]:
        inp = preprocess_clip(clip_rgb, self.frame_size, self.mean, self.std)
        tensor = torch.from_numpy(inp).to(self.device)
        t0 = time.perf_counter()
        with self._lock:
            with torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
            ):
                logits = self.model(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        return float(probs[0]), float(probs[1]), float(probs[2])


class RabbitMQEventPublisher:
    """Resilient topic-exchange RabbitMQ publisher for incident.detections."""

    def __init__(self, amqp_url: Optional[str], exchange: str = "incidents") -> None:
        self.amqp_url = amqp_url
        self.exchange = exchange
        self._conn: Optional[pika.BlockingConnection] = None
        self._channel: Optional[pika.adapters.blocking_connection.BlockingChannel] = None
        self._lock = threading.Lock()

    def _ensure_channel(self) -> Optional[pika.adapters.blocking_connection.BlockingChannel]:
        if not self.amqp_url:
            return None
        if self._conn is not None and self._conn.is_open and self._channel is not None and self._channel.is_open:
            return self._channel
        params = pika.URLParameters(self.amqp_url)
        self._conn = pika.BlockingConnection(params)
        self._channel = self._conn.channel()
        self._channel.exchange_declare(exchange=self.exchange, exchange_type="topic", durable=True)
        return self._channel

    def publish(self, routing_key: str, payload: dict[str, Any]) -> None:
        if not self.amqp_url:
            print(f"[DRY-RUN EVENT] {routing_key}: {json.dumps(payload)}")
            return
        with self._lock:
            for attempt in range(2):
                try:
                    ch = self._ensure_channel()
                    assert ch is not None
                    ch.basic_publish(
                        exchange=self.exchange,
                        routing_key=routing_key,
                        body=json.dumps(payload).encode("utf-8"),
                        properties=pika.BasicProperties(
                            content_type="application/json",
                            delivery_mode=2,
                        ),
                    )
                    return
                except Exception as exc:
                    print(f"[RabbitMQ] publish attempt {attempt + 1} failed: {exc}")
                    self._conn = None
                    self._channel = None


def dispatch_evidence_and_event(
    camera_id: str,
    ring_buffer: CameraRingBuffer,
    publisher: RabbitMQEventPublisher,
    incident_id: str,
    subclass: str,
    confidence: float,
    trigger_ts: float,
    pre_roll_sec: float,
    post_roll_sec: float,
    backend_url: Optional[str],
    internal_token: str,
    local_evidence_dir: Path,
) -> None:
    """Publish alert immediately for low latency, then capture post-roll clip & upload."""
    start_ts = trigger_ts - pre_roll_sec
    end_ts = trigger_ts + post_roll_sec
    payload = {
        "incident_id": incident_id,
        "camera_id": camera_id,
        "event_type": "violence",
        "subclass": subclass,
        "confidence": round(confidence, 4),
        "timestamp": datetime.fromtimestamp(trigger_ts, tz=timezone.utc).isoformat(),
        "details": {
            "clip_start": datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat(),
            "clip_end": datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat(),
        },
    }
    publisher.publish("violence.detected", payload)

    time.sleep(post_roll_sec)
    keyframe_bytes, mp4_bytes = ring_buffer.export_evidence(start_ts, end_ts)

    uploaded = False
    if backend_url:
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{backend_url.rstrip('/')}/internal/v1/evidence/{incident_id}",
                    headers={"X-Internal-Token": internal_token},
                    files={
                        "keyframe": ("keyframe.jpg", keyframe_bytes, "image/jpeg"),
                        "video": ("evidence.mp4", mp4_bytes, "video/mp4"),
                    },
                    timeout=15,
                )
                if resp.status_code in (200, 201):
                    uploaded = True
                    break
                print(f"[{camera_id}] Evidence upload HTTP {resp.status_code}: {resp.text}")
            except Exception as exc:
                print(f"[{camera_id}] Evidence upload attempt {attempt + 1} failed: {exc}")
            time.sleep(0.5)

    if not uploaded:
        out_dir = local_evidence_dir / incident_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "keyframe.jpg").write_bytes(keyframe_bytes)
        (out_dir / "evidence.mp4").write_bytes(mp4_bytes)


class LiveStreamHub:
    """Thread-safe store of latest preview JPEG and AI telemetry per camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[bytes, float]] = {}
        self._telemetry: dict[str, dict[str, Any]] = {}

    def update_frame(self, camera_id: str, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if w > 640:
            new_h = max(2, int(round(h * (640.0 / w))))
            preview = cv2.resize(frame_bgr, (640, new_h), interpolation=cv2.INTER_AREA)
        else:
            preview = frame_bgr
        ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            with self._lock:
                self._frames[camera_id] = (buf.tobytes(), time.time())

    def update_telemetry(self, camera_id: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._telemetry[camera_id] = {**data, "updated_at": time.time()}

    def get_frame(self, camera_id: str) -> Optional[tuple[bytes, float]]:
        with self._lock:
            return self._frames.get(camera_id)

    def get_all_telemetry(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._telemetry.items()}


def start_live_stream_server(hub: LiveStreamHub, port: int) -> ThreadingHTTPServer:
    """Start HTTP server serving /streams/<id>.mjpg, /snapshots/<id>.jpg, and /telemetry."""

    class StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/telemetry":
                body = json.dumps(hub.get_all_telemetry()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/snapshots/") and path.endswith(".jpg"):
                cam_id = path[len("/snapshots/") : -len(".jpg")]
                item = hub.get_frame(cam_id)
                if item is None:
                    self.send_error(404, "No frame available")
                    return
                jpg, _ = item
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path.startswith("/streams/") and path.endswith(".mjpg"):
                cam_id = path[len("/streams/") : -len(".mjpg")]
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                last_sent_ts = 0.0
                try:
                    while True:
                        item = hub.get_frame(cam_id)
                        if item is not None and item[1] > last_sent_ts:
                            jpg, ts = item
                            last_sent_ts = ts
                            header = (
                                f"--frame\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(jpg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.06)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(404, "Not found")

    server = ThreadingHTTPServer(("0.0.0.0", port), StreamHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True, name="mjpeg-server")
    t.start()
    print(f"[cv-worker] MJPEG & telemetry server listening on :{port}")
    return server


class CameraStreamWorker(threading.Thread):
    """Ingests one RTSP/video stream, maintains ring buffer, and runs sliding-window detection."""

    def __init__(
        self,
        camera_id: str,
        source_url: str,
        classifier: Any,
        publisher: RabbitMQEventPublisher,
        stop_event: threading.Event,
        window_frames: int = 16,
        window_span: int = 30,
        stride_frames: int = 8,
        threshold: float = 0.75,
        ema_alpha: float = 0.6,
        confirm_windows: int = 2,
        cooldown_seconds: float = 10.0,
        backend_url: Optional[str] = None,
        internal_token: str = "",
        local_evidence_dir: Path = Path("computer-vision/evidence_out"),
        live_hub: Optional[LiveStreamHub] = None,
    ) -> None:
        super().__init__(daemon=True, name=f"cam-{camera_id}")
        self.camera_id = camera_id
        self.source_url = source_url
        self.classifier = classifier
        self.publisher = publisher
        self.stop_event = stop_event
        self.window_frames = window_frames
        self.window_span = window_span
        self.stride_frames = stride_frames
        self.backend_url = backend_url
        self.internal_token = internal_token
        self.local_evidence_dir = local_evidence_dir
        self.live_hub = live_hub

        self.ring_buffer = CameraRingBuffer(max_seconds=12.0, expected_fps=30.0)
        self.tracker = CameraAlertTracker(
            threshold=threshold,
            ema_alpha=ema_alpha,
            confirm_windows=confirm_windows,
            cooldown_seconds=cooldown_seconds,
        )

    def run(self) -> None:
        backoff = 1.0
        frame_counter = 0
        fps_window_start = time.perf_counter()
        fps_frames = 0
        current_fps = 0.0
        last_probs = (1.0, 0.0, 0.0)
        last_ema = 0.0
        last_subclass = "normal"

        src: int | str = int(self.source_url) if self.source_url.isdigit() else self.source_url
        while not self.stop_event.is_set():
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                CAMERA_CONNECTED.labels(camera_id=self.camera_id).set(0)
                if self.live_hub is not None:
                    self.live_hub.update_telemetry(
                        self.camera_id,
                        {
                            "connected": False,
                            "fps": 0.0,
                            "p_normal": 1.0,
                            "p_violence": 0.0,
                            "p_weaponized": 0.0,
                            "ema_prob": 0.0,
                            "subclass": "offline",
                        },
                    )
                time.sleep(backoff)
                backoff = min(15.0, backoff * 2.0)
                continue

            CAMERA_CONNECTED.labels(camera_id=self.camera_id).set(1)
            backoff = 1.0
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                now = time.time()
                self.ring_buffer.push(frame, now)
                FRAMES_INGESTED.labels(camera_id=self.camera_id).inc()
                frame_counter += 1
                fps_frames += 1

                if self.live_hub is not None and frame_counter % 2 == 0:
                    self.live_hub.update_frame(self.camera_id, frame)

                dt_fps = time.perf_counter() - fps_window_start
                if dt_fps >= 1.0:
                    current_fps = round(fps_frames / dt_fps, 1)
                    fps_window_start = time.perf_counter()
                    fps_frames = 0

                if frame_counter % self.stride_frames == 0:
                    win = self.ring_buffer.get_latest_window(
                        num_frames=self.window_frames, window_span=self.window_span
                    )
                    if win is not None:
                        clip_rgb, ts = win
                        probs = self.classifier.predict(clip_rgb)
                        decision = self.tracker.update(probs, ts)
                        last_probs = probs
                        last_ema = decision.ema_prob
                        last_subclass = decision.subclass
                        if self.live_hub is not None:
                            self.live_hub.update_telemetry(
                                self.camera_id,
                                {
                                    "connected": True,
                                    "fps": current_fps,
                                    "p_normal": round(last_probs[0], 4),
                                    "p_violence": round(last_probs[1], 4),
                                    "p_weaponized": round(last_probs[2], 4),
                                    "ema_prob": round(last_ema, 4),
                                    "subclass": last_subclass,
                                },
                            )
                        if decision.triggered:
                            ALERTS_TRIGGERED.labels(
                                camera_id=self.camera_id, subclass=decision.subclass
                            ).inc()
                            incident_id = str(uuid.uuid4())
                            print(
                                f"[ALERT] {self.camera_id} | {decision.subclass} "
                                f"conf={decision.confidence:.3f} ema={decision.ema_prob:.3f} id={incident_id}"
                            )
                            t = threading.Thread(
                                target=dispatch_evidence_and_event,
                                args=(
                                    self.camera_id,
                                    self.ring_buffer,
                                    self.publisher,
                                    incident_id,
                                    decision.subclass,
                                    decision.confidence,
                                    ts,
                                    4.0,
                                    3.0,
                                    self.backend_url,
                                    self.internal_token,
                                    self.local_evidence_dir,
                                ),
                                daemon=True,
                            )
                            t.start()
            cap.release()
            CAMERA_CONNECTED.labels(camera_id=self.camera_id).set(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-time SCVD RTSP inference worker.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", type=Path, help="PyTorch .pt checkpoint (GPU AMP FP16)")
    group.add_argument("--onnx", type=Path, help="Exported .onnx model")
    parser.add_argument("--frame-size", type=int, default=112)
    parser.add_argument("--norm-preset", choices=["imagenet", "kinetics"], default="kinetics")
    parser.add_argument(
        "--streams",
        nargs="+",
        required=True,
        help="Camera specs as camera_id=rtsp_or_file_url",
    )
    parser.add_argument("--amqp-url", type=str, default=None)
    parser.add_argument("--backend-url", type=str, default=None)
    parser.add_argument("--internal-token", type=str, default="scvd_internal_token_dev")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--metrics-port", type=int, default=9101)
    parser.add_argument("--stream-port", type=int, default=9102)
    args = parser.parse_args()

    start_http_server(args.metrics_port)
    live_hub = LiveStreamHub()
    start_live_stream_server(live_hub, args.stream_port)

    if args.ckpt is not None:
        classifier: Any = PyTorchVideoClassifier(args.ckpt)
    else:
        classifier = ONNXVideoClassifier(
            args.onnx, frame_size=args.frame_size, norm_preset=args.norm_preset
        )
    publisher = RabbitMQEventPublisher(amqp_url=args.amqp_url)
    stop_event = threading.Event()

    workers: list[CameraStreamWorker] = []
    for spec in args.streams:
        cam_id, url = spec.split("=", 1)
        w = CameraStreamWorker(
            camera_id=cam_id,
            source_url=url,
            classifier=classifier,
            publisher=publisher,
            stop_event=stop_event,
            threshold=args.threshold,
            backend_url=args.backend_url,
            internal_token=args.internal_token,
            live_hub=live_hub,
        )
        w.start()
        workers.append(w)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop_event.set()
        for w in workers:
            w.join(timeout=3.0)


if __name__ == "__main__":
    main()

