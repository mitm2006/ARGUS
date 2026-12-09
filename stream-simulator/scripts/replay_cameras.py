"""Simulated multi-camera RTSP feeder using SCVD_converted/Test clips.

Generates per-camera FFmpeg concat playlists interleaving Normal, Violence, and
Weaponized clips from test_clips.csv and streams them to MediaMTX via local
ffmpeg (if installed) or the jrottenberg/ffmpeg Docker image.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd


def build_playlists(
    test_clips_csv: Path,
    raw_root: Path,
    playlist_dir: Path,
    num_cameras: int = 2,
    use_docker_paths: bool = False,
) -> list[Path]:
    df = pd.read_csv(test_clips_csv)
    normals = df[df["class_name"] == "Normal"]["rel_path"].tolist()
    violents = df[df["class_name"].isin(["Violence", "Weaponized"])]["rel_path"].tolist()

    playlist_dir.mkdir(parents=True, exist_ok=True)
    playlists: list[Path] = []
    for cam_idx in range(num_cameras):
        lines: list[str] = []
        cam_norm = normals[cam_idx::num_cameras]
        cam_viol = violents[cam_idx::num_cameras]
        max_len = max(len(cam_norm), len(cam_viol))
        for i in range(max_len):
            if i < len(cam_norm):
                p = (Path("/data") / cam_norm[i]) if use_docker_paths else (raw_root.resolve() / cam_norm[i])
                lines.append(f"file '{p.as_posix()}'")
            if i < len(cam_viol):
                p = (Path("/data") / cam_viol[i]) if use_docker_paths else (raw_root.resolve() / cam_viol[i])
                lines.append(f"file '{p.as_posix()}'")

        pl_path = playlist_dir / f"camera{cam_idx + 1:02d}.txt"
        pl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        playlists.append(pl_path)
    return playlists


def launch_streams(
    playlists: list[Path],
    rtsp_base: str,
    raw_root: Path,
    use_docker: bool,
) -> list[subprocess.Popen]:
    procs: list[subprocess.Popen] = []
    for pl_path in playlists:
        stream_name = pl_path.stem
        rtsp_url = f"{rtsp_base.rstrip('/')}/{stream_name}"
        if use_docker:
            container_rtsp = rtsp_url.replace("://localhost", "://host.docker.internal").replace(
                "://127.0.0.1", "://host.docker.internal"
            )
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                f"scvd-sim-{stream_name}",
                "--add-host=host.docker.internal:host-gateway",
                "-v",
                f"{raw_root.resolve()}:/data:ro",
                "-v",
                f"{pl_path.parent.resolve()}:/playlists:ro",
                "jrottenberg/ffmpeg:6.1-alpine",
                "-re",
                "-stream_loop",
                "-1",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                f"/playlists/{pl_path.name}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                container_rtsp,
            ]
        else:
            cmd = [
                "ffmpeg",
                "-re",
                "-stream_loop",
                "-1",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(pl_path),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-f",
                "rtsp",
                rtsp_url,
            ]
        print(f"Starting {stream_name} -> {rtsp_url}")
        procs.append(subprocess.Popen(cmd))
    return procs


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay SCVD test clips as RTSP streams.")
    parser.add_argument(
        "--test-clips", type=Path, default=Path("datasets/processed/SCVD/test_clips.csv")
    )
    parser.add_argument("--raw-root", type=Path, default=Path("SCVD"))
    parser.add_argument(
        "--playlist-dir", type=Path, default=Path("stream-simulator/playlists")
    )
    parser.add_argument("--cameras", type=int, default=2)
    parser.add_argument("--rtsp-base", type=str, default="rtsp://localhost:8554")
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()

    has_ffmpeg = shutil.which("ffmpeg") is not None
    use_docker = not has_ffmpeg
    playlists = build_playlists(
        test_clips_csv=args.test_clips,
        raw_root=args.raw_root,
        playlist_dir=args.playlist_dir,
        num_cameras=args.cameras,
        use_docker_paths=use_docker,
    )
    print(f"Generated {len(playlists)} playlists in {args.playlist_dir}")
    if args.generate_only:
        return

    import threading

    stop_event = threading.Event()

    def run_loop(cam_idx: int, pl_path: Path) -> None:
        while not stop_event.is_set():
            procs = launch_streams([pl_path], args.rtsp_base, args.raw_root, use_docker=use_docker)
            # Adjust container name per camera index
            proc = procs[0]
            while proc.poll() is None and not stop_event.is_set():
                stop_event.wait(0.5)
            if stop_event.is_set() and proc.poll() is None:
                proc.terminate()

    threads = [
        threading.Thread(target=run_loop, args=(i, pl), daemon=True)
        for i, pl in enumerate(playlists)
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            stop_event.wait(1.0)
    except KeyboardInterrupt:
        stop_event.set()
        for t in threads:
            t.join(timeout=3.0)


if __name__ == "__main__":
    main()

