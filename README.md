# Smart-City CCTV Violence Detection (SCVD)

Real-time CCTV violence and weaponized-violence detection platform trained on **SCVD** (`Normal`, `Violence`, `Weaponized`), built for local 4 GB VRAM GPUs (`AMP FP16`).
Using this Arch you can adapt the model to new real-world CCTV environments (e.g., reducing false positives in very different lighting, crowds, or camera angles) or add new threat classes beyond Normal, Violence, and Weaponized.



# Dataset
- **Smart-City CCTV Violence Detection Dataset (SCVD)** - [Dataset Link](https://www.kaggle.com/datasets/toluwaniaremu/smartcity-cctv-violence-detection-dataset-scvd)


## Architecture
- **Computer Vision (`computer-vision/`):** Leakage-free dataset audit/splitting (`StratifiedGroupKFold` by perceptual scene group), 4 GB VRAM training (`MobileNetV3BiGRU`, `R(2+1)D-18`), ONNX export, and multi-stream RTSP sliding-window inference with ring-buffer PyAV MP4 evidence capture.
- **Stream Simulator (`stream-simulator/`):** MediaMTX RTSP/WebRTC/HLS server + FFmpeg concat playlist feeder (`replay_cameras.py`) replaying held-out `SCVD_converted/Test` clips.
- **Backend (`backend/go-api/`):** Go 1.24+ REST & WebSocket API, RabbitMQ consumer with Dead Letter Queue, PostgreSQL persistence, and MinIO evidence storage.
- **Operator Dashboard (`frontend/`):** React + TypeScript live camera grid, WebSocket alerts, HTML5 evidence clip player, and operator triage actions (`Acknowledge`, `Resolve`, `False Alarm`).
- **Infrastructure (`infrastructure/`):** Docker Compose for PostgreSQL, RabbitMQ, MinIO, MediaMTX, and Prometheus.

# Main Dashboard
![Main Dashboard](frontend/images/Main.png)

# Stats Analysis
![Stats Analysis](frontend/images/Stats.png)

# Clips Replay
![Clips Replay](frontend/images/Clips.png)


## End-to-End Runbook

### 1. Start Infrastructure (PostgreSQL, RabbitMQ, MinIO, MediaMTX)
```powershell
docker compose -f infrastructure/docker-compose.yml up -d
```

### 2. Start Go Backend API & RabbitMQ Worker
```powershell
cd backend/go-api
go run ./cmd/server
```

### 3. Start Operator Dashboard (Dev)
```powershell
cd frontend
npm run dev
```
Sign in at `http://localhost:3000` with default seeded admin credentials (`admin` / `admin123`).

### 4. Start Simulated CCTV Cameras (2 RTSP Streams)
```powershell
.\computer-vision\.venv\Scripts\python.exe stream-simulator/scripts/replay_cameras.py --cameras 2
```

### 5. Start Real-Time CV Inference Worker (PyTorch CUDA FP16)
```powershell
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/inference/worker.py `
  --ckpt computer-vision/checkpoints/r2plus1d_18/best.pt `
  --streams camera01=rtsp://localhost:8554/camera01 camera02=rtsp://localhost:8554/camera02 `
  --amqp-url amqp://scvd:scvd_dev_password@localhost:5672/ `
  --backend-url http://localhost:8080
```

## Offline Training & Evaluation Commands
```powershell
.\computer-vision\.venv\Scripts\python.exe -m pytest computer-vision/tests -v
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/data/audit_scvd.py
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/data/prepare_splits.py
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/data/cache_sec_frames.py
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/training/train.py --arch r2plus1d_18
.\computer-vision\.venv\Scripts\python.exe computer-vision/src/training/evaluate.py --ckpt computer-vision/checkpoints/r2plus1d_18/best.pt --threshold 0.70 --export-onnx computer-vision/checkpoints/r2plus1d_18/model.onnx
```
