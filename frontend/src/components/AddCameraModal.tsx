import React, { useState } from "react";
import { addCamera } from "../api";

interface AddCameraModalProps {
  token: string;
  onClose: () => void;
  onSaved: () => void;
}

export default function AddCameraModal({ token, onClose, onSaved }: AddCameraModalProps) {
  const [cameraId, setCameraId] = useState("camera03");
  const [name, setName] = useState("Simulated Cam 03");
  const [location, setLocation] = useState("South Concourse");
  const [rtspUrl, setRtspUrl] = useState("rtsp://mediamtx:8554/camera03");
  const [error, setError] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    try {
      await addCamera(token, { camera_id: cameraId, name, location, rtsp_url: rtspUrl });
      onSaved();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to register camera");
    }
  };

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.7)",
        display: "grid",
        placeItems: "center",
        padding: 20,
        zIndex: 60,
      }}
    >
      <form
        onSubmit={handleSubmit}
        onClick={(e) => e.stopPropagation()}
        style={{
          background: "#1e293b",
          border: "1px solid #334155",
          borderRadius: 12,
          width: 400,
          padding: 20,
          display: "grid",
          gap: 12,
        }}
      >
        <h3 style={{ margin: 0 }}>Register Camera Stream</h3>
        <input
          value={cameraId}
          onChange={(e) => setCameraId(e.target.value)}
          placeholder="Camera ID (e.g. camera03)"
          required
          style={{ padding: 9, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
        />
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Display Name"
          required
          style={{ padding: 9, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
        />
        <input
          value={location}
          onChange={(e) => setLocation(e.target.value)}
          placeholder="Location"
          style={{ padding: 9, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
        />
        <input
          value={rtspUrl}
          onChange={(e) => setRtspUrl(e.target.value)}
          placeholder="RTSP URL"
          required
          style={{ padding: 9, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
        />
        {error && <div style={{ color: "#f87171", fontSize: 12 }}>{error}</div>}
        <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
          <button
            type="button"
            onClick={onClose}
            style={{ padding: "8px 12px", borderRadius: 6, border: "1px solid #475569", background: "transparent", color: "#cbd5e1", cursor: "pointer" }}
          >
            Cancel
          </button>
          <button
            type="submit"
            style={{ padding: "8px 14px", borderRadius: 6, border: 0, background: "#2563eb", color: "#fff", fontWeight: 600, cursor: "pointer" }}
          >
            Save Camera
          </button>
        </div>
      </form>
    </div>
  );
}

