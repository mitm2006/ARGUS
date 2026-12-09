import React, { useState } from "react";
import {
  CameraInfo,
  CameraTelemetry,
  IncidentItem,
  cameraSnapshotUrl,
  cameraStreamUrl,
} from "../api";

interface CameraWallProps {
  token: string;
  cameras: CameraInfo[];
  telemetry: Record<string, CameraTelemetry>;
  history: Record<string, number[]>;
  incidents: IncidentItem[];
  onInspectIncident: (inc: IncidentItem) => void;
  onDeleteCamera: (cameraId: string) => void;
}

function ThreatSparkline({ values, alert }: { values: number[]; alert: boolean }) {
  const pts = values.length > 1 ? values : [0, 0];
  const width = 120;
  const height = 26;
  const coords = pts
    .map((v, i) => {
      const x = (i / Math.max(1, pts.length - 1)) * width;
      const y = height - Math.min(1, Math.max(0, v)) * (height - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const threshY = height - 0.7 * (height - 4) - 2;

  return (
    <svg width={width} height={height} style={{ display: "block" }}>
      <line
        x1={0}
        y1={threshY}
        x2={width}
        y2={threshY}
        stroke="#475569"
        strokeDasharray="3 3"
        strokeWidth={1}
      />
      <polyline
        fill="none"
        stroke={alert ? "#ef4444" : "#38bdf8"}
        strokeWidth={2}
        points={coords}
      />
    </svg>
  );
}

export default function CameraWall({
  token,
  cameras,
  telemetry,
  history,
  incidents,
  onInspectIncident,
  onDeleteCamera,
}: CameraWallProps) {
  const [columns, setColumns] = useState<"auto" | 2 | 3>("auto");
  const [streamsPaused, setStreamsPaused] = useState(false);
  const [spotlightId, setSpotlightId] = useState<string | null>(null);

  const gridTemplate =
    columns === "auto"
      ? "repeat(auto-fit, minmax(380px, 1fr))"
      : `repeat(${columns}, minmax(0, 1fr))`;

  const spotlightCam = cameras.find((c) => c.camera_id === spotlightId) || null;
  const spotlightTelem = spotlightCam ? telemetry[spotlightCam.camera_id] : undefined;
  const spotlightIncidents = spotlightCam
    ? incidents.filter((i) => i.camera_id === spotlightCam.camera_id).slice(0, 6)
    : [];

  return (
    <div style={{ display: "grid", gap: 14 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 10,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <h2 style={{ margin: 0, fontSize: 16 }}>Live Multi-Camera Wall ({cameras.length})</h2>
          <span style={{ fontSize: 12, color: "#94a3b8" }}>
            Simultaneous MJPEG feeds + real-time 3-class AI telemetry
          </span>
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {(["auto", 2, 3] as const).map((mode) => (
            <button
              key={String(mode)}
              onClick={() => setColumns(mode)}
              style={{
                padding: "5px 10px",
                borderRadius: 6,
                border: "1px solid #334155",
                background: columns === mode ? "#2563eb" : "#0f172a",
                color: "#e2e8f0",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              {mode === "auto" ? "Auto Grid" : `${mode}-Col`}
            </button>
          ))}
          <button
            onClick={() => setStreamsPaused((p) => !p)}
            style={{
              padding: "5px 10px",
              borderRadius: 6,
              border: "1px solid #475569",
              background: streamsPaused ? "#b45309" : "#1e293b",
              color: "#f8fafc",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {streamsPaused ? "Resume Feeds" : "Pause Feeds"}
          </button>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: gridTemplate, gap: 16 }}>
        {cameras.map((cam) => {
          const t = telemetry[cam.camera_id];
          const isOnline = t?.connected ?? false;
          const ema = t?.ema_prob ?? 0;
          const isAlert = ema >= 0.7 || cam.open_incidents > 0;
          const threatPct = Math.round(ema * 100);
          const normPct = Math.round((t?.p_normal ?? 1) * 100);
          const violPct = Math.round((t?.p_violence ?? 0) * 100);
          const weapPct = Math.round((t?.p_weaponized ?? 0) * 100);
          const subLabel = (t?.subclass || (isOnline ? "normal" : "offline")).toUpperCase();

          return (
            <div
              key={cam.camera_id}
              style={{
                background: "#0b1220",
                border: `2px solid ${ema >= 0.7 ? "#ef4444" : isAlert ? "#f59e0b" : "#1e293b"}`,
                borderRadius: 12,
                overflow: "hidden",
                boxShadow: ema >= 0.7 ? "0 0 18px rgba(239,68,68,0.35)" : "none",
                display: "grid",
              }}
            >
              {/* Video Viewport */}
              <div
                onClick={() => setSpotlightId(cam.camera_id)}
                style={{
                  position: "relative",
                  aspectRatio: "16 / 9",
                  background: "#020617",
                  cursor: "pointer",
                  overflow: "hidden",
                }}
              >
                {!streamsPaused ? (
                  <img
                    src={cameraStreamUrl(token, cam.camera_id)}
                    alt={cam.name}
                    style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
                  />
                ) : (
                  <div
                    style={{
                      width: "100%",
                      height: "100%",
                      display: "grid",
                      placeItems: "center",
                      color: "#64748b",
                      fontSize: 13,
                    }}
                  >
                    Stream Paused
                  </div>
                )}

                {/* Top HUD */}
                <div
                  style={{
                    position: "absolute",
                    top: 8,
                    left: 8,
                    right: 8,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    pointerEvents: "none",
                  }}
                >
                  <div
                    style={{
                      background: "rgba(2, 6, 23, 0.78)",
                      padding: "4px 8px",
                      borderRadius: 6,
                      fontSize: 12,
                      display: "flex",
                      alignItems: "center",
                      gap: 6,
                    }}
                  >
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: isOnline ? "#22c55e" : "#64748b",
                        display: "inline-block",
                      }}
                    />
                    <strong>{cam.name}</strong>
                    <span style={{ color: "#94a3b8" }}>
                      {isOnline ? `${t?.fps?.toFixed(0) ?? 0} FPS` : "OFFLINE"}
                    </span>
                  </div>

                  <span
                    style={{
                      padding: "4px 9px",
                      borderRadius: 6,
                      fontSize: 11,
                      fontWeight: 700,
                      background:
                        ema >= 0.7
                          ? "rgba(220, 38, 38, 0.92)"
                          : isOnline
                          ? "rgba(20, 83, 45, 0.85)"
                          : "rgba(51, 65, 85, 0.85)",
                      color: "#fff",
                    }}
                  >
                    {ema >= 0.7 ? `ALERT: ${subLabel} ${threatPct}%` : subLabel}
                  </span>
                </div>

                {/* Bottom Confidence Strip */}
                <div
                  style={{
                    position: "absolute",
                    bottom: 0,
                    left: 0,
                    right: 0,
                    background: "linear-gradient(transparent, rgba(2,6,23,0.9))",
                    padding: "16px 10px 8px",
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "flex-end",
                    pointerEvents: "none",
                  }}
                >
                  <div style={{ fontSize: 11, color: "#cbd5e1" }}>
                    <div>{cam.location || cam.camera_id}</div>
                    <div style={{ color: "#94a3b8", marginTop: 2 }}>
                      N {normPct}% · V {violPct}% · W {weapPct}%
                    </div>
                  </div>
                  <ThreatSparkline values={history[cam.camera_id] || []} alert={ema >= 0.7} />
                </div>
              </div>

              {/* Camera Footer Controls */}
              <div
                style={{
                  padding: "8px 12px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  background: "#111827",
                  borderTop: "1px solid #1e293b",
                  fontSize: 12,
                }}
              >
                <span style={{ color: cam.open_incidents > 0 ? "#fca5a5" : "#94a3b8" }}>
                  {cam.open_incidents > 0
                    ? `${cam.open_incidents} active incident(s)`
                    : "No open incidents"}
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  <a
                    href={cameraSnapshotUrl(token, cam.camera_id)}
                    download={`${cam.camera_id}_snapshot.jpg`}
                    style={{
                      padding: "4px 8px",
                      borderRadius: 5,
                      border: "1px solid #334155",
                      color: "#cbd5e1",
                      textDecoration: "none",
                    }}
                  >
                    Snapshot
                  </a>
                  <button
                    onClick={() => setSpotlightId(cam.camera_id)}
                    style={{
                      padding: "4px 8px",
                      borderRadius: 5,
                      border: "1px solid #334155",
                      background: "#1e293b",
                      color: "#e2e8f0",
                      cursor: "pointer",
                    }}
                  >
                    Expand
                  </button>
                  <button
                    onClick={() => onDeleteCamera(cam.camera_id)}
                    title="Remove camera"
                    style={{
                      padding: "4px 8px",
                      borderRadius: 5,
                      border: "1px solid #7f1d1d",
                      background: "transparent",
                      color: "#fca5a5",
                      cursor: "pointer",
                    }}
                  >
                    Remove
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Camera Spotlight Modal */}
      {spotlightCam && (
        <div
          onClick={() => setSpotlightId(null)}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.78)",
            display: "grid",
            placeItems: "center",
            padding: 20,
            zIndex: 50,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              background: "#0f172a",
              border: "1px solid #334155",
              borderRadius: 12,
              maxWidth: 960,
              width: "100%",
              padding: 18,
              display: "grid",
              gap: 14,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <h3 style={{ margin: 0 }}>{spotlightCam.name} ({spotlightCam.camera_id})</h3>
                <div style={{ fontSize: 12, color: "#94a3b8" }}>{spotlightCam.location}</div>
              </div>
              <button
                onClick={() => setSpotlightId(null)}
                style={{
                  padding: "6px 12px",
                  borderRadius: 6,
                  border: "1px solid #475569",
                  background: "#1e293b",
                  color: "#e2e8f0",
                  cursor: "pointer",
                }}
              >
                Close
              </button>
            </div>

            <img
              src={cameraStreamUrl(token, spotlightCam.camera_id)}
              alt={spotlightCam.name}
              style={{ width: "100%", borderRadius: 8, background: "#000", aspectRatio: "16 / 9", objectFit: "contain" }}
            />

            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10 }}>
              {[
                { label: "Normal", val: spotlightTelem?.p_normal ?? 0, color: "#22c55e" },
                { label: "Violence", val: spotlightTelem?.p_violence ?? 0, color: "#f59e0b" },
                { label: "Weaponized", val: spotlightTelem?.p_weaponized ?? 0, color: "#ef4444" },
              ].map((bar) => (
                <div key={bar.label} style={{ background: "#1e293b", padding: 10, borderRadius: 8 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                    <span>{bar.label}</span>
                    <strong>{Math.round(bar.val * 100)}%</strong>
                  </div>
                  <div style={{ height: 6, background: "#0f172a", borderRadius: 4, marginTop: 6 }}>
                    <div
                      style={{
                        width: `${Math.round(bar.val * 100)}%`,
                        height: "100%",
                        background: bar.color,
                        borderRadius: 4,
                        transition: "width 0.2s",
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>

            {spotlightIncidents.length > 0 && (
              <div>
                <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>
                  Recent Incidents on {spotlightCam.camera_id}
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                  {spotlightIncidents.map((inc) => (
                    <button
                      key={inc.incident_id}
                      onClick={() => {
                        setSpotlightId(null);
                        onInspectIncident(inc);
                      }}
                      style={{
                        padding: "6px 10px",
                        borderRadius: 6,
                        border: "1px solid #334155",
                        background: "#1e293b",
                        color: "#e2e8f0",
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      {inc.subclass.toUpperCase()} ({Math.round(inc.confidence * 100)}%) · {inc.status}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

