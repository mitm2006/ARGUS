import React, { useEffect, useState } from "react";
import {
  IncidentDetail,
  IncidentItem,
  evidenceUrl,
  fetchIncidentDetail,
  updateIncidentStatus,
} from "../api";

interface IncidentModalProps {
  token: string;
  incident: IncidentItem;
  onClose: () => void;
  onUpdated: () => void;
}

export default function IncidentModal({
  token,
  incident,
  onClose,
  onUpdated,
}: IncidentModalProps) {
  const [detail, setDetail] = useState<IncidentDetail | null>(null);
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetchIncidentDetail(token, incident.incident_id)
      .then(setDetail)
      .catch(() => setDetail(null));
  }, [token, incident.incident_id]);

  const handleAction = async (action: "acknowledge" | "resolve" | "discard") => {
    setBusy(true);
    try {
      await updateIncidentStatus(token, incident.incident_id, action, notes);
      onUpdated();
      onClose();
    } finally {
      setBusy(false);
    }
  };

  const active = detail || incident;

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.75)",
        display: "grid",
        placeItems: "center",
        padding: 20,
        zIndex: 60,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          background: "#1e293b",
          border: "1px solid #334155",
          borderRadius: 12,
          maxWidth: 760,
          width: "100%",
          maxHeight: "90vh",
          overflowY: "auto",
          padding: 20,
          display: "grid",
          gap: 14,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <h3 style={{ margin: 0 }}>
              Incident {active.incident_id.slice(0, 8)} ·{" "}
              <span style={{ color: active.subclass === "weaponized" ? "#fca5a5" : "#fcd34d" }}>
                {active.subclass.toUpperCase()}
              </span>
            </h3>
            <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 4 }}>
              Camera: <strong>{active.camera_id}</strong> · Confidence:{" "}
              <strong>{(active.confidence * 100).toFixed(1)}%</strong> · Status:{" "}
              <strong>{active.status}</strong>
            </div>
          </div>
          <button
            onClick={onClose}
            style={{
              padding: "6px 12px",
              borderRadius: 6,
              border: "1px solid #475569",
              background: "#0f172a",
              color: "#cbd5e1",
              cursor: "pointer",
            }}
          >
            Close
          </button>
        </div>

        {active.has_evidence ? (
          <div style={{ display: "grid", gap: 8 }}>
            <video
              src={evidenceUrl(token, active.incident_id, "video")}
              poster={evidenceUrl(token, active.incident_id, "image")}
              controls
              autoPlay
              style={{ width: "100%", borderRadius: 8, background: "#000", maxHeight: 380 }}
            />
            <div style={{ display: "flex", gap: 10, justifyContent: "flex-end", fontSize: 12 }}>
              <a
                href={evidenceUrl(token, active.incident_id, "image")}
                download={`incident_${active.incident_id.slice(0, 8)}.jpg`}
                style={{ color: "#93c5fd" }}
              >
                Download Keyframe (.jpg)
              </a>
              <a
                href={evidenceUrl(token, active.incident_id, "video")}
                download={`incident_${active.incident_id.slice(0, 8)}.mp4`}
                style={{ color: "#93c5fd" }}
              >
                Download Evidence Clip (.mp4)
              </a>
            </div>
          </div>
        ) : (
          <div
            style={{
              color: "#94a3b8",
              padding: 24,
              textAlign: "center",
              background: "#0f172a",
              borderRadius: 8,
            }}
          >
            Evidence clip encoding/uploading...
          </div>
        )}

        <div style={{ display: "grid", gap: 8 }}>
          <input
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional operator triage notes (e.g. Dispatched patrol unit 4)..."
            style={{
              padding: 10,
              borderRadius: 6,
              border: "1px solid #475569",
              background: "#0f172a",
              color: "#f8fafc",
            }}
          />
          <div style={{ display: "flex", gap: 10, justifyContent: "flex-end" }}>
            <button
              disabled={busy}
              onClick={() => handleAction("acknowledge")}
              style={{
                padding: "8px 14px",
                borderRadius: 6,
                border: 0,
                background: "#2563eb",
                color: "#fff",
                cursor: "pointer",
              }}
            >
              Acknowledge
            </button>
            <button
              disabled={busy}
              onClick={() => handleAction("resolve")}
              style={{
                padding: "8px 14px",
                borderRadius: 6,
                border: 0,
                background: "#16a34a",
                color: "#fff",
                cursor: "pointer",
              }}
            >
              Resolve
            </button>
            <button
              disabled={busy}
              onClick={() => handleAction("discard")}
              style={{
                padding: "8px 14px",
                borderRadius: 6,
                border: 0,
                background: "#dc2626",
                color: "#fff",
                cursor: "pointer",
              }}
            >
              False Alarm
            </button>
          </div>
        </div>

        {detail && detail.actions && detail.actions.length > 0 && (
          <div style={{ borderTop: "1px solid #334155", paddingTop: 12 }}>
            <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>Audit Timeline</div>
            <div style={{ display: "grid", gap: 6, fontSize: 12 }}>
              {detail.actions.map((act, idx) => (
                <div
                  key={idx}
                  style={{
                    background: "#0f172a",
                    padding: "6px 10px",
                    borderRadius: 6,
                    display: "flex",
                    justifyContent: "space-between",
                    gap: 10,
                  }}
                >
                  <span>
                    <strong>{act.action_type}</strong> by {act.username}
                    {act.notes ? ` — "${act.notes}"` : ""}
                  </span>
                  <span style={{ color: "#94a3b8" }}>
                    {new Date(act.created_at).toLocaleString()}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

