import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AnalyticsSummary,
  CameraInfo,
  CameraTelemetry,
  IncidentItem,
  deleteCamera,
  fetchAnalytics,
  fetchCameras,
  fetchIncidents,
  fetchTelemetry,
  login,
  updateIncidentStatus,
} from "./api";
import AddCameraModal from "./components/AddCameraModal";
import AnalyticsPanel from "./components/AnalyticsPanel";
import CameraWall from "./components/CameraWall";
import IncidentModal from "./components/IncidentModal";

function playAlertChime() {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.setValueAtTime(660, ctx.currentTime + 0.12);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.32);
  } catch {
    // audio blocked by browser autoplay policy
  }
}

export default function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("scvd_token") || "");
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("admin123");
  const [authError, setAuthError] = useState("");

  const [tab, setTab] = useState<"live" | "incidents" | "analytics">("live");
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [telemetry, setTelemetry] = useState<Record<string, CameraTelemetry>>({});
  const [scoreHistory, setScoreHistory] = useState<Record<string, number[]>>({});
  const [incidents, setIncidents] = useState<IncidentItem[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const soundRef = useRef(soundEnabled);
  soundRef.current = soundEnabled;

  const [liveBanner, setLiveBanner] = useState<string>("");
  const [selectedIncident, setSelectedIncident] = useState<IncidentItem | null>(null);
  const [showAddCam, setShowAddCam] = useState(false);

  const [statusFilter, setStatusFilter] = useState("");
  const [cameraFilter, setCameraFilter] = useState("");
  const [subclassFilter, setSubclassFilter] = useState("");
  const [searchText, setSearchText] = useState("");

  const refreshData = useCallback(async (tok: string) => {
    try {
      const [cams, incs, stats] = await Promise.all([
        fetchCameras(tok),
        fetchIncidents(tok),
        fetchAnalytics(tok),
      ]);
      setCameras(cams);
      setIncidents(incs);
      setAnalytics(stats);
    } catch {
      // handled gracefully
    }
  }, []);

  // Poll live AI telemetry every 600ms for sparklines & FPS HUD
  useEffect(() => {
    if (!token) return;
    let active = true;
    const poll = async () => {
      const data = await fetchTelemetry(token);
      if (!active || !data) return;
      setTelemetry(data);
      setScoreHistory((prev) => {
        const next = { ...prev };
        for (const [camId, t] of Object.entries(data)) {
          const arr = prev[camId] ? [...prev[camId], t.ema_prob] : [t.ema_prob];
          next[camId] = arr.slice(-30);
        }
        return next;
      });
    };
    poll();
    const timer = window.setInterval(poll, 600);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [token]);

  // WebSocket live alert stream
  useEffect(() => {
    if (!token) return;
    refreshData(token);
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(
      `${proto}://${window.location.host}/ws/alerts?token=${encodeURIComponent(token)}`
    );
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "incident.confirmed") {
          setLiveBanner(
            `ALERT [${String(msg.subclass).toUpperCase()}] on ${msg.camera_id} · ${(
              Number(msg.confidence) * 100
            ).toFixed(0)}% confidence`
          );
          if (soundRef.current) playAlertChime();
        }
        refreshData(token);
      } catch {
        // ignore malformed ws message
      }
    };
    return () => ws.close();
  }, [token, refreshData]);

  const filteredIncidents = useMemo(() => {
    return incidents.filter((inc) => {
      if (statusFilter && inc.status !== statusFilter) return false;
      if (cameraFilter && inc.camera_id !== cameraFilter) return false;
      if (subclassFilter && inc.subclass !== subclassFilter) return false;
      if (
        searchText &&
        !inc.incident_id.toLowerCase().includes(searchText.toLowerCase()) &&
        !inc.camera_id.toLowerCase().includes(searchText.toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [incidents, statusFilter, cameraFilter, subclassFilter, searchText]);

  const openAlertsCount = useMemo(
    () => incidents.filter((i) => i.status === "CONFIRMED" || i.status === "DETECTED").length,
    [incidents]
  );

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError("");
    try {
      const res = await login(username, password);
      localStorage.setItem("scvd_token", res.token);
      setToken(res.token);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Login failed");
    }
  };

  if (!token) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", background: "#020617" }}>
        <form
          onSubmit={handleLogin}
          style={{
            background: "#1e293b",
            border: "1px solid #334155",
            borderRadius: 12,
            padding: 24,
            width: 350,
            display: "grid",
            gap: 12,
          }}
        >
          <h2 style={{ margin: 0 }}>SCVD Command Console</h2>
          <div style={{ fontSize: 12, color: "#94a3b8" }}>
            Real-Time CCTV Violence & Weaponized Threat Monitor
          </div>
          <input
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="Username"
            style={{ padding: 10, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
          />
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Password"
            style={{ padding: 10, borderRadius: 6, border: "1px solid #475569", background: "#0f172a", color: "#fff" }}
          />
          {authError && <div style={{ color: "#f87171", fontSize: 13 }}>{authError}</div>}
          <button
            type="submit"
            style={{ padding: 10, borderRadius: 6, border: 0, background: "#3b82f6", color: "#fff", fontWeight: 600, cursor: "pointer" }}
          >
            Sign In
          </button>
        </form>
      </div>
    );
  }

  return (
    <div style={{ maxWidth: 1440, margin: "0 auto", padding: 18, display: "grid", gap: 18 }}>
      {/* Top SOC Header */}
      <header
        style={{
          background: "#111827",
          border: "1px solid #1e293b",
          borderRadius: 12,
          padding: "12px 18px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
          <div>
            <h1 style={{ margin: 0, fontSize: 20 }}>SCVD Security Operations Console</h1>
            <div style={{ color: "#94a3b8", fontSize: 12 }}>
              R(2+1)D-18 · 3-Class Real-Time Detection (Normal / Violence / Weaponized)
            </div>
          </div>
          <span
            style={{
              fontSize: 11,
              padding: "4px 10px",
              borderRadius: 99,
              background: wsConnected ? "#14532d" : "#7f1d1d",
              color: "#fff",
              fontWeight: 600,
            }}
          >
            {wsConnected ? "● WS LIVE" : "● WS RECONNECTING"}
          </span>
          {openAlertsCount > 0 && (
            <span
              style={{
                fontSize: 11,
                padding: "4px 10px",
                borderRadius: 99,
                background: "#991b1b",
                color: "#fecaca",
                fontWeight: 700,
              }}
            >
              {openAlertsCount} OPEN ALERTS
            </span>
          )}
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          {(
            [
              ["live", "Live Wall"],
              ["incidents", `Incidents (${incidents.length})`],
              ["analytics", "Analytics"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              style={{
                padding: "7px 14px",
                borderRadius: 7,
                border: "1px solid #334155",
                background: tab === key ? "#2563eb" : "#0f172a",
                color: "#f8fafc",
                fontWeight: 600,
                fontSize: 13,
                cursor: "pointer",
              }}
            >
              {label}
            </button>
          ))}

          <button
            onClick={() => setShowAddCam(true)}
            style={{
              padding: "7px 12px",
              borderRadius: 7,
              border: "1px solid #334155",
              background: "#1e293b",
              color: "#e2e8f0",
              fontSize: 13,
              cursor: "pointer",
            }}
          >
            + Add Camera
          </button>

          <button
            onClick={() => setSoundEnabled((s) => !s)}
            style={{
              padding: "7px 12px",
              borderRadius: 7,
              border: "1px solid #334155",
              background: soundEnabled ? "#065f46" : "#0f172a",
              color: "#e2e8f0",
              fontSize: 13,
              cursor: "pointer",
            }}
          >
            {soundEnabled ? "Sound: ON" : "Sound: MUTED"}
          </button>

          <button
            onClick={() => {
              localStorage.removeItem("scvd_token");
              setToken("");
            }}
            style={{
              padding: "7px 12px",
              borderRadius: 7,
              border: "1px solid #475569",
              background: "transparent",
              color: "#cbd5e1",
              fontSize: 13,
              cursor: "pointer",
            }}
          >
            Sign Out
          </button>
        </div>
      </header>

      {/* Live WebSocket Alert Banner */}
      {liveBanner && (
        <div
          style={{
            background: "linear-gradient(90deg, #7f1d1d, #991b1b)",
            border: "1px solid #ef4444",
            padding: "12px 16px",
            borderRadius: 10,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          <strong>{liveBanner}</strong>
          <div style={{ display: "flex", gap: 10 }}>
            {incidents[0] && (
              <button
                onClick={() => setSelectedIncident(incidents[0])}
                style={{
                  padding: "5px 10px",
                  borderRadius: 6,
                  border: 0,
                  background: "#fff",
                  color: "#7f1d1d",
                  fontWeight: 700,
                  cursor: "pointer",
                }}
              >
                Inspect Latest
              </button>
            )}
            <button
              onClick={() => setLiveBanner("")}
              style={{ background: "transparent", border: 0, color: "#fecaca", cursor: "pointer" }}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* TAB 1: Simultaneous Live Camera Wall + Recent Alert Strip */}
      {tab === "live" && (
        <div style={{ display: "grid", gap: 18 }}>
          <CameraWall
            token={token}
            cameras={cameras}
            telemetry={telemetry}
            history={scoreHistory}
            incidents={incidents}
            onInspectIncident={setSelectedIncident}
            onDeleteCamera={async (cid) => {
              await deleteCamera(token, cid);
              refreshData(token);
            }}
          />

          <section
            style={{
              background: "#1e293b",
              border: "1px solid #334155",
              borderRadius: 10,
              padding: 16,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <h2 style={{ margin: 0, fontSize: 16 }}>Live Alert Feed (Latest 8)</h2>
              <button
                onClick={() => setTab("incidents")}
                style={{
                  background: "transparent",
                  border: "1px solid #475569",
                  borderRadius: 6,
                  color: "#93c5fd",
                  padding: "4px 10px",
                  cursor: "pointer",
                  fontSize: 12,
                }}
              >
                View All Incidents →
              </button>
            </div>
            <div style={{ display: "grid", gap: 8 }}>
              {incidents.slice(0, 8).map((inc) => (
                <div
                  key={inc.incident_id}
                  style={{
                    background: "#0f172a",
                    border: "1px solid #1e293b",
                    borderRadius: 8,
                    padding: "10px 12px",
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    flexWrap: "wrap",
                    gap: 10,
                    fontSize: 13,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span
                      style={{
                        padding: "2px 8px",
                        borderRadius: 6,
                        background: inc.subclass === "weaponized" ? "#7f1d1d" : "#78350f",
                        fontSize: 11,
                        fontWeight: 700,
                      }}
                    >
                      {inc.subclass.toUpperCase()}
                    </span>
                    <strong>{inc.camera_id}</strong>
                    <span style={{ color: "#94a3b8" }}>
                      {(inc.confidence * 100).toFixed(1)}% · {new Date(inc.start_ts).toLocaleTimeString()}
                    </span>
                    <span style={{ color: "#cbd5e1", fontSize: 12 }}>[{inc.status}]</span>
                  </div>
                  <div style={{ display: "flex", gap: 8 }}>
                    {inc.status === "CONFIRMED" && (
                      <button
                        onClick={async () => {
                          await updateIncidentStatus(token, inc.incident_id, "acknowledge");
                          refreshData(token);
                        }}
                        style={{
                          padding: "4px 10px",
                          borderRadius: 6,
                          border: 0,
                          background: "#2563eb",
                          color: "#fff",
                          fontSize: 12,
                          cursor: "pointer",
                        }}
                      >
                        Quick Ack
                      </button>
                    )}
                    <button
                      onClick={() => setSelectedIncident(inc)}
                      style={{
                        padding: "4px 10px",
                        borderRadius: 6,
                        border: "1px solid #475569",
                        background: "#1e293b",
                        color: "#e2e8f0",
                        fontSize: 12,
                        cursor: "pointer",
                      }}
                    >
                      {inc.has_evidence ? "Play Evidence" : "Inspect"}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}

      {/* TAB 2: Full Filterable Incident Triage Table */}
      {tab === "incidents" && (
        <section
          style={{
            background: "#1e293b",
            border: "1px solid #334155",
            borderRadius: 10,
            padding: 16,
            display: "grid",
            gap: 14,
          }}
        >
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <input
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Search camera or incident ID..."
              style={{
                padding: "7px 10px",
                borderRadius: 6,
                border: "1px solid #475569",
                background: "#0f172a",
                color: "#fff",
                minWidth: 220,
              }}
            />
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              style={{ padding: "7px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #475569" }}
            >
              <option value="">All Statuses</option>
              <option value="CONFIRMED">CONFIRMED</option>
              <option value="ACKNOWLEDGED">ACKNOWLEDGED</option>
              <option value="RESOLVED">RESOLVED</option>
              <option value="DISCARDED">DISCARDED</option>
            </select>
            <select
              value={cameraFilter}
              onChange={(e) => setCameraFilter(e.target.value)}
              style={{ padding: "7px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #475569" }}
            >
              <option value="">All Cameras</option>
              {cameras.map((c) => (
                <option key={c.camera_id} value={c.camera_id}>
                  {c.camera_id}
                </option>
              ))}
            </select>
            <select
              value={subclassFilter}
              onChange={(e) => setSubclassFilter(e.target.value)}
              style={{ padding: "7px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #475569" }}
            >
              <option value="">All Threat Types</option>
              <option value="violence">Violence</option>
              <option value="weaponized">Weaponized</option>
            </select>
            <span style={{ fontSize: 12, color: "#94a3b8", marginLeft: "auto" }}>
              Showing {filteredIncidents.length} of {incidents.length}
            </span>
          </div>

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid #334155", color: "#94a3b8" }}>
                  <th style={{ padding: 8 }}>Time</th>
                  <th style={{ padding: 8 }}>Camera</th>
                  <th style={{ padding: 8 }}>Type</th>
                  <th style={{ padding: 8 }}>Confidence</th>
                  <th style={{ padding: 8 }}>Evidence</th>
                  <th style={{ padding: 8 }}>Status</th>
                  <th style={{ padding: 8 }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredIncidents.map((inc) => (
                  <tr key={inc.incident_id} style={{ borderBottom: "1px solid #0f172a" }}>
                    <td style={{ padding: 8 }}>{new Date(inc.start_ts).toLocaleString()}</td>
                    <td style={{ padding: 8 }}>{inc.camera_id}</td>
                    <td style={{ padding: 8 }}>
                      <span
                        style={{
                          padding: "2px 8px",
                          borderRadius: 6,
                          background: inc.subclass === "weaponized" ? "#7f1d1d" : "#78350f",
                          fontSize: 12,
                        }}
                      >
                        {inc.subclass.toUpperCase()}
                      </span>
                    </td>
                    <td style={{ padding: 8 }}>{(inc.confidence * 100).toFixed(1)}%</td>
                    <td style={{ padding: 8, color: inc.has_evidence ? "#86efac" : "#94a3b8" }}>
                      {inc.has_evidence ? "MP4 Ready" : "Pending"}
                    </td>
                    <td style={{ padding: 8 }}>{inc.status}</td>
                    <td style={{ padding: 8 }}>
                      <button
                        onClick={() => setSelectedIncident(inc)}
                        style={{
                          padding: "4px 10px",
                          borderRadius: 6,
                          border: "1px solid #475569",
                          background: "#0f172a",
                          color: "#e2e8f0",
                          cursor: "pointer",
                        }}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* TAB 3: Analytics */}
      {tab === "analytics" && <AnalyticsPanel summary={analytics} />}

      {selectedIncident && (
        <IncidentModal
          token={token}
          incident={selectedIncident}
          onClose={() => setSelectedIncident(null)}
          onUpdated={() => refreshData(token)}
        />
      )}

      {showAddCam && (
        <AddCameraModal
          token={token}
          onClose={() => setShowAddCam(false)}
          onSaved={() => refreshData(token)}
        />
      )}
    </div>
  );
}
