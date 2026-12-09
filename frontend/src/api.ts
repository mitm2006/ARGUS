export interface CameraInfo {
  camera_id: string;
  name: string;
  location: string;
  rtsp_url: string;
  status: string;
  open_incidents: number;
}

export interface CameraTelemetry {
  connected: boolean;
  fps: number;
  p_normal: number;
  p_violence: number;
  p_weaponized: number;
  ema_prob: number;
  subclass: string;
  updated_at?: number;
}

export interface IncidentItem {
  incident_id: string;
  camera_id: string;
  subclass: "violence" | "weaponized";
  confidence: number;
  status: "DETECTED" | "CONFIRMED" | "ACKNOWLEDGED" | "RESOLVED" | "DISCARDED";
  start_ts: string;
  end_ts: string;
  has_evidence: boolean;
}

export interface IncidentAction {
  action_type: string;
  notes: string;
  username: string;
  created_at: string;
}

export interface IncidentDetail extends IncidentItem {
  actions: IncidentAction[];
}

export interface AnalyticsSummary {
  total_incidents: number;
  by_status: Record<string, number>;
  by_subclass: Record<string, number>;
  by_camera: Record<string, number>;
  false_alarm_rate: number;
}

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export async function login(
  username: string,
  password: string
): Promise<{ token: string; username: string; role: string }> {
  const res = await fetch(`${API_BASE}/api/v1/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) throw new Error("Invalid credentials");
  return res.json();
}

export async function fetchCameras(token: string): Promise<CameraInfo[]> {
  const res = await fetch(`${API_BASE}/api/v1/cameras`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to fetch cameras");
  return res.json();
}

export async function addCamera(
  token: string,
  cam: { camera_id: string; name: string; location: string; rtsp_url: string }
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/cameras`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(cam),
  });
  if (!res.ok) throw new Error("Failed to save camera");
}

export async function deleteCamera(token: string, cameraId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to delete camera");
}

export async function fetchTelemetry(token: string): Promise<Record<string, CameraTelemetry>> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/telemetry`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) return {};
  return res.json();
}

export async function fetchIncidents(
  token: string,
  status = "",
  cameraId = ""
): Promise<IncidentItem[]> {
  const params = new URLSearchParams();
  if (status) params.set("status", status);
  if (cameraId) params.set("camera_id", cameraId);
  params.set("limit", "100");
  const res = await fetch(`${API_BASE}/api/v1/incidents?${params.toString()}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to fetch incidents");
  return res.json();
}

export async function fetchIncidentDetail(
  token: string,
  incidentId: string
): Promise<IncidentDetail> {
  const res = await fetch(`${API_BASE}/api/v1/incidents/${incidentId}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to fetch incident detail");
  return res.json();
}

export async function updateIncidentStatus(
  token: string,
  incidentId: string,
  action: "acknowledge" | "resolve" | "discard",
  notes = ""
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/incidents/${incidentId}/${action}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ notes }),
  });
  if (!res.ok) throw new Error(`Failed to ${action} incident`);
}

export async function fetchAnalytics(token: string): Promise<AnalyticsSummary> {
  const res = await fetch(`${API_BASE}/api/v1/analytics/summary`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error("Failed to fetch analytics");
  return res.json();
}

export function cameraStreamUrl(token: string, cameraId: string): string {
  return `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/stream?token=${encodeURIComponent(token)}`;
}

export function cameraSnapshotUrl(token: string, cameraId: string): string {
  return `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/snapshot?token=${encodeURIComponent(token)}`;
}

export function evidenceUrl(
  token: string,
  incidentId: string,
  kind: "image" | "video"
): string {
  return `${API_BASE}/api/v1/incidents/${incidentId}/evidence/${kind}?token=${encodeURIComponent(token)}`;
}
