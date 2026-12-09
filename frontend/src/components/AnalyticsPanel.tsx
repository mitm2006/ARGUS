import React from "react";
import { AnalyticsSummary } from "../api";

function BarGroup({
  title,
  data,
  colors,
}: {
  title: string;
  data: Record<string, number>;
  colors: Record<string, string>;
}) {
  const entries = Object.entries(data);
  const maxVal = Math.max(1, ...entries.map(([, v]) => v));

  return (
    <div
      style={{
        background: "#1e293b",
        border: "1px solid #334155",
        borderRadius: 10,
        padding: 16,
        display: "grid",
        gap: 10,
      }}
    >
      <h3 style={{ margin: 0, fontSize: 15 }}>{title}</h3>
      {entries.length === 0 ? (
        <div style={{ color: "#64748b", fontSize: 13 }}>No incidents recorded yet.</div>
      ) : (
        entries.map(([k, v]) => (
          <div key={k} style={{ display: "grid", gap: 4 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}>
              <span>{k}</span>
              <strong>{v}</strong>
            </div>
            <div style={{ height: 8, background: "#0f172a", borderRadius: 4 }}>
              <div
                style={{
                  width: `${Math.round((v / maxVal) * 100)}%`,
                  height: "100%",
                  borderRadius: 4,
                  background: colors[k] || "#38bdf8",
                }}
              />
            </div>
          </div>
        ))
      )}
    </div>
  );
}

export default function AnalyticsPanel({ summary }: { summary: AnalyticsSummary | null }) {
  if (!summary) {
    return <div style={{ color: "#94a3b8" }}>Loading analytics...</div>;
  }

  const confirmed = summary.by_status["CONFIRMED"] || 0;
  const resolved = summary.by_status["RESOLVED"] || 0;
  const weaponized = summary.by_subclass["weaponized"] || 0;
  const falsePct = (summary.false_alarm_rate * 100).toFixed(1);

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 14 }}>
        {[
          { label: "Total Incidents", val: summary.total_incidents, color: "#e2e8f0" },
          { label: "Open (Confirmed)", val: confirmed, color: "#fca5a5" },
          { label: "Resolved", val: resolved, color: "#86efac" },
          { label: "Weaponized Alerts", val: weaponized, color: "#f87171" },
          { label: "False Alarm Rate", val: `${falsePct}%`, color: "#fcd34d" },
        ].map((kpi) => (
          <div
            key={kpi.label}
            style={{
              background: "#1e293b",
              border: "1px solid #334155",
              borderRadius: 10,
              padding: 16,
            }}
          >
            <div style={{ fontSize: 12, color: "#94a3b8" }}>{kpi.label}</div>
            <div style={{ fontSize: 26, fontWeight: 700, marginTop: 6, color: kpi.color }}>
              {kpi.val}
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 14 }}>
        <BarGroup
          title="By Status"
          data={summary.by_status}
          colors={{
            CONFIRMED: "#ef4444",
            ACKNOWLEDGED: "#3b82f6",
            RESOLVED: "#22c55e",
            DISCARDED: "#64748b",
          }}
        />
        <BarGroup
          title="By Threat Subclass"
          data={summary.by_subclass}
          colors={{ violence: "#f59e0b", weaponized: "#dc2626" }}
        />
        <BarGroup title="By Camera" data={summary.by_camera} colors={{}} />
      </div>
    </div>
  );
}

