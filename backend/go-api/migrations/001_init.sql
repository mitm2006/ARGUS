-- SCVD Violence Detection PostgreSQL Schema

CREATE TABLE IF NOT EXISTS users (
    user_id UUID PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('operator', 'admin')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    rtsp_url TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'INACTIVE', 'OFFLINE')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id UUID PRIMARY KEY,
    camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL DEFAULT 'violence',
    subclass TEXT NOT NULL CHECK (subclass IN ('violence', 'weaponized')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    status TEXT NOT NULL DEFAULT 'CONFIRMED' CHECK (
        status IN ('DETECTED', 'CONFIRMED', 'ACKNOWLEDGED', 'RESOLVED', 'DISCARDED')
    ),
    start_ts TIMESTAMPTZ NOT NULL,
    end_ts TIMESTAMPTZ NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS incident_evidence (
    evidence_id UUID PRIMARY KEY,
    incident_id UUID NOT NULL REFERENCES incidents(incident_id) ON DELETE CASCADE,
    image_key TEXT NOT NULL,
    video_key TEXT NOT NULL,
    image_sha256 TEXT NOT NULL DEFAULT '',
    video_sha256 TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (incident_id)
);

CREATE TABLE IF NOT EXISTS incident_actions (
    action_id UUID PRIMARY KEY,
    incident_id UUID NOT NULL REFERENCES incidents(incident_id) ON DELETE CASCADE,
    user_id UUID REFERENCES users(user_id) ON DELETE SET NULL,
    action_type TEXT NOT NULL CHECK (action_type IN ('DETECTED', 'CONFIRMED', 'ACKNOWLEDGED', 'RESOLVED', 'DISCARDED')),
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_incidents_camera_created ON incidents (camera_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_incidents_status_created ON incidents (status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_incident_actions_incident ON incident_actions (incident_id, created_at DESC);

