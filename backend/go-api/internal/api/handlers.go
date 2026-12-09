package api

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/scvd-project/go-api/internal/auth"
	"github.com/scvd-project/go-api/internal/evidence"
	"github.com/scvd-project/go-api/internal/ws"
)

type Server struct {
	Pool            *pgxpool.Pool
	EvidenceStore   *evidence.Store
	Hub             *ws.Hub
	JWTSecret       string
	InternalToken   string
	CVStreamBaseURL string
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) Healthz(w http.ResponseWriter, r *http.Request) {
	if err := s.Pool.Ping(r.Context()); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "db_down"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) Login(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	var req struct {
		Username string `json:"username"`
		Password string `json:"password"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid json"})
		return
	}
	var userID, hash, role string
	err := s.Pool.QueryRow(
		r.Context(),
		`SELECT user_id::text, password_hash, role FROM users WHERE username = $1`,
		req.Username,
	).Scan(&userID, &hash, &role)
	if err != nil || !auth.CheckPassword(hash, req.Password) {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "invalid credentials"})
		return
	}
	tok, err := auth.IssueToken(s.JWTSecret, userID, req.Username, role, 24*time.Hour)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "token generation failed"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"token":    tok,
		"username": req.Username,
		"role":     role,
	})
}

func (s *Server) Cameras(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		rows, err := s.Pool.Query(
			r.Context(),
			`SELECT c.camera_id, c.name, c.location, c.rtsp_url, c.status,
			        (SELECT COUNT(*) FROM incidents i WHERE i.camera_id = c.camera_id AND i.status IN ('DETECTED','CONFIRMED')) AS open_incidents
			 FROM cameras c ORDER BY c.camera_id`,
		)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		defer rows.Close()
		var out []map[string]any
		for rows.Next() {
			var id, name, loc, url, status string
			var openCount int
			if err := rows.Scan(&id, &name, &loc, &url, &status, &openCount); err != nil {
				continue
			}
			out = append(out, map[string]any{
				"camera_id":      id,
				"name":           name,
				"location":       loc,
				"rtsp_url":       url,
				"status":         status,
				"open_incidents": openCount,
			})
		}
		if out == nil {
			out = []map[string]any{}
		}
		writeJSON(w, http.StatusOK, out)

	case http.MethodPost:
		var req struct {
			CameraID string `json:"camera_id"`
			Name     string `json:"name"`
			Location string `json:"location"`
			RTSPURL  string `json:"rtsp_url"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.CameraID == "" {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid camera payload"})
			return
		}
		_, err := s.Pool.Exec(
			r.Context(),
			`INSERT INTO cameras (camera_id, name, location, rtsp_url, status)
			 VALUES ($1, $2, $3, $4, 'ACTIVE')
			 ON CONFLICT (camera_id) DO UPDATE SET name=EXCLUDED.name, location=EXCLUDED.location, rtsp_url=EXCLUDED.rtsp_url, updated_at=NOW()`,
			req.CameraID, req.Name, req.Location, req.RTSPURL,
		)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusCreated, map[string]string{"camera_id": req.CameraID})

	default:
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
	}
}

func (s *Server) CameraAction(w http.ResponseWriter, r *http.Request) {
	// Routes: /api/v1/cameras/telemetry
	//         /api/v1/cameras/{id}/stream
	//         /api/v1/cameras/{id}/snapshot
	//         /api/v1/cameras/{id} (DELETE)
	trimmed := strings.TrimPrefix(r.URL.Path, "/api/v1/cameras/")
	trimmed = strings.Trim(trimmed, "/")

	if trimmed == "telemetry" && r.Method == http.MethodGet {
		if s.CVStreamBaseURL == "" {
			writeJSON(w, http.StatusOK, map[string]any{})
			return
		}
		client := &http.Client{Timeout: 2 * time.Second}
		resp, err := client.Get(strings.TrimRight(s.CVStreamBaseURL, "/") + "/telemetry")
		if err != nil {
			writeJSON(w, http.StatusOK, map[string]any{})
			return
		}
		defer resp.Body.Close()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
		return
	}

	parts := strings.Split(trimmed, "/")
	if len(parts) == 1 && parts[0] != "" && r.Method == http.MethodDelete {
		tag, err := s.Pool.Exec(r.Context(), `DELETE FROM cameras WHERE camera_id = $1`, parts[0])
		if err != nil || tag.RowsAffected() == 0 {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "camera not found"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"deleted": parts[0]})
		return
	}

	if len(parts) == 2 && r.Method == http.MethodGet && (parts[1] == "stream" || parts[1] == "snapshot") {
		if s.CVStreamBaseURL == "" {
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "stream server unconfigured"})
			return
		}
		targetURL, err := url.Parse(s.CVStreamBaseURL)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "invalid stream base url"})
			return
		}
		camID := parts[0]
		targetPath := "/streams/" + camID + ".mjpg"
		if parts[1] == "snapshot" {
			targetPath = "/snapshots/" + camID + ".jpg"
		}
		proxy := httputil.NewSingleHostReverseProxy(targetURL)
		proxy.FlushInterval = -1
		origDirector := proxy.Director
		proxy.Director = func(req *http.Request) {
			origDirector(req)
			req.URL.Path = targetPath
			req.URL.RawQuery = ""
		}
		proxy.ErrorHandler = func(rw http.ResponseWriter, _ *http.Request, _ error) {
			writeJSON(rw, http.StatusBadGateway, map[string]string{"error": "camera stream offline"})
		}
		proxy.ServeHTTP(w, r)
		return
	}

	writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown camera route"})
}

func (s *Server) ListIncidents(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	statusFilter := r.URL.Query().Get("status")
	cameraFilter := r.URL.Query().Get("camera_id")
	limit := 50
	if lStr := r.URL.Query().Get("limit"); lStr != "" {
		if parsed, err := strconv.Atoi(lStr); err == nil && parsed > 0 && parsed <= 200 {
			limit = parsed
		}
	}

	rows, err := s.Pool.Query(
		r.Context(),
		`SELECT i.incident_id::text, i.camera_id, i.subclass, i.confidence, i.status, i.start_ts, i.end_ts,
		        COALESCE(e.image_key, ''), COALESCE(e.video_key, '')
		 FROM incidents i
		 LEFT JOIN incident_evidence e ON e.incident_id = i.incident_id
		 WHERE ($1 = '' OR i.status = $1)
		   AND ($2 = '' OR i.camera_id = $2)
		 ORDER BY i.created_at DESC
		 LIMIT $3`,
		statusFilter, cameraFilter, limit,
	)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	defer rows.Close()

	var items []map[string]any
	for rows.Next() {
		var id, camID, sub, st, imgKey, vidKey string
		var conf float64
		var startTS, endTS time.Time
		if err := rows.Scan(&id, &camID, &sub, &conf, &st, &startTS, &endTS, &imgKey, &vidKey); err != nil {
			continue
		}
		items = append(items, map[string]any{
			"incident_id":  id,
			"camera_id":    camID,
			"subclass":     sub,
			"confidence":   conf,
			"status":       st,
			"start_ts":     startTS.Format(time.RFC3339),
			"end_ts":       endTS.Format(time.RFC3339),
			"has_evidence": vidKey != "",
		})
	}
	if items == nil {
		items = []map[string]any{}
	}
	writeJSON(w, http.StatusOK, items)
}

func (s *Server) IncidentAction(w http.ResponseWriter, r *http.Request) {
	// Routes: /api/v1/incidents/{id}
	//         /api/v1/incidents/{id}/acknowledge|resolve|discard
	//         /api/v1/incidents/{id}/evidence/image|video
	trimmed := strings.TrimPrefix(r.URL.Path, "/api/v1/incidents/")
	parts := strings.Split(strings.Trim(trimmed, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "missing incident id"})
		return
	}
	incID := parts[0]

	if len(parts) == 1 && r.Method == http.MethodGet {
		var camID, sub, st, imgKey, vidKey string
		var conf float64
		var startTS, endTS time.Time
		err := s.Pool.QueryRow(
			r.Context(),
			`SELECT i.camera_id, i.subclass, i.confidence, i.status, i.start_ts, i.end_ts,
			        COALESCE(e.image_key, ''), COALESCE(e.video_key, '')
			 FROM incidents i
			 LEFT JOIN incident_evidence e ON e.incident_id = i.incident_id
			 WHERE i.incident_id = $1::uuid`,
			incID,
		).Scan(&camID, &sub, &conf, &st, &startTS, &endTS, &imgKey, &vidKey)
		if err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "incident not found"})
			return
		}
		actionRows, _ := s.Pool.Query(
			r.Context(),
			`SELECT a.action_type, a.notes, COALESCE(u.username, 'system'), a.created_at
			 FROM incident_actions a
			 LEFT JOIN users u ON u.user_id = a.user_id
			 WHERE a.incident_id = $1::uuid
			 ORDER BY a.created_at ASC`,
			incID,
		)
		actions := []map[string]any{}
		if actionRows != nil {
			defer actionRows.Close()
			for actionRows.Next() {
				var aType, notes, uname string
				var ts time.Time
				if err := actionRows.Scan(&aType, &notes, &uname, &ts); err == nil {
					actions = append(actions, map[string]any{
						"action_type": aType,
						"notes":       notes,
						"username":    uname,
						"created_at":  ts.Format(time.RFC3339),
					})
				}
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"incident_id":  incID,
			"camera_id":    camID,
			"subclass":     sub,
			"confidence":   conf,
			"status":       st,
			"start_ts":     startTS.Format(time.RFC3339),
			"end_ts":       endTS.Format(time.RFC3339),
			"has_evidence": vidKey != "",
			"actions":      actions,
		})
		return
	}

	if len(parts) == 3 && parts[1] == "evidence" && r.Method == http.MethodGet {
		if s.EvidenceStore == nil {
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "evidence store unavailable"})
			return
		}
		var imgKey, vidKey string
		err := s.Pool.QueryRow(
			r.Context(),
			`SELECT image_key, video_key FROM incident_evidence WHERE incident_id = $1::uuid`,
			incID,
		).Scan(&imgKey, &vidKey)
		if err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "evidence not found"})
			return
		}
		key := imgKey
		ctype := "image/jpeg"
		filename := "keyframe.jpg"
		if parts[2] == "video" {
			key = vidKey
			ctype = "video/mp4"
			filename = "evidence.mp4"
		}
		obj, info, err := s.EvidenceStore.GetObject(r.Context(), key)
		if err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "object missing"})
			return
		}
		defer obj.Close()
		w.Header().Set("Content-Type", ctype)
		http.ServeContent(w, r, filename, info.LastModified, obj)
		return
	}

	if len(parts) == 2 && r.Method == http.MethodPost {
		actionMap := map[string]string{
			"acknowledge": "ACKNOWLEDGED",
			"resolve":     "RESOLVED",
			"discard":     "DISCARDED",
		}
		newStatus, ok := actionMap[parts[1]]
		if !ok {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid action"})
			return
		}
		var req struct {
			Notes string `json:"notes"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		claims, _ := auth.ClaimsFromContext(r.Context())
		var userUUID any
		if claims != nil && claims.UserID != "" {
			userUUID = claims.UserID
		}

		tag, err := s.Pool.Exec(
			r.Context(),
			`UPDATE incidents SET status = $1, updated_at = NOW() WHERE incident_id = $2::uuid`,
			newStatus, incID,
		)
		if err != nil || tag.RowsAffected() == 0 {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "incident not found"})
			return
		}
		_, _ = s.Pool.Exec(
			r.Context(),
			`INSERT INTO incident_actions (action_id, incident_id, user_id, action_type, notes)
			 VALUES ($1, $2::uuid, $3::uuid, $4, $5)`,
			uuid.New(), incID, userUUID, newStatus, req.Notes,
		)
		s.Hub.Broadcast(map[string]any{
			"type":        "incident.updated",
			"incident_id": incID,
			"status":      newStatus,
		})
		writeJSON(w, http.StatusOK, map[string]string{"incident_id": incID, "status": newStatus})
		return
	}

	writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown route"})
}

func (s *Server) UploadInternalEvidence(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	if r.Header.Get("X-Internal-Token") != s.InternalToken {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "invalid internal token"})
		return
	}
	if s.EvidenceStore == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "evidence store unavailable"})
		return
	}
	incID := strings.TrimPrefix(r.URL.Path, "/internal/v1/evidence/")
	incID = strings.Trim(incID, "/")
	if _, err := uuid.Parse(incID); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid incident uuid"})
		return
	}

	if err := r.ParseMultipartForm(64 << 20); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "multipart parse failed"})
		return
	}
	kfFile, _, err := r.FormFile("keyframe")
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing keyframe"})
		return
	}
	defer kfFile.Close()
	kfBytes, _ := io.ReadAll(kfFile)

	vidFile, _, err := r.FormFile("video")
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing video"})
		return
	}
	defer vidFile.Close()
	vidBytes, _ := io.ReadAll(vidFile)

	imgKey := "incidents/" + incID + "/keyframe.jpg"
	vidKey := "incidents/" + incID + "/evidence.mp4"
	imgSHA, err := s.EvidenceStore.PutObject(r.Context(), imgKey, kfBytes, "image/jpeg")
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	vidSHA, err := s.EvidenceStore.PutObject(r.Context(), vidKey, vidBytes, "video/mp4")
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}

	_, err = s.Pool.Exec(
		r.Context(),
		`INSERT INTO incident_evidence (evidence_id, incident_id, image_key, video_key, image_sha256, video_sha256)
		 VALUES ($1, $2::uuid, $3, $4, $5, $6)
		 ON CONFLICT (incident_id) DO UPDATE SET image_key=EXCLUDED.image_key, video_key=EXCLUDED.video_key,
		   image_sha256=EXCLUDED.image_sha256, video_sha256=EXCLUDED.video_sha256`,
		uuid.New(), incID, imgKey, vidKey, imgSHA, vidSHA,
	)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}
	s.Hub.Broadcast(map[string]any{
		"type":        "evidence.ready",
		"incident_id": incID,
	})
	writeJSON(w, http.StatusCreated, map[string]string{
		"incident_id": incID,
		"image_key":   imgKey,
		"video_key":   vidKey,
	})
}

func (s *Server) AnalyticsSummary(w http.ResponseWriter, r *http.Request) {
	byStatus := map[string]int{}
	total := 0
	if rows, err := s.Pool.Query(r.Context(), `SELECT status, COUNT(*) FROM incidents GROUP BY status`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var st string
			var cnt int
			if err := rows.Scan(&st, &cnt); err == nil {
				byStatus[st] = cnt
				total += cnt
			}
		}
	}

	bySubclass := map[string]int{}
	if rows, err := s.Pool.Query(r.Context(), `SELECT subclass, COUNT(*) FROM incidents GROUP BY subclass`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var sub string
			var cnt int
			if err := rows.Scan(&sub, &cnt); err == nil {
				bySubclass[sub] = cnt
			}
		}
	}

	byCamera := map[string]int{}
	if rows, err := s.Pool.Query(r.Context(), `SELECT camera_id, COUNT(*) FROM incidents GROUP BY camera_id`); err == nil {
		defer rows.Close()
		for rows.Next() {
			var cam string
			var cnt int
			if err := rows.Scan(&cam, &cnt); err == nil {
				byCamera[cam] = cnt
			}
		}
	}

	falseAlarmRate := 0.0
	if total > 0 {
		falseAlarmRate = float64(byStatus["DISCARDED"]) / float64(total)
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"total_incidents":  total,
		"by_status":        byStatus,
		"by_subclass":      bySubclass,
		"by_camera":        byCamera,
		"false_alarm_rate": falseAlarmRate,
	})
}

