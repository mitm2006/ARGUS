package events

import (
	"context"
	"encoding/json"
	"log"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgxpool"
	amqp "github.com/rabbitmq/amqp091-go"
	"github.com/scvd-project/go-api/internal/ws"
)

type DetectionEvent struct {
	IncidentID string         `json:"incident_id"`
	CameraID   string         `json:"camera_id"`
	EventType  string         `json:"event_type"`
	Subclass   string         `json:"subclass"`
	Confidence float64        `json:"confidence"`
	Timestamp  string         `json:"timestamp"`
	Details    map[string]any `json:"details"`
}

func StartConsumer(ctx context.Context, amqpURL string, pool *pgxpool.Pool, hub *ws.Hub) {
	go func() {
		for {
			if ctx.Err() != nil {
				return
			}
			if err := consumeLoop(ctx, amqpURL, pool, hub); err != nil {
				log.Printf("[rabbitmq] consumer disconnected: %v; reconnecting in 5s", err)
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(5 * time.Second):
			}
		}
	}()
}

func consumeLoop(ctx context.Context, amqpURL string, pool *pgxpool.Pool, hub *ws.Hub) error {
	conn, err := amqp.Dial(amqpURL)
	if err != nil {
		return err
	}
	defer conn.Close()

	ch, err := conn.Channel()
	if err != nil {
		return err
	}
	defer ch.Close()

	// Declare main exchange & DLX
	if err := ch.ExchangeDeclare("incidents", "topic", true, false, false, false, nil); err != nil {
		return err
	}
	if err := ch.ExchangeDeclare("incidents.dlx", "direct", true, false, false, false, nil); err != nil {
		return err
	}
	if _, err := ch.QueueDeclare("incident.failed", true, false, false, false, nil); err != nil {
		return err
	}
	if err := ch.QueueBind("incident.failed", "failed", "incidents.dlx", false, nil); err != nil {
		return err
	}

	args := amqp.Table{
		"x-dead-letter-exchange":    "incidents.dlx",
		"x-dead-letter-routing-key": "failed",
	}
	q, err := ch.QueueDeclare("incident.detections", true, false, false, false, args)
	if err != nil {
		return err
	}
	if err := ch.QueueBind(q.Name, "violence.detected", "incidents", false, nil); err != nil {
		return err
	}

	msgs, err := ch.Consume(q.Name, "go-incident-worker", false, false, false, false, nil)
	if err != nil {
		return err
	}
	log.Printf("[rabbitmq] listening on queue %s", q.Name)

	for {
		select {
		case <-ctx.Done():
			return nil
		case d, ok := <-msgs:
			if !ok {
				return amqp.ErrClosed
			}
			if err := handleMessage(ctx, pool, hub, d.Body); err != nil {
				log.Printf("[rabbitmq] handleMessage failed (sending to DLQ): %v", err)
				_ = d.Nack(false, false)
			} else {
				_ = d.Ack(false)
			}
		}
	}
}

func handleMessage(ctx context.Context, pool *pgxpool.Pool, hub *ws.Hub, body []byte) error {
	var evt DetectionEvent
	if err := json.Unmarshal(body, &evt); err != nil {
		return err
	}
	incUUID, err := uuid.Parse(evt.IncidentID)
	if err != nil {
		incUUID = uuid.New()
	}
	ts, err := time.Parse(time.RFC3339, evt.Timestamp)
	if err != nil {
		ts = time.Now().UTC()
	}
	subclass := evt.Subclass
	if subclass != "violence" && subclass != "weaponized" {
		subclass = "violence"
	}

	detailsJSON, _ := json.Marshal(evt.Details)

	// Ensure camera exists even if dynamically added by CV worker
	_, err = pool.Exec(
		ctx,
		`INSERT INTO cameras (camera_id, name, location, rtsp_url, status)
		 VALUES ($1, $1, 'Auto-Registered', '', 'ACTIVE')
		 ON CONFLICT (camera_id) DO NOTHING`,
		evt.CameraID,
	)
	if err != nil {
		return err
	}

	tag, err := pool.Exec(
		ctx,
		`INSERT INTO incidents (incident_id, camera_id, event_type, subclass, confidence, status, start_ts, end_ts, details)
		 VALUES ($1, $2, 'violence', $3, $4, 'CONFIRMED', $5, $5, $6::jsonb)
		 ON CONFLICT (incident_id) DO NOTHING`,
		incUUID, evt.CameraID, subclass, evt.Confidence, ts, string(detailsJSON),
	)
	if err != nil {
		return err
	}

	if tag.RowsAffected() > 0 {
		_, _ = pool.Exec(
			ctx,
			`INSERT INTO incident_actions (action_id, incident_id, action_type, notes)
			 VALUES ($1, $2, 'CONFIRMED', 'Confirmed by CV sliding-window hysteresis')`,
			uuid.New(), incUUID,
		)
		hub.Broadcast(map[string]any{
			"type":        "incident.confirmed",
			"incident_id": incUUID.String(),
			"camera_id":   evt.CameraID,
			"subclass":    subclass,
			"confidence":  evt.Confidence,
			"timestamp":   ts.Format(time.RFC3339),
			"status":      "CONFIRMED",
		})
	}
	return nil
}

