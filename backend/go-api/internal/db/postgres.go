package db

import (
	"context"
	"fmt"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgxpool"
	"golang.org/x/crypto/bcrypt"
)

func Connect(ctx context.Context, dsn string) (*pgxpool.Pool, error) {
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return nil, fmt.Errorf("pgxpool.New: %w", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		return nil, fmt.Errorf("postgres ping: %w", err)
	}
	return pool, nil
}

func SeedDefaults(ctx context.Context, pool *pgxpool.Pool, adminUser, adminPass string) error {
	var userCount int
	if err := pool.QueryRow(ctx, "SELECT COUNT(*) FROM users").Scan(&userCount); err != nil {
		return fmt.Errorf("count users: %w", err)
	}
	if userCount == 0 {
		hash, err := bcrypt.GenerateFromPassword([]byte(adminPass), bcrypt.DefaultCost)
		if err != nil {
			return fmt.Errorf("bcrypt admin: %w", err)
		}
		_, err = pool.Exec(
			ctx,
			`INSERT INTO users (user_id, username, password_hash, role) VALUES ($1, $2, $3, 'admin') ON CONFLICT DO NOTHING`,
			uuid.New(), adminUser, string(hash),
		)
		if err != nil {
			return fmt.Errorf("insert admin: %w", err)
		}
	}

	defaultCams := []struct {
		id, name, loc, url string
	}{
		{"camera01", "Simulated Cam 01", "Transit Plaza North", "rtsp://mediamtx:8554/camera01"},
		{"camera02", "Simulated Cam 02", "Metro Entrance West", "rtsp://mediamtx:8554/camera02"},
	}
	for _, c := range defaultCams {
		_, err := pool.Exec(
			ctx,
			`INSERT INTO cameras (camera_id, name, location, rtsp_url, status)
			 VALUES ($1, $2, $3, $4, 'ACTIVE') ON CONFLICT (camera_id) DO NOTHING`,
			c.id, c.name, c.loc, c.url,
		)
		if err != nil {
			return fmt.Errorf("seed camera %s: %w", c.id, err)
		}
	}
	return nil
}

