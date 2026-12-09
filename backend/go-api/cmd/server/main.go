package main

import (
	"context"
	"log"
	"net/http"
	"os/signal"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/scvd-project/go-api/internal/api"
	"github.com/scvd-project/go-api/internal/auth"
	"github.com/scvd-project/go-api/internal/config"
	"github.com/scvd-project/go-api/internal/db"
	"github.com/scvd-project/go-api/internal/events"
	"github.com/scvd-project/go-api/internal/evidence"
	"github.com/scvd-project/go-api/internal/ws"
)

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Internal-Token")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func main() {
	cfg := config.Load()
	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	pool, err := db.Connect(ctx, cfg.PostgresDSN)
	if err != nil {
		log.Fatalf("postgres connect failed: %v", err)
	}
	defer pool.Close()

	if err := db.SeedDefaults(ctx, pool, cfg.DefaultAdminUser, cfg.DefaultAdminPass); err != nil {
		log.Fatalf("seed defaults failed: %v", err)
	}

	var store *evidence.Store
	store, err = evidence.NewStore(ctx, cfg.MinIOEndpoint, cfg.MinIOAccessKey, cfg.MinIOSecretKey, cfg.MinIOBucket, cfg.MinIOUseSSL)
	if err != nil {
		log.Printf("[warn] minio unavailable at startup (%v); evidence routes disabled", err)
	}

	hub := ws.NewHub()
	events.StartConsumer(ctx, cfg.RabbitMQURL, pool, hub)

	srv := &api.Server{
		Pool:            pool,
		EvidenceStore:   store,
		Hub:             hub,
		JWTSecret:       cfg.JWTSecret,
		InternalToken:   cfg.InternalServiceToken,
		CVStreamBaseURL: cfg.CVStreamBaseURL,
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", srv.Healthz)
	mux.Handle("/metrics", promhttp.Handler())
	mux.HandleFunc("/api/v1/auth/login", srv.Login)
	mux.HandleFunc("/internal/v1/evidence/", srv.UploadInternalEvidence)

	// Protected routes
	mux.Handle("/api/v1/cameras", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(srv.Cameras)))
	mux.Handle("/api/v1/cameras/", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(srv.CameraAction)))
	mux.Handle("/api/v1/incidents", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(srv.ListIncidents)))
	mux.Handle("/api/v1/incidents/", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(srv.IncidentAction)))
	mux.Handle("/api/v1/analytics/summary", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(srv.AnalyticsSummary)))
	mux.Handle("/ws/alerts", auth.Middleware(cfg.JWTSecret, http.HandlerFunc(hub.ServeWS)))

	httpServer := &http.Server{
		Addr:              cfg.HTTPAddr,
		Handler:           corsMiddleware(mux),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		log.Printf("[go-api] listening on %s", cfg.HTTPAddr)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("http server error: %v", err)
		}
	}()

	<-ctx.Done()
	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer shutdownCancel()
	_ = httpServer.Shutdown(shutdownCtx)
}
