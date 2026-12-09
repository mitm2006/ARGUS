package config

import (
	"os"
	"strconv"
)

type Config struct {
	HTTPAddr             string
	PostgresDSN          string
	RabbitMQURL          string
	MinIOEndpoint        string
	MinIOAccessKey       string
	MinIOSecretKey       string
	MinIOBucket          string
	MinIOUseSSL          bool
	JWTSecret            string
	InternalServiceToken string
	CVStreamBaseURL      string
	DefaultAdminUser     string
	DefaultAdminPass     string
}

func Load() Config {
	return Config{
		HTTPAddr:             getenv("HTTP_ADDR", ":8080"),
		PostgresDSN:          getenv("POSTGRES_DSN", "postgres://scvd:scvd_dev_password@localhost:5432/scvd_db?sslmode=disable"),
		RabbitMQURL:          getenv("RABBITMQ_URL", "amqp://scvd:scvd_dev_password@localhost:5672/"),
		MinIOEndpoint:        getenv("MINIO_ENDPOINT", "localhost:9000"),
		MinIOAccessKey:       getenv("MINIO_ACCESS_KEY", "scvdminio"),
		MinIOSecretKey:       getenv("MINIO_SECRET_KEY", "scvd_minio_dev_password"),
		MinIOBucket:          getenv("MINIO_BUCKET", "incidents"),
		MinIOUseSSL:          getenvBool("MINIO_USE_SSL", false),
		JWTSecret:            getenv("JWT_SECRET", "change_me_in_production_32chars_min"),
		InternalServiceToken: getenv("INTERNAL_SERVICE_TOKEN", "scvd_internal_token_dev"),
		CVStreamBaseURL:      getenv("CV_STREAM_BASE_URL", "http://localhost:9102"),
		DefaultAdminUser:     getenv("DEFAULT_ADMIN_USER", "admin"),
		DefaultAdminPass:     getenv("DEFAULT_ADMIN_PASS", "admin123"),
	}
}

func getenv(k, fallback string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return fallback
}

func getenvBool(k string, fallback bool) bool {
	if v := os.Getenv(k); v != "" {
		b, err := strconv.ParseBool(v)
		if err == nil {
			return b
		}
	}
	return fallback
}

