FROM golang:1.24-alpine AS builder
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -o /go-api ./cmd/server

FROM alpine:3.21
WORKDIR /app
COPY --from=builder /go-api /app/go-api
EXPOSE 8080
ENTRYPOINT ["/app/go-api"]

