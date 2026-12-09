package auth

import (
	"testing"
	"time"
)

func TestIssueAndParseToken(t *testing.T) {
	secret := "test-secret-32-chars-minimum-len"
	tok, err := IssueToken(secret, "user-123", "operator1", "operator", time.Hour)
	if err != nil {
		t.Fatalf("IssueToken failed: %v", err)
	}
	claims, err := ParseToken(secret, tok)
	if err != nil {
		t.Fatalf("ParseToken failed: %v", err)
	}
	if claims.UserID != "user-123" || claims.Username != "operator1" || claims.Role != "operator" {
		t.Fatalf("unexpected claims: %+v", claims)
	}
}

