package loomcopilot

import (
	"testing"

	"github.com/masterkeysrd/loom/llm"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

func TestSessionErrorToError(t *testing.T) {
	strPtr := func(s string) *string { return &s }
	f64Ptr := func(f float64) *float64 { return &f }

	tests := []struct {
		name         string
		data         copilot.SessionErrorData
		wantOverflow bool
		wantMessage  string
	}{
		{"context_limit category", copilot.SessionErrorData{ErrorType: "context_limit", Message: "too big"}, true, "copilot: too big"},
		{"request_too_large error code", copilot.SessionErrorData{ErrorType: "query", ErrorCode: strPtr("request_too_large"), Message: "payload exceeds limit"}, true, "copilot: payload exceeds limit"},
		{"static_context_blocked error code", copilot.SessionErrorData{ErrorType: "query", ErrorCode: strPtr("static_context_blocked"), Message: "static context exceeds budget"}, true, "copilot: static context exceeds budget"},
		{"capacity error with retry_after_seconds", copilot.SessionErrorData{ErrorType: "capacity", ErrorCode: strPtr("flex_capacity_unavailable"), Message: "flex tier busy", RetryAfterSeconds: f64Ptr(5)}, false, "copilot: flex tier busy (retry after 5s)"},
		{"rate limit stays generic", copilot.SessionErrorData{ErrorType: "rate_limit", Message: "slow down"}, false, "copilot: slow down"},
		{"missing message falls back to type", copilot.SessionErrorData{ErrorType: "query"}, false, "copilot: query"},
		{"missing message and type falls back to code", copilot.SessionErrorData{ErrorCode: strPtr("empty_turn")}, false, "copilot: empty_turn"},
		{"message mentioning context is not enough", copilot.SessionErrorData{ErrorType: "query", Message: "context window exceeded"}, false, "copilot: context window exceeded"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := sessionErrorToError(&tt.data)
			if got := llm.IsContextOverflow(err); got != tt.wantOverflow {
				t.Fatalf("IsContextOverflow = %v, want %v", got, tt.wantOverflow)
			}
			if tt.wantOverflow {
				if want := "copilot: " + llm.ErrContextOverflow.Error() + ": " + tt.wantMessage; err.Error() != want {
					t.Errorf("message = %q, want %q", err.Error(), want)
				}
			} else if err.Error() != tt.wantMessage {
				t.Errorf("message = %q, want %q", err.Error(), tt.wantMessage)
			}
		})
	}
}
