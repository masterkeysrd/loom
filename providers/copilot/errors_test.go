package loomcopilot

import (
	"testing"

	"github.com/masterkeysrd/loom/llm"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

func TestSessionErrorToError(t *testing.T) {
	tests := []struct {
		name         string
		data         copilot.SessionErrorData
		wantOverflow bool
		wantMessage  string
	}{
		{"context_limit category", copilot.SessionErrorData{ErrorType: "context_limit", Message: "too big"}, true, "copilot: too big"},
		{"rate limit stays generic", copilot.SessionErrorData{ErrorType: "rate_limit", Message: "slow down"}, false, "copilot: slow down"},
		{"missing message falls back to type", copilot.SessionErrorData{ErrorType: "query"}, false, "copilot: query"},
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
