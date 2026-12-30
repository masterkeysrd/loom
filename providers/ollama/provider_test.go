package loomollama

import (
	"context"
	"errors"
	"io"
	"net/http"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/ollama/ollama/api"
)

func TestStreamEarlyBreakDoesNotPanic(t *testing.T) {
	p := newTestOllamaProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, `{"model":"llama3","message":{"role":"assistant","content":"chunk1"},"done":false}`+"\n")
		_, _ = io.WriteString(w, `{"model":"llama3","message":{"role":"assistant","content":"chunk2"},"done":true}`+"\n")
	})

	streamResp, err := p.Stream(context.Background(), &llm.Request{
		Model:    "llama3",
		Messages: []message.Message{message.NewUser(&message.TextBlock{Text: "hi"})},
	})
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}

	got := 0
	for chunk, streamErr := range streamResp {
		if streamErr != nil {
			t.Fatalf("unexpected stream error: %v", streamErr)
		}
		got++
		if chunk.Content.Text() != "chunk1" {
			t.Fatalf("got text %q, want %q", chunk.Content.Text(), "chunk1")
		}
		break
	}
	if got != 1 {
		t.Fatalf("expected 1 chunk before break, got %d", got)
	}
}

func TestStreamTruncatedBeforeDoneReturnsUnexpectedEOF(t *testing.T) {
	p := newTestOllamaProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, `{"model":"llama3","message":{"role":"assistant","content":"partial"},"done":false}`+"\n")
	})

	streamResp, err := p.Stream(context.Background(), &llm.Request{
		Model:    "llama3",
		Messages: []message.Message{message.NewUser(&message.TextBlock{Text: "hi"})},
	})
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}

	var gotErr error
	for _, streamErr := range streamResp {
		if streamErr != nil {
			gotErr = streamErr
		}
	}
	if !errors.Is(gotErr, io.ErrUnexpectedEOF) {
		t.Fatalf("expected error wrapping io.ErrUnexpectedEOF, got %v", gotErr)
	}
}

func TestStreamEmptyBodyHTTPErrorsPreserveTypedErrors(t *testing.T) {
	t.Run("401 empty body preserves AuthorizationError", func(t *testing.T) {
		p := newTestOllamaProvider(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
		})

		streamResp, err := p.Stream(context.Background(), &llm.Request{
			Model:    "llama3",
			Messages: []message.Message{message.NewUser(&message.TextBlock{Text: "hi"})},
		})
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		var gotErr error
		for _, streamErr := range streamResp {
			if streamErr != nil {
				gotErr = streamErr
			}
		}
		var authErr api.AuthorizationError
		if !errors.As(gotErr, &authErr) || authErr.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected api.AuthorizationError(401), got %v", gotErr)
		}
	})

	t.Run("500 empty body preserves StatusError", func(t *testing.T) {
		p := newTestOllamaProvider(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		})

		streamResp, err := p.Stream(context.Background(), &llm.Request{
			Model:    "llama3",
			Messages: []message.Message{message.NewUser(&message.TextBlock{Text: "hi"})},
		})
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		var gotErr error
		for _, streamErr := range streamResp {
			if streamErr != nil {
				gotErr = streamErr
			}
		}
		var statusErr api.StatusError
		if !errors.As(gotErr, &statusErr) || statusErr.StatusCode != http.StatusInternalServerError {
			t.Fatalf("expected api.StatusError(500), got %v", gotErr)
		}
	})
}
