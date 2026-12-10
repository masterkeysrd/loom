package loomanthropic

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
)

func sseStream(stopReason string) string {
	events := []string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":10,"output_tokens":1}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"` + stopReason + `","stop_sequence":null},"usage":{"output_tokens":5}}`,
		`{"type":"message_stop"}`,
	}

	var b strings.Builder
	for _, e := range events {
		typ, _, _ := strings.Cut(strings.Split(e, `"type":"`)[1], `"`)
		b.WriteString("event: " + typ + "\ndata: " + e + "\n\n")
	}
	return b.String()
}

func streamAll(t *testing.T, p *Provider) (text string, chunks int, err error) {
	t.Helper()
	resp, err := p.Stream(context.Background(), &llm.Request{
		Model:     "claude-test",
		MaxTokens: 16,
		Messages:  []message.Message{message.NewUserText("hello")},
	})
	if err != nil {
		return "", 0, err
	}
	for chunk, err := range resp {
		if err != nil {
			return text, chunks, err
		}
		chunks++
		for _, block := range chunk.Content {
			if tb, ok := block.(*message.TextBlock); ok {
				text += tb.Text
			}
		}
	}
	return text, chunks, nil
}

func TestStream_ContextWindowStopReasonIsOverflow(t *testing.T) {
	p := newTestAnthropicProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sseStream("model_context_window_exceeded")))
	})

	text, _, err := streamAll(t, p)
	if !llm.IsContextOverflow(err) {
		t.Fatalf("expected context overflow, got %v", err)
	}
	if text != "partial" {
		t.Errorf("expected partial output to be delivered before the error, got %q", text)
	}

	var overflow *llm.ContextOverflowError
	if !errors.As(err, &overflow) || overflow.Model != "claude-test" {
		t.Errorf("unexpected overflow details: %+v", overflow)
	}
}

func TestStream_NormalStopReasonIsNotOverflow(t *testing.T) {
	for _, reason := range []string{"end_turn", "max_tokens"} {
		t.Run(reason, func(t *testing.T) {
			p := newTestAnthropicProvider(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte(sseStream(reason)))
			})

			if _, _, err := streamAll(t, p); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestStream_PromptTooLongIsNotClassified(t *testing.T) {
	p := newTestAnthropicProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}`))
	})

	_, _, err := streamAll(t, p)
	if err == nil {
		t.Fatal("expected an error")
	}
	if llm.IsContextOverflow(err) {
		t.Fatal("input overflow has no structured signal and must not be inferred from message text")
	}
}
