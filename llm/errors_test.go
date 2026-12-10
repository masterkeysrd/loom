package llm_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
)

func TestContextOverflowError_Matching(t *testing.T) {
	cause := errors.New("upstream failure")
	err := fmt.Errorf("call failed: %w", &llm.ContextOverflowError{
		Provider:    "openai",
		InputTokens: 210,
		MaxTokens:   200,
		Err:         cause,
	})

	if !errors.Is(err, llm.ErrContextOverflow) {
		t.Fatal("expected errors.Is(err, ErrContextOverflow)")
	}
	if !llm.IsContextOverflow(err) {
		t.Fatal("expected IsContextOverflow to be true")
	}
	if !errors.Is(err, cause) {
		t.Fatal("expected original cause to remain reachable")
	}

	var overflow *llm.ContextOverflowError
	if !errors.As(err, &overflow) || overflow.InputTokens != 210 {
		t.Fatalf("expected errors.As to extract overflow details, got %+v", overflow)
	}

	for _, want := range []string{"openai", "input 210 tokens > 200", "upstream failure"} {
		if !strings.Contains(overflow.Error(), want) {
			t.Errorf("error %q missing %q", overflow.Error(), want)
		}
	}
}

func TestContextOverflowError_EstimatedAndNil(t *testing.T) {
	err := &llm.ContextOverflowError{InputTokens: 5, MaxTokens: 4, Estimated: true}
	if !strings.Contains(err.Error(), "estimated input 5 tokens > 4") {
		t.Errorf("unexpected message: %q", err.Error())
	}

	var nilErr *llm.ContextOverflowError
	if nilErr.Error() != "" || nilErr.Unwrap() != nil {
		t.Error("nil receiver should be safe")
	}

	if llm.IsContextOverflow(errors.New("other")) || llm.IsContextOverflow(nil) {
		t.Error("unrelated errors must not match")
	}
}

func TestContextOverflowMiddleware(t *testing.T) {
	long := message.NewUserText(strings.Repeat("word ", 400)) // ~500 tokens
	short := message.NewUserText("hi")

	tests := []struct {
		name      string
		window    int
		messages  []message.Message
		wantErr   bool
		wantCalls int
	}{
		{"over window is rejected before sending", 100, []message.Message{long}, true, 0},
		{"under window passes through", 100, []message.Message{short}, false, 1},
		{"no window configured skips the check", 0, []message.Message{long}, false, 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &middlewareMockProvider{}
			calls := 0
			counting := func(next llm.Streamer) llm.Streamer {
				return func(ctx context.Context, req *llm.Request) (llm.StreamResponse, error) {
					calls++
					return next(ctx, req)
				}
			}

			model, err := llm.NewModel(provider, "m", &llm.ModelConfig{ContextWindow: tt.window})
			if err != nil {
				t.Fatal(err)
			}
			model = model.WithMiddleware(llm.ContextOverflowMiddleware(nil), counting)

			_, err = model.Stream(context.Background(), tt.messages)
			if tt.wantErr {
				var overflow *llm.ContextOverflowError
				if !errors.As(err, &overflow) {
					t.Fatalf("expected ContextOverflowError, got %v", err)
				}
				if !overflow.Estimated || overflow.MaxTokens != tt.window || overflow.Provider != "mock" || overflow.Model != "m" {
					t.Errorf("unexpected details: %+v", overflow)
				}
			} else if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if calls != tt.wantCalls {
				t.Errorf("downstream calls = %d, want %d", calls, tt.wantCalls)
			}
		})
	}
}
