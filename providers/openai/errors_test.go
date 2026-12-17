package loomopenai

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
)

func newErrorTestProvider(t *testing.T, handler http.HandlerFunc, opts ...Option) *Provider {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test"),
		option.WithMaxRetries(0),
	)
	return NewProvider(&client, opts...)
}

func drain(t *testing.T, p *Provider, model string) error {
	t.Helper()
	resp, err := p.Stream(context.Background(), &llm.Request{
		Model:    model,
		Messages: []message.Message{message.NewUserText("hello")},
	})
	if err != nil {
		return err
	}
	for _, err := range resp {
		if err != nil {
			return err
		}
	}
	return nil
}

func TestStream_ChatContextLengthExceeded(t *testing.T) {
	tests := []struct {
		name         string
		body         string
		wantOverflow bool
	}{
		{
			name:         "legacy message with numbers",
			body:         `{"error":{"message":"This model's maximum context length is 128000 tokens.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}`,
			wantOverflow: true,
		},
		{
			name:         "new message without numbers",
			body:         `{"error":{"message":"Your input exceeds the context window of this model.","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}`,
			wantOverflow: true,
		},
		{
			name:         "same wording but different code is not overflow",
			body:         `{"error":{"message":"maximum context length exceeded","type":"invalid_request_error","param":null,"code":"invalid_value"}}`,
			wantOverflow: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newErrorTestProvider(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(tt.body))
			})

			err := drain(t, p, "gpt-4o")
			if err == nil {
				t.Fatal("expected an error")
			}
			if got := llm.IsContextOverflow(err); got != tt.wantOverflow {
				t.Fatalf("IsContextOverflow = %v, want %v (err: %v)", got, tt.wantOverflow, err)
			}
			if !tt.wantOverflow {
				return
			}

			var overflow *llm.ContextOverflowError
			if !errors.As(err, &overflow) || overflow.Provider != p.Name() || overflow.Model != "gpt-4o" {
				t.Errorf("unexpected overflow details: %+v", overflow)
			}
			var apiErr *openai.Error
			if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusBadRequest {
				t.Errorf("expected original *openai.Error to stay reachable, got %v", apiErr)
			}
		})
	}
}

func TestStream_ResponsesFailedContextLengthExceeded(t *testing.T) {
	p := newErrorTestProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("event: response.failed\n" +
			`data: {"type":"response.failed","sequence_number":3,"response":{"id":"resp_1","object":"response","status":"failed","error":{"code":"context_length_exceeded","message":"Your input exceeds the context window of this model."}}}` +
			"\n\n"))
	}, WithAPIMode(APIModeResponses))

	err := drain(t, p, "gpt-4o")
	if !llm.IsContextOverflow(err) {
		t.Fatalf("expected context overflow, got %v", err)
	}
}

func TestStream_ResponsesFailedOtherCodeIsNotOverflow(t *testing.T) {
	err := classifyErrorCode("openai", "m", "server_error", "boom")
	if err != nil {
		t.Fatalf("expected nil for non-overflow code, got %v", err)
	}
	if classifyError("openai", "m", errors.New("plain")) == nil || llm.IsContextOverflow(classifyError("openai", "m", errors.New("plain"))) {
		t.Fatal("plain errors must pass through unclassified")
	}
	if classifyError("openai", "m", nil) != nil {
		t.Fatal("nil must stay nil")
	}
}

func TestStream_ResponsesSurfacesAPIErrorDetails(t *testing.T) {
	p := newErrorTestProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"Hosted tool 'image_generation' is not supported on this route.","type":"invalid_request_error","param":"tools","code":"unsupported_tool"}}`))
	}, WithAPIMode(APIModeResponses))

	err := drain(t, p, "gpt-5")
	if err == nil {
		t.Fatal("expected an error")
	}
	msg := err.Error()
	for _, want := range []string{"400 Bad Request", "unsupported_tool", "param=tools", "Hosted tool 'image_generation' is not supported"} {
		if !strings.Contains(msg, want) {
			t.Errorf("error %q missing %q", msg, want)
		}
	}
	var apiErr *openai.Error
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusBadRequest {
		t.Errorf("expected wrapped *openai.Error, got %v", apiErr)
	}
}
