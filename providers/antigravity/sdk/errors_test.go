package sdk

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"golang.org/x/oauth2"
)

func TestEndpointAPIErrors(t *testing.T) {
	const claudeError = `{
		"type": "error",
		"error": {
			"type": "invalid_request_error",
			"message": "bad tool schema"
		},
		"request_id": "req-123"
	}`

	t.Setenv("ANTIGRAVITY_COMPANION_PROJECT", "")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		err := json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"code":    http.StatusBadRequest,
				"status":  "INVALID_ARGUMENT",
				"message": claudeError,
			},
		})
		if err != nil {
			t.Errorf("write error response: %v", err)
		}
	}))
	defer server.Close()

	token := oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "test"})
	client := NewClient(token, WithBaseURL(server.URL))
	ctx := t.Context()

	t.Run("loadCodeAssist", func(t *testing.T) {
		_, err := client.LoadCodeAssist(ctx)
		checkInvalidSchemaError(t, "loadCodeAssist", err)
	})
	t.Run("fetch models", func(t *testing.T) {
		_, err := client.FetchAvailableModels(ctx)
		checkInvalidSchemaError(t, "fetch models", err)
	})
	t.Run("retrieveUserQuotaSummary", func(t *testing.T) {
		_, err := client.RetrieveUserQuotaSummary(ctx)
		checkInvalidSchemaError(t, "retrieveUserQuotaSummary", err)
	})
	t.Run("streamGenerateContent", func(t *testing.T) {
		_, err := client.StreamGenerateContent(ctx, "model", GenerateContentRequest{})
		checkInvalidSchemaError(t, "streamGenerateContent", err)
	})
	t.Run("count tokens", func(t *testing.T) {
		_, err := client.CountTokens(ctx, CountTokensRequest{})
		checkInvalidSchemaError(t, "count tokens", err)
	})
	t.Run("canceled context is not an API error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := client.CountTokens(ctx, CountTokensRequest{})
		if !errors.Is(err, context.Canceled) {
			t.Errorf("CountTokens() error = %v, want context.Canceled", err)
		}
		if api, ok := errors.AsType[*APIError](err); ok {
			t.Errorf("cancellation was reported as an API error: %v", api)
		}
	})
}

func checkInvalidSchemaError(t *testing.T, operation string, err error) {
	t.Helper()
	api := requireAPIError(t, err)
	if !strings.Contains(err.Error(), operation) {
		t.Errorf("error %q does not identify operation %q", err, operation)
	}
	checkField(t, "HTTP status", api.StatusCode, http.StatusBadRequest)
	checkField(t, "provider status", api.Status, "INVALID_ARGUMENT")
	checkField(t, "reason", api.Reason, "invalid_request_error")
	checkField(t, "message", api.Message, "bad tool schema")
	checkField(t, "request ID", api.RequestID, "req-123")
}

func TestStreamAPIError(t *testing.T) {
	const rateLimitError = `{
		"error": {
			"code": 429,
			"status": "RESOURCE_EXHAUSTED",
			"message": "slow down",
			"details": [
				{
					"@type": "type.googleapis.com/google.rpc.ErrorInfo",
					"reason": "RATE_LIMIT"
				},
				{
					"@type": "type.googleapis.com/google.rpc.RetryInfo",
					"retryDelay": "1.5s"
				}
			]
		}
	}`
	var eventData bytes.Buffer
	if err := json.Compact(&eventData, []byte(rateLimitError)); err != nil {
		t.Fatal(err)
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("X-Request-ID", "req-42")
		_, _ = fmt.Fprintf(w, "event: error\ndata: %s\n\n", eventData.String())
		_, _ = io.WriteString(w, "data: {}\n\n")
	}))
	defer server.Close()

	token := oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "test"})
	client := NewClient(token, WithBaseURL(server.URL), WithCompanionProject("test"))
	stream, err := client.StreamGenerateContent(t.Context(), "model", GenerateContentRequest{})
	if err != nil {
		t.Fatal(err)
	}

	events := 0
	for envelope, err := range stream {
		events++
		if envelope != nil {
			t.Errorf("expected only an error, got envelope %+v", envelope)
		}
		api := requireAPIError(t, err)
		checkField(t, "HTTP status", api.StatusCode, http.StatusTooManyRequests)
		checkField(t, "provider status", api.Status, "RESOURCE_EXHAUSTED")
		checkField(t, "message", api.Message, "slow down")
		checkField(t, "reason", api.Reason, "RATE_LIMIT")
		checkField(t, "request ID", api.RequestID, "req-42")
		checkRetryDelay(t, api.RetryAfter, 1500*time.Millisecond)
	}
	checkField(t, "events before stream termination", events, 1)
}

func TestAPIErrorLimitsPlainTextBody(t *testing.T) {
	const extraBytes = 100
	body := strings.NewReader(strings.Repeat("X", maxErrorBody+extraBytes))
	resp := &http.Response{
		StatusCode: http.StatusBadGateway,
		Body:       io.NopCloser(body),
		Header:     http.Header{"Retry-After": {"12"}},
	}

	api := requireAPIError(t, readAPIError(resp))
	checkField(t, "message length", len(api.Message), maxErrorBody)
	checkField(t, "unread bytes", body.Len(), extraBytes)
	checkRetryDelay(t, api.RetryAfter, 12*time.Second)
}

func TestAPIErrorPreservesBodyReadError(t *testing.T) {
	resp := &http.Response{
		StatusCode: http.StatusBadGateway,
		Body:       io.NopCloser(iotest.ErrReader(context.DeadlineExceeded)),
	}
	err := readAPIError(resp)
	_ = requireAPIError(t, err)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("body read error = %v, want context.DeadlineExceeded", err)
	}
}

func TestRetryAfterDate(t *testing.T) {
	now := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	t.Run("past date means no wait", func(t *testing.T) {
		past := now.Add(-time.Hour).Format(http.TimeFormat)
		checkRetryDelay(t, parseRetryAfter(past, now), 0)
	})
	t.Run("future date gives remaining delay", func(t *testing.T) {
		future := now.Add(time.Hour).Format(http.TimeFormat)
		checkRetryDelay(t, parseRetryAfter(future, now), time.Hour)
	})
}

func TestInvalidRetryAfter(t *testing.T) {
	for _, header := range []string{"", "-1", "1.5", "9999999999999999999999"} {
		if delay := parseRetryAfter(header, time.Time{}); delay != nil {
			t.Errorf("Retry-After %q produced delay %s, want nil", header, *delay)
		}
	}
}

func requireAPIError(t *testing.T, err error) *APIError {
	t.Helper()
	var api *APIError
	if !errors.As(err, &api) {
		t.Fatalf("expected *APIError, got %v", err)
	}
	return api
}

func checkRetryDelay(t *testing.T, got *time.Duration, want time.Duration) {
	t.Helper()
	if got == nil {
		t.Fatalf("missing retry delay, want %s", want)
	}
	checkField(t, "retry delay", *got, want)
}

func checkField[T comparable](t *testing.T, name string, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("%s: got %v, want %v", name, got, want)
	}
}
