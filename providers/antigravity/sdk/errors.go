package sdk

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const maxErrorBody = 64 << 10

type APIError struct {
	StatusCode int
	Status     string
	Reason     string
	Message    string
	RequestID  string
	RetryAfter *time.Duration
}

func (e *APIError) Error() string {
	parts := []string{"API error"}
	if e.StatusCode != 0 {
		parts = append(parts, fmt.Sprintf("(status %d)", e.StatusCode))
	}
	for _, field := range []string{e.Status, e.Reason, e.Message} {
		if field != "" {
			parts = append(parts, field)
		}
	}
	if e.RequestID != "" {
		parts = append(parts, "(request ID: "+e.RequestID+")")
	}
	return strings.Join(parts, " ")
}

type errorEnvelope struct {
	Error     json.RawMessage `json:"error"`
	RequestID string          `json:"request_id"`
}

func readAPIError(resp *http.Response) error {
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	var env errorEnvelope
	_ = json.Unmarshal(body, &env)
	e := env.decode(resp.StatusCode, resp.Header)
	if e.Message == "" {
		e.Message = strings.TrimSpace(string(body))
	}
	if err != nil {
		return errors.Join(e, err)
	}
	return e
}

type providerError struct {
	Code    int
	Status  string
	Type    string
	Message string
	Details []rpcErrorDetail
}

type rpcErrorDetail struct {
	Type       string `json:"@type"`
	Reason     string
	RetryDelay string
}

func (env errorEnvelope) decode(httpStatus int, header http.Header) *APIError {
	e := &APIError{
		StatusCode: httpStatus,
		RequestID:  cmp.Or(env.RequestID, header.Get("X-Request-ID"), header.Get("Request-ID")),
		RetryAfter: parseRetryAfter(header.Get("Retry-After"), time.Now()),
	}

	var payload providerError
	if err := json.Unmarshal(env.Error, &payload); err != nil {
		_ = json.Unmarshal(env.Error, &e.Message)
		return e
	}

	e.StatusCode = cmp.Or(httpStatus, payload.Code)
	e.Status = payload.Status
	e.Reason = payload.Type
	e.Message = payload.Message
	e.unpackClaudeError()
	for _, detail := range payload.Details {
		e.applyRPCDetail(detail)
	}
	return e
}

func (e *APIError) unpackClaudeError() {
	start := strings.IndexByte(e.Message, '{')
	if start < 0 {
		return
	}

	var claude struct {
		Error     struct{ Type, Message string }
		RequestID string `json:"request_id"`
	}
	err := json.Unmarshal([]byte(e.Message[start:]), &claude)
	if err != nil || claude.Error.Message == "" {
		return
	}
	e.Message = claude.Error.Message
	e.Reason = claude.Error.Type
	e.RequestID = cmp.Or(claude.RequestID, e.RequestID)
}

func (e *APIError) applyRPCDetail(detail rpcErrorDetail) {
	switch detail.Type {
	case "type.googleapis.com/google.rpc.ErrorInfo":
		e.Reason = cmp.Or(e.Reason, detail.Reason)
	case "type.googleapis.com/google.rpc.RetryInfo":
		if e.RetryAfter != nil {
			return
		}
		delay, err := time.ParseDuration(detail.RetryDelay)
		if err == nil && delay >= 0 {
			e.RetryAfter = &delay
		}
	}
}

func parseRetryAfter(value string, now time.Time) *time.Duration {
	if _, err := strconv.ParseUint(value, 10, 64); err == nil {
		if delay, err := time.ParseDuration(value + "s"); err == nil {
			return &delay
		}
	}
	if date, err := http.ParseTime(value); err == nil {
		delay := max(time.Duration(0), date.Sub(now))
		return &delay
	}
	return nil
}
