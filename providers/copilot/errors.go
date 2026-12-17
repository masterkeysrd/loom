package loomcopilot

import (
	"fmt"

	"github.com/masterkeysrd/loom/llm"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

const (
	// errorTypeContextLimit is the documented Copilot session error category for
	// requests that exceed the model's context window.
	errorTypeContextLimit = "context_limit"

	// errorCodeRequestTooLarge is emitted when a turn's request cannot be
	// brought under the model endpoint's size limit.
	errorCodeRequestTooLarge = "request_too_large"

	// errorCodeStaticContextBlocked is emitted when static context exceeds the
	// session's context budget.
	errorCodeStaticContextBlocked = "static_context_blocked"
)

// sessionErrorToError converts a Copilot session error event into a Go error.
// Errors in the documented context_limit category or overflow error codes
// (request_too_large, static_context_blocked) become an
// [llm.ContextOverflowError]; all others keep the generic form.
func sessionErrorToError(d *copilot.SessionErrorData) error {
	msg := d.Message
	if msg == "" {
		msg = d.ErrorType
	}
	if msg == "" && d.ErrorCode != nil {
		msg = *d.ErrorCode
	}
	if d.RetryAfterSeconds != nil && *d.RetryAfterSeconds > 0 {
		msg = fmt.Sprintf("%s (retry after %gs)", msg, *d.RetryAfterSeconds)
	}
	err := fmt.Errorf("copilot: %s", msg)

	if isContextOverflowError(d) {
		return &llm.ContextOverflowError{Provider: "copilot", Err: err}
	}

	return err
}

func isContextOverflowError(d *copilot.SessionErrorData) bool {
	if d.ErrorType == errorTypeContextLimit {
		return true
	}
	if d.ErrorCode == nil {
		return false
	}
	switch *d.ErrorCode {
	case errorCodeRequestTooLarge, errorCodeStaticContextBlocked:
		return true
	default:
		return false
	}
}
