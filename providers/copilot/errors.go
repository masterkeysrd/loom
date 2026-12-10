package loomcopilot

import (
	"fmt"

	"github.com/masterkeysrd/loom/llm"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

// errorTypeContextLimit is the documented Copilot session error category for
// requests that exceed the model's context window.
const errorTypeContextLimit = "context_limit"

// sessionErrorToError converts a Copilot session error event into a Go error.
// Errors in the documented context_limit category become an
// [llm.ContextOverflowError]; all others keep the generic form.
func sessionErrorToError(d *copilot.SessionErrorData) error {
	msg := d.Message
	if msg == "" {
		msg = d.ErrorType
	}
	err := fmt.Errorf("copilot: %s", msg)

	if d.ErrorType == errorTypeContextLimit {
		return &llm.ContextOverflowError{Provider: "copilot", Err: err}
	}

	return err
}
