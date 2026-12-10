package loomanthropic

import (
	"errors"

	"github.com/anthropics/anthropic-sdk-go"
)

var errContextWindowStop = errors.New("generation stopped: model_context_window_exceeded")

// isContextWindowStop reports whether event is the message delta that carries
// the documented model_context_window_exceeded stop reason. Anthropic reports
// input that is already too long as a generic 400 invalid_request_error with
// no dedicated code, so that case is intentionally not classified here.
func isContextWindowStop(event anthropic.MessageStreamEventUnion) bool {
	delta, ok := event.AsAny().(anthropic.MessageDeltaEvent)
	return ok && delta.Delta.StopReason == anthropic.StopReasonModelContextWindowExceeded
}
