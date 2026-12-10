package llm

import (
	"context"
	"errors"
	"fmt"

	"github.com/masterkeysrd/loom/message"
)

// ErrContextOverflow is matched by [errors.Is] for any [ContextOverflowError].
// It signals that the conversation does not fit in the model's context window.
// The condition is deterministic: retrying the same request cannot succeed, so
// callers should shrink the input (trim, summarize, drop tools) instead.
var ErrContextOverflow = errors.New("llm: context window exceeded")

// ContextOverflowError reports that a request exceeded a model's context
// window.
//
// Providers return it only when the upstream API gives a structured signal
// (a documented error code, error category, or stop reason). It is never
// inferred from free-form error text. When the provider offers no such signal,
// use [ContextOverflowMiddleware] to detect overflow before sending.
type ContextOverflowError struct {
	// Provider is the name of the provider that reported the overflow.
	Provider string

	// Model is the model the request was sent to, when known.
	Model string

	// InputTokens is the size of the rejected input. Zero when unknown.
	InputTokens int

	// MaxTokens is the context window size. Zero when unknown.
	MaxTokens int

	// Estimated is true when InputTokens came from a local estimate and the
	// provider was never contacted.
	Estimated bool

	// Err is the original provider error, if any.
	Err error
}

// Error implements the error interface.
func (e *ContextOverflowError) Error() string {
	if e == nil {
		return ""
	}

	msg := ErrContextOverflow.Error()
	if e.Provider != "" {
		msg = e.Provider + ": " + msg
	}
	if e.InputTokens > 0 && e.MaxTokens > 0 {
		kind := "input"
		if e.Estimated {
			kind = "estimated input"
		}
		msg = fmt.Sprintf("%s (%s %d tokens > %d)", msg, kind, e.InputTokens, e.MaxTokens)
	}
	if e.Err != nil {
		msg = fmt.Sprintf("%s: %v", msg, e.Err)
	}

	return msg
}

// Is reports whether target is [ErrContextOverflow].
func (e *ContextOverflowError) Is(target error) bool {
	return target == ErrContextOverflow
}

// Unwrap returns the original provider error.
func (e *ContextOverflowError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// IsContextOverflow reports whether err is, or wraps, a context overflow.
func IsContextOverflow(err error) bool {
	return errors.Is(err, ErrContextOverflow)
}

// ContextOverflowMiddleware returns a [Middleware] that rejects a request
// before it is sent when the estimated input exceeds the model's configured
// context window. It is opt-in and intended for providers that report no
// structured overflow signal.
//
// A nil counter defaults to [ApproximateTokenCounter]. Because estimates can be
// wrong, the check is skipped when no context window is configured, and only
// message content is counted (tool definitions are not).
func ContextOverflowMiddleware(counter TokenCounter) Middleware {
	if counter == nil {
		counter = ApproximateTokenCounter{}
	}

	return func(next Streamer) Streamer {
		return func(ctx context.Context, req *Request) (StreamResponse, error) {
			if req != nil && req.ContextWindow > 0 {
				used, err := counter.CountTokens(ctx, message.MessageList(req.Messages))
				if err != nil {
					return nil, fmt.Errorf("llm: count tokens: %w", err)
				}
				if used > req.ContextWindow {
					overflow := &ContextOverflowError{
						Model:       req.Model,
						InputTokens: used,
						MaxTokens:   req.ContextWindow,
						Estimated:   true,
					}
					if rt, ok := RuntimeFromContext(ctx); ok && rt != nil {
						overflow.Provider = rt.Provider
					}
					return nil, overflow
				}
			}

			return next(ctx, req)
		}
	}
}
