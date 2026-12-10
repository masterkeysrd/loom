package loomopenai

import (
	"errors"

	"github.com/masterkeysrd/loom/llm"
	"github.com/openai/openai-go/v3"
)

// codeContextLengthExceeded is the documented OpenAI error code for requests
// whose input does not fit the model's context window. The human-readable
// message accompanying it has changed over time, so only the code is trusted.
const codeContextLengthExceeded = "context_length_exceeded"

// classifyError returns an [llm.ContextOverflowError] wrapping err
// when err is an OpenAI API error carrying the context-length-exceeded code.
// Otherwise it returns err unchanged.
func classifyError(provider, model string, err error) error {
	if err == nil {
		return nil
	}

	var apiErr *openai.Error
	if errors.As(err, &apiErr) && apiErr.Code == codeContextLengthExceeded {
		return &llm.ContextOverflowError{Provider: provider, Model: model, Err: err}
	}

	return err
}

// classifyErrorCode builds an [llm.ContextOverflowError] for a failure
// reported inside a Responses stream event, or returns nil when code is not
// the context-length-exceeded code.
func classifyErrorCode(provider, model, code, msg string) error {
	if code != codeContextLengthExceeded {
		return nil
	}

	return &llm.ContextOverflowError{
		Provider: provider,
		Model:    model,
		Err:      errors.New(provider + ": " + code + ": " + msg),
	}
}
