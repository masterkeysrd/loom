package loomopenai

import (
	"errors"
	"fmt"
	"strings"

	"github.com/masterkeysrd/loom/llm"
	"github.com/openai/openai-go/v4"
)

// codeContextLengthExceeded is the documented OpenAI error code for requests
// whose input does not fit the model's context window. The human-readable
// message accompanying it has changed over time, so only the code is trusted.
const codeContextLengthExceeded = "context_length_exceeded"

// classifyError returns an [llm.ContextOverflowError] wrapping err
// when err is an OpenAI API error carrying the context-length-exceeded code.
// For other OpenAI API errors it surfaces the provider's code, param, and
// message while keeping the original [*openai.Error] reachable via errors.As.
func classifyError(provider, model string, err error) error {
	if err == nil {
		return nil
	}

	var apiErr *openai.Error
	if !errors.As(err, &apiErr) {
		return err
	}

	detailed := formatAPIError(err, apiErr)
	if apiErr.Code == codeContextLengthExceeded {
		return &llm.ContextOverflowError{Provider: provider, Model: model, Err: detailed}
	}

	return detailed
}

func formatAPIError(err error, apiErr *openai.Error) error {
	var details []string
	if apiErr.Code != "" {
		details = append(details, apiErr.Code)
	} else if apiErr.Type != "" {
		details = append(details, apiErr.Type)
	}
	if apiErr.Param != "" {
		details = append(details, "param="+apiErr.Param)
	}
	if apiErr.Message != "" {
		if len(details) > 0 {
			return fmt.Errorf("%w (%s): %s", err, strings.Join(details, ", "), apiErr.Message)
		}
		return fmt.Errorf("%w: %s", err, apiErr.Message)
	}
	if len(details) > 0 {
		return fmt.Errorf("%w (%s)", err, strings.Join(details, ", "))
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
