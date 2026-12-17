package loomopenai

import (
	"github.com/masterkeysrd/loom/llm"
)

// Metadata keys for OpenAI response tracking and encrypted reasoning.
const (
	// ResponseIDKey is the metadata key on Assistant messages and chunks storing the OpenAI response ID (e.g. "resp_...").
	ResponseIDKey = "openai.response_id"

	// EncryptedContentKey is the key stored in ThinkingBlock.Extras preserving the opaque encrypted reasoning blob.
	EncryptedContentKey = "openai.encrypted_content"

	// ReasoningIDKey is the key stored in ThinkingBlock.Extras preserving the reasoning item ID (e.g. "rs_...").
	ReasoningIDKey = "openai.reasoning_id"

	// PartialImageIndexKey is the metadata key stored in ImageBlock.Extras for partial image streaming previews.
	PartialImageIndexKey = "openai.partial_image_index"

	// ResponsesExtensionID is the unique extension ID for ResponsesOptions.
	ResponsesExtensionID = "openai.responses"

	// AudioOutputExtensionID is the unique extension ID for AudioOutput.
	AudioOutputExtensionID = "openai.audio_output"

	// AudioExpiresAtKey is the metadata key stored in AudioBlock.Extras for the Unix expiry timestamp.
	AudioExpiresAtKey = "openai.audio_expires_at"
)

var (
	_ llm.Extension = (*ResponsesOptions)(nil)
	_ llm.Extension = (*AudioOutput)(nil)
)

// AudioOutput configures audio output on OpenAI Chat Completions audio models
// (such as gpt-audio and gpt-4o-audio-preview).
type AudioOutput struct {
	// Voice selects the spoken voice (e.g. "alloy", "ash", "ballad", "coral",
	// "echo", "sage", "shimmer", "marin", "cedar"). Defaults to "alloy" when empty.
	Voice string `json:"voice,omitempty"`
	// Format selects the output audio format ("pcm16", "wav", "mp3", "flac", "opus", "aac").
	// OpenAI streaming audio requires "pcm16" (used as default when empty).
	Format string `json:"format,omitempty"`
}

// ExtensionID returns the identifier for AudioOutput in llm.Request extensions.
func (AudioOutput) ExtensionID() string { return AudioOutputExtensionID }

// WithAudioOutput returns an AudioOutput extension configuring voice and optional format.
func WithAudioOutput(voice string, format ...string) AudioOutput {
	ao := AudioOutput{Voice: voice}
	if len(format) > 0 {
		ao.Format = format[0]
	}
	return ao
}

func extractAudioOutput(req *llm.Request) (AudioOutput, bool) {
	if req == nil || req.Extensions == nil {
		return AudioOutput{}, false
	}
	ext, ok := req.Extensions[AudioOutputExtensionID]
	if !ok {
		return AudioOutput{}, false
	}
	switch v := ext.(type) {
	case AudioOutput:
		return v, true
	case *AudioOutput:
		if v != nil {
			return *v, true
		}
	}
	return AudioOutput{}, false
}

// APIMode determines the underlying OpenAI endpoint used for inference.
type APIMode string

const (
	// APIModeChatCompletions routes inference to /v1/chat/completions (default).
	APIModeChatCompletions APIMode = "chat_completions"

	// APIModeResponses routes inference to /v1/responses.
	APIModeResponses APIMode = "responses"
)

// FileSearchConfig specifies parameters for OpenAI's built-in file search tool.
type FileSearchConfig struct {
	// VectorStoreIDs lists the vector store identifiers to query.
	VectorStoreIDs []string `json:"vector_store_ids"`

	// MaxNumResults specifies the maximum number of search results to retrieve (1-50).
	MaxNumResults int64 `json:"max_num_results,omitempty"`
}

// ImageGenerationConfig specifies parameters for OpenAI's built-in image_generation tool.
type ImageGenerationConfig struct {
	Model                string `json:"model,omitempty"`
	Action               string `json:"action,omitempty"`
	Background           string `json:"background,omitempty"`
	InputFidelity        string `json:"input_fidelity,omitempty"`
	Moderation           string `json:"moderation,omitempty"`
	OutputFormat         string `json:"output_format,omitempty"`
	OutputCompression    *int   `json:"output_compression,omitempty"`
	PartialImages        *int   `json:"partial_images,omitempty"`
	Quality              string `json:"quality,omitempty"`
	Size                 string `json:"size,omitempty"`
	Complexity           string `json:"complexity,omitempty"`
	InputImageMaskURL    string `json:"input_image_mask_url,omitempty"`
	InputImageMaskFileID string `json:"input_image_mask_file_id,omitempty"`
}

// ResponsesOptions configures OpenAI Responses API behavior for an individual request or model.
type ResponsesOptions struct {
	// Enabled forces the request to be routed to the Responses API.
	Enabled bool `json:"enabled,omitempty"`

	// Store determines whether OpenAI stores conversation state on the server.
	// When true (or nil/default), OpenAI stores conversation turns for stateful continuation.
	// When false, Zero Data Retention (ZDR) is honored; full history and encrypted reasoning
	// are managed client-side.
	Store *bool `json:"store,omitempty"`

	// UsePreviousResponseID enables automatic conversation state continuation:
	// it finds the most recent Assistant message with a ResponseIDKey in its metadata or extras,
	// passes its ID as previous_response_id, and prunes preceding messages from the wire payload.
	// Only applicable when Store is not explicitly false.
	UsePreviousResponseID bool `json:"use_previous_response_id,omitempty"`

	// PreviousResponseID manually sets the conversation turn to continue from.
	PreviousResponseID string `json:"previous_response_id,omitempty"`

	// WebSearch enables OpenAI's built-in web search tool.
	WebSearch bool `json:"web_search,omitempty"`

	// FileSearch enables OpenAI's built-in file search tool with vector stores.
	FileSearch *FileSearchConfig `json:"file_search,omitempty"`

	// CodeInterpreter enables OpenAI's built-in code interpreter tool.
	CodeInterpreter bool `json:"code_interpreter,omitempty"`

	// ToolSearch enables OpenAI's built-in server-side tool_search tool (requires gpt-5.4 or later).
	ToolSearch bool `json:"tool_search,omitempty"`

	// ImageGeneration enables OpenAI's built-in image_generation tool.
	ImageGeneration *ImageGenerationConfig `json:"image_generation,omitempty"`

	// StrictTools enables strict parameter validation (Structured Outputs) for function tools.
	// When false (default), standard schema rules apply, allowing optional parameters.
	// When true, all properties must be marked as required and additionalProperties must be false.
	StrictTools bool `json:"strict_tools,omitempty"`
}

// ExtensionID returns the identifier for ResponsesOptions in llm.Request extensions.
func (r ResponsesOptions) ExtensionID() string {
	return ResponsesExtensionID
}

// WithWebSearch returns a ResponsesOptions extension enabling built-in web search.
func WithWebSearch() ResponsesOptions {
	return ResponsesOptions{WebSearch: true}
}

// WithFileSearch returns a ResponsesOptions extension enabling built-in file search with the given vector store IDs.
func WithFileSearch(vectorStoreIDs ...string) ResponsesOptions {
	return ResponsesOptions{
		FileSearch: &FileSearchConfig{
			VectorStoreIDs: vectorStoreIDs,
		},
	}
}

// WithToolSearch returns a ResponsesOptions extension enabling built-in server-side tool search.
func WithToolSearch() ResponsesOptions {
	return ResponsesOptions{ToolSearch: true}
}

// WithImageGeneration returns a ResponsesOptions extension enabling OpenAI's
// built-in image_generation tool. Optional cfg values override API defaults.
func WithImageGeneration(cfg ...ImageGenerationConfig) ResponsesOptions {
	var c ImageGenerationConfig
	if len(cfg) > 0 {
		c = cfg[0]
	}
	return ResponsesOptions{ImageGeneration: &c}
}

// WithPreviousResponse returns a ResponsesOptions extension with an explicit previous response ID.
func WithPreviousResponse(responseID string) ResponsesOptions {
	return ResponsesOptions{
		PreviousResponseID: responseID,
	}
}

// WithStrictTools returns a ResponsesOptions extension enabling strict schema validation for function tools.
func WithStrictTools(strict bool) ResponsesOptions {
	return ResponsesOptions{
		StrictTools: strict,
	}
}

// Option configures a Provider.
type Option func(*Provider)

// WithAPIMode sets the default API mode for the Provider (ChatCompletions or Responses).
func WithAPIMode(mode APIMode) Option {
	return func(p *Provider) {
		p.defaultAPIMode = mode
	}
}

// WithResponsesAPI enables or disables the Responses API globally as the default for the Provider.
func WithResponsesAPI(enabled bool) Option {
	return func(p *Provider) {
		if enabled {
			p.defaultAPIMode = APIModeResponses
		} else {
			p.defaultAPIMode = APIModeChatCompletions
		}
	}
}
