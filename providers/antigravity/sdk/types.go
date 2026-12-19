package sdk

import "encoding/json"

// RequestEnvelope represents the outer JSON envelope required by the internal
// Cloud Code / Antigravity streaming endpoint.
type RequestEnvelope struct {
	Project      string                 `json:"project,omitempty"`
	Model        string                 `json:"model"`
	Request      GenerateContentRequest `json:"request"`
	RequestID    string                 `json:"requestId,omitempty"`
	UserAgent    string                 `json:"userAgent,omitempty"`
	UserPromptID string                 `json:"user_prompt_id,omitempty"`
}

// GenerateContentRequest represents the inner payload containing chat contents,
// system instructions, generation knobs, and tool declarations.
type GenerateContentRequest struct {
	Contents          []Content         `json:"contents"`
	SystemInstruction *Content          `json:"systemInstruction,omitempty"`
	GenerationConfig  *GenerationConfig `json:"generationConfig,omitempty"`
	Tools             []Tool            `json:"tools,omitempty"`
	ToolConfig        *ToolConfig       `json:"toolConfig,omitempty"`
	SessionID         string            `json:"session_id,omitempty"`
}

// Content represents a single conversational turn (user, model, or tool response).
type Content struct {
	Role  string `json:"role,omitempty"`
	Parts []Part `json:"parts"`
}

// Part is a polymorphic element of a content turn (text, image, audio, tool call, etc.).
type Part struct {
	Text             string            `json:"text,omitempty"`
	Thought          bool              `json:"thought,omitempty"`
	ThoughtSignature string            `json:"thoughtSignature,omitempty"`
	InlineData       *Blob             `json:"inlineData,omitempty"`
	FileData         *FileData         `json:"fileData,omitempty"`
	VideoMetadata    *VideoMetadata    `json:"videoMetadata,omitempty"`
	FunctionCall     *FunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *FunctionResponse `json:"functionResponse,omitempty"`
}

// UnmarshalJSON unmarshals a Part, supporting both camelCase (thoughtSignature)
// and snake_case (thought_signature) as emitted by Google endpoints.
func (p *Part) UnmarshalJSON(data []byte) error {
	type Alias Part
	var aux struct {
		Alias
		ThoughtSignatureSnake string `json:"thought_signature"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	*p = Part(aux.Alias)
	if p.ThoughtSignature == "" && aux.ThoughtSignatureSnake != "" {
		p.ThoughtSignature = aux.ThoughtSignatureSnake
	}
	return nil
}

// Blob represents inlined binary content (e.g. images, audio) encoded in Base64.
type Blob struct {
	MIMEType string `json:"mimeType"`
	Data     string `json:"data"`
}

// VideoMetadata controls how a video part is sampled. Offsets use the JSON
// duration form (for example "10s" or "1.5s").
type VideoMetadata struct {
	StartOffset string   `json:"startOffset,omitempty"`
	EndOffset   string   `json:"endOffset,omitempty"`
	FPS         *float64 `json:"fps,omitempty"`
}

// FileData references a file hosted externally or uploaded to Google Cloud storage.
type FileData struct {
	MIMEType string `json:"mimeType"`
	FileURI  string `json:"fileUri"`
}

// FunctionCall represents a tool execution requested by the model.
type FunctionCall struct {
	ID   string         `json:"id,omitempty"`
	Name string         `json:"name"`
	Args map[string]any `json:"args,omitempty"`
}

// MarshalJSON always emits "args" as a JSON object, because Cloud Code maps it
// to Anthropic's tool_use.input, which is required even for zero-arg calls.
func (c FunctionCall) MarshalJSON() ([]byte, error) {
	args := c.Args
	if args == nil {
		args = map[string]any{}
	}
	return json.Marshal(struct {
		ID   string         `json:"id,omitempty"`
		Name string         `json:"name"`
		Args map[string]any `json:"args"`
	}{ID: c.ID, Name: c.Name, Args: args})
}

// FunctionResponse represents the result of a tool execution sent back to the model.
type FunctionResponse struct {
	ID       string                 `json:"id,omitempty"`
	Name     string                 `json:"name"`
	Response map[string]any         `json:"response"`
	Parts    []FunctionResponsePart `json:"parts,omitempty"`
}

// FunctionResponsePart is a media part of a function response, carried either
// as inline bytes or as a file reference.
type FunctionResponsePart struct {
	InlineData *Blob     `json:"inlineData,omitempty"`
	FileData   *FileData `json:"fileData,omitempty"`
}

// GenerationConfig holds knobs for controlling the generation process.
type GenerationConfig struct {
	Temperature        *float32        `json:"temperature,omitempty"`
	TopP               *float32        `json:"topP,omitempty"`
	TopK               *float32        `json:"topK,omitempty"`
	MaxOutputTokens    int32           `json:"maxOutputTokens,omitempty"`
	StopSequences      []string        `json:"stopSequences,omitempty"`
	ThinkingConfig     *ThinkingConfig `json:"thinkingConfig,omitempty"`
	ResponseMIMEType   string          `json:"responseMimeType,omitempty"`
	ResponseSchema     any             `json:"responseSchema,omitempty"`
	ResponseModalities []string        `json:"responseModalities,omitempty"`
	ImageConfig        *ImageConfig    `json:"imageConfig,omitempty"`
	SpeechConfig       *SpeechConfig   `json:"speechConfig,omitempty"`
	MediaResolution    string          `json:"mediaResolution,omitempty"`
}

// PrebuiltVoiceConfig selects a named prebuilt voice for speech synthesis.
type PrebuiltVoiceConfig struct {
	VoiceName string `json:"voiceName,omitempty"`
}

// VoiceConfig specifies voice selection settings for speech generation.
type VoiceConfig struct {
	PrebuiltVoiceConfig *PrebuiltVoiceConfig `json:"prebuiltVoiceConfig,omitempty"`
}

// SpeakerVoiceConfig binds a speaker identifier to a voice configuration.
type SpeakerVoiceConfig struct {
	Speaker     string       `json:"speaker,omitempty"`
	VoiceConfig *VoiceConfig `json:"voiceConfig,omitempty"`
}

// MultiSpeakerVoiceConfig configures multi-speaker dialogue voice assignments.
type MultiSpeakerVoiceConfig struct {
	SpeakerVoiceConfigs []SpeakerVoiceConfig `json:"speakerVoiceConfigs,omitempty"`
}

// SpeechConfig configures native multimodal audio/speech generation parameters.
type SpeechConfig struct {
	VoiceConfig             *VoiceConfig             `json:"voiceConfig,omitempty"`
	LanguageCode            string                   `json:"languageCode,omitempty"`
	MultiSpeakerVoiceConfig *MultiSpeakerVoiceConfig `json:"multiSpeakerVoiceConfig,omitempty"`
}

// ImageConfig configures native multimodal image generation parameters.
type ImageConfig struct {
	AspectRatio              string `json:"aspectRatio,omitempty"`
	ImageSize                string `json:"imageSize,omitempty"`
	PersonGeneration         string `json:"personGeneration,omitempty"`
	OutputMIMEType           string `json:"outputMimeType,omitempty"`
	OutputCompressionQuality *int32 `json:"outputCompressionQuality,omitempty"`
}

// ThinkingConfig controls reasoning and chain-of-thought token generation.
type ThinkingConfig struct {
	IncludeThoughts bool   `json:"includeThoughts,omitempty"`
	ThinkingBudget  *int32 `json:"thinkingBudget,omitempty"`
	ThinkingLevel   string `json:"thinkingLevel,omitempty"`
}

// Tool declares function calling capabilities available to the model.
type Tool struct {
	FunctionDeclarations []FunctionDeclaration `json:"functionDeclarations,omitempty"`
}

// FunctionDeclaration defines a callable function's name, description, and input schema.
type FunctionDeclaration struct {
	Name                 string `json:"name"`
	Description          string `json:"description,omitempty"`
	Parameters           any    `json:"parameters,omitempty"`
	ParametersJSONSchema any    `json:"parametersJsonSchema,omitempty"`
}

// ToolConfig specifies runtime constraints on tool usage.
type ToolConfig struct {
	FunctionCallingConfig *FunctionCallingConfig `json:"functionCallingConfig,omitempty"`
}

// FunctionCallingConfig specifies the calling mode (e.g., AUTO, ANY, NONE).
type FunctionCallingConfig struct {
	Mode string `json:"mode,omitempty"`
}

// ResponseEnvelope captures both wrapped and unwrapped SSE chunk envelopes
// returned by the internal endpoint.
type ResponseEnvelope struct {
	Response      *GenerateContentResponse `json:"response,omitempty"`
	Candidates    []*Candidate             `json:"candidates,omitempty"`
	UsageMetadata *UsageMetadata           `json:"usageMetadata,omitempty"`
}

// Result extracts the effective GenerateContentResponse regardless of whether
// the response is nested under "response" or returned at root.
func (e *ResponseEnvelope) Result() *GenerateContentResponse {
	if e == nil {
		return nil
	}
	if e.Response != nil {
		return e.Response
	}
	if len(e.Candidates) > 0 || e.UsageMetadata != nil {
		return &GenerateContentResponse{
			Candidates:    e.Candidates,
			UsageMetadata: e.UsageMetadata,
		}
	}
	return nil
}

// GenerateContentResponse represents the core completion chunk from the stream.
type GenerateContentResponse struct {
	Candidates    []*Candidate   `json:"candidates,omitempty"`
	UsageMetadata *UsageMetadata `json:"usageMetadata,omitempty"`
}

// Candidate represents a single generated output candidate.
type Candidate struct {
	Index             *int               `json:"index,omitempty"`
	GroundingMetadata *GroundingMetadata `json:"groundingMetadata,omitempty"`
	Content           *Content           `json:"content,omitempty"`
	FinishReason      string             `json:"finishReason,omitempty"`
	FinishMessage     string             `json:"finishMessage,omitempty"`
}

type GroundingMetadata struct {
	Raw               json.RawMessage    `json:"-"`
	GroundingChunks   []GroundingChunk   `json:"groundingChunks,omitempty"`
	GroundingSupports []GroundingSupport `json:"groundingSupports,omitempty"`
}

func (m *GroundingMetadata) UnmarshalJSON(data []byte) error {
	type fields GroundingMetadata
	var parsed fields
	if err := json.Unmarshal(data, &parsed); err != nil {
		return err
	}
	*m = GroundingMetadata(parsed)
	return m.Raw.UnmarshalJSON(data)
}

type GroundingChunk struct {
	Web *GroundingWeb `json:"web,omitempty"`
}

type GroundingWeb struct {
	URI   string `json:"uri,omitempty"`
	Title string `json:"title,omitempty"`
}

type GroundingSupport struct {
	Segment               GroundingSegment `json:"segment"`
	GroundingChunkIndices []*int           `json:"groundingChunkIndices,omitempty"`
}

type GroundingSegment struct {
	PartIndex  *int   `json:"partIndex,omitempty"`
	StartIndex *int   `json:"startIndex,omitempty"`
	EndIndex   *int   `json:"endIndex,omitempty"`
	Text       string `json:"text,omitempty"`
}

// UsageMetadata contains token usage metrics for the prompt and response.
type UsageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount,omitempty"`
	CandidatesTokenCount    int `json:"candidatesTokenCount,omitempty"`
	TotalTokenCount         int `json:"totalTokenCount,omitempty"`
	CachedContentTokenCount int `json:"cachedContentTokenCount,omitempty"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount,omitempty"`
}

// CountTokensRequest represents the payload for counting tokens.
type CountTokensRequest struct {
	Contents []Content `json:"contents"`
}

// countTokensEnvelope wraps CountTokensRequest for the internal Cloud Code endpoint.
type countTokensEnvelope struct {
	Request CountTokensRequest `json:"request"`
}

// CountTokensResponse represents the response from the countTokens endpoint.
type CountTokensResponse struct {
	TotalTokens int `json:"totalTokens"`
}

// QuotaInfo describes the per-model short-window remaining fraction and reset timestamp
// returned directly by `/v1internal:fetchAvailableModels`.
type QuotaInfo struct {
	RemainingFraction float64 `json:"remainingFraction"`
	ResetTime         string  `json:"resetTime,omitempty"`
}

// AvailableModel describes a raw model entry returned by `/v1internal:fetchAvailableModels`.
type AvailableModel struct {
	ID                 string          `json:"-"`
	DisplayName        string          `json:"displayName"`
	Description        string          `json:"description"`
	MaxTokens          int             `json:"maxTokens"`
	MaxOutputTokens    int             `json:"maxOutputTokens"`
	SupportsImages     bool            `json:"supportsImages"`
	SupportsVideo      bool            `json:"supportsVideo"`
	SupportsThinking   bool            `json:"supportsThinking"`
	ThinkingBudget     int             `json:"thinkingBudget"`
	MinThinkingBudget  int             `json:"minThinkingBudget"`
	ThinkingLevel      int             `json:"thinkingLevel"`
	SupportedMimeTypes map[string]bool `json:"supportedMimeTypes"`
	Quota              *QuotaInfo      `json:"quotaInfo"`
	APIProvider        string          `json:"apiProvider"`
	ModelProvider      string          `json:"modelProvider"`
}

// UserQuotaBucket represents a single rate-limit bucket returned by
// `/v1internal:retrieveUserQuotaSummary`.
type UserQuotaBucket struct {
	BucketID          string  `json:"bucketId"`
	DisplayName       string  `json:"displayName"`
	Window            string  `json:"window"`
	ResetTime         string  `json:"resetTime,omitempty"`
	Description       string  `json:"description,omitempty"`
	RemainingFraction float64 `json:"remainingFraction"`
}

// UserQuotaGroup represents a named model group sharing quota buckets
// returned by `/v1internal:retrieveUserQuotaSummary`.
type UserQuotaGroup struct {
	DisplayName string            `json:"displayName"`
	Description string            `json:"description,omitempty"`
	Buckets     []UserQuotaBucket `json:"buckets"`
}

// UserQuotaSummaryResponse represents the response from `/v1internal:retrieveUserQuotaSummary`.
type UserQuotaSummaryResponse struct {
	Groups      []UserQuotaGroup `json:"groups"`
	Description string           `json:"description,omitempty"`
}
