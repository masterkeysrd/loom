package loomopenai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/shared"
)

func toUserMessageParam(m *message.User) (openai.ChatCompletionMessageParamUnion, error) {
	return toUserMessageParamWithModel("", m)
}

func toUserMessageParamWithModel(model string, m *message.User) (openai.ChatCompletionMessageParamUnion, error) {
	var parts []openai.ChatCompletionContentPartUnionParam
	for _, block := range m.Content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil {
				parts = append(parts, openai.TextContentPart(b.Text))
			}
		case *message.ImageBlock:
			if b != nil && b.FileID != "" && b.URL == "" && len(b.Data) == 0 {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "openai chat completions API does not support image file IDs; use the Responses API")
			}
			if b == nil || (b.URL == "" && len(b.Data) == 0) {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing both data and url")
			}
			url := b.URL
			if url == "" {
				mimeType := b.MIMEType
				if mimeType == "" {
					mimeType = "image/jpeg"
				}
				url = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(b.Data))
			}
			parts = append(parts, openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{
				URL: url,
			}))
		case *message.AudioBlock:
			if b != nil && b.FileID != "" && b.URL == "" && len(b.Data) == 0 {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai chat completions API does not support audio file IDs; use the Responses API")
			}
			if b == nil || (b.URL == "" && len(b.Data) == 0) {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "audio block is empty: missing both data and url")
			}
			if len(b.Data) == 0 {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai chat completions input_audio requires inline data and does not support audio URLs")
			}
			format := "wav" // default
			if strings.Contains(b.MIMEType, "mp3") {
				format = "mp3"
			}
			parts = append(parts, openai.InputAudioContentPart(openai.ChatCompletionContentPartInputAudioInputAudioParam{
				Data:   base64.StdEncoding.EncodeToString(b.Data),
				Format: format,
			}))
		case *message.VideoBlock:
			return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai chat completions API does not support video inputs")
		case *message.DocumentBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return openai.ChatCompletionMessageParamUnion{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "document block is empty: missing data, url and file id")
			}
			fileParam := openai.ChatCompletionContentPartFileFileParam{}
			if b.FileID != "" {
				fileParam.FileID = openai.String(b.FileID)
			} else if b.URL != "" {
				fileParam.FileID = openai.String(b.URL)
			}
			if len(b.Data) > 0 {
				fileParam.FileData = openai.String(base64.StdEncoding.EncodeToString(b.Data))
			}
			parts = append(parts, openai.FileContentPart(fileParam))
		}
	}

	if len(parts) == 0 {
		return openai.UserMessage(""), nil
	}

	// If it's just one text part, use the simple string version for better compatibility
	if len(parts) == 1 {
		if text := parts[0].GetText(); text != nil {
			return openai.UserMessage(*text), nil
		}
	}

	return openai.UserMessage(parts), nil
}

func toChatCompletionNewParams(request *llm.Request) (openai.ChatCompletionNewParams, error) {
	for _, t := range request.Tools {
		if t.DeferLoading {
			return openai.ChatCompletionNewParams{}, fmt.Errorf("openai chat completions API does not support deferred tool loading (tool %q); use the Responses API with gpt-5.4 or later", t.Name)
		}
	}
	if hasToolReferenceBlock(request) {
		return openai.ChatCompletionNewParams{}, fmt.Errorf("openai chat completions API does not support tool reference blocks; use the Responses API with gpt-5.4 or later")
	}
	if hasToolDefinitionBlock(request) {
		return openai.ChatCompletionNewParams{}, fmt.Errorf("openai chat completions API does not support inline tool definition blocks; use the Responses API with gpt-5.4 or later")
	}

	params := openai.ChatCompletionNewParams{
		Model: openai.ChatModel(request.Model),
	}

	var messages []openai.ChatCompletionMessageParamUnion
	var pendingIDs []string

	// flushPending ensures all tool calls emitted by the assistant have a response.
	// OpenAI requires that every tool_call_id in an assistant message is followed by a tool message.
	flushPending := func() {
		for _, id := range pendingIDs {
			messages = append(messages, openai.ToolMessage("Tool not found or execution skipped.", id))
		}
		pendingIDs = nil
	}

	if request.MaxTokens > 0 {
		params.MaxCompletionTokens = openai.Int(int64(request.MaxTokens))
	}

	if request.Temperature != nil {
		params.Temperature = openai.Float(float64(*request.Temperature))
	}

	if request.TopP != nil {
		params.TopP = openai.Float(float64(*request.TopP))
	}

	if request.PresencePenalty != nil {
		params.PresencePenalty = openai.Float(float64(*request.PresencePenalty))
	}

	if request.FrequencyPenalty != nil {
		params.FrequencyPenalty = openai.Float(float64(*request.FrequencyPenalty))
	}

	if len(request.Stop) > 0 {
		params.Stop = openai.ChatCompletionNewParamsStopUnion{
			OfStringArray: request.Stop,
		}
	}

	if request.ResponseFormat == "json_object" {
		rf := shared.NewResponseFormatJSONObjectParam()
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONObject: &rf,
		}
	}

	if request.ResponseSchema != nil {
		name := request.ResponseSchema.Title
		if name == "" {
			name = "response"
		}
		// OpenAI requires name to be a-z, A-Z, 0-9, or contain underscores and dashes.
		// For now we'll just use the name as is or a safe default.
		strictSchema, err := strictResponseSchema(request.ResponseSchema)
		if err != nil {
			return openai.ChatCompletionNewParams{}, err
		}
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{
				JSONSchema: shared.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:        name,
					Strict:      openai.Bool(true),
					Description: openai.String(request.ResponseSchema.Description),
					Schema:      strictSchema,
				},
			},
		}
	}

	params.StreamOptions = openai.ChatCompletionStreamOptionsParam{
		IncludeUsage: openai.Bool(true),
	}

	if request.Thinking != nil && request.Thinking.Effort != "" {
		params.ReasoningEffort = shared.ReasoningEffort(request.Thinking.Effort)
	}

	if ext, ok := request.Extensions[PromptCache{}.ExtensionID()]; ok {
		if pc, ok := ext.(PromptCache); ok {
			if pc.Key != "" {
				params.PromptCacheKey = openai.String(pc.Key)
			}
			if pc.Retention != "" {
				params.PromptCacheRetention = openai.ChatCompletionNewParamsPromptCacheRetention(pc.Retention)
			}
		}
	}

	if ao, ok := extractAudioOutput(request); ok {
		params.Modalities = []string{"text", "audio"}
		voice := ao.Voice
		if voice == "" {
			voice = "alloy"
		}
		format := ao.Format
		if format == "" {
			format = "pcm16"
		}
		params.Audio = openai.ChatCompletionAudioParam{
			Voice:  openai.ChatCompletionAudioParamVoiceUnion{OfString: openai.String(voice)},
			Format: openai.ChatCompletionAudioParamFormat(format),
		}
	}

	for _, msg := range request.Messages {
		switch m := msg.(type) {
		case *message.System:
			flushPending()
			if err := validateNoMediaBlocks(request.Model, "system messages", m.Content); err != nil {
				return openai.ChatCompletionNewParams{}, err
			}
			messages = append(messages, openai.SystemMessage(m.Content.Text()))
		case *message.User:
			flushPending()
			userMsg, err := toUserMessageParamWithModel(request.Model, m)
			if err != nil {
				return openai.ChatCompletionNewParams{}, err
			}
			messages = append(messages, userMsg)
		case *message.Assistant:
			flushPending()
			assistantMsg, err := toAssistantMessageParamWithModel(request.Model, m)
			if err != nil {
				return openai.ChatCompletionNewParams{}, err
			}
			// Track tool calls to ensure they are answered
			for _, tc := range assistantMsg.ToolCalls {
				if tc.OfFunction != nil {
					pendingIDs = append(pendingIDs, tc.OfFunction.ID)
				}
			}
			messages = append(messages, openai.ChatCompletionMessageParamUnion{
				OfAssistant: &assistantMsg,
			})
		case *message.Tool:
			// Match and remove from pending IDs
			foundIdx := -1
			for i, id := range pendingIDs {
				if id == m.ToolCallID {
					foundIdx = i
					break
				}
			}
			if foundIdx != -1 {
				pendingIDs = append(pendingIDs[:foundIdx], pendingIDs[foundIdx+1:]...)
			}

			toolStr, err := toToolStringWithModel(request.Model, m)
			if err != nil {
				return openai.ChatCompletionNewParams{}, err
			}
			messages = append(messages, openai.ToolMessage(ensureValidContent(toolStr), m.ToolCallID))
		}
	}
	flushPending()

	params.Messages = messages

	if len(request.Tools) > 0 {
		tools := make([]openai.ChatCompletionToolUnionParam, 0, len(request.Tools))
		for _, t := range request.Tools {
			var paramsMap map[string]any
			if t.InputSchema != nil {
				// Convert jsonschema.Schema to map[string]any
				data, _ := json.Marshal(t.InputSchema)
				_ = json.Unmarshal(data, &paramsMap)
			}

			if paramsMap == nil {
				paramsMap = make(map[string]any)
			}

			// OpenAI requires 'properties' if 'type' is 'object'.
			// If it's an empty object, we ensure 'properties' is an empty map instead of missing.
			if paramsMap["type"] == "object" {
				if paramsMap["properties"] == nil {
					paramsMap["properties"] = make(map[string]any)
				}
				if paramsMap["additionalProperties"] == nil {
					paramsMap["additionalProperties"] = false
				}
			}

			tools = append(tools, openai.ChatCompletionFunctionTool(shared.FunctionDefinitionParam{
				Name:        t.Name,
				Description: openai.String(t.Description),
				Parameters:  shared.FunctionParameters(paramsMap),
			}))
		}
		params.Tools = tools
	}

	return params, nil
}

func chatAudioFormatToMIMEType(format string) string {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "", "pcm16":
		return "audio/pcm;rate=24000"
	case "wav":
		return "audio/wav"
	case "mp3":
		return "audio/mpeg"
	case "flac":
		return "audio/flac"
	case "opus":
		return "audio/opus"
	case "aac":
		return "audio/aac"
	default:
		return "audio/" + strings.ToLower(strings.TrimSpace(format))
	}
}

// strictResponseSchema returns schema as a map prepared for OpenAI strict
// structured outputs, which require every object to set additionalProperties
// to false and to list all of its properties as required. Objects that already
// set additionalProperties keep it. The input schema is never modified.
func strictResponseSchema(schema *jsonschema.Schema) (map[string]any, error) {
	data, err := json.Marshal(schema)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal response schema: %w", err)
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("openai: decode response schema: %w", err)
	}
	makeSchemaStrict(out)
	return out, nil
}

func makeSchemaStrict(node map[string]any) {
	props, _ := node["properties"].(map[string]any)
	if node["type"] == "object" || props != nil {
		if _, set := node["additionalProperties"]; !set {
			node["additionalProperties"] = false
		}
		if node["additionalProperties"] == false && len(props) > 0 {
			node["required"] = slices.Sorted(maps.Keys(props))
		}
	}
	for _, p := range props {
		if child, ok := p.(map[string]any); ok {
			makeSchemaStrict(child)
		}
	}
	for _, key := range []string{"items", "additionalProperties", "not"} {
		if child, ok := node[key].(map[string]any); ok {
			makeSchemaStrict(child)
		}
	}
	for _, key := range []string{"anyOf", "oneOf", "allOf", "prefixItems"} {
		if list, ok := node[key].([]any); ok {
			for _, item := range list {
				if child, ok := item.(map[string]any); ok {
					makeSchemaStrict(child)
				}
			}
		}
	}
	for _, key := range []string{"$defs", "definitions"} {
		if defs, ok := node[key].(map[string]any); ok {
			for _, d := range defs {
				if child, ok := d.(map[string]any); ok {
					makeSchemaStrict(child)
				}
			}
		}
	}
}

func validateNoMediaBlocks(model, roleDesc string, content message.Content) error {
	for _, block := range content {
		switch block.(type) {
		case *message.ImageBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, fmt.Sprintf("openai %s do not support image blocks", roleDesc))
		case *message.AudioBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, fmt.Sprintf("openai %s do not support audio blocks", roleDesc))
		case *message.VideoBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, fmt.Sprintf("openai %s do not support video blocks", roleDesc))
		case *message.DocumentBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, fmt.Sprintf("openai %s do not support document blocks", roleDesc))
		}
	}
	return nil
}

func toAssistantMessageParam(m *message.Assistant) (openai.ChatCompletionAssistantMessageParam, error) {
	return toAssistantMessageParamWithModel("", m)
}

func toAssistantMessageParamWithModel(model string, m *message.Assistant) (openai.ChatCompletionAssistantMessageParam, error) {
	assistantMsg := openai.ChatCompletionAssistantMessageParam{}
	var audioID string
	var toolCalls []openai.ChatCompletionMessageToolCallUnionParam

	for _, block := range m.Content {
		switch b := block.(type) {
		case *message.ImageBlock:
			return openai.ChatCompletionAssistantMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "openai assistant messages do not support image blocks")
		case *message.AudioBlock:
			if b == nil || b.ID == "" {
				return openai.ChatCompletionAssistantMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai assistant messages only support audio blocks with a provider audio ID")
			}
			audioID = b.ID
		case *message.VideoBlock:
			return openai.ChatCompletionAssistantMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai assistant messages do not support video blocks")
		case *message.DocumentBlock:
			return openai.ChatCompletionAssistantMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "openai assistant messages do not support document blocks")
		case *message.ToolCall:
			args := "{}"
			if len(b.Args) > 0 {
				if bytes, err := json.Marshal(b.Args); err == nil {
					args = string(bytes)
				}
			}
			toolCalls = append(toolCalls, openai.ChatCompletionMessageToolCallUnionParam{
				OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
					ID: b.ID,
					Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
						Name:      b.Name,
						Arguments: args,
					},
				},
			})
		}
	}

	content := m.Content.Text()
	if content != "" {
		assistantMsg.Content = openai.ChatCompletionAssistantMessageParamContentUnion{
			OfString: openai.String(content),
		}
	}
	if audioID != "" {
		assistantMsg.Audio = openai.ChatCompletionAssistantMessageParamAudio{
			ID: audioID,
		}
	}
	if len(toolCalls) > 0 {
		assistantMsg.ToolCalls = toolCalls
		if content == "" {
			assistantMsg.Content = openai.ChatCompletionAssistantMessageParamContentUnion{
				OfString: param.Null[string](),
			}
		}
	}

	return assistantMsg, nil
}

func toToolStringWithModel(model string, m *message.Tool) (string, error) {
	if len(m.Content) > 0 {
		if err := validateNoMediaBlocks(model, "tool messages", m.Content); err != nil {
			return "", err
		}

		var sb strings.Builder
		if m.IsError {
			sb.WriteString("Error: ")
		}

		sb.WriteString(m.Content.Text())
		return sb.String(), nil
	}

	if m.StructuredContent != nil {
		data, _ := m.CanonicalStructuredContent()
		return string(data), nil
	}

	return "", nil
}

func ensureValidContent(content string) string {
	if content == "" {
		return "Tool executed successfully."
	}
	return content
}

type chatAudioStreamState struct {
	id       string
	mimeType string
}

func toAssistantChunk(chunk *openai.ChatCompletionChunk) (message.AssistantChunk, error) {
	return toAssistantChunkWithAudio(chunk, &chatAudioStreamState{})
}

func toAssistantChunkWithAudio(chunk *openai.ChatCompletionChunk, state *chatAudioStreamState) (message.AssistantChunk, error) {
	if state == nil {
		state = &chatAudioStreamState{}
	}
	res := message.AssistantChunk{}
	if chunk.ID != "" {
		res.ID = chunk.ID
		res.Metadata = map[string]any{
			ResponseIDKey: chunk.ID,
		}
	}

	if len(chunk.Choices) > 0 {
		choice := chunk.Choices[0]
		if choice.Delta.Content != "" {
			res.Content = append(res.Content, &message.TextBlock{
				Text: choice.Delta.Content,
			})
		}

		audio := choice.Delta.Audio
		if audio.ID != "" {
			state.id = audio.ID
		}
		if audio.ID != "" || audio.Data != "" || audio.Transcript != "" || audio.ExpiresAt != 0 {
			var data []byte
			if audio.Data != "" {
				decoded, err := base64.StdEncoding.DecodeString(audio.Data)
				if err != nil {
					return message.AssistantChunk{}, fmt.Errorf("failed to decode audio chunk data: %w", err)
				}
				data = decoded
			}
			mime := state.mimeType
			if mime == "" {
				mime = "audio/pcm;rate=24000"
			}
			var extras map[string]any
			if audio.ExpiresAt != 0 {
				extras = map[string]any{
					AudioExpiresAtKey: audio.ExpiresAt,
				}
			}
			res.Content = append(res.Content, &message.AudioBlock{
				ID:         state.id,
				Data:       data,
				MIMEType:   mime,
				Transcript: audio.Transcript,
				Extras:     extras,
			})
		}

		for _, tc := range choice.Delta.ToolCalls {
			res.Content = append(res.Content, &message.ToolCallChunk{
				Index:     int(tc.Index),
				ID:        tc.ID,
				Name:      tc.Function.Name,
				ArgsChunk: tc.Function.Arguments,
			})
		}
	}

	if chunk.Usage.TotalTokens > 0 {
		res.Metrics = &message.TokenMetrics{
			TotalTokens: int(chunk.Usage.TotalTokens),
			Tokens: message.TokenDetails{
				Input:     int(chunk.Usage.PromptTokens),
				Output:    int(chunk.Usage.CompletionTokens),
				CacheRead: int(chunk.Usage.PromptTokensDetails.CachedTokens),
				Reasoning: int(chunk.Usage.CompletionTokensDetails.ReasoningTokens),
			},
		}
	}

	return res, nil
}
