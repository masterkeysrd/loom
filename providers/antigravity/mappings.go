package loomantigravity

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
	"github.com/masterkeysrd/loom/tool"
)

const (
	// ThoughtSignatureKey is the key in message block Extras storing Google's thought signature.
	ThoughtSignatureKey = "thought_signature"

	// ThoughtKey is the key in message block Extras marking interim thought blocks (such as thought images).
	ThoughtKey = "thought"

	// DummyThoughtSignature is Google's documented fallback signature for functionCall parts
	// in conversational history when an explicit signature was not preserved.
	// See: https://ai.google.dev/gemini-api/docs/thought-signatures
	DummyThoughtSignature = "ErQCCrECAdHtim8MtxgeMCRCiNiyoyImxtYAEDzz4NXOr/HSL3rA7rPPvHWZCm+T9VSDYh/mt9lESoH4wQh/ca1zDtWTN6XOL1+S3krYLQeqp47RV/b1eSq5jdZF28S4Lb7w4A3/EFdybc4SFb2/YhMm+CulYLmLA4Tr4VSu0eMWgxM3HVt6u0jECf5BbXzj0qjJ32tEQYJvKvV8H1tCHvB6J+RZhsDr+TcyOCaqxDoR4WKxXYxNRZb3hYTuCnBEDPhn1lROumVaghi9nEIgc17z002zLoyqIptlLfIVw70FXkCLsPUSL1SjPQYtGL8PVncVajeqGogRD/eZSVZ1Zr5tshxh3DQ+JAYNcrHaRHWC4Hg0H6oftYx+JdJD9B/81NYV9jyGxP7zHKFHOELl0IUP5GEXP9I="
)

// toGenerateContentRequest converts a generic [llm.Request] into the wire-format
// sdk.GenerateContentRequest expected by Cloud Code / Antigravity.
func toGenerateContentRequest(req *llm.Request) (sdk.GenerateContentRequest, error) {
	out := sdk.GenerateContentRequest{}
	if req == nil {
		return out, fmt.Errorf("request cannot be nil")
	}
	if sess, ok := extractSession(req); ok && sess.ID != "" {
		out.SessionID = sess.ID
	}

	for _, d := range req.Tools {
		if d.DeferLoading {
			return out, fmt.Errorf("antigravity provider does not support deferred tool loading (tool %q)", d.Name)
		}
	}
	if slices.ContainsFunc(req.Messages, hasToolReferenceBlock) {
		return out, fmt.Errorf("antigravity provider does not support tool reference blocks")
	}
	if slices.ContainsFunc(req.Messages, hasToolDefinitionBlock) {
		return out, fmt.Errorf("antigravity provider does not support inline tool definition blocks")
	}

	// 1. Generation Config
	cfg := &sdk.GenerationConfig{}
	hasConfig := false

	if req.MaxTokens > 0 && !isImageGenerationModel(req.Model) {
		cfg.MaxOutputTokens = int32(req.MaxTokens)
		hasConfig = true
	}
	if req.Temperature != nil {
		cfg.Temperature = req.Temperature
		hasConfig = true
	}
	if req.TopP != nil {
		cfg.TopP = req.TopP
		hasConfig = true
	}
	if req.TopK != nil {
		topK := float32(*req.TopK)
		cfg.TopK = &topK
		hasConfig = true
	}
	if len(req.Stop) > 0 {
		cfg.StopSequences = req.Stop
		hasConfig = true
	}
	if req.ResponseFormat == "json_object" {
		cfg.ResponseMIMEType = "application/json"
		hasConfig = true
	}
	if req.ResponseSchema != nil {
		cfg.ResponseMIMEType = "application/json"
		sanitized, err := sanitizeSchema(req.ResponseSchema)
		if err != nil {
			return out, fmt.Errorf("response schema: %w", err)
		}
		cfg.ResponseSchema = sanitized
		hasConfig = true
	}
	if req.Thinking != nil {
		cfg.ThinkingConfig = &sdk.ThinkingConfig{
			IncludeThoughts: true,
		}
		if req.Thinking.Budget > 0 {
			b := int32(req.Thinking.Budget)
			cfg.ThinkingConfig.ThinkingBudget = &b
		}
		if req.Thinking.Effort != "" {
			cfg.ThinkingConfig.ThinkingLevel = strings.ToUpper(req.Thinking.Effort)
		}
		hasConfig = true
	}
	level, hasLevel, err := extractMediaResolution(req)
	if err != nil {
		return out, err
	}
	if hasLevel {
		cfg.MediaResolution = level
		hasConfig = true
	}
	if imgGen, ok := extractImageGeneration(req); ok {
		cfg.ResponseModalities = mergeResponseModalities(cfg.ResponseModalities, toResponseModalities(imgGen.Modalities, "TEXT", "IMAGE"))
		if imgGen.AspectRatio != "" || imgGen.ImageSize != "" || imgGen.PersonGeneration != "" ||
			imgGen.OutputMIMEType != "" || imgGen.OutputCompressionQuality != nil {
			cfg.ImageConfig = &sdk.ImageConfig{
				AspectRatio:              imgGen.AspectRatio,
				ImageSize:                imgGen.ImageSize,
				PersonGeneration:         imgGen.PersonGeneration,
				OutputMIMEType:           imgGen.OutputMIMEType,
				OutputCompressionQuality: imgGen.OutputCompressionQuality,
			}
		}
		hasConfig = true
	}
	if audioGen, ok := extractAudioGeneration(req); ok {
		cfg.ResponseModalities = mergeResponseModalities(cfg.ResponseModalities, toResponseModalities(audioGen.Modalities, "AUDIO"))
		if speechCfg := toSpeechConfig(audioGen); speechCfg != nil {
			cfg.SpeechConfig = speechCfg
		}
		hasConfig = true
	}
	if hasConfig {
		out.GenerationConfig = cfg
	}

	// 2. Messages & System Instructions
	activeToolTurnIdx := -1
	for i, msg := range req.Messages {
		switch v := msg.(type) {
		case *message.System:
			activeToolTurnIdx = -1
			if v == nil {
				return out, fmt.Errorf("system message at index %d: nil message", i)
			}
			text, err := extractPlainText(v.GetContent(), req.Model, "system")
			if err != nil {
				return out, fmt.Errorf("system message at index %d: %w", i, err)
			}
			if out.SystemInstruction == nil {
				out.SystemInstruction = &sdk.Content{
					Parts: []sdk.Part{{Text: text}},
				}
			} else {
				out.SystemInstruction.Parts[0].Text += "\n" + text
			}

		case *message.User:
			activeToolTurnIdx = -1
			if v == nil {
				return out, fmt.Errorf("user message at index %d: nil message", i)
			}
			parts, err := toUserParts(v.GetContent(), req.Model)
			if err != nil {
				return out, fmt.Errorf("user message at index %d: %w", i, err)
			}
			out.Contents = append(out.Contents, sdk.Content{
				Role:  "user",
				Parts: parts,
			})

		case *message.Assistant:
			activeToolTurnIdx = -1
			if v == nil {
				return out, fmt.Errorf("assistant message at index %d: nil message", i)
			}
			parts, err := toAssistantPartsForModel(v.GetContent(), req.Model)
			if err != nil {
				return out, fmt.Errorf("assistant message at index %d: %w", i, err)
			}
			out.Contents = append(out.Contents, sdk.Content{
				Role:  "model",
				Parts: parts,
			})

		case *message.Tool:
			if v == nil {
				return out, fmt.Errorf("tool message at index %d: nil message", i)
			}
			part, err := toFunctionResponsePart(v, req.Model)
			if err != nil {
				return out, fmt.Errorf("tool message at index %d: %w", i, err)
			}
			// Tool results answering the preceding assistant turn are grouped into a single user turn.
			if activeToolTurnIdx != -1 {
				out.Contents[activeToolTurnIdx].Parts = append(out.Contents[activeToolTurnIdx].Parts, part)
			} else {
				out.Contents = append(out.Contents, sdk.Content{
					Role:  "user",
					Parts: []sdk.Part{part},
				})
				activeToolTurnIdx = len(out.Contents) - 1
			}

		default:
			return out, fmt.Errorf("unsupported message type at index %d: %T", i, msg)
		}
	}

	// 3. Tools
	if len(req.Tools) > 0 {
		t, err := toTools(req.Tools)
		if err != nil {
			return out, fmt.Errorf("convert tools: %w", err)
		}
		out.Tools = []sdk.Tool{t}
	}

	return out, nil
}

func mediaBlockModality(block message.Block) (mod profile.Modality, label string, ok bool) {
	switch block.(type) {
	case *message.ImageBlock:
		return profile.ModalityImage, "image", true
	case *message.AudioBlock:
		return profile.ModalityAudio, "audio", true
	case *message.VideoBlock:
		return profile.ModalityVideo, "video", true
	case *message.DocumentBlock:
		return profile.ModalityPDF, "document", true
	default:
		return "", "", false
	}
}

func extractPlainText(content message.Content, model, role string) (string, error) {
	var sb strings.Builder
	first := true
	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			if !first {
				sb.WriteString("\n")
			}
			sb.WriteString(v.Text)
			first = false
		default:
			if mod, label, ok := mediaBlockModality(block); ok {
				return "", profile.NewUnsupportedModalityError("antigravity", model, mod, fmt.Sprintf("%s messages do not support %s content", role, label))
			}
			return "", fmt.Errorf("unsupported block type in %s content: %T", role, block)
		}
	}
	return sb.String(), nil
}

// isImageGenerationModel reports whether model is a Gemini image generation
// model (Nano Banana). Google documents that these models do not support
// max_output_tokens, so it is omitted for them: it does not cap image tokens
// or billed output, and it can make the request fail or come back incomplete.
func isImageGenerationModel(model string) bool {
	lower := strings.ToLower(model)
	return strings.Contains(lower, "-image") || strings.Contains(lower, "nano-banana")
}

func mediaPart(model string, modality profile.Modality, data []byte, url, mimeType string) (sdk.Part, error) {
	if len(data) > 0 {
		return sdk.Part{
			InlineData: &sdk.Blob{
				Data:     base64.StdEncoding.EncodeToString(data),
				MIMEType: mimeType,
			},
		}, nil
	}
	if url != "" {
		return sdk.Part{
			FileData: &sdk.FileData{
				FileURI:  url,
				MIMEType: mimeType,
			},
		}, nil
	}
	return sdk.Part{}, profile.NewUnsupportedModalityError("antigravity", model, modality, "media block has neither inline data nor URL")
}

func toUserParts(content message.Content, model string) ([]sdk.Part, error) {
	var parts []sdk.Part
	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			parts = append(parts, sdk.Part{Text: v.Text})
		case *message.ImageBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityImage, "nil image block")
			}
			part, err := mediaPart(model, profile.ModalityImage, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.AudioBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityAudio, "nil audio block")
			}
			part, err := mediaPart(model, profile.ModalityAudio, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.VideoBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityVideo, "nil video block")
			}
			if strings.TrimSpace(v.MIMEType) == "" && (len(v.Data) > 0 || v.URL != "") {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityVideo, "video block requires a MIME type (for example \"video/mp4\")")
			}
			part, err := mediaPart(model, profile.ModalityVideo, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			if err := applyVideoMetadata(&part, v); err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.DocumentBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityPDF, "nil document block")
			}
			part, err := mediaPart(model, profile.ModalityPDF, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.ThinkingBlock:
			// Do not send thinking blocks back in user content
		default:
			return nil, fmt.Errorf("unsupported block type in user content: %T", block)
		}
	}
	return parts, nil
}

func toAssistantParts(content message.Content) ([]sdk.Part, error) {
	return toAssistantPartsForModel(content, "")
}

func toAssistantPartsForModel(content message.Content, model string) ([]sdk.Part, error) {
	var parts []sdk.Part
	var firstFCSeen bool
	var pendingSig string

	attachOrHoldSig := func(sig string) {
		if sig == "" {
			return
		}
		if n := len(parts); n > 0 && parts[n-1].FunctionCall == nil && parts[n-1].ThoughtSignature == "" {
			parts[n-1].ThoughtSignature = sig
			return
		}
		pendingSig = sig
	}

	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			sig, _ := v.Extras[ThoughtSignatureKey].(string)
			if v.Text == "" {
				attachOrHoldSig(sig)
				continue
			}
			p := sdk.Part{Text: v.Text}
			if sig != "" {
				p.ThoughtSignature = sig
			} else if pendingSig != "" {
				p.ThoughtSignature = pendingSig
				pendingSig = ""
			}
			parts = append(parts, p)

		case *message.ToolCall:
			if v == nil {
				return nil, fmt.Errorf("nil tool call block in assistant content")
			}
			p := sdk.Part{
				FunctionCall: &sdk.FunctionCall{
					ID:   v.ID,
					Name: v.Name,
					Args: v.Args,
				},
			}
			if sig, ok := v.Extras[ThoughtSignatureKey].(string); ok && sig != "" {
				p.ThoughtSignature = sig
			}
			if p.ThoughtSignature == "" && pendingSig != "" {
				p.ThoughtSignature = pendingSig
				pendingSig = ""
			}
			// For parallel function calls, Gemini only places thoughtSignature on the first
			// functionCall part; calls #2..N intentionally carry no signature.
			if !firstFCSeen && p.ThoughtSignature == "" {
				p.ThoughtSignature = DummyThoughtSignature
			}
			firstFCSeen = true
			parts = append(parts, p)

		case *message.ThinkingBlock:
			if v == nil {
				continue
			}
			sig, _ := v.Extras[ThoughtSignatureKey].(string)
			origin, _ := v.Extras[claudeSignatureModelKey].(string)
			if v.Thinking == "" && (origin == "" || sig == "") {
				attachOrHoldSig(sig)
				continue
			}
			p := sdk.Part{
				Text:    v.Thinking,
				Thought: true,
			}
			if sig != "" {
				p.ThoughtSignature = sig
			}
			parts = append(parts, p)

		case *message.ImageBlock:
			if isClaudeModel(model) {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityImage, "claude assistant messages do not support image content")
			}
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityImage, "nil image block")
			}
			p, err := mediaPart(model, profile.ModalityImage, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			if sig, ok := v.Extras[ThoughtSignatureKey].(string); ok && sig != "" {
				p.ThoughtSignature = sig
			} else if pendingSig != "" {
				p.ThoughtSignature = pendingSig
				pendingSig = ""
			}
			if thought, ok := v.Extras[ThoughtKey].(bool); ok && thought {
				p.Thought = true
			}
			parts = append(parts, p)

		case *message.AudioBlock:
			if isClaudeModel(model) {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityAudio, "claude assistant messages do not support audio content")
			}
			if v == nil {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, profile.ModalityAudio, "nil audio block")
			}
			p, err := mediaPart(model, profile.ModalityAudio, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			if sig, ok := v.Extras[ThoughtSignatureKey].(string); ok && sig != "" {
				p.ThoughtSignature = sig
			} else if pendingSig != "" {
				p.ThoughtSignature = pendingSig
				pendingSig = ""
			}
			if thought, ok := v.Extras[ThoughtKey].(bool); ok && thought {
				p.Thought = true
			}
			parts = append(parts, p)

		default:
			if mod, label, ok := mediaBlockModality(block); ok {
				return nil, profile.NewUnsupportedModalityError("antigravity", model, mod, fmt.Sprintf("assistant messages do not support %s content", label))
			}
			return nil, fmt.Errorf("unsupported block type in assistant content: %T", block)
		}
	}
	return parts, nil
}

// splitToolResultMedia separates the media blocks of a tool result from its
// other blocks and converts them to function response parts.
func splitToolResultMedia(content message.Content, model string) (message.Content, []sdk.FunctionResponsePart, error) {
	var rest message.Content
	var parts []sdk.FunctionResponsePart
	for _, block := range content {
		modality, _, isMedia := mediaBlockModality(block)
		if !isMedia {
			rest = append(rest, block)
			continue
		}
		var data []byte
		var url, mimeType string
		switch v := block.(type) {
		case *message.ImageBlock:
			if v != nil {
				data, url, mimeType = v.Data, v.URL, v.MIMEType
			}
		case *message.AudioBlock:
			if v != nil {
				data, url, mimeType = v.Data, v.URL, v.MIMEType
			}
		case *message.VideoBlock:
			if v != nil {
				if strings.TrimSpace(v.MIMEType) == "" && (len(v.Data) > 0 || v.URL != "") {
					return nil, nil, profile.NewUnsupportedModalityError("antigravity", model, modality, "video block requires a MIME type (for example \"video/mp4\")")
				}
				data, url, mimeType = v.Data, v.URL, v.MIMEType
			}
		case *message.DocumentBlock:
			if v != nil {
				data, url, mimeType = v.Data, v.URL, v.MIMEType
			}
		}
		part, err := mediaPart(model, modality, data, url, mimeType)
		if err != nil {
			return nil, nil, err
		}
		parts = append(parts, sdk.FunctionResponsePart{InlineData: part.InlineData, FileData: part.FileData})
	}
	return rest, parts, nil
}

func toFunctionResponsePart(msg *message.Tool, model string) (sdk.Part, error) {
	response := make(map[string]any)
	textKey := "output"
	if msg.IsError {
		textKey = "error"
	}

	var mediaParts []sdk.FunctionResponsePart
	if len(msg.Content) > 0 {
		textContent := msg.Content
		if !isClaudeModel(model) {
			var err error
			textContent, mediaParts, err = splitToolResultMedia(msg.Content, model)
			if err != nil {
				return sdk.Part{}, err
			}
		}
		text, err := extractPlainText(textContent, model, "tool")
		if err != nil {
			return sdk.Part{}, err
		}
		response[textKey] = text
	} else if text, ok := msg.StructuredContent.(string); ok {
		response[textKey] = text
	} else if msg.StructuredContent != nil {
		data, _ := msg.CanonicalStructuredContent()
		_ = json.Unmarshal(data, &response)
	}

	if msg.IsError && response["error"] == nil {
		response["error"] = "unknown error"
	}

	return sdk.Part{
		FunctionResponse: &sdk.FunctionResponse{
			ID:       msg.ToolCallID,
			Name:     msg.Name,
			Response: response,
			Parts:    mediaParts,
		},
	}, nil
}

func toTools(defs []tool.Definition) (sdk.Tool, error) {
	decls := make([]sdk.FunctionDeclaration, 0, len(defs))
	for _, d := range defs {
		if d.DeferLoading {
			return sdk.Tool{}, fmt.Errorf("antigravity provider does not support deferred tool loading (tool %q)", d.Name)
		}
		decl := sdk.FunctionDeclaration{Name: d.Name, Description: d.Description}
		if d.InputSchema != nil {
			decl.ParametersJSONSchema = d.InputSchema
		}
		decls = append(decls, decl)
	}
	return sdk.Tool{FunctionDeclarations: decls}, nil
}

func prepareToolSchemas(model string, tools []sdk.Tool) error {
	claude := isClaudeModel(model)
	for _, t := range tools {
		for i := range t.FunctionDeclarations {
			d := &t.FunctionDeclarations[i]
			if d.Parameters != nil {
				d.ParametersJSONSchema = nil
				continue
			}
			if claude {
				if d.ParametersJSONSchema == nil {
					d.ParametersJSONSchema = map[string]any{"type": "object", "properties": map[string]any{}}
				}
				continue
			}
			if d.ParametersJSONSchema != nil {
				params, err := sanitizeSchema(d.ParametersJSONSchema)
				if err != nil {
					return fmt.Errorf("tool %q: sanitize input schema: %w", d.Name, err)
				}
				d.Parameters, d.ParametersJSONSchema = params, nil
			}
		}
	}
	return nil
}

// toAssistantChunk converts a stream chunk response into an AssistantChunk.
func toAssistantChunk(resp *sdk.GenerateContentResponse, model string) (message.AssistantChunk, error) {
	var grounding groundingState
	return grounding.toAssistantChunk(resp, model)
}

func (h *groundingHistory) mapPart(part sdk.Part, model string, claude bool, candidate, position int) message.Block {
	if claude {
		return h.claude.block(model, candidate, position, part)
	}
	var extras map[string]any
	if part.ThoughtSignature != "" {
		extras = map[string]any{ThoughtSignatureKey: part.ThoughtSignature}
	}
	return responseBlock(part, extras)
}

func toResponseModalities(modalities []profile.Modality, fallback ...string) []string {
	if len(fallback) == 0 {
		fallback = []string{"TEXT", "IMAGE"}
	}
	if len(modalities) == 0 {
		return slices.Clone(fallback)
	}
	out := make([]string, 0, len(modalities))
	for _, m := range modalities {
		switch m {
		case profile.ModalityText:
			out = append(out, "TEXT")
		case profile.ModalityImage:
			out = append(out, "IMAGE")
		case profile.ModalityAudio:
			out = append(out, "AUDIO")
		default:
			if s := strings.TrimSpace(string(m)); s != "" {
				out = append(out, strings.ToUpper(s))
			}
		}
	}
	if len(out) == 0 {
		return slices.Clone(fallback)
	}
	return out
}

func mergeResponseModalities(existing, incoming []string) []string {
	out := slices.Clone(existing)
	for _, m := range incoming {
		if !slices.Contains(out, m) {
			out = append(out, m)
		}
	}
	return out
}

func toSpeechConfig(audioGen AudioGeneration) *sdk.SpeechConfig {
	var voiceCfg *sdk.VoiceConfig
	if audioGen.Voice != "" {
		voiceCfg = &sdk.VoiceConfig{
			PrebuiltVoiceConfig: &sdk.PrebuiltVoiceConfig{VoiceName: audioGen.Voice},
		}
	}
	var multiSpeakerCfg *sdk.MultiSpeakerVoiceConfig
	if len(audioGen.MultiSpeaker) > 0 {
		speakerConfigs := make([]sdk.SpeakerVoiceConfig, 0, len(audioGen.MultiSpeaker))
		for _, s := range audioGen.MultiSpeaker {
			if s.Speaker == "" && s.Voice == "" {
				continue
			}
			sc := sdk.SpeakerVoiceConfig{Speaker: s.Speaker}
			if s.Voice != "" {
				sc.VoiceConfig = &sdk.VoiceConfig{
					PrebuiltVoiceConfig: &sdk.PrebuiltVoiceConfig{VoiceName: s.Voice},
				}
			}
			speakerConfigs = append(speakerConfigs, sc)
		}
		if len(speakerConfigs) > 0 {
			multiSpeakerCfg = &sdk.MultiSpeakerVoiceConfig{
				SpeakerVoiceConfigs: speakerConfigs,
			}
		}
	}
	if voiceCfg == nil && audioGen.LanguageCode == "" && multiSpeakerCfg == nil {
		return nil
	}
	return &sdk.SpeechConfig{
		VoiceConfig:             voiceCfg,
		LanguageCode:            audioGen.LanguageCode,
		MultiSpeakerVoiceConfig: multiSpeakerCfg,
	}
}

func withThoughtExtra(extras map[string]any, thought bool) map[string]any {
	if !thought {
		return extras
	}
	out := make(map[string]any, len(extras)+1)
	maps.Copy(out, extras)
	out[ThoughtKey] = true
	return out
}

func mediaResponseBlock(mimeType string, data []byte, uri string, extras map[string]any) message.Block {
	lower := strings.ToLower(strings.TrimSpace(mimeType))
	switch {
	case strings.HasPrefix(lower, "image/"):
		return &message.ImageBlock{Data: data, MIMEType: mimeType, URL: uri, Extras: extras}
	case strings.HasPrefix(lower, "audio/"):
		return &message.AudioBlock{Data: data, MIMEType: mimeType, URL: uri, Extras: extras}
	case strings.HasPrefix(lower, "video/"):
		return &message.VideoBlock{Data: data, MIMEType: mimeType, URL: uri, Extras: extras}
	default:
		return &message.DocumentBlock{Data: data, MIMEType: mimeType, URL: uri, Extras: extras}
	}
}

func responseBlock(part sdk.Part, extras map[string]any) message.Block {
	switch {
	case part.FunctionCall != nil:
		call := part.FunctionCall
		return &message.ToolCall{ID: call.ID, Name: call.Name, Args: call.Args, Extras: extras}
	case part.InlineData != nil:
		var data []byte
		if part.InlineData.Data != "" {
			decoded, ok := decodeBase64Any(part.InlineData.Data)
			if !ok {
				return nil
			}
			data = decoded
		}
		if len(data) == 0 && len(extras) == 0 && !part.Thought {
			return nil
		}
		mimeType := part.InlineData.MIMEType
		if mimeType == "" && len(data) > 0 {
			mimeType = http.DetectContentType(data)
		}
		return mediaResponseBlock(mimeType, data, "", withThoughtExtra(extras, part.Thought))
	case part.FileData != nil:
		if part.FileData.FileURI == "" && len(extras) == 0 && !part.Thought {
			return nil
		}
		return mediaResponseBlock(part.FileData.MIMEType, nil, part.FileData.FileURI, withThoughtExtra(extras, part.Thought))
	case part.Thought:
		return &message.ThinkingBlock{Thinking: part.Text, Extras: extras}
	case part.Text != "" || part.ThoughtSignature != "":
		return &message.TextBlock{Text: part.Text, Extras: extras}
	default:
		return nil
	}
}

func (g *groundingState) toAssistantChunk(resp *sdk.GenerateContentResponse, model string) (message.AssistantChunk, error) {
	claude := isClaudeModel(model)
	chunk := message.AssistantChunk{
		Model: model,
	}

	var metadataChanged bool
	for position, cand := range resp.Candidates {
		if cand == nil {
			continue
		}
		index := position
		if cand.Index != nil {
			index = *cand.Index
		}
		history := g.history(index)
		first := len(history.parts)
		if cand.FinishReason != "" {
			chunk.Done = true
			chunk.DoneReason = cand.FinishReason
		}

		if cand.Content != nil {
			for position, part := range cand.Content.Parts {
				block := history.mapPart(part, model, claude, index, position)
				if block == nil {
					history.parts = append(history.parts, groundingPart{block: -1})
					continue
				}
				chunk.Content = append(chunk.Content, block)
				history.parts = append(history.parts, g.record(block, position == 0))
			}
		}
		if claude && cand.FinishReason != "" {
			history.claude.close()
		}
		if len(history.parts) != first {
			history.lastChunk = first
		}
		meta := cand.GroundingMetadata
		if meta == nil {
			continue
		}
		chunk.Content = append(chunk.Content, g.citationUpdates(meta, history)...)
		if history.recordPayload(meta.Raw) {
			metadataChanged = true
		}
	}
	if metadataChanged {
		chunk.Metadata = map[string]any{"grounding_metadata": g.metadataSnapshot()}
	}

	if resp.UsageMetadata != nil {
		chunk.Metrics = &message.TokenMetrics{
			TotalTokens: resp.UsageMetadata.TotalTokenCount,
			Tokens: message.TokenDetails{
				Input:     resp.UsageMetadata.PromptTokenCount,
				Output:    resp.UsageMetadata.CandidatesTokenCount,
				CacheRead: resp.UsageMetadata.CachedContentTokenCount,
				Reasoning: resp.UsageMetadata.ThoughtsTokenCount,
			},
		}
	}

	return chunk, nil
}

// ToCountTokensRequest converts a message.MessageList into a CountTokensRequest.
func ToCountTokensRequest(messages message.MessageList) (sdk.CountTokensRequest, error) {
	var contents []sdk.Content
	for i, msg := range messages {
		switch v := msg.(type) {
		case *message.System:
			if v == nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("system message at index %d: nil message", i)
			}
			text, err := extractPlainText(v.GetContent(), "", "system")
			if err != nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("system message at index %d: %w", i, err)
			}
			if text != "" {
				contents = append(contents, sdk.Content{
					Role:  "system",
					Parts: []sdk.Part{{Text: text}},
				})
			}
		case *message.User:
			if v == nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("user message at index %d: nil message", i)
			}
			parts, err := toUserParts(v.GetContent(), "")
			if err != nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("user message at index %d: %w", i, err)
			}
			contents = append(contents, sdk.Content{
				Role:  "user",
				Parts: parts,
			})
		case *message.Assistant:
			if v == nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("assistant message at index %d: nil message", i)
			}
			parts, err := toAssistantPartsForModel(v.GetContent(), "")
			if err != nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("assistant message at index %d: %w", i, err)
			}
			contents = append(contents, sdk.Content{
				Role:  "model",
				Parts: parts,
			})
		case *message.Tool:
			if v == nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("tool message at index %d: nil message", i)
			}
			part, err := toFunctionResponsePart(v, "")
			if err != nil {
				return sdk.CountTokensRequest{}, fmt.Errorf("tool message at index %d: %w", i, err)
			}
			contents = append(contents, sdk.Content{
				Role:  "user",
				Parts: []sdk.Part{part},
			})
		default:
			return sdk.CountTokensRequest{}, fmt.Errorf("unsupported message type at index %d: %T", i, msg)
		}
	}
	return sdk.CountTokensRequest{Contents: contents}, nil
}

// sanitizeSchema converts a standard JSON Schema (such as from jsonschema.For or an MCP server)
// into Google's strict Schema proto format accepted by Cloud Code and Gemini endpoints.
// Specifically:
//   - Disallowed proto metadata fields ($schema, $defs, definitions, $id, etc.) are stripped.
//   - Multi-type arrays (e.g. ["null", "string"] or ["string", "null"]) are converted into a
//     single type string (e.g. "STRING") with nullable: true.
//   - anyOf branches with {"type": "null"} are collapsed and marked as nullable: true.
func sanitizeSchema(raw any) (map[string]any, error) {
	if raw == nil {
		return nil, nil
	}
	data, err := json.Marshal(raw)
	if err != nil {
		return nil, err
	}
	var m any
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	result, ok := sanitizeNode(m).(map[string]any)
	if !ok {
		return nil, fmt.Errorf("schema must be an object")
	}
	return result, nil
}

func sanitizeNode(v any) any {
	switch node := v.(type) {
	case []any:
		out := make([]any, len(node))
		for i, item := range node {
			out[i] = sanitizeNode(item)
		}
		return out

	case map[string]any:
		out := make(map[string]any, len(node))

		// 1. Remove disallowed schema root/metadata keys that Google's proto rejects
		for k, val := range node {
			switch k {
			case "$schema", "$id", "$defs", "definitions", "$comment", "$anchor", "$dynamicAnchor", "$dynamicRef", "$vocabulary":
				continue
			default:
				out[k] = sanitizeNode(val)
			}
		}

		// 2. Handle `type` if it's a list (e.g. ["null", "string"]) or string
		if rawType, ok := out["type"]; ok {
			switch t := rawType.(type) {
			case []any:
				var nonNullTypes []string
				hasNull := false
				for _, item := range t {
					s := strings.ToLower(fmt.Sprint(item))
					if s == "null" {
						hasNull = true
					} else if s != "" {
						nonNullTypes = append(nonNullTypes, s)
					}
				}
				if hasNull {
					out["nullable"] = true
				}
				if len(nonNullTypes) > 0 {
					out["type"] = toGoogleType(nonNullTypes[0])
				} else {
					out["type"] = "STRING"
					out["nullable"] = true
				}
			case string:
				if strings.ToLower(t) == "null" {
					delete(out, "type")
					out["nullable"] = true
				} else {
					out["type"] = toGoogleType(t)
				}
			}
		}

		// 3. Handle `anyOf`: if any branch is a null branch, extract nullability
		if anyOf, ok := out["anyOf"].([]any); ok {
			var filtered []any
			for _, item := range anyOf {
				if itemMap, ok := item.(map[string]any); ok {
					t, _ := itemMap["type"].(string)
					isOnlyNull := strings.ToLower(t) == "null" || (itemMap["nullable"] == true && len(itemMap) == 1)
					if isOnlyNull {
						out["nullable"] = true
						continue
					}
				}
				filtered = append(filtered, item)
			}
			if len(filtered) == 1 {
				if singleMap, ok := filtered[0].(map[string]any); ok {
					delete(out, "anyOf")
					for k, v := range singleMap {
						if _, exists := out[k]; !exists {
							out[k] = v
						}
					}
				} else {
					out["anyOf"] = filtered
				}
			} else if len(filtered) > 0 {
				out["anyOf"] = filtered
			} else {
				delete(out, "anyOf")
			}
		}

		return out

	default:
		return v
	}
}

func toGoogleType(t string) string {
	switch strings.ToLower(t) {
	case "string":
		return "STRING"
	case "number":
		return "NUMBER"
	case "integer":
		return "INTEGER"
	case "boolean":
		return "BOOLEAN"
	case "array":
		return "ARRAY"
	case "object":
		return "OBJECT"
	default:
		return strings.ToUpper(t)
	}
}

func hasToolReferenceBlock(msg message.Message) bool {
	if msg == nil {
		return false
	}
	return slices.ContainsFunc(msg.GetContent(), blockHasToolReference)
}

func blockHasToolReference(b message.Block) bool {
	switch v := b.(type) {
	case *message.ToolReferenceBlock:
		return true
	case *message.ServerToolResult:
		if slices.ContainsFunc(v.Content, blockHasToolReference) {
			return true
		}
	}
	return false
}

func hasToolDefinitionBlock(msg message.Message) bool {
	if msg == nil {
		return false
	}
	return slices.ContainsFunc(msg.GetContent(), blockHasToolDefinition)
}

func blockHasToolDefinition(b message.Block) bool {
	switch v := b.(type) {
	case *message.ToolDefinitionBlock:
		return true
	case *message.ServerToolResult:
		if slices.ContainsFunc(v.Content, blockHasToolDefinition) {
			return true
		}
	}
	return false
}
