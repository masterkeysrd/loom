package loomgenai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	"google.golang.org/genai"
)

const (
	providerName          = "google-genai"
	ThoughtKey            = "thought"
	ThoughtSignatureKey   = "thought_signature"
	DummyThoughtSignature = "ErQCCrECAdHtim8MtxgeMCRCiNiyoyImxtYAEDzz4NXOr/HSL3rA7rPPvHWZCm+T9VSDYh/mt9lESoH4wQh/ca1zDtWTN6XOL1+S3krYLQeqp47RV/b1eSq5jdZF28S4Lb7w4A3/EFdybc4SFb2/YhMm+CulYLmLA4Tr4VSu0eMWgxM3HVt6u0jECf5BbXzj0qjJ32tEQYJvKvV8H1tCHvB6J+RZhsDr+TcyOCaqxDoR4WKxXYxNRZb3hYTuCnBEDPhn1lROumVaghi9nEIgc17z002zLoyqIptlLfIVw70FXkCLsPUSL1SjPQYtGL8PVncVajeqGogRD/eZSVZ1Zr5tshxh3DQ+JAYNcrHaRHWC4Hg0H6oftYx+JdJD9B/81NYV9jyGxP7zHKFHOELl0IUP5GEXP9I="
)

// toGenerateContentArgs converts a generic [llm.Request] into the arguments
// expected by the Google GenAI GenerateContentStream call: a content slice and a
// config struct. System messages are extracted and placed in SystemInstruction.
func toGenerateContentArgs(req *llm.Request) ([]*genai.Content, *genai.GenerateContentConfig, error) {
	if req == nil {
		return nil, nil, fmt.Errorf("request cannot be nil")
	}
	for _, d := range req.Tools {
		if d.DeferLoading {
			return nil, nil, fmt.Errorf("genai provider does not support deferred tool loading (tool %q)", d.Name)
		}
	}
	if slices.ContainsFunc(req.Messages, hasToolReferenceBlock) {
		return nil, nil, fmt.Errorf("genai provider does not support tool reference blocks")
	}
	if slices.ContainsFunc(req.Messages, hasToolDefinitionBlock) {
		return nil, nil, fmt.Errorf("genai provider does not support inline tool definition blocks")
	}

	config := &genai.GenerateContentConfig{}

	if ext, ok := req.Extensions[ContextCache{}.ExtensionID()]; ok {
		switch cc := ext.(type) {
		case ContextCache:
			config.CachedContent = cc.ID
		case *ContextCache:
			if cc != nil {
				config.CachedContent = cc.ID
			}
		}
	}

	if ext, ok := req.Extensions[CacheControl{}.ExtensionID()]; ok {
		var mode genai.RequestCacheControlMode
		switch cc := ext.(type) {
		case CacheControl:
			mode = cc.Mode
		case *CacheControl:
			if cc != nil {
				mode = cc.Mode
			}
		}
		if mode != "" {
			config.CacheControl = &genai.RequestCacheControl{Mode: mode}
		}
	}

	if ext, ok := req.Extensions[ServiceTier{}.ExtensionID()]; ok {
		var tier genai.ServiceTier
		switch st := ext.(type) {
		case ServiceTier:
			tier = st.Tier
		case *ServiceTier:
			if st != nil {
				tier = st.Tier
			}
		}
		if tier != "" {
			config.ServiceTier = tier
		}
	}

	if ext, ok := req.Extensions[MediaResolutionExtensionID]; ok {
		switch mr := ext.(type) {
		case MediaResolution:
			config.MediaResolution = mr.Level
		case *MediaResolution:
			if mr != nil {
				config.MediaResolution = mr.Level
			}
		}
	}

	if ext, ok := req.Extensions[ImageGenerationExtensionID]; ok {
		var ig *ImageGeneration
		switch v := ext.(type) {
		case ImageGeneration:
			ig = &v
		case *ImageGeneration:
			ig = v
		}
		if ig != nil {
			config.ResponseModalities = mergeResponseModalities(config.ResponseModalities, ig.Modalities, "TEXT", "IMAGE")

			if ig.AspectRatio != "" || ig.ImageSize != "" || ig.PersonGeneration != "" ||
				ig.OutputMIMEType != "" || ig.OutputCompressionQuality != nil {
				imgCfg := &genai.ImageConfig{
					AspectRatio:      ig.AspectRatio,
					ImageSize:        ig.ImageSize,
					PersonGeneration: ig.PersonGeneration,
					OutputMIMEType:   ig.OutputMIMEType,
				}
				if ig.OutputCompressionQuality != nil {
					imgCfg.OutputCompressionQuality = new(*ig.OutputCompressionQuality)
				}
				config.ImageConfig = imgCfg
			}
		}
	}

	if ext, ok := req.Extensions[AudioGenerationExtensionID]; ok {
		var ag *AudioGeneration
		switch v := ext.(type) {
		case AudioGeneration:
			ag = &v
		case *AudioGeneration:
			ag = v
		}
		if ag != nil {
			config.ResponseModalities = mergeResponseModalities(config.ResponseModalities, ag.Modalities, "AUDIO")

			if ag.Voice != "" || len(ag.MultiSpeaker) > 0 || ag.LanguageCode != "" || ag.TextNormalization != "" {
				speechCfg := &genai.SpeechConfig{
					LanguageCode:      ag.LanguageCode,
					TextNormalization: ag.TextNormalization,
				}
				if len(ag.MultiSpeaker) > 0 {
					speakerCfgs := make([]*genai.SpeakerVoiceConfig, 0, len(ag.MultiSpeaker))
					for _, sv := range ag.MultiSpeaker {
						speakerCfgs = append(speakerCfgs, &genai.SpeakerVoiceConfig{
							Speaker: sv.Speaker,
							VoiceConfig: &genai.VoiceConfig{
								PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
									VoiceName: sv.Voice,
								},
							},
						})
					}
					speechCfg.MultiSpeakerVoiceConfig = &genai.MultiSpeakerVoiceConfig{
						SpeakerVoiceConfigs: speakerCfgs,
					}
				} else if ag.Voice != "" {
					speechCfg.VoiceConfig = &genai.VoiceConfig{
						PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
							VoiceName: ag.Voice,
						},
					}
				}
				config.SpeechConfig = speechCfg
			}
		}
	}

	if req.MaxTokens > 0 && !isImageGenerationModel(req.Model) {
		config.MaxOutputTokens = int32(req.MaxTokens)
	}

	if req.Temperature != nil {
		config.Temperature = new(*req.Temperature)
	}

	if req.TopP != nil {
		config.TopP = new(*req.TopP)
	}

	if req.TopK != nil {
		config.TopK = new(float32(*req.TopK))
	}

	if req.PresencePenalty != nil {
		config.PresencePenalty = new(*req.PresencePenalty)
	}

	if req.FrequencyPenalty != nil {
		config.FrequencyPenalty = new(*req.FrequencyPenalty)
	}

	if len(req.Stop) > 0 {
		config.StopSequences = req.Stop
	}

	if req.ResponseFormat == "json_object" {
		config.ResponseMIMEType = "application/json"
	}

	if req.ResponseSchema != nil {
		config.ResponseMIMEType = "application/json"
		config.ResponseJsonSchema = req.ResponseSchema
	}

	if req.Thinking != nil {
		if config.ThinkingConfig == nil {
			config.ThinkingConfig = &genai.ThinkingConfig{}
		}
		if req.Thinking.Enabled {
			config.ThinkingConfig.IncludeThoughts = true
		}
		if req.Thinking.Budget > 0 {
			config.ThinkingConfig.IncludeThoughts = true
			config.ThinkingConfig.ThinkingBudget = new(int32(req.Thinking.Budget))
		}
		if req.Thinking.Effort != "" {
			config.ThinkingConfig.IncludeThoughts = true
			config.ThinkingConfig.ThinkingLevel = genai.ThinkingLevel(strings.ToUpper(strings.TrimSpace(req.Thinking.Effort)))
		}
	}

	var contents []*genai.Content
	var activeToolTurn *genai.Content

	for i, msg := range req.Messages {
		switch v := msg.(type) {
		case *message.System:
			if v == nil {
				return nil, nil, fmt.Errorf("system message at index %d is nil", i)
			}
			activeToolTurn = nil
			// GenAI accepts a single system instruction at the config level.
			// When multiple system messages are present, their text is concatenated.
			text, err := extractSystemText(req.Model, v.Content)
			if err != nil {
				return nil, nil, fmt.Errorf("system message at index %d: %w", i, err)
			}
			if config.SystemInstruction == nil {
				config.SystemInstruction = &genai.Content{
					Parts: []*genai.Part{{Text: text}},
				}
			} else {
				existing := config.SystemInstruction.Parts[0].Text
				config.SystemInstruction.Parts[0].Text = existing + "\n" + text
			}

		case *message.User:
			if v == nil {
				return nil, nil, fmt.Errorf("user message at index %d is nil", i)
			}
			activeToolTurn = nil
			parts, err := toUserParts(v.GetContent())
			if err != nil {
				return nil, nil, fmt.Errorf("user message at index %d: %w", i, err)
			}
			contents = append(contents, &genai.Content{
				Role:  "user",
				Parts: parts,
			})

		case *message.Assistant:
			if v == nil {
				return nil, nil, fmt.Errorf("assistant message at index %d is nil", i)
			}
			activeToolTurn = nil
			parts, err := toModelPartsForModel(req.Model, v.GetContent())
			if err != nil {
				return nil, nil, fmt.Errorf("assistant message at index %d: %w", i, err)
			}
			contents = append(contents, &genai.Content{
				Role:  "model",
				Parts: parts,
			})

		case *message.Tool:
			if v == nil {
				return nil, nil, fmt.Errorf("tool message at index %d is nil", i)
			}
			part, err := toFunctionResponsePart(v)
			if err != nil {
				return nil, nil, fmt.Errorf("tool message at index %d: %w", i, err)
			}
			// Tool results answering the preceding assistant turn are grouped into a single user turn.
			if activeToolTurn != nil {
				activeToolTurn.Parts = append(activeToolTurn.Parts, part)
			} else {
				activeToolTurn = &genai.Content{
					Role:  "user",
					Parts: []*genai.Part{part},
				}
				contents = append(contents, activeToolTurn)
			}

		default:
			return nil, nil, fmt.Errorf("unsupported message type at index %d: %T", i, msg)
		}
	}

	if len(req.Tools) > 0 {
		t, err := toGenaiTools(req.Tools)
		if err != nil {
			return nil, nil, fmt.Errorf("convert tools: %w", err)
		}
		config.Tools = []*genai.Tool{t}
	}

	return contents, config, nil
}

func mergeResponseModalities(existing []string, modalities []profile.Modality, defaults ...string) []string {
	converted := make([]string, 0, len(modalities))
	for _, m := range modalities {
		var s string
		switch m {
		case profile.ModalityText:
			s = "TEXT"
		case profile.ModalityImage:
			s = "IMAGE"
		case profile.ModalityAudio:
			s = "AUDIO"
		default:
			s = strings.ToUpper(strings.TrimSpace(string(m)))
		}
		if s != "" {
			converted = append(converted, s)
		}
	}
	if len(converted) == 0 {
		converted = defaults
	}
	for _, s := range converted {
		if !slices.Contains(existing, s) {
			existing = append(existing, s)
		}
	}
	return existing
}

// isImageGenerationModel reports whether model is a Gemini image generation
// model (Nano Banana). Google documents that these models do not support
// max_output_tokens, so it is omitted for them: it does not cap image tokens
// or billed output, and it can make the request fail or come back incomplete.
func isImageGenerationModel(model string) bool {
	lower := strings.ToLower(model)
	return strings.Contains(lower, "-image") || strings.Contains(lower, "nano-banana")
}

func extractSystemText(model string, content message.Content) (string, error) {
	var sb strings.Builder
	first := true
	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			if !first {
				sb.WriteByte('\n')
			}
			sb.WriteString(v.Text)
			first = false
		case *message.ThinkingBlock:
			// Thinking blocks are not sent to GenAI.
		case *message.ImageBlock:
			return "", profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, "system messages do not support image blocks")
		case *message.AudioBlock:
			return "", profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "system messages do not support audio blocks")
		case *message.VideoBlock:
			return "", profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "system messages do not support video blocks")
		case *message.DocumentBlock:
			return "", profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "system messages do not support document blocks")
		default:
			return "", fmt.Errorf("unsupported content block type in system message: %T", block)
		}
	}
	return sb.String(), nil
}

func mediaBlockToPart(modality profile.Modality, data []byte, url, mimeType string) (*genai.Part, error) {
	if len(data) > 0 {
		return &genai.Part{
			InlineData: &genai.Blob{
				Data:     data,
				MIMEType: mimeType,
			},
		}, nil
	}
	if url != "" {
		// GenAI supports FileData for URIs (typically gs:// or Files API URLs).
		return &genai.Part{
			FileData: &genai.FileData{
				FileURI:  url,
				MIMEType: mimeType,
			},
		}, nil
	}
	return nil, fmt.Errorf("%s block has neither inline data nor URL", modality)
}

func mediaBlockToFunctionResponsePart(modality profile.Modality, data []byte, url, mimeType string) (*genai.FunctionResponsePart, error) {
	if len(data) > 0 {
		return genai.NewFunctionResponsePartFromBytes(data, mimeType), nil
	}
	if url != "" {
		return genai.NewFunctionResponsePartFromURI(url, mimeType), nil
	}
	return nil, fmt.Errorf("%s block has neither inline data nor URL", modality)
}

// toUserParts converts content blocks from a user message into GenAI Part values.
func toUserParts(content message.Content) ([]*genai.Part, error) {
	var parts []*genai.Part
	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			parts = append(parts, &genai.Part{Text: v.Text})
		case *message.ImageBlock:
			if v == nil {
				return nil, fmt.Errorf("image block cannot be nil")
			}
			part, err := mediaBlockToPart(profile.ModalityImage, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.AudioBlock:
			if v == nil {
				return nil, fmt.Errorf("audio block cannot be nil")
			}
			part, err := mediaBlockToPart(profile.ModalityAudio, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.VideoBlock:
			part, err := videoBlockToPart(v)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.DocumentBlock:
			if v == nil {
				return nil, fmt.Errorf("document block cannot be nil")
			}
			part, err := mediaBlockToPart(profile.ModalityPDF, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case *message.ThinkingBlock:
			// Thinking blocks are not sent to GenAI.
		default:
			return nil, fmt.Errorf("unsupported content block type in user message: %T", block)
		}
	}
	return parts, nil
}

// toModelParts converts content blocks from an assistant message into GenAI
// Part values, mapping ToolCall blocks to FunctionCall parts.
func toModelParts(content message.Content) ([]*genai.Part, error) {
	return toModelPartsForModel("", content)
}

func toModelPartsForModel(model string, content message.Content) ([]*genai.Part, error) {
	var parts []*genai.Part
	var firstFCSeen bool
	var pendingSig []byte
	for _, block := range content {
		switch v := block.(type) {
		case *message.TextBlock:
			if v == nil {
				continue
			}
			var sig []byte
			if s, ok := v.Extras[ThoughtSignatureKey].(string); ok && s != "" {
				decodedSig, err := decodeThoughtSignature(s)
				if err != nil {
					return nil, fmt.Errorf("decode thought signature for text block: %w", err)
				}
				sig = decodedSig
			}
			if v.Text == "" {
				if len(sig) > 0 {
					if n := len(parts); n > 0 && parts[n-1].FunctionCall == nil && len(parts[n-1].ThoughtSignature) == 0 {
						parts[n-1].ThoughtSignature = sig
					} else {
						pendingSig = sig
					}
				}
				continue
			}
			parts = append(parts, &genai.Part{
				Text:             v.Text,
				ThoughtSignature: sig,
			})
		case *message.ThinkingBlock:
			if v == nil {
				continue
			}
			var sig []byte
			if s, ok := v.Extras[ThoughtSignatureKey].(string); ok && s != "" {
				decodedSig, err := decodeThoughtSignature(s)
				if err != nil {
					return nil, fmt.Errorf("decode thought signature for thinking block: %w", err)
				}
				sig = decodedSig
			}

			if v.Thinking == "" {
				// A thought part without text is rejected by the API
				// ("Unsupported input part"). Attach its signature to the preceding
				// non-function part if possible, or carry it over to the next part.
				if len(sig) > 0 {
					if n := len(parts); n > 0 && parts[n-1].FunctionCall == nil && len(parts[n-1].ThoughtSignature) == 0 {
						parts[n-1].ThoughtSignature = sig
					} else {
						pendingSig = sig
					}
				}
				continue
			}

			parts = append(parts, &genai.Part{
				Text:             v.Thinking,
				Thought:          true,
				ThoughtSignature: sig,
			})
		case *message.ToolCall:
			if v == nil {
				return nil, fmt.Errorf("tool call block cannot be nil")
			}
			part := &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   v.ID,
					Name: v.Name,
					Args: v.Args,
				},
			}

			if sig, ok := v.Extras[ThoughtSignatureKey].(string); ok {
				decodedSig, err := decodeThoughtSignature(sig)
				if err != nil {
					return nil, fmt.Errorf("decode thought signature for tool call %q: %w", v.ID, err)
				}
				part.ThoughtSignature = decodedSig
			}

			if len(part.ThoughtSignature) == 0 && len(pendingSig) > 0 {
				part.ThoughtSignature = pendingSig
				pendingSig = nil
			}

			if !firstFCSeen && len(part.ThoughtSignature) == 0 {
				decodedDummy, err := decodeThoughtSignature(DummyThoughtSignature)
				if err != nil {
					return nil, fmt.Errorf("decode dummy thought signature: %w", err)
				}
				part.ThoughtSignature = decodedDummy
			}
			firstFCSeen = true

			parts = append(parts, part)
		case *message.ImageBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, "image block cannot be nil")
			}
			part, err := mediaBlockToPart(profile.ModalityImage, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, err.Error())
			}
			if s, ok := v.Extras[ThoughtSignatureKey].(string); ok && s != "" {
				decodedSig, err := decodeThoughtSignature(s)
				if err != nil {
					return nil, fmt.Errorf("decode thought signature for image block: %w", err)
				}
				part.ThoughtSignature = decodedSig
			}
			if thought, ok := v.Extras[ThoughtKey].(bool); ok && thought {
				part.Thought = true
			}
			parts = append(parts, part)
		case *message.AudioBlock:
			if v == nil {
				return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "audio block cannot be nil")
			}
			part, err := mediaBlockToPart(profile.ModalityAudio, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, err.Error())
			}
			if s, ok := v.Extras[ThoughtSignatureKey].(string); ok && s != "" {
				decodedSig, err := decodeThoughtSignature(s)
				if err != nil {
					return nil, fmt.Errorf("decode thought signature for audio block: %w", err)
				}
				part.ThoughtSignature = decodedSig
			}
			if thought, ok := v.Extras[ThoughtKey].(bool); ok && thought {
				part.Thought = true
			}
			parts = append(parts, part)
		case *message.VideoBlock:
			return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "assistant messages do not support video blocks")
		case *message.DocumentBlock:
			return nil, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "assistant messages do not support document blocks")
		default:
			return nil, fmt.Errorf("unsupported content block type in assistant message: %T", block)
		}

		// Attach a signature carried over from an empty thinking block to the
		// text part just appended, if it has none of its own.
		if n := len(parts); n > 0 && len(pendingSig) > 0 {
			if last := parts[n-1]; !last.Thought && last.FunctionCall == nil && len(last.ThoughtSignature) == 0 {
				last.ThoughtSignature = pendingSig
				pendingSig = nil
			}
		}
	}
	if len(pendingSig) > 0 {
		parts = append(parts, &genai.Part{ThoughtSignature: pendingSig})
	}
	return parts, nil
}

// toFunctionResponsePart converts a tool result message into a GenAI
// FunctionResponse Part, including structured content and multimodal parts.
func toFunctionResponsePart(msg *message.Tool) (*genai.Part, error) {
	if msg == nil {
		return nil, fmt.Errorf("tool message cannot be nil")
	}
	response := make(map[string]any)

	// First check if Content is populated. If so, map Content.
	if len(msg.Content) > 0 {
		text := msg.Content.Text()
		if msg.IsError {
			response["error"] = text
		} else {
			response["output"] = text
		}
	} else if msg.StructuredContent != nil {
		// Fall back to StructuredContent if Content is not populated
		data, _ := msg.CanonicalStructuredContent()
		_ = json.Unmarshal(data, &response)
	}

	// Ensure error key is set if IsError is true but missing from structured content
	if msg.IsError && response["error"] == nil {
		if text := msg.Content.Text(); text != "" {
			response["error"] = text
		} else {
			response["error"] = "unknown error"
		}
	}

	fr := &genai.FunctionResponse{
		ID:       msg.ToolCallID,
		Name:     msg.Name,
		Response: response,
	}

	// Comprehensive multimodal support for all types
	for _, block := range msg.Content {
		switch v := block.(type) {
		case *message.TextBlock, *message.ThinkingBlock:
			// TextBlock is already mapped via msg.Content.Text(); ThinkingBlock is ignored.
		case *message.ImageBlock:
			if v == nil {
				return nil, fmt.Errorf("image block cannot be nil")
			}
			part, err := mediaBlockToFunctionResponsePart(profile.ModalityImage, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			fr.Parts = append(fr.Parts, part)
		case *message.AudioBlock:
			if v == nil {
				return nil, fmt.Errorf("audio block cannot be nil")
			}
			part, err := mediaBlockToFunctionResponsePart(profile.ModalityAudio, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			fr.Parts = append(fr.Parts, part)
		case *message.VideoBlock:
			if err := validateVideoBlock(v); err != nil {
				return nil, err
			}
			part, err := mediaBlockToFunctionResponsePart(profile.ModalityVideo, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			fr.Parts = append(fr.Parts, part)
		case *message.DocumentBlock:
			if v == nil {
				return nil, fmt.Errorf("document block cannot be nil")
			}
			part, err := mediaBlockToFunctionResponsePart(profile.ModalityPDF, v.Data, v.URL, v.MIMEType)
			if err != nil {
				return nil, err
			}
			fr.Parts = append(fr.Parts, part)
		default:
			return nil, fmt.Errorf("unsupported content block type in tool message: %T", block)
		}
	}

	return &genai.Part{FunctionResponse: fr}, nil
}

// toGenaiTools converts a slice of [tool.Definition] values into a single
// [genai.Tool] containing one FunctionDeclaration per tool.
func toGenaiTools(defs []tool.Definition) (*genai.Tool, error) {
	decls := make([]*genai.FunctionDeclaration, 0, len(defs))
	for _, d := range defs {
		if d.DeferLoading {
			return nil, fmt.Errorf("genai provider does not support deferred tool loading (tool %q)", d.Name)
		}
		schema, err := toGenaiSchema(d.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("tool %q: convert schema: %w", d.Name, err)
		}
		decls = append(decls, &genai.FunctionDeclaration{
			Name:        d.Name,
			Description: d.Description,
			Parameters:  schema,
		})
	}
	return &genai.Tool{FunctionDeclarations: decls}, nil
}

func toGenaiSchema(schema *jsonschema.Schema) (*genai.Schema, error) {
	if schema == nil {
		return nil, nil
	}

	return &genai.Schema{
		Type:        genai.Type(schema.Type),
		Properties:  toGenaiSchemaMap(schema.Properties),
		Required:    schema.Required,
		Description: schema.Description,
	}, nil
}

func toGenaiSchemaMap(props map[string]*jsonschema.Schema) map[string]*genai.Schema {
	if props == nil {
		return nil
	}

	result := make(map[string]*genai.Schema, len(props))
	for k, v := range props {
		schema, err := toGenaiSchema(v)
		if err != nil {
			return nil
		}
		result[k] = schema
	}
	return result
}

// toAssistantChunk converts a [genai.GenerateContentResponse] into an
// [message.AssistantChunk], mapping text and function call parts and populating
// token metrics when usage metadata is available.
func toAssistantChunk(resp *genai.GenerateContentResponse) (message.AssistantChunk, error) {
	var state citationState
	chunk, err := state.chunk(resp)
	if err == nil {
		state.finish(&chunk)
	}
	return chunk, err
}

func responseBlock(part *genai.Part) message.Block {
	if part == nil {
		return nil
	}
	var extras map[string]any
	if len(part.ThoughtSignature) > 0 {
		extras = map[string]any{ThoughtSignatureKey: encodeThoughtSignature(part.ThoughtSignature)}
	}
	switch {
	case part.FunctionCall != nil:
		call := part.FunctionCall
		return &message.ToolCall{ID: call.ID, Name: call.Name, Args: call.Args, Extras: extras}
	case part.InlineData != nil:
		data := slices.Clone(part.InlineData.Data)
		mimeType := part.InlineData.MIMEType
		if mimeType == "" && len(data) > 0 {
			mimeType = http.DetectContentType(data)
		}
		if part.Thought {
			if extras == nil {
				extras = make(map[string]any, 1)
			}
			extras[ThoughtKey] = true
		}
		return mediaResponseBlock(data, "", mimeType, extras)
	case part.FileData != nil:
		if part.Thought {
			if extras == nil {
				extras = make(map[string]any, 1)
			}
			extras[ThoughtKey] = true
		}
		return mediaResponseBlock(nil, part.FileData.FileURI, part.FileData.MIMEType, extras)
	case part.Text == "" && extras == nil:
		return nil
	case part.Thought:
		return &message.ThinkingBlock{Thinking: part.Text, Extras: extras}
	default:
		return &message.TextBlock{Text: part.Text, Extras: extras}
	}
}

func mediaResponseBlock(data []byte, url, mimeType string, extras map[string]any) message.Block {
	lower := strings.ToLower(strings.TrimSpace(mimeType))
	switch {
	case strings.HasPrefix(lower, "image/"):
		return &message.ImageBlock{Data: data, URL: url, MIMEType: mimeType, Extras: extras}
	case strings.HasPrefix(lower, "audio/"):
		return &message.AudioBlock{Data: data, URL: url, MIMEType: mimeType, Extras: extras}
	case strings.HasPrefix(lower, "video/"):
		return &message.VideoBlock{Data: data, URL: url, MIMEType: mimeType, Extras: extras}
	default:
		return &message.DocumentBlock{Data: data, URL: url, MIMEType: mimeType, Extras: extras}
	}
}

func (s *citationState) chunk(resp *genai.GenerateContentResponse) (message.AssistantChunk, error) {
	var chunk message.AssistantChunk
	var finishReasons []string
	var finishMessages []string
	for _, candidate := range resp.Candidates {
		if candidate == nil {
			continue
		}
		if candidate.FinishReason != "" {
			finishReasons = append(finishReasons, string(candidate.FinishReason))
		}
		if candidate.FinishMessage != "" {
			finishMessages = append(finishMessages, candidate.FinishMessage)
		}
		if err := s.addCandidate(&chunk, candidate); err != nil {
			return message.AssistantChunk{}, err
		}
	}
	chunk.Done = len(finishReasons) > 0
	chunk.DoneReason = strings.Join(finishReasons, ",")

	if len(finishMessages) > 0 {
		if chunk.Metadata == nil {
			chunk.Metadata = make(map[string]any)
		}
		chunk.Metadata["finish_message"] = strings.Join(finishMessages, "\n")
	}

	if resp.UsageMetadata != nil {
		chunk.Metrics = &message.TokenMetrics{
			TotalTokens: int(resp.UsageMetadata.TotalTokenCount),
			Tokens: message.TokenDetails{
				Input:     int(resp.UsageMetadata.PromptTokenCount),
				Output:    int(resp.UsageMetadata.CandidatesTokenCount),
				CacheRead: int(resp.UsageMetadata.CachedContentTokenCount),
				Reasoning: int(resp.UsageMetadata.ThoughtsTokenCount),
			},
		}
		if resp.UsageMetadata.ServiceTier != "" {
			if chunk.Metadata == nil {
				chunk.Metadata = make(map[string]any)
			}
			chunk.Metadata["service_tier"] = string(resp.UsageMetadata.ServiceTier)
		}
	}

	return chunk, nil
}

// Convert the thought signature into a base64-encoded string that can be
// safely transmitted in the extras map of a ToolCall.
func encodeThoughtSignature(signature []byte) string {
	return base64.StdEncoding.EncodeToString(signature)
}

func decodeThoughtSignature(encoded string) ([]byte, error) {
	decodedBytes, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return nil, fmt.Errorf("decode thought signature: %w", err)
	}
	return decodedBytes, nil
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
