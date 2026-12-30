package loomanthropic

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
)

// toMessageNewParams translates a generic [llm.Request] into an Anthropic-specific request.
func toMessageNewParams(request *llm.Request) (anthropic.MessageNewParams, error) {
	if request == nil {
		return anthropic.MessageNewParams{}, fmt.Errorf("request is nil")
	}

	anthropicReq := anthropic.MessageNewParams{
		Model:     anthropic.Model(request.Model),
		Messages:  make([]anthropic.MessageParam, 0, len(request.Messages)),
		MaxTokens: int64(request.MaxTokens),
	}

	if request.Temperature != nil {
		anthropicReq.Temperature = anthropic.Float(float64(*request.Temperature))
	}

	if request.TopP != nil {
		anthropicReq.TopP = anthropic.Float(float64(*request.TopP))
	}

	if request.TopK != nil {
		anthropicReq.TopK = anthropic.Int(int64(*request.TopK))
	}

	if len(request.Stop) > 0 {
		anthropicReq.StopSequences = request.Stop
	}

	if request.Thinking != nil {
		if request.Thinking.Budget > 0 || request.Thinking.Adaptive {
			if request.Thinking.Adaptive {
				anthropicReq.Thinking = anthropic.ThinkingConfigParamUnion{
					OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{},
				}
			} else {
				anthropicReq.Thinking = anthropic.ThinkingConfigParamOfEnabled(int64(request.Thinking.Budget))
			}
		}

		if request.Thinking.Effort != "" {
			anthropicReq.OutputConfig = anthropic.OutputConfigParam{
				Effort: anthropic.OutputConfigEffort(request.Thinking.Effort),
			}
		}
	}

	var cacheHeader bool
	var cacheAuto bool
	if ext, ok := request.Extensions[PromptCaching{}.ExtensionID()]; ok {
		if pc, ok := ext.(PromptCaching); ok {
			cacheHeader = pc.CacheHeader
			cacheAuto = pc.Auto
		}
	}

	var toolSearch *ToolSearch
	if ext, ok := request.Extensions[ToolSearch{}.ExtensionID()]; ok {
		if ts, ok := ext.(ToolSearch); ok {
			toolSearch = &ts
		} else if ts, ok := ext.(*ToolSearch); ok {
			toolSearch = ts
		}
	}

	supportsToolSearch := modelSupportsToolSearch(request.Model)
	if !supportsToolSearch {
		if toolSearch != nil {
			return anthropic.MessageNewParams{}, fmt.Errorf("model %q does not support server-side tool search", request.Model)
		}
		for _, tool := range request.Tools {
			if tool.DeferLoading {
				return anthropic.MessageNewParams{}, fmt.Errorf("model %q does not support deferred tool loading (tool %q)", request.Model, tool.Name)
			}
		}
		if slices.ContainsFunc(request.Messages, hasToolReferenceBlock) {
			return anthropic.MessageNewParams{}, fmt.Errorf("model %q does not support tool reference blocks", request.Model)
		}
	}

	if hasMidConversationToolAddition(request) && !modelSupportsInlineTools(request.Model) {
		return anthropic.MessageNewParams{}, fmt.Errorf("model %q does not support mid-conversation inline tool additions", request.Model)
	}

	var pendingToolCallIDs []string
	flushPending := func() {
		for _, id := range pendingToolCallIDs {
			anthropicReq.Messages = append(anthropicReq.Messages, anthropic.NewUserMessage(
				anthropic.NewToolResultBlock(id, "", false),
			))
		}
		pendingToolCallIDs = nil
	}

	for _, msg := range request.Messages {
		if msg == nil {
			continue
		}

		var cache bool
		if ext, ok := msg.GetExtensions()[MetadataCache]; ok {
			if mc, ok := ext.(*MessageCache); ok {
				cache = mc.Enabled
			}
		}

		switch msg := msg.(type) {
		case *message.System:
			if len(anthropicReq.Messages) == 0 && !hasToolAdditionBlock(msg.Content) {
				sysBlocks, err := toTextBlocksParams(request.Model, msg.Content, false)
				if err != nil {
					return anthropic.MessageNewParams{}, err
				}
				anthropicReq.System = append(anthropicReq.System, sysBlocks...)
			} else {
				for _, b := range msg.Content {
					if err := unsupportedSystemModalityError(request.Model, b); err != nil {
						return anthropic.MessageNewParams{}, err
					}
				}
				flushPending()
				content, err := toContentBlocksParams(request.Model, msg, cache)
				if err != nil {
					return anthropic.MessageNewParams{}, err
				}
				anthropicReq.Messages = append(anthropicReq.Messages, anthropic.MessageParam{
					Role:    anthropic.MessageParamRoleSystem,
					Content: content,
				})
			}
		case *message.Assistant:
			flushPending()
			content, err := toContentBlocksParams(request.Model, msg, cache)
			if err != nil {
				return anthropic.MessageNewParams{}, err
			}
			anthropicReq.Messages = append(anthropicReq.Messages, anthropic.NewAssistantMessage(
				content...,
			))

			for _, block := range msg.ToolCalls() {
				pendingToolCallIDs = append(pendingToolCallIDs, block.ID)
			}
		case *message.User:
			flushPending()
			content, err := toContentBlocksParams(request.Model, msg, cache)
			if err != nil {
				return anthropic.MessageNewParams{}, err
			}
			anthropicReq.Messages = append(anthropicReq.Messages, anthropic.NewUserMessage(
				content...,
			))
		case *message.Tool:
			foundIdx := -1
			for i, id := range pendingToolCallIDs {
				if id == msg.ToolCallID {
					foundIdx = i
					break
				}
			}
			if foundIdx != -1 {
				pendingToolCallIDs = append(pendingToolCallIDs[:foundIdx], pendingToolCallIDs[foundIdx+1:]...)
			}

			// Consistently use ToolResultBlockParam for all tool outputs.
			var contentBlocks []anthropic.ToolResultBlockParamContentUnion
			if len(msg.Content) > 0 {
				var err error
				contentBlocks, err = toToolResultContent(request.Model, msg.Content)
				if err != nil {
					return anthropic.MessageNewParams{}, err
				}
			} else if msg.StructuredContent != nil {
				data, _ := msg.CanonicalStructuredContent()
				contentBlocks = []anthropic.ToolResultBlockParamContentUnion{
					{
						OfText: &anthropic.TextBlockParam{
							Text: string(data),
						},
					},
				}
			}
			trbp := &anthropic.ToolResultBlockParam{
				ToolUseID: msg.ToolCallID,
				Content:   contentBlocks,
				IsError:   anthropic.Bool(msg.IsError),
			}

			var toolDefBlocks []*message.ToolDefinitionBlock
			for _, b := range msg.Content {
				if tdb, ok := b.(*message.ToolDefinitionBlock); ok {
					toolDefBlocks = append(toolDefBlocks, tdb)
				}
			}

			msgContent := []anthropic.ContentBlockParamUnion{
				{
					OfToolResult: trbp,
				},
			}

			if cache && len(toolDefBlocks) == 0 {
				trbp.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}

			for j, tdb := range toolDefBlocks {
				isLast := cache && (j == len(toolDefBlocks)-1)
				additionBlock := toolDefinitionToAdditionParam(tdb, isLast)
				msgContent = append(msgContent, additionBlock)
			}

			anthropicReq.Messages = append(anthropicReq.Messages, anthropic.MessageParam{
				Role:    anthropic.MessageParamRoleUser,
				Content: msgContent,
			})
		}
	}

	flushPending()

	if cacheHeader && len(anthropicReq.System) > 0 {
		anthropicReq.System[len(anthropicReq.System)-1].CacheControl = anthropic.NewCacheControlEphemeralParam()
	}

	if cacheAuto {
		anthropicReq.CacheControl = anthropic.NewCacheControlEphemeralParam()
	}

	inlineToolNames := make(map[string]bool)
	for _, msg := range request.Messages {
		for _, b := range msg.GetContent() {
			if tdb, ok := b.(*message.ToolDefinitionBlock); ok {
				inlineToolNames[tdb.Name] = true
			}
		}
	}

	var filteredTools []tool.Definition
	for _, tool := range request.Tools {
		if !inlineToolNames[tool.Name] {
			filteredTools = append(filteredTools, tool)
		}
	}

	lastNonDeferredIdx := -1
	if toolSearch == nil && cacheHeader {
		for i, v := range slices.Backward(filteredTools) {
			if !v.DeferLoading {
				lastNonDeferredIdx = i
				break
			}
		}
	}

	if len(filteredTools) > 0 {
		anthropicReq.Tools = make([]anthropic.ToolUnionParam, 0, len(filteredTools))
		for i, tool := range filteredTools {
			cache := i == lastNonDeferredIdx
			toolParam, err := toToolParam(tool, cache)
			if err != nil {
				return anthropic.MessageNewParams{}, fmt.Errorf("failed to convert tool definition: %w", err)
			}

			anthropicReq.Tools = append(anthropicReq.Tools, anthropic.ToolUnionParam{
				OfTool: &toolParam,
			})
		}
	}

	if toolSearch != nil {
		if anthropicReq.Tools == nil {
			anthropicReq.Tools = make([]anthropic.ToolUnionParam, 0, 1)
		}
		if toolSearch.Strategy == ToolSearchRegex {
			tsTool := anthropic.ToolUnionParamOfToolSearchToolRegex20251119(anthropic.ToolSearchToolRegex20251119TypeToolSearchToolRegex20251119)
			if cacheHeader {
				tsTool.OfToolSearchToolRegex20251119.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			anthropicReq.Tools = append(anthropicReq.Tools, tsTool)
		} else {
			tsTool := anthropic.ToolUnionParamOfToolSearchToolBm25_20251119(anthropic.ToolSearchToolBm25_20251119TypeToolSearchToolBm25_20251119)
			if cacheHeader {
				tsTool.OfToolSearchToolBm25_20251119.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			anthropicReq.Tools = append(anthropicReq.Tools, tsTool)
		}
	}

	return anthropicReq, nil
}

func toTextBlocksParams(model string, content message.Content, cache bool) ([]anthropic.TextBlockParam, error) {
	blocks := make([]anthropic.TextBlockParam, 0, len(content))
	for i, block := range content {
		switch block := block.(type) {
		case *message.TextBlock:
			if block == nil {
				continue
			}
			param := anthropic.TextBlockParam{
				Text: block.Text,
			}
			if cache && i == len(content)-1 {
				param.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			blocks = append(blocks, param)
		case *message.ImageBlock, *message.AudioBlock, *message.VideoBlock, *message.DocumentBlock:
			return nil, unsupportedSystemModalityError(model, block)
		}
	}

	return blocks, nil
}

func unsupportedSystemModalityError(model string, block message.Block) error {
	var mod profile.Modality
	switch block.(type) {
	case *message.ImageBlock:
		mod = profile.ModalityImage
	case *message.AudioBlock:
		mod = profile.ModalityAudio
	case *message.VideoBlock:
		mod = profile.ModalityVideo
	case *message.DocumentBlock:
		mod = profile.ModalityPDF
	default:
		return nil
	}
	return profile.NewUnsupportedModalityError("anthropic", model, mod, "system prompt only supports text blocks")
}

func toContentBlocksParams(
	model string,
	msg message.Message,
	cache bool,
) ([]anthropic.ContentBlockParamUnion, error) {
	content := msg.GetContent()
	blocks := make([]anthropic.ContentBlockParamUnion, 0, len(content))
	for i, block := range content {
		isLast := cache && i == len(content)-1
		var b anthropic.ContentBlockParamUnion
		var set bool
		switch block := block.(type) {
		case *message.ThinkingBlock:
			if msg.Role() != message.RoleAssistant || block == nil {
				continue
			}
			signature, _ := block.Extras[thinkingSignatureKey].(string)
			if signature == "" {
				continue
			}
			b = anthropic.NewThinkingBlock(signature, block.Thinking)
			set = true
		case *message.TextBlock:
			if block == nil {
				continue
			}
			tb := anthropic.TextBlockParam{
				Text: block.Text,
			}
			if isLast {
				tb.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			b = anthropic.ContentBlockParamUnion{
				OfText: &tb,
			}
			set = true
		case *message.ImageBlock:
			ib, err := toImageBlockParam(model, block, isLast)
			if err != nil {
				return nil, err
			}
			b = anthropic.ContentBlockParamUnion{
				OfImage: &ib,
			}
			set = true
		case *message.DocumentBlock:
			db, err := toDocumentBlockParam(model, block, isLast)
			if err != nil {
				return nil, err
			}
			b = anthropic.ContentBlockParamUnion{
				OfDocument: &db,
			}
			set = true
		case *message.AudioBlock:
			return nil, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityAudio, "anthropic does not support audio input")
		case *message.VideoBlock:
			return nil, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityVideo, "anthropic does not support video input")
		case *message.ToolCall:
			if block.Args == nil {
				block.Args = make(map[string]any)
			}
			tub := anthropic.ToolUseBlockParam{
				ID:    block.ID,
				Input: block.Args,
				Name:  block.Name,
			}
			if cache && i == len(content)-1 {
				tub.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			b = anthropic.ContentBlockParamUnion{
				OfToolUse: &tub,
			}
			set = true
		case *message.ToolReferenceBlock:
			addition := anthropic.BetaRequestToolAdditionBlockParam{
				Tool: anthropic.BetaRequestToolAdditionBlockToolUnionParam{
					OfToolReference: &anthropic.BetaToolChangeToolReferenceParam{
						Name: block.ToolName,
					},
				},
			}
			if cache && i == len(content)-1 {
				addition.CacheControl = anthropic.NewBetaCacheControlEphemeralParam()
			}
			b = param.Override[anthropic.ContentBlockParamUnion](addition)
			set = true
		case *message.ToolDefinitionBlock:
			b = toolDefinitionToAdditionParam(block, cache && i == len(content)-1)
			set = true
		case *message.ServerToolCall:
			args := block.Args
			if args == nil {
				args = make(map[string]any)
			}
			stub := anthropic.ServerToolUseBlockParam{
				ID:    block.ID,
				Input: args,
				Name:  anthropic.ServerToolUseBlockParamName(block.Name),
			}
			if cache && i == len(content)-1 {
				stub.CacheControl = anthropic.NewCacheControlEphemeralParam()
			}
			b = anthropic.ContentBlockParamUnion{
				OfServerToolUse: &stub,
			}
			set = true
		case *message.ServerToolResult:
			if block.IsError {
				errorCode := anthropic.ToolSearchToolResultErrorCodeUnavailable
				if block.Extras != nil {
					if ec, ok := block.Extras["error_code"].(string); ok && ec != "" {
						errorCode = anthropic.ToolSearchToolResultErrorCode(ec)
					}
				}
				errText := block.Content.Text()
				if errText == "" {
					if s, ok := block.Output.(string); ok {
						errText = s
					}
				}
				errParam := anthropic.ToolSearchToolResultErrorParam{
					ErrorCode: errorCode,
				}
				if errText != "" {
					errParam.ErrorMessage = anthropic.String(errText)
				}
				trbp := anthropic.ToolSearchToolResultBlockParam{
					ToolUseID: block.ToolCallID,
					Content: anthropic.ToolSearchToolResultBlockParamContentUnion{
						OfRequestToolSearchToolResultError: &errParam,
					},
				}
				if cache && i == len(content)-1 {
					trbp.CacheControl = anthropic.NewCacheControlEphemeralParam()
				}
				b = anthropic.ContentBlockParamUnion{
					OfToolSearchToolResult: &trbp,
				}
			} else {
				var refs []anthropic.ToolReferenceBlockParam
				for _, c := range block.Content {
					if tr, ok := c.(*message.ToolReferenceBlock); ok {
						refs = append(refs, anthropic.ToolReferenceBlockParam{
							ToolName: tr.ToolName,
						})
					}
				}
				resParam := anthropic.ToolSearchToolSearchResultBlockParam{
					ToolReferences: refs,
				}
				trbp := anthropic.ToolSearchToolResultBlockParam{
					ToolUseID: block.ToolCallID,
					Content: anthropic.ToolSearchToolResultBlockParamContentUnion{
						OfRequestToolSearchToolSearchResultBlock: &resParam,
					},
				}
				if cache && i == len(content)-1 {
					trbp.CacheControl = anthropic.NewCacheControlEphemeralParam()
				}
				b = anthropic.ContentBlockParamUnion{
					OfToolSearchToolResult: &trbp,
				}
			}
			set = true
		}

		if set {
			blocks = append(blocks, b)
		}
	}

	return blocks, nil
}

func toolDefinitionToAdditionParam(block *message.ToolDefinitionBlock, cache bool) anthropic.ContentBlockParamUnion {
	jsonSchema, err := json.Marshal(block.InputSchema)
	var anthropicSchema anthropic.BetaToolInputSchemaParam
	if err == nil {
		_ = json.Unmarshal(jsonSchema, &anthropicSchema)
	}
	betaToolParam := anthropic.BetaToolParam{
		Name:        block.Name,
		Description: anthropic.String(block.Description),
		InputSchema: anthropicSchema,
	}
	addition := anthropic.BetaRequestToolAdditionBlockParam{
		Tool: anthropic.BetaRequestToolAdditionBlockToolUnionParam{
			OfToolDefinition: &anthropic.BetaToolChangeToolDefinitionParam{
				Definition: anthropic.BetaToolUnionParam{
					OfTool: &betaToolParam,
				},
			},
		},
	}
	if cache {
		addition.CacheControl = anthropic.NewBetaCacheControlEphemeralParam()
	}
	return param.Override[anthropic.ContentBlockParamUnion](addition)
}

func toToolParam(def tool.Definition, cache bool) (anthropic.ToolParam, error) {
	jsonSchema, err := json.Marshal(def.InputSchema)
	if err != nil {
		return anthropic.ToolParam{}, err
	}

	var anthropicSchema anthropic.ToolInputSchemaParam
	if err := json.Unmarshal(jsonSchema, &anthropicSchema); err != nil {
		return anthropic.ToolParam{}, err
	}

	param := anthropic.ToolParam{
		Name:        def.Name,
		Description: anthropic.String(def.Description),
		InputSchema: anthropicSchema,
	}

	if def.DeferLoading {
		param.DeferLoading = anthropic.Bool(true)
	}

	if cache && !def.DeferLoading {
		param.CacheControl = anthropic.NewCacheControlEphemeralParam()
	}

	return param, nil
}

const thinkingSignatureKey = "anthropic.signature"

func thinkingBlock(index int64, text, signature string) *message.ThinkingBlock {
	block := &message.ThinkingBlock{
		ID:       fmt.Sprintf("anthropic:%d", index),
		Thinking: text,
	}
	if signature != "" {
		block.Extras = map[string]any{thinkingSignatureKey: signature}
	}
	return block
}

func toAssistantChunk(event anthropic.MessageStreamEventUnion) (message.AssistantChunk, error) {
	chunk := message.AssistantChunk{}
	switch e := event.AsAny().(type) {
	case anthropic.MessageStartEvent:
		chunk.ID = e.Message.ID
	case anthropic.ContentBlockDeltaEvent:
		switch delta := e.Delta.AsAny().(type) {
		case anthropic.TextDelta:
			chunk.Content = append(chunk.Content, &message.TextBlock{
				Text: delta.Text,
			})
		case anthropic.ThinkingDelta:
			chunk.Content = append(chunk.Content, thinkingBlock(e.Index, delta.Thinking, ""))
		case anthropic.SignatureDelta:
			chunk.Content = append(chunk.Content, thinkingBlock(e.Index, "", delta.Signature))
		case anthropic.InputJSONDelta:
		default:
			return message.AssistantChunk{}, fmt.Errorf("unsupported content block delta type: %q", e.Delta.Type)
		}
	case anthropic.MessageDeltaEvent:
		inputTokens := int(e.Usage.InputTokens)
		outputTokens := int(e.Usage.OutputTokens)
		cacheRead := int(e.Usage.CacheReadInputTokens)
		cacheWrite := int(e.Usage.CacheCreationInputTokens)

		chunk.Metrics = &message.TokenMetrics{
			TotalTokens: inputTokens + outputTokens + cacheRead + cacheWrite,
			Tokens: message.TokenDetails{
				// Anthropic input_tokens excludes cache tokens; add them back so
				// Input is the total prompt size (cache tokens are a subset).
				Input:      inputTokens + cacheRead + cacheWrite,
				Output:     outputTokens,
				CacheRead:  cacheRead,
				CacheWrite: cacheWrite,
				Reasoning:  int(e.Usage.OutputTokensDetails.ThinkingTokens),
			},
		}
	case anthropic.ContentBlockStartEvent, anthropic.ContentBlockStopEvent, anthropic.MessageStopEvent:
	default:
		return message.AssistantChunk{}, fmt.Errorf("unsupported event type: %T", e)
	}

	return chunk, nil
}

func toImageBlockParam(model string, block *message.ImageBlock, cache bool) (anthropic.ImageBlockParam, error) {
	if block == nil {
		return anthropic.ImageBlockParam{}, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityImage, "image block is nil")
	}

	var source anthropic.ImageBlockParamSourceUnion
	switch {
	case len(block.Data) > 0:
		mimeType := block.MIMEType
		if mimeType == "" {
			mimeType = "image/jpeg"
		}
		source = anthropic.ImageBlockParamSourceUnion{
			OfBase64: &anthropic.Base64ImageSourceParam{
				Data:      base64.StdEncoding.EncodeToString(block.Data),
				MediaType: anthropic.Base64ImageSourceMediaType(mimeType),
			},
		}
	case strings.TrimSpace(block.URL) != "":
		source = anthropic.ImageBlockParamSourceUnion{
			OfURL: &anthropic.URLImageSourceParam{
				URL: block.URL,
			},
		}
	default:
		return anthropic.ImageBlockParam{}, profile.NewUnsupportedModalityError(
			"anthropic",
			model,
			profile.ModalityImage,
			"image block has neither data nor url",
		)
	}

	ib := anthropic.ImageBlockParam{
		Source: source,
	}
	if cache {
		ib.CacheControl = anthropic.NewCacheControlEphemeralParam()
	}
	return ib, nil
}

func toDocumentBlockParam(model string, block *message.DocumentBlock, cache bool) (anthropic.DocumentBlockParam, error) {
	if block == nil {
		return anthropic.DocumentBlockParam{}, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityPDF, "document block is nil")
	}

	mime := normalizeMIME(block.MIMEType)
	var source anthropic.DocumentBlockParamSourceUnion

	switch {
	case len(block.Data) > 0:
		switch mime {
		case "", "application/pdf":
			source = anthropic.DocumentBlockParamSourceUnion{
				OfBase64: &anthropic.Base64PDFSourceParam{
					Data: base64.StdEncoding.EncodeToString(block.Data),
				},
			}
		case "text/plain":
			source = anthropic.DocumentBlockParamSourceUnion{
				OfText: &anthropic.PlainTextSourceParam{
					Data: string(block.Data),
				},
			}
		default:
			return anthropic.DocumentBlockParam{}, profile.NewUnsupportedModalityError(
				"anthropic",
				model,
				profile.ModalityPDF,
				fmt.Sprintf("unsupported document MIME type %q (supported: application/pdf, text/plain)", block.MIMEType),
			)
		}
	case strings.TrimSpace(block.URL) != "":
		if mime != "" && mime != "application/pdf" {
			return anthropic.DocumentBlockParam{}, profile.NewUnsupportedModalityError(
				"anthropic",
				model,
				profile.ModalityPDF,
				fmt.Sprintf("URL document source only supports application/pdf, got %q", block.MIMEType),
			)
		}
		source = anthropic.DocumentBlockParamSourceUnion{
			OfURL: &anthropic.URLPDFSourceParam{
				URL: block.URL,
			},
		}
	default:
		return anthropic.DocumentBlockParam{}, profile.NewUnsupportedModalityError(
			"anthropic",
			model,
			profile.ModalityPDF,
			"document block has neither data nor url",
		)
	}

	db := anthropic.DocumentBlockParam{
		Source: source,
	}
	if cache {
		db.CacheControl = anthropic.NewCacheControlEphemeralParam()
	}
	return db, nil
}

func normalizeMIME(mimeType string) string {
	mt := strings.ToLower(strings.TrimSpace(mimeType))
	if idx := strings.IndexByte(mt, ';'); idx >= 0 {
		mt = strings.TrimSpace(mt[:idx])
	}
	return mt
}

func toToolResultContent(model string, content message.Content) ([]anthropic.ToolResultBlockParamContentUnion, error) {
	blocks := make([]anthropic.ToolResultBlockParamContentUnion, 0, len(content))
	for _, block := range content {
		switch block := block.(type) {
		case *message.TextBlock:
			if block == nil {
				continue
			}
			blocks = append(blocks, anthropic.ToolResultBlockParamContentUnion{
				OfText: &anthropic.TextBlockParam{
					Text: block.Text,
				},
			})
		case *message.ImageBlock:
			ib, err := toImageBlockParam(model, block, false)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, anthropic.ToolResultBlockParamContentUnion{
				OfImage: &ib,
			})
		case *message.DocumentBlock:
			db, err := toDocumentBlockParam(model, block, false)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, anthropic.ToolResultBlockParamContentUnion{
				OfDocument: &db,
			})
		case *message.AudioBlock:
			return nil, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityAudio, "anthropic does not support audio input")
		case *message.VideoBlock:
			return nil, profile.NewUnsupportedModalityError("anthropic", model, profile.ModalityVideo, "anthropic does not support video input")
		case *message.ToolReferenceBlock:
			blocks = append(blocks, anthropic.ToolResultBlockParamContentUnion{
				OfToolReference: &anthropic.ToolReferenceBlockParam{
					ToolName: block.ToolName,
				},
			})
		}
	}
	return blocks, nil
}

// fromToolSearchToolResultBlock converts an Anthropic ToolSearchToolResultBlock into a *message.ServerToolResult.
func fromToolSearchToolResultBlock(cb anthropic.ToolSearchToolResultBlock) *message.ServerToolResult {
	if cb.Content.Type == "tool_search_tool_result_error" {
		errBlock := cb.Content.AsResponseToolSearchToolResultError()
		return &message.ServerToolResult{
			ToolCallID: cb.ToolUseID,
			Name:       "tool_search_tool",
			IsError:    true,
			Content: []message.Block{
				&message.TextBlock{Text: errBlock.ErrorMessage},
			},
			Extras: map[string]any{
				"error_code": string(errBlock.ErrorCode),
			},
		}
	}

	resBlock := cb.Content.AsResponseToolSearchToolSearchResultBlock()
	refs := make([]message.Block, 0, len(resBlock.ToolReferences))
	for _, ref := range resBlock.ToolReferences {
		refs = append(refs, &message.ToolReferenceBlock{
			ToolName: ref.ToolName,
		})
	}
	return &message.ServerToolResult{
		ToolCallID: cb.ToolUseID,
		Name:       "tool_search_tool",
		Content:    refs,
	}
}

// hasMidConversationToolAddition checks if any mid-conversation message in request.Messages
// contains a *message.ToolDefinitionBlock or *message.ToolReferenceBlock (outside *message.Tool),
// which requires the inline-tools-2026-09-15 beta header.
func hasMidConversationToolAddition(request *llm.Request) bool {
	if request == nil {
		return false
	}
	startedMessages := false
	for _, msg := range request.Messages {
		switch m := msg.(type) {
		case *message.System:
			for _, b := range m.Content {
				if _, ok := b.(*message.ToolDefinitionBlock); ok {
					return true
				}
				if startedMessages {
					if _, ok := b.(*message.ToolReferenceBlock); ok {
						return true
					}
				}
			}
		case *message.Tool:
			// Tool results contain ToolReferenceBlock as result content, not tool addition.
			startedMessages = true
			for _, b := range m.Content {
				if _, ok := b.(*message.ToolDefinitionBlock); ok {
					return true
				}
			}
		case *message.User:
			startedMessages = true
			for _, b := range m.Content {
				if _, ok := b.(*message.ToolDefinitionBlock); ok {
					return true
				}
				if _, ok := b.(*message.ToolReferenceBlock); ok {
					return true
				}
			}
		case *message.Assistant:
			startedMessages = true
			for _, b := range m.Content {
				if _, ok := b.(*message.ToolDefinitionBlock); ok {
					return true
				}
				if _, ok := b.(*message.ToolReferenceBlock); ok {
					return true
				}
			}
		}
	}
	return false
}

func hasToolAdditionBlock(content message.Content) bool {
	for _, b := range content {
		switch b.(type) {
		case *message.ToolReferenceBlock, *message.ToolDefinitionBlock:
			return true
		}
	}
	return false
}

// requestOptions returns the Anthropic request options required for the given request.
func requestOptions(request *llm.Request) []option.RequestOption {
	var opts []option.RequestOption
	if hasMidConversationToolAddition(request) {
		opts = append(opts, option.WithHeaderAdd("anthropic-beta", string(anthropic.AnthropicBetaInlineTools2026_09_15)))
	}
	return opts
}

func hasToolReferenceBlock(msg message.Message) bool {
	if msg == nil {
		return false
	}
	for _, block := range msg.GetContent() {
		if _, ok := block.(*message.ToolReferenceBlock); ok {
			return true
		}
		if str, ok := block.(*message.ServerToolResult); ok {
			for _, subBlock := range str.Content {
				if _, ok := subBlock.(*message.ToolReferenceBlock); ok {
					return true
				}
			}
		}
	}
	return false
}

var supportedToolSearchPrefixes = []string{
	"claude-fable-5",
	"claude-mythos-5",
	"claude-opus-5",
	"claude-sonnet-5",
	"claude-haiku-5",
	"claude-opus-4-5",
	"claude-opus-4.5",
	"claude-opus-4-6",
	"claude-opus-4.6",
	"claude-opus-4-7",
	"claude-opus-4.7",
	"claude-opus-4-8",
	"claude-opus-4.8",
	"claude-sonnet-4-5",
	"claude-sonnet-4.5",
	"claude-sonnet-4-6",
	"claude-sonnet-4.6",
	"claude-haiku-4-5",
	"claude-haiku-4.5",
}

// modelSupportsToolSearch reports whether the model supports native Anthropic tool search
// and deferred tool loading.
func modelSupportsToolSearch(modelName string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelName))
	for _, prefix := range supportedToolSearchPrefixes {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}

var supportedInlineToolsPrefixes = []string{
	"claude-fable-5",
	"claude-mythos-5",
	"claude-opus-5",
	"claude-opus-4-8",
	"claude-opus-4.8",
	"claude-sonnet-5-5",
	"claude-sonnet-5.5",
	"claude-sonnet-5-6",
	"claude-sonnet-5.6",
	"claude-haiku-5-5",
	"claude-haiku-5.5",
}

// modelSupportsInlineTools reports whether the model natively supports mid-conversation
// inline tool additions.
func modelSupportsInlineTools(modelName string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelName))
	for _, prefix := range supportedInlineToolsPrefixes {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}
