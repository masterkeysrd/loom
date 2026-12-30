package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/tool"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/responses"
	"github.com/openai/openai-go/v4/shared"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

func (p *Provider) streamResponses(ctx context.Context, request *llm.Request, opts ResponsesOptions) (llm.StreamResponse, error) {
	var client *responses.ResponseService
	if p.client != nil {
		client = &p.client.Responses
	}
	params, err := EncodeResponsesRequest(request, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		return nil, fmt.Errorf("failed to convert responses request: %w", err)
	}
	return StreamResponsesRequest(ctx, client, params, p.Name(), false), nil
}

// StreamResponsesRequest streams an encoded request as Loom chunks. When
// requireCompletion is set, missing or unsuccessful terminal events yield an error.
func StreamResponsesRequest(ctx context.Context, client *responses.ResponseService, params responses.ResponseNewParams, provider string, requireCompletion bool) llm.StreamResponse {
	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": provider,
				"payload":  params,
			},
		})
	}

	// OpenAI Specific Span Decoration
	span := trace.SpanFromContext(ctx)
	span.SetAttributes(
		attribute.String("openai.api.type", "responses"),
	)
	if params.ServiceTier != "" {
		span.SetAttributes(attribute.String("openai.request.service_tier", string(params.ServiceTier)))
	}

	return func(yield func(message.AssistantChunk, error) bool) {
		respStream := client.NewStreaming(ctx, params)
		defer func() { _ = respStream.Close() }()
		textStream := responseTextStream{send: yield}

		type toolInfo struct {
			index    int
			callID   string
			name     string
			hasDelta bool
		}
		toolCallsMap := make(map[string]*toolInfo)
		toolCallsByIndex := make(map[int64]*toolInfo)
		imageGenCallsEmitted := make(map[string]bool)

		for respStream.Next() {
			event := respStream.Current()
			switch event.Type {
			case "response.created":
				if event.Response.ID != "" {
					textStream.id = event.Response.ID
				}

			case "response.output_item.added":
				switch event.Item.Type {
				case "function_call":
					info := &toolInfo{
						index:  int(event.OutputIndex),
						callID: event.Item.CallID,
						name:   event.Item.Name,
					}
					toolCallsMap[event.Item.ID] = info
					toolCallsByIndex[event.OutputIndex] = info
				case "image_generation_call":
					if !imageGenCallsEmitted[event.Item.ID] {
						chunk := message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: textStream.id},
							Content: []message.Block{
								&message.ServerToolCall{
									ID:    event.Item.ID,
									Name:  "image_generation",
									Index: int(event.OutputIndex),
									Extras: map[string]any{
										ResponseIDKey: textStream.id,
									},
								},
							},
							Metadata: map[string]any{
								ResponseIDKey: textStream.id,
							},
						}
						if !textStream.emit(chunk) {
							return
						}
						imageGenCallsEmitted[event.Item.ID] = true
					}
				}

			case "response.image_generation_call.partial_image":
				partial := event.AsResponseImageGenerationCallPartialImage()
				if !imageGenCallsEmitted[partial.ItemID] && partial.ItemID != "" {
					callChunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ServerToolCall{
								ID:    partial.ItemID,
								Name:  "image_generation",
								Index: int(partial.OutputIndex),
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(callChunk) {
						return
					}
					imageGenCallsEmitted[partial.ItemID] = true
				}
				if partial.PartialImageB64 != "" {
					imgBytes, err := base64.StdEncoding.DecodeString(partial.PartialImageB64)
					if err != nil {
						yield(message.AssistantChunk{}, fmt.Errorf("%s: decode partial image %q: %w", provider, partial.ItemID, err))
						return
					}
					mimeType := imageFormatToMIMEType(partial.OutputFormat, imgBytes)
					metadataMap := map[string]any{
						"status":              "generating",
						"partial_image_index": int(partial.PartialImageIndex),
					}
					if partial.Background != "" {
						metadataMap["background"] = partial.Background
					}
					if partial.OutputFormat != "" {
						metadataMap["output_format"] = partial.OutputFormat
					}
					if partial.Quality != "" {
						metadataMap["quality"] = partial.Quality
					}
					if partial.Size != "" {
						metadataMap["size"] = partial.Size
					}
					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ServerToolResult{
								ToolCallID: partial.ItemID,
								Name:       "image_generation",
								Partial:    true,
								Content: message.Content{
									&message.ImageBlock{
										Data:     imgBytes,
										MIMEType: mimeType,
										Extras: map[string]any{
											PartialImageIndexKey: int(partial.PartialImageIndex),
											ResponseIDKey:        textStream.id,
										},
									},
								},
								Output: metadataMap,
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				}

			case "response.output_text.delta", "response.output_text.done":
				part := textStream.part(event.ItemID, event.OutputIndex, event.ContentIndex)
				if event.Type == "response.output_text.delta" {
					if !textStream.text(part, event.Delta, false) {
						return
					}
				} else if !textStream.snapshot(part, event.Text, nil) {
					return
				}

			case "response.output_text.annotation.added":
				part := textStream.part(event.ItemID, event.OutputIndex, event.ContentIndex)
				part.add(event.AnnotationIndex, event.Annotation.RawJSON())
				if !textStream.flush(part, false) {
					return
				}

			case "response.content_part.done":
				if event.Part.Type == "output_text" {
					part := textStream.part(event.ItemID, event.OutputIndex, event.ContentIndex)
					if !textStream.snapshot(part, event.Part.Text, event.Part.Annotations) {
						return
					}
				}

			case "response.reasoning_text.delta":
				if event.Delta != "" {
					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ThinkingBlock{
								ID:       event.ItemID,
								Thinking: event.Delta,
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				}

			case "response.function_call_arguments.delta":
				if event.Delta != "" {
					var callID, name string
					idx := int(event.OutputIndex)
					if info, ok := toolCallsMap[event.ItemID]; ok {
						info.hasDelta = true
						callID = info.callID
						name = info.name
						idx = info.index
					} else if info, ok := toolCallsByIndex[event.OutputIndex]; ok {
						info.hasDelta = true
						callID = info.callID
						name = info.name
					}

					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ToolCallChunk{
								Index:     idx,
								ID:        callID,
								Name:      name,
								ArgsChunk: event.Delta,
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				}

			case "response.output_item.done":
				if !textStream.item(event.OutputIndex, event.Item) {
					return
				}
				if requireCompletion && event.Item.Type == "function_call" {
					info := toolCallsByIndex[event.OutputIndex]
					if info == nil || !info.hasDelta {
						args := event.Item.AsFunctionCall().Arguments
						if args == "" {
							args = "{}"
						}
						chunk := message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: textStream.id},
							Content: []message.Block{&message.ToolCallChunk{
								Index: int(event.OutputIndex), ID: event.Item.CallID, Name: event.Item.Name, ArgsChunk: args,
							}},
						}
						if !textStream.emit(chunk) {
							return
						}
					}
				}
				// For reasoning items, capture encrypted_content from output_item.done
				if event.Item.Type == "reasoning" && event.Item.EncryptedContent != "" {
					extras := map[string]any{
						EncryptedContentKey: event.Item.EncryptedContent,
						ReasoningIDKey:      event.Item.ID,
						ResponseIDKey:       textStream.id,
					}
					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ThinkingBlock{
								ID:     event.Item.ID,
								Extras: extras,
							},
						},
						Metadata: map[string]any{
							ResponseIDKey:       textStream.id,
							EncryptedContentKey: event.Item.EncryptedContent,
							ReasoningIDKey:      event.Item.ID,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				} else if event.Item.Type == "tool_search_call" {
					tsc := event.Item.AsToolSearchCall()
					callID := tsc.CallID
					if callID == "" {
						callID = tsc.ID
					}
					var args map[string]any
					switch a := tsc.Arguments.(type) {
					case map[string]any:
						args = a
					case string:
						_ = json.Unmarshal([]byte(a), &args)
					}
					if args == nil {
						args = make(map[string]any)
					}
					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ServerToolCall{
								ID:   callID,
								Name: "tool_search",
								Args: args,
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				} else if event.Item.Type == "tool_search_output" {
					tso := event.Item.AsToolSearchOutput()
					callID := tso.CallID
					if callID == "" {
						callID = tso.ID
					}
					var refs []message.Block
					for _, t := range tso.Tools {
						if t.Name != "" {
							refs = append(refs, &message.ToolReferenceBlock{
								ToolName: t.Name,
							})
						}
					}
					chunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ServerToolResult{
								ToolCallID: callID,
								Name:       "tool_search",
								Content:    refs,
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(chunk) {
						return
					}
				} else if event.Item.Type == "image_generation_call" {
					ig := event.Item.AsImageGenerationCall()
					if !imageGenCallsEmitted[ig.ID] {
						callChunk := message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: textStream.id},
							Content: []message.Block{
								&message.ServerToolCall{
									ID:    ig.ID,
									Name:  "image_generation",
									Index: int(event.OutputIndex),
									Extras: map[string]any{
										ResponseIDKey: textStream.id,
									},
								},
							},
							Metadata: map[string]any{
								ResponseIDKey: textStream.id,
							},
						}
						if !textStream.emit(callChunk) {
							return
						}
						imageGenCallsEmitted[ig.ID] = true
					}

					var content message.Content
					if ig.Result != "" {
						imgBytes, err := base64.StdEncoding.DecodeString(ig.Result)
						if err != nil {
							yield(message.AssistantChunk{}, fmt.Errorf("%s: decode generated image %q: %w", provider, ig.ID, err))
							return
						}
						mimeType := imageFormatToMIMEType(ig.OutputFormat, imgBytes)
						content = message.Content{
							&message.ImageBlock{
								Data:     imgBytes,
								MIMEType: mimeType,
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						}
					}

					output := map[string]any{
						"status": ig.Status,
					}
					if ig.RevisedPrompt != "" {
						output["revised_prompt"] = ig.RevisedPrompt
					}
					if ig.Action != "" {
						output["action"] = ig.Action
					}
					if ig.Background != "" {
						output["background"] = ig.Background
					}
					if ig.OutputFormat != "" {
						output["output_format"] = ig.OutputFormat
					}
					if ig.Quality != "" {
						output["quality"] = ig.Quality
					}
					if ig.Size != "" {
						output["size"] = ig.Size
					}
					if ig.Error.Code != "" || ig.Error.Message != "" || ig.Error.Type != "" || ig.Error.Param != "" {
						errMap := map[string]any{}
						if ig.Error.Code != "" {
							errMap["code"] = ig.Error.Code
						}
						if ig.Error.Message != "" {
							errMap["message"] = ig.Error.Message
						}
						if ig.Error.Type != "" {
							errMap["type"] = ig.Error.Type
						}
						if ig.Error.Param != "" {
							errMap["param"] = ig.Error.Param
						}
						output["error"] = errMap
					}

					resChunk := message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: textStream.id},
						Content: []message.Block{
							&message.ServerToolResult{
								ToolCallID: ig.ID,
								Name:       "image_generation",
								Partial:    false,
								Content:    content,
								Output:     output,
								IsError:    ig.Status == "failed",
								Extras: map[string]any{
									ResponseIDKey: textStream.id,
								},
							},
						},
						Metadata: map[string]any{
							ResponseIDKey: textStream.id,
						},
					}
					if !textStream.emit(resChunk) {
						return
					}
				}

			case "response.completed":
				resp := event.Response
				if resp.ID != "" {
					textStream.id = resp.ID
				}
				for i, item := range resp.Output {
					if !textStream.item(int64(i), item) {
						return
					}
				}
				if !textStream.finish() {
					return
				}
				var metrics *message.TokenMetrics
				if resp.Usage.TotalTokens > 0 {
					metrics = &message.TokenMetrics{
						TotalTokens: int(resp.Usage.TotalTokens),
						Tokens: message.TokenDetails{
							Input:     int(resp.Usage.InputTokens),
							Output:    int(resp.Usage.OutputTokens),
							CacheRead: int(resp.Usage.InputTokensDetails.CachedTokens),
							Reasoning: int(resp.Usage.OutputTokensDetails.ReasoningTokens),
						},
					}
				}
				chunk := message.AssistantChunk{
					BaseChunk: message.BaseChunk{ID: textStream.id},
					Done:      true,
					Metrics:   metrics,
					Metadata: map[string]any{
						ResponseIDKey: textStream.id,
					},
				}
				if !textStream.emit(chunk) || requireCompletion {
					return
				}
			case "response.failed":
				if overflow := classifyErrorCode(provider, string(params.Model), string(event.Response.Error.Code), event.Response.Error.Message); overflow != nil {
					yield(message.AssistantChunk{}, overflow)
					return
				}
				if requireCompletion {
					yield(message.AssistantChunk{}, fmt.Errorf("%s: response failed (%s): %s", provider, event.Response.Error.Code, event.Response.Error.Message))
					return
				}
			case "response.incomplete":
				if requireCompletion {
					yield(message.AssistantChunk{}, fmt.Errorf("%s: response incomplete (%s)", provider, event.Response.IncompleteDetails.Reason))
					return
				}
			case "error":
				if overflow := classifyErrorCode(provider, string(params.Model), event.Code, event.Message); overflow != nil {
					yield(message.AssistantChunk{}, overflow)
					return
				}
				if requireCompletion {
					yield(message.AssistantChunk{}, fmt.Errorf("%s: response error (%s): %s", provider, event.Code, event.Message))
					return
				}
			}
		}

		if err := respStream.Err(); err != nil {
			yield(message.AssistantChunk{}, classifyError(provider, string(params.Model), fmt.Errorf("stream error: %w", err)))
		} else if requireCompletion {
			yield(message.AssistantChunk{}, fmt.Errorf("%s: stream ended without response.completed", provider))
		} else {
			textStream.finish()
		}
	}
}

// EncodeResponsesRequest maps Loom messages and tools to Responses input. The
// developer role keeps system messages in history; the system role promotes
// leading plain-text system messages to top-level instructions.
func EncodeResponsesRequest(request *llm.Request, opts ResponsesOptions, systemRole responses.EasyInputMessageRole) (responses.ResponseNewParams, error) {
	if !modelSupportsToolSearch(request.Model) {
		if opts.ToolSearch {
			return responses.ResponseNewParams{}, fmt.Errorf("model %q does not support tool_search; tool search requires gpt-5.4 or later", request.Model)
		}
		if systemRole != responses.EasyInputMessageRoleDeveloper {
			for _, t := range request.Tools {
				if t.DeferLoading {
					return responses.ResponseNewParams{}, fmt.Errorf("model %q does not support deferred tool loading (tool %q); deferred tools require gpt-5.4 or later", request.Model, t.Name)
				}
			}
			if hasToolReferenceBlock(request) {
				return responses.ResponseNewParams{}, fmt.Errorf("model %q does not support tool reference blocks; tool reference blocks require gpt-5.4 or later", request.Model)
			}
			if hasToolDefinitionBlock(request) {
				return responses.ResponseNewParams{}, fmt.Errorf("model %q does not support inline tool definition blocks; inline tool definitions require gpt-5.4 or later", request.Model)
			}
		}
	}

	params := responses.ResponseNewParams{
		Model: shared.ResponsesModel(request.Model),
	}

	if opts.Store != nil {
		params.Store = openai.Bool(*opts.Store)
	}

	if request.MaxTokens > 0 {
		params.MaxOutputTokens = openai.Int(int64(request.MaxTokens))
	}

	if request.Temperature != nil {
		params.Temperature = openai.Float(float64(*request.Temperature))
	}

	if request.TopP != nil {
		params.TopP = openai.Float(float64(*request.TopP))
	}

	if request.Thinking != nil && request.Thinking.Effort != "" {
		params.Reasoning = shared.ReasoningParam{
			Effort: shared.ReasoningEffort(request.Thinking.Effort),
		}
	}

	if ext, ok := request.Extensions[PromptCache{}.ExtensionID()]; ok {
		if pc, ok := ext.(PromptCache); ok && pc.Key != "" {
			params.PromptCacheKey = openai.String(pc.Key)
		}
	}

	if request.ResponseFormat == "json_object" {
		rf := shared.NewResponseFormatJSONObjectParam()
		params.Text = responses.ResponseTextConfigParam{
			Format: responses.ResponseFormatTextConfigUnionParam{
				OfJSONObject: &rf,
			},
		}
	} else if request.ResponseSchema != nil {
		name := request.ResponseSchema.Title
		if name == "" {
			name = "response"
		}
		schemaMap, err := strictResponseSchema(request.ResponseSchema)
		if err != nil {
			return responses.ResponseNewParams{}, err
		}

		params.Text = responses.ResponseTextConfigParam{
			Format: responses.ResponseFormatTextConfigUnionParam{
				OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
					Name:   name,
					Schema: schemaMap,
					Strict: openai.Bool(true),
				},
			},
		}
	}

	// 1. Separate instructions (System messages) and conversation messages
	var instructions []string
	var convMessages []message.Message
	seenNonSystem := false
	for _, msg := range request.Messages {
		if sys, ok := msg.(*message.System); ok {
			if err := validateNoMediaBlocks(request.Model, "system messages", sys.Content); err != nil {
				return responses.ResponseNewParams{}, err
			}
			refNames := extractToolReferences(sys.Content)
			inlineDefs := extractToolDefinitions(sys.Content)
			if systemRole == responses.EasyInputMessageRoleSystem && !seenNonSystem && len(refNames) == 0 && len(inlineDefs) == 0 {
				if text := sys.Content.Text(); text != "" {
					instructions = append(instructions, text)
				}
			} else {
				convMessages = append(convMessages, msg)
			}
		} else {
			seenNonSystem = true
			convMessages = append(convMessages, msg)
		}
	}

	if len(instructions) > 0 {
		params.Instructions = openai.String(strings.Join(instructions, "\n\n"))
	}

	// 2. Handle PreviousResponseID & Message Pruning (only when Store is not explicitly false)
	isStoreFalse := opts.Store != nil && !*opts.Store
	if !isStoreFalse {
		prevID := opts.PreviousResponseID
		if prevID == "" && opts.UsePreviousResponseID {
			for i, msg := range slices.Backward(convMessages) {

				if msg.Role() == message.RoleAssistant {
					if id := extractResponseID(msg); id != "" {
						prevID = id
						convMessages = convMessages[i+1:]
						break
					}
				}
			}
		}
		if prevID != "" {
			params.PreviousResponseID = openai.String(prevID)
		}
	}

	// 3. Convert remaining messages to input items
	var inputItems []responses.ResponseInputItemUnionParam
	mediaUsers := map[int]responses.ResponseMediaUserMessageParam{}
	hasVideo := false
	for _, msg := range convMessages {
		switch m := msg.(type) {
		case *message.System:
			if text := m.Content.Text(); text != "" {
				inputItems = append(inputItems, responses.ResponseInputItemParamOfMessage(
					text,
					systemRole,
				))
			}
			refNames := extractToolReferences(m.Content)
			inlineDefs := extractToolDefinitions(m.Content)
			if len(refNames) > 0 || len(inlineDefs) > 0 {
				var additionTools []responses.ToolUnionParam
				for _, name := range refNames {
					additionTools = append(additionTools, resolveToolParam(name, request.Tools, opts.StrictTools))
				}
				for _, def := range inlineDefs {
					additionTools = append(additionTools, toolDefinitionToParam(def, opts.StrictTools))
				}
				inputItems = append(inputItems, responses.ResponseInputItemParamOfAdditionalTools(additionTools))
			}

		case *message.User:
			refNames := extractToolReferences(m.Content)
			inlineDefs := extractToolDefinitions(m.Content)
			hasUserContent := false
			for _, b := range m.Content {
				switch b.(type) {
				case *message.TextBlock, *message.ImageBlock, *message.AudioBlock, *message.VideoBlock, *message.DocumentBlock:
					hasUserContent = true
				}
			}
			if userNeedsMediaList(m) {
				mediaMsg, err := toResponseMediaUserMessage(request.Model, m)
				if err != nil {
					return responses.ResponseNewParams{}, err
				}
				hasVideo = hasVideo || userHasVideo(m)
				mediaUsers[len(inputItems)] = mediaMsg
				inputItems = append(inputItems, responses.ResponseInputItemUnionParam{})
			} else if hasUserContent || (len(refNames) == 0 && len(inlineDefs) == 0) {
				userItem, err := toResponseUserInputItemWithModel(request.Model, m)
				if err != nil {
					return responses.ResponseNewParams{}, err
				}
				inputItems = append(inputItems, userItem)
			}
			if len(refNames) > 0 || len(inlineDefs) > 0 {
				var additionTools []responses.ToolUnionParam
				for _, name := range refNames {
					additionTools = append(additionTools, resolveToolParam(name, request.Tools, opts.StrictTools))
				}
				for _, def := range inlineDefs {
					additionTools = append(additionTools, toolDefinitionToParam(def, opts.StrictTools))
				}
				inputItems = append(inputItems, responses.ResponseInputItemParamOfAdditionalTools(additionTools))
			}

		case *message.Assistant:
			if err := validateNoMediaBlocks(request.Model, "assistant messages", m.Content); err != nil {
				return responses.ResponseNewParams{}, err
			}

			// Include reasoning encrypted_content if present (critical when store: false)
			for _, block := range m.Content {
				if tb, ok := block.(*message.ThinkingBlock); ok {
					if enc, ok := tb.Extras[EncryptedContentKey].(string); ok && enc != "" {
						rParam := responses.ResponseReasoningItemParam{
							EncryptedContent: openai.String(enc),
							Summary:          []responses.ResponseReasoningItemSummaryParam{},
						}
						if rID, ok := tb.Extras[ReasoningIDKey].(string); ok && rID != "" {
							rParam.ID = rID
						}
						inputItems = append(inputItems, responses.ResponseInputItemUnionParam{
							OfReasoning: &rParam,
						})
					}
				}
			}

			// Include assistant text
			if text := m.Content.Text(); text != "" {
				inputItems = append(inputItems, responses.ResponseInputItemParamOfMessage(
					text,
					responses.EasyInputMessageRoleAssistant,
				))
			}

			// Include tool calls / server tool calls / server tool results
			for _, block := range m.Content {
				if tc, ok := block.(*message.ToolCall); ok {
					args := "{}"
					if len(tc.Args) > 0 {
						if b, err := json.Marshal(tc.Args); err == nil {
							args = string(b)
						}
					}
					inputItems = append(inputItems, responses.ResponseInputItemParamOfFunctionCall(
						args,
						tc.ID,
						tc.Name,
					))
				} else if stc, ok := block.(*message.ServerToolCall); ok {
					switch stc.Name {
					case "image_generation":
						// OpenAI Responses input schema represents call+result as a single
						// image_generation_call item emitted from ServerToolResult.
					default:
						args := stc.Args
						if args == nil {
							args = make(map[string]any)
						}
						stcParam := responses.ResponseInputItemToolSearchCallParam{
							Arguments: args,
							Status:    "completed",
							Execution: "server",
						}
						if stc.ID != "" {
							stcParam.CallID = openai.String(stc.ID)
						}
						inputItems = append(inputItems, responses.ResponseInputItemUnionParam{
							OfToolSearchCall: &stcParam,
						})
					}
				} else if str, ok := block.(*message.ServerToolResult); ok {
					switch str.Name {
					case "image_generation":
						status := "completed"
						if str.IsError {
							status = "failed"
						}
						outMap, _ := str.Output.(map[string]any)
						if s, ok := outMap["status"].(string); ok && s != "" {
							status = s
						}
						igParam := responses.ResponseInputItemImageGenerationCallParam{
							ID:     str.ToolCallID,
							Status: status,
						}
						for _, b := range str.Content {
							if img, ok := b.(*message.ImageBlock); ok && img != nil && len(img.Data) > 0 {
								igParam.Result = openai.String(base64.StdEncoding.EncodeToString(img.Data))
								break
							}
						}
						if v, ok := outMap["revised_prompt"].(string); ok && v != "" {
							igParam.RevisedPrompt = openai.String(v)
						}
						if v, ok := outMap["action"].(string); ok && v != "" {
							igParam.Action = openai.String(v)
						}
						if v, ok := outMap["background"].(string); ok && v != "" {
							igParam.Background = openai.String(v)
						}
						if v, ok := outMap["output_format"].(string); ok && v != "" {
							igParam.OutputFormat = openai.String(v)
						}
						if v, ok := outMap["quality"].(string); ok && v != "" {
							igParam.Quality = v
						}
						if v, ok := outMap["size"].(string); ok && v != "" {
							igParam.Size = openai.String(v)
						}
						inputItems = append(inputItems, responses.ResponseInputItemUnionParam{
							OfImageGenerationCall: &igParam,
						})
					default:
						tsoTools := make([]responses.ResponseToolSearchOutputItemParamToolUnion, 0)
						for _, b := range str.Content {
							if ref, ok := b.(*message.ToolReferenceBlock); ok {
								resolved := resolveToolParam(ref.ToolName, request.Tools, opts.StrictTools)
								if resolved.OfFunction != nil {
									tsoTools = append(tsoTools, responses.ResponseToolSearchOutputItemParamToolUnion{
										OfFunction: resolved.OfFunction,
									})
								}
							} else if tdb, ok := b.(*message.ToolDefinitionBlock); ok {
								funcParam := toolDefinitionToParam(tdb, opts.StrictTools)
								if funcParam.OfFunction != nil {
									tsoTools = append(tsoTools, responses.ResponseToolSearchOutputItemParamToolUnion{
										OfFunction: funcParam.OfFunction,
									})
								}
							}
						}
						tsoParam := responses.ResponseToolSearchOutputItemParam{
							Tools:     tsoTools,
							Status:    responses.ResponseToolSearchOutputItemParamStatusCompleted,
							Execution: responses.ResponseToolSearchOutputItemParamExecutionServer,
						}
						if str.ToolCallID != "" {
							tsoParam.CallID = openai.String(str.ToolCallID)
						}
						inputItems = append(inputItems, responses.ResponseInputItemUnionParam{
							OfToolSearchOutput: &tsoParam,
						})
					}
				}
			}

		case *message.Tool:
			output, err := toFunctionCallOutput(request.Model, m)
			if err != nil {
				return responses.ResponseNewParams{}, err
			}
			inputItems = append(inputItems, responses.ResponseInputItemUnionParam{
				OfFunctionCallOutput: &responses.ResponseInputItemFunctionCallOutputParam{
					CallID: openai.String(m.ToolCallID),
					Output: output,
				},
			})
			refNames := extractToolReferences(m.Content)
			inlineDefs := extractToolDefinitions(m.Content)
			if len(refNames) > 0 || len(inlineDefs) > 0 {
				var additionTools []responses.ToolUnionParam
				for _, name := range refNames {
					additionTools = append(additionTools, resolveToolParam(name, request.Tools, opts.StrictTools))
				}
				for _, def := range inlineDefs {
					additionTools = append(additionTools, toolDefinitionToParam(def, opts.StrictTools))
				}
				inputItems = append(inputItems, responses.ResponseInputItemParamOfAdditionalTools(additionTools))
			}
		}
	}

	if len(mediaUsers) > 0 {
		params.Input = responses.ResponseNewParamsInputUnion{
			OfMediaInputItemList: toResponseMediaInputItems(inputItems, mediaUsers),
		}
	} else if len(inputItems) > 0 {
		params.Input = responses.ResponseNewParamsInputUnion{
			OfInputItemList: inputItems,
		}
	}

	// 4. Tools (Built-in + Custom Function Tools)
	var tools []responses.ToolUnionParam
	if opts.WebSearch {
		tools = append(tools, responses.ToolParamOfWebSearch(responses.WebSearchToolTypeWebSearch))
	}
	if opts.FileSearch != nil && len(opts.FileSearch.VectorStoreIDs) > 0 {
		tools = append(tools, responses.ToolParamOfFileSearch(opts.FileSearch.VectorStoreIDs))
	}
	if opts.CodeInterpreter {
		tools = append(tools, responses.ToolParamOfCodeInterpreter("auto"))
	}
	if opts.ToolSearch {
		tools = append(tools, responses.ToolUnionParam{
			OfToolSearch: &responses.ToolSearchToolParam{
				Execution: responses.ToolSearchToolExecutionServer,
			},
		})
	}
	if opts.ImageGeneration != nil {
		cfg := opts.ImageGeneration
		igTool := responses.ToolImageGenerationParam{
			Model:         cfg.Model,
			Action:        cfg.Action,
			Background:    cfg.Background,
			InputFidelity: cfg.InputFidelity,
			Moderation:    cfg.Moderation,
			OutputFormat:  cfg.OutputFormat,
			Quality:       cfg.Quality,
			Size:          cfg.Size,
			Complexity:    cfg.Complexity,
		}
		if cfg.OutputCompression != nil {
			igTool.OutputCompression = openai.Int(int64(*cfg.OutputCompression))
		}
		if cfg.PartialImages != nil {
			igTool.PartialImages = openai.Int(int64(*cfg.PartialImages))
		}
		if cfg.InputImageMaskURL != "" || cfg.InputImageMaskFileID != "" {
			if cfg.InputImageMaskURL != "" {
				igTool.InputImageMask.ImageURL = openai.String(cfg.InputImageMaskURL)
			}
			if cfg.InputImageMaskFileID != "" {
				igTool.InputImageMask.FileID = openai.String(cfg.InputImageMaskFileID)
			}
		}
		tools = append(tools, responses.ToolUnionParam{
			OfImageGeneration: &igTool,
		})
	}

	inlineToolNames := make(map[string]bool)
	for _, msg := range request.Messages {
		for _, b := range msg.GetContent() {
			if tdb, ok := b.(*message.ToolDefinitionBlock); ok {
				inlineToolNames[tdb.Name] = true
			}
		}
	}

	for _, t := range request.Tools {
		if inlineToolNames[t.Name] {
			continue
		}
		var paramsMap map[string]any
		if t.InputSchema != nil {
			data, _ := json.Marshal(t.InputSchema)
			_ = json.Unmarshal(data, &paramsMap)
		}
		if paramsMap == nil {
			paramsMap = make(map[string]any)
		}
		if paramsMap["type"] == "object" {
			if paramsMap["properties"] == nil {
				paramsMap["properties"] = make(map[string]any)
			}
			if paramsMap["additionalProperties"] == nil {
				paramsMap["additionalProperties"] = false
			}
		}
		funcTool := responses.ToolParamOfFunction(t.Name, paramsMap, opts.StrictTools)
		if t.Description != "" {
			funcTool.OfFunction.Description = openai.String(t.Description)
		}
		if t.DeferLoading {
			funcTool.OfFunction.DeferLoading = openai.Bool(true)
		}
		tools = append(tools, funcTool)
	}

	if hasVideo {
		tools = append(tools, responses.ToolParamOfVideoRead(responses.ResponseVideoReadToolExecutionServer))
	}

	if len(tools) > 0 {
		params.Tools = tools
	}

	return params, nil
}

func extractToolReferences(content []message.Block) []string {
	var names []string
	for _, block := range content {
		if ref, ok := block.(*message.ToolReferenceBlock); ok {
			names = append(names, ref.ToolName)
		} else if str, ok := block.(*message.ServerToolResult); ok {
			for _, b := range str.Content {
				if ref, ok := b.(*message.ToolReferenceBlock); ok {
					names = append(names, ref.ToolName)
				}
			}
		}
	}
	return names
}

func resolveToolParam(name string, tools []tool.Definition, strict bool) responses.ToolUnionParam {
	for _, t := range tools {
		if t.Name == name {
			var paramsMap map[string]any
			if t.InputSchema != nil {
				data, _ := json.Marshal(t.InputSchema)
				_ = json.Unmarshal(data, &paramsMap)
			}
			if paramsMap == nil {
				paramsMap = make(map[string]any)
			}
			if paramsMap["type"] == "object" {
				if paramsMap["properties"] == nil {
					paramsMap["properties"] = make(map[string]any)
				}
				if paramsMap["additionalProperties"] == nil {
					paramsMap["additionalProperties"] = false
				}
			}
			funcTool := responses.ToolParamOfFunction(t.Name, paramsMap, strict)
			if t.Description != "" {
				funcTool.OfFunction.Description = openai.String(t.Description)
			}
			return funcTool
		}
	}
	return responses.ToolParamOfFunction(name, map[string]any{
		"type":                 "object",
		"properties":           map[string]any{},
		"additionalProperties": false,
	}, strict)
}

func extractToolDefinitions(content []message.Block) []*message.ToolDefinitionBlock {
	var defs []*message.ToolDefinitionBlock
	for _, block := range content {
		if tdb, ok := block.(*message.ToolDefinitionBlock); ok {
			defs = append(defs, tdb)
		} else if str, ok := block.(*message.ServerToolResult); ok {
			for _, b := range str.Content {
				if tdb, ok := b.(*message.ToolDefinitionBlock); ok {
					defs = append(defs, tdb)
				}
			}
		}
	}
	return defs
}

func toolDefinitionToParam(b *message.ToolDefinitionBlock, strict bool) responses.ToolUnionParam {
	var paramsMap map[string]any
	if b.InputSchema != nil {
		data, _ := json.Marshal(b.InputSchema)
		_ = json.Unmarshal(data, &paramsMap)
	}
	if paramsMap == nil {
		paramsMap = make(map[string]any)
	}
	if paramsMap["type"] == "object" {
		if paramsMap["properties"] == nil {
			paramsMap["properties"] = make(map[string]any)
		}
		if paramsMap["additionalProperties"] == nil {
			paramsMap["additionalProperties"] = false
		}
	}
	funcTool := responses.ToolParamOfFunction(b.Name, paramsMap, strict)
	if b.Description != "" {
		funcTool.OfFunction.Description = openai.String(b.Description)
	}
	return funcTool
}

func extractResponseID(msg message.Message) string {
	if meta := msg.GetMetadata(); meta != nil {
		if id, ok := meta[ResponseIDKey].(string); ok && id != "" {
			return id
		}
	}
	for _, block := range msg.GetContent() {
		switch b := block.(type) {
		case *message.TextBlock:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
		case *message.ThinkingBlock:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
		case *message.ToolCall:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
		case *message.ServerToolCall:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
		case *message.ServerToolResult:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
			for _, nested := range b.Content {
				if img, ok := nested.(*message.ImageBlock); ok && img != nil {
					if id, ok := img.Extras[ResponseIDKey].(string); ok && id != "" {
						return id
					}
				}
			}
		case *message.ImageBlock:
			if id, ok := b.Extras[ResponseIDKey].(string); ok && id != "" {
				return id
			}
		}
	}
	return msg.GetID()
}

func imageFormatToMIMEType(format string, data []byte) string {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "png":
		return "image/png"
	case "jpeg", "jpg":
		return "image/jpeg"
	case "webp":
		return "image/webp"
	case "gif":
		return "image/gif"
	case "svg":
		return "image/svg+xml"
	}
	if len(data) > 0 {
		return http.DetectContentType(data)
	}
	return "image/png"
}

// toFunctionCallOutput builds the output of a function call from a tool
// message. Text-only results stay a plain string. Results holding images,
// documents, or audio become an ordered list of text, image, file, and audio
// parts, which the Responses API accepts. Video is rejected: the API has no
// output part for it.
func toFunctionCallOutput(model string, m *message.Tool) (responses.ResponseInputItemFunctionCallOutputOutputUnionParam, error) {
	var out responses.ResponseInputItemFunctionCallOutputOutputUnionParam
	hasMedia := false
	for _, block := range m.Content {
		switch block.(type) {
		case *message.ImageBlock, *message.DocumentBlock, *message.AudioBlock:
			hasMedia = true
		case *message.VideoBlock:
			return out, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai tool messages do not support video blocks")
		}
	}
	if !hasMedia {
		toolStr, err := toToolStringWithModel(model, m)
		if err != nil {
			return out, err
		}
		out.OfString = openai.String(ensureValidContent(toolStr))
		return out, nil
	}

	var items responses.ResponseFunctionCallOutputItemListParam
	errorPrefix := ""
	if m.IsError {
		errorPrefix = "Error: "
	}
	for _, block := range m.Content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b == nil || b.Text == "" {
				continue
			}
			items = append(items, responses.ResponseFunctionCallOutputItemUnionParam{
				OfInputText: &responses.ResponseInputTextContentParam{Text: errorPrefix + b.Text},
			})
			errorPrefix = ""
		case *message.ImageBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return out, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing data, url and file id")
			}
			img := responses.ResponseInputImageContentParam{}
			switch {
			case b.FileID != "":
				img.FileID = openai.String(b.FileID)
			case b.URL != "":
				img.ImageURL = openai.String(b.URL)
			default:
				mime := b.MIMEType
				if mime == "" {
					mime = "image/jpeg"
				}
				img.ImageURL = openai.String("data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(b.Data))
			}
			items = append(items, responses.ResponseFunctionCallOutputItemUnionParam{OfInputImage: &img})
		case *message.DocumentBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return out, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "document block is empty: missing data, url and file id")
			}
			file := responses.ResponseInputFileContentParam{}
			switch {
			case b.FileID != "":
				file.FileID = openai.String(b.FileID)
			case b.URL != "":
				file.FileURL = openai.String(b.URL)
			default:
				file.FileData = openai.String(base64.StdEncoding.EncodeToString(b.Data))
			}
			items = append(items, responses.ResponseFunctionCallOutputItemUnionParam{OfInputFile: &file})
		case *message.AudioBlock:
			if b == nil || (b.FileID == "" && len(b.Data) == 0 && b.URL == "") {
				return out, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "audio block is empty: missing data, url and file id")
			}
			audioPart := responses.ResponseToolAudioParam{}
			switch {
			case b.FileID != "":
				audioPart.FileID = openai.String(b.FileID)
			case len(b.Data) > 0:
				mime := b.MIMEType
				if mime == "" {
					mime = "audio/wav"
				}
				audioPart.AudioURL = openai.String("data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(b.Data))
			default:
				if !strings.HasPrefix(b.URL, "data:") {
					return out, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai tool audio requires FileID, inline data, or a base64 data URL")
				}
				audioPart.AudioURL = openai.String(b.URL)
			}
			items = append(items, responses.ResponseFunctionCallOutputItemUnionParam{OfInputAudio: &audioPart})
		}
	}
	out.OfResponseFunctionCallOutputItemArray = items
	return out, nil
}

func toResponseUserInputItemWithModel(model string, m *message.User) (responses.ResponseInputItemUnionParam, error) {
	var contentList []responses.ResponseInputContentUnionParam
	for _, block := range m.Content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil {
				contentList = append(contentList, responses.ResponseInputContentParamOfInputText(b.Text))
			}
		case *message.ImageBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return responses.ResponseInputItemUnionParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing data, url and file id")
			}
			imageParam := responses.ResponseInputImageParam{}
			switch {
			case b.FileID != "":
				imageParam.FileID = openai.String(b.FileID)
			case b.URL != "":
				imageParam.ImageURL = openai.String(b.URL)
			default:
				mime := b.MIMEType
				if mime == "" {
					mime = "image/jpeg"
				}
				imageParam.ImageURL = openai.String(fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(b.Data)))
			}
			contentList = append(contentList, responses.ResponseInputContentUnionParam{
				OfInputImage: &imageParam,
			})
		case *message.AudioBlock:
			if b == nil || len(b.Data) == 0 {
				return responses.ResponseInputItemUnionParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "audio block is empty or URL-only: Responses API requires inline audio data")
			}
			format := "wav"
			if strings.Contains(b.MIMEType, "mp3") || strings.Contains(b.MIMEType, "mpeg") {
				format = "mp3"
			}
			contentList = append(contentList, param.Override[responses.ResponseInputContentUnionParam](
				responses.ResponseInputAudioParam{
					InputAudio: responses.ResponseInputAudioInputAudioParam{
						Data:   base64.StdEncoding.EncodeToString(b.Data),
						Format: format,
					},
				},
			))
		case *message.VideoBlock:
			return responses.ResponseInputItemUnionParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai responses API does not support video inputs")
		case *message.DocumentBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return responses.ResponseInputItemUnionParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "document block is empty: missing data, url and file id")
			}
			fileParam := responses.ResponseInputFileParam{}
			if b.FileID != "" {
				fileParam.FileID = openai.String(b.FileID)
			} else {
				if b.URL != "" {
					fileParam.FileURL = openai.String(b.URL)
				}
				if len(b.Data) > 0 {
					fileParam.FileData = openai.String(base64.StdEncoding.EncodeToString(b.Data))
				}
			}
			contentList = append(contentList, responses.ResponseInputContentUnionParam{
				OfInputFile: &fileParam,
			})
		}
	}

	if len(contentList) == 1 && contentList[0].OfInputText != nil {
		return responses.ResponseInputItemParamOfMessage(
			contentList[0].OfInputText.Text,
			responses.EasyInputMessageRoleUser,
		), nil
	}

	if len(contentList) > 0 {
		return responses.ResponseInputItemParamOfInputMessage(
			contentList,
			"user",
		), nil
	}

	return responses.ResponseInputItemParamOfMessage(
		"",
		responses.EasyInputMessageRoleUser,
	), nil
}
