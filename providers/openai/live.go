package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/param"
	oaiws "github.com/openai/openai-go/v4/packages/websocket"
	"github.com/openai/openai-go/v4/realtime"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var (
	_ live.Provider  = (*Provider)(nil)
	_ live.Extension = (*RealtimeOptions)(nil)
)

// RealtimeExtensionID is the unique extension ID for [RealtimeOptions].
const RealtimeExtensionID = "openai.realtime"

// RealtimeOptions configures OpenAI Realtime-specific parameters via
// [live.ConnectRequest.Extensions] or [live.Model.WithExtension].
type RealtimeOptions struct {
	NoiseReduction     string   `json:"noise_reduction,omitempty"`     // e.g. "near_field", "far_field"
	SemanticVAD        bool     `json:"semantic_vad,omitempty"`        // use semantic_vad instead of server_vad
	Eagerness          string   `json:"eagerness,omitempty"`           // semantic_vad eagerness: "low", "medium", "high", "auto"
	Speed              *float64 `json:"speed,omitempty"`               // output audio speed
	MaxOutputTokens    int      `json:"max_output_tokens,omitempty"`   // response max output tokens
	TranscriptionModel string   `json:"transcription_model,omitempty"` // e.g. "gpt-transcribe", "gpt-live-transcribe", "gpt-realtime-whisper"
	VoiceID            string   `json:"voice_id,omitempty"`            // custom voice ID
}

// ExtensionID returns [RealtimeExtensionID].
func (RealtimeOptions) ExtensionID() string { return RealtimeExtensionID }

// ConnectLive establishes a bidirectional OpenAI Realtime WebSocket session
// configured from req and returns a [live.Transport].
func (p *Provider) ConnectLive(ctx context.Context, req *live.ConnectRequest) (live.Transport, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("openai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("live: connect request cannot be nil")
	}
	if strings.TrimSpace(req.Model) == "" {
		return nil, fmt.Errorf("openai: live model cannot be empty")
	}

	opts := extractRealtimeOptions(req)
	sessionParam, outMIME, err := buildRealtimeSessionParam(req, opts)
	if err != nil {
		return nil, err
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(attribute.String("openai.api.type", "realtime"))

	conn, err := p.client.Realtime.Connect(ctx, realtime.RealtimeConnectionOptions{}, option.WithQuery("model", req.Model))
	if err != nil {
		return nil, classifyError(p.Name(), req.Model, err)
	}

	if err := conn.Send(ctx, realtime.RealtimeClientEventParamOfSessionUpdate(sessionParam)); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("openai: send realtime session.update: %w", err)
	}

	for _, msg := range req.Input.History {
		if err := sendRealtimeHistoryItem(ctx, conn, req.Model, msg); err != nil {
			_ = conn.Close()
			return nil, err
		}
	}

	recvCtx, recvCancel := context.WithCancel(context.Background())
	return &openaiLiveTransport{
		conn:         conn,
		providerName: p.Name(),
		model:        req.Model,
		outMIME:      outMIME,
		recvCtx:      recvCtx,
		recvCancel:   recvCancel,
	}, nil
}

type openaiLiveTransport struct {
	conn         *realtime.RealtimeConnection
	providerName string
	model        string
	outMIME      string

	recvCtx    context.Context
	recvCancel context.CancelFunc

	closed    atomic.Bool
	closeOnce sync.Once
	closeErr  error
}

func (t *openaiLiveTransport) Send(ctx context.Context, msgs ...message.Message) error {
	if t.closed.Load() {
		return live.ErrSessionClosed
	}
	if len(msgs) == 0 {
		return nil
	}

	var pendingToolBatch bool
	flushToolBatch := func() error {
		if !pendingToolBatch {
			return nil
		}
		pendingToolBatch = false
		return t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
			OfResponseCreate: &realtime.ResponseCreateEventParam{},
		})
	}

	for _, msg := range msgs {
		if msg == nil {
			continue
		}

		if toolMsg, ok := msg.(*message.Tool); ok {
			toolStr, err := toToolStringWithModel(t.model, toolMsg)
			if err != nil {
				return err
			}
			item := realtime.ConversationItemParamOfFunctionCallOutput(toolMsg.ToolCallID, ensureValidContent(toolStr))
			if err := t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
				OfConversationItemCreate: &realtime.ConversationItemCreateEventParam{Item: item},
			}); err != nil {
				return err
			}
			pendingToolBatch = true
			continue
		}

		if err := flushToolBatch(); err != nil {
			return err
		}

		switch m := msg.(type) {
		case *message.User:
			if err := t.sendUserMessage(ctx, m); err != nil {
				return err
			}
		case *message.Assistant:
			if err := sendRealtimeAssistantItem(ctx, t.conn, t.model, m); err != nil {
				return err
			}
		case *message.System:
			if err := validateNoMediaBlocks(t.model, "system messages", m.Content); err != nil {
				return err
			}
			session := realtime.RealtimeSessionCreateRequestParam{
				Instructions: param.NewOpt(m.Content.Text()),
			}
			if err := t.conn.Send(ctx, realtime.RealtimeClientEventParamOfSessionUpdate(session)); err != nil {
				return err
			}
		}
	}

	return flushToolBatch()
}

func (t *openaiLiveTransport) sendUserMessage(ctx context.Context, m *message.User) error {
	if m == nil || len(m.Content) == 0 {
		return nil
	}

	if isAudioOnlyBlocks(m.Content) {
		for _, blk := range m.Content {
			aud, ok := blk.(*message.AudioBlock)
			if !ok {
				continue
			}
			if aud == nil || len(aud.Data) == 0 {
				return profile.NewUnsupportedModalityError(t.providerName, t.model, profile.ModalityAudio, "openai realtime audio input requires inline audio bytes and does not support empty or URL-only audio blocks")
			}
			encoded := base64.StdEncoding.EncodeToString(aud.Data)
			if err := t.conn.Send(ctx, realtime.RealtimeClientEventParamOfInputAudioBufferAppend(encoded)); err != nil {
				return err
			}
		}
		return nil
	}

	parts, hasText, err := toRealtimeUserParts(t.model, m)
	if err != nil {
		return err
	}
	if len(parts) == 0 {
		return nil
	}

	item := realtime.RealtimeConversationItemUserMessageParam{
		Content: parts,
	}
	if err := t.conn.Send(ctx, realtime.RealtimeClientEventParamOfConversationItemCreate(item)); err != nil {
		return err
	}

	if hasText {
		return t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
			OfResponseCreate: &realtime.ResponseCreateEventParam{},
		})
	}
	return nil
}

func (t *openaiLiveTransport) Commit(ctx context.Context) error {
	if t.closed.Load() {
		return live.ErrSessionClosed
	}
	if err := t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
		OfInputAudioBufferCommit: &realtime.InputAudioBufferCommitEventParam{},
	}); err != nil {
		return err
	}
	return t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
		OfResponseCreate: &realtime.ResponseCreateEventParam{},
	})
}

func (t *openaiLiveTransport) Interrupt(ctx context.Context) error {
	if t.closed.Load() {
		return live.ErrSessionClosed
	}
	return t.conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
		OfResponseCancel: &realtime.ResponseCancelEventParam{},
	})
}

func (t *openaiLiveTransport) Events() iter.Seq2[live.Event, error] {
	return func(yield func(live.Event, error) bool) {
		var activeResponse bool

		for {
			if t.closed.Load() {
				return
			}

			ev, err := t.conn.Recv(t.recvCtx)
			if err != nil {
				if t.closed.Load() || isCleanRealtimeClose(err) {
					return
				}
				yield(nil, err)
				return
			}

			switch ev.Type {
			case "session.created":
				sc := ev.AsSessionCreatedEvent()
				if !yield(&live.ReadyEvent{
					SessionID: extractRealtimeSessionID(sc),
				}, nil) {
					return
				}

			case "response.created":
				activeResponse = true

			case "response.output_audio.delta":
				activeResponse = true
				e := ev.AsResponseAudioDeltaEvent()
				var audioBytes []byte
				if e.Delta != "" {
					var decErr error
					audioBytes, decErr = base64.StdEncoding.DecodeString(e.Delta)
					if decErr != nil {
						yield(nil, fmt.Errorf("openai: decode realtime output audio delta: %w", decErr))
						return
					}
				}
				chunk := message.AssistantChunk{
					Content: message.Content{
						&message.AudioBlock{
							ID:       e.ItemID,
							Data:     audioBytes,
							MIMEType: t.outMIME,
						},
					},
				}
				chunk.ID = e.ResponseID
				if !yield(&live.ChunkEvent{Chunk: chunk}, nil) {
					return
				}

			case "response.output_text.delta":
				activeResponse = true
				e := ev.AsResponseTextDeltaEvent()
				chunk := message.AssistantChunk{
					Content: message.Content{
						&message.TextBlock{
							Text: e.Delta,
						},
					},
				}
				chunk.ID = e.ResponseID
				if !yield(&live.ChunkEvent{Chunk: chunk}, nil) {
					return
				}

			case "response.output_audio_transcript.delta":
				activeResponse = true
				e := ev.AsResponseAudioTranscriptDeltaEvent()
				if !yield(&live.TranscriptEvent{
					Role:  message.RoleAssistant,
					Text:  e.Delta,
					Final: false,
				}, nil) {
					return
				}

			case "response.output_audio_transcript.done":
				e := ev.AsResponseAudioTranscriptDoneEvent()
				if !yield(&live.TranscriptEvent{
					Role:  message.RoleAssistant,
					Text:  e.Transcript,
					Final: true,
				}, nil) {
					return
				}

			case "conversation.item.input_audio_transcription.delta":
				e := ev.AsConversationItemInputAudioTranscriptionDeltaEvent()
				if !yield(&live.TranscriptEvent{
					Role:  message.RoleUser,
					Text:  e.Delta,
					Final: false,
				}, nil) {
					return
				}

			case "conversation.item.input_audio_transcription.completed":
				e := ev.AsConversationItemInputAudioTranscriptionCompletedEvent()
				if !yield(&live.TranscriptEvent{
					Role:  message.RoleUser,
					Text:  e.Transcript,
					Final: true,
				}, nil) {
					return
				}

			case "input_audio_buffer.speech_started":
				if !yield(&live.VADEvent{Speaking: true}, nil) {
					return
				}
				if activeResponse {
					activeResponse = false
					if !yield(&live.InterruptedEvent{Reason: "speech_started"}, nil) {
						return
					}
				}

			case "input_audio_buffer.speech_stopped":
				if !yield(&live.VADEvent{Speaking: false}, nil) {
					return
				}

			case "response.output_item.done":
				e := ev.AsResponseOutputItemDoneEvent()
				if e.Item.Type == "function_call" {
					activeResponse = true
					fc := e.Item.AsRealtimeConversationItemFunctionCall()
					var args map[string]any
					if strings.TrimSpace(fc.Arguments) != "" {
						if unmarshalErr := json.Unmarshal([]byte(fc.Arguments), &args); unmarshalErr != nil {
							yield(nil, fmt.Errorf("openai: decode realtime function call arguments for %q: %w", fc.Name, unmarshalErr))
							return
						}
					}
					if args == nil {
						args = map[string]any{}
					}
					callID := fc.CallID
					if callID == "" {
						callID = fc.ID
					}
					chunk := message.AssistantChunk{
						Content: message.Content{
							&message.ToolCall{
								ID:   callID,
								Name: fc.Name,
								Args: args,
							},
						},
					}
					chunk.ID = e.ResponseID
					if !yield(&live.ChunkEvent{Chunk: chunk}, nil) {
						return
					}
				}

			case "response.done":
				activeResponse = false
				e := ev.AsResponseDoneEvent()
				metrics := toRealtimeTokenMetrics(e.Response.Usage)
				if e.Response.Status == realtime.RealtimeResponseStatusCancelled {
					if !yield(&live.InterruptedEvent{Reason: "cancelled"}, nil) {
						return
					}
				}
				if !yield(&live.TurnCompleteEvent{Metrics: metrics}, nil) {
					return
				}

			case "error":
				e := ev.AsRealtimeErrorEvent()
				if !yield(nil, formatRealtimeError(t.providerName, t.model, e.Error)) {
					return
				}
			}
		}
	}
}

func (t *openaiLiveTransport) Close() error {
	t.closeOnce.Do(func() {
		t.closed.Store(true)
		if t.recvCancel != nil {
			t.recvCancel()
		}
		if t.conn != nil {
			t.closeErr = t.conn.Close()
		}
	})
	return t.closeErr
}

func extractRealtimeOptions(req *live.ConnectRequest) RealtimeOptions {
	if req == nil || req.Extensions == nil {
		return RealtimeOptions{}
	}
	ext, ok := req.Extensions[RealtimeExtensionID]
	if !ok || ext == nil {
		return RealtimeOptions{}
	}
	switch o := ext.(type) {
	case RealtimeOptions:
		return o
	case *RealtimeOptions:
		if o != nil {
			return *o
		}
	}
	return RealtimeOptions{}
}

func buildRealtimeSessionParam(req *live.ConnectRequest, opts RealtimeOptions) (realtime.RealtimeSessionCreateRequestParam, string, error) {
	session := realtime.RealtimeSessionCreateRequestParam{}

	if req.Input.Instructions != "" {
		session.Instructions = param.NewOpt(req.Input.Instructions)
	}

	if modalities := toRealtimeOutputModalities(req.Config.Modalities); len(modalities) > 0 {
		session.OutputModalities = modalities
	}

	if inFmt, _, ok, err := toRealtimeAudioFormatParam(req.Model, req.Config.InputFormat); err != nil {
		return realtime.RealtimeSessionCreateRequestParam{}, "", err
	} else if ok {
		session.Audio.Input.Format = inFmt
	}

	if opts.NoiseReduction != "" {
		session.Audio.Input.NoiseReduction = realtime.RealtimeAudioConfigInputNoiseReductionParam{
			Type: realtime.NoiseReductionType(opts.NoiseReduction),
		}
	}

	if req.Config.TranscribeIn || opts.TranscriptionModel != "" {
		txModel := realtime.AudioTranscriptionModel(opts.TranscriptionModel)
		if txModel == "" {
			txModel = realtime.AudioTranscriptionModelGPTTranscribe
		}
		session.Audio.Input.Transcription = realtime.AudioTranscriptionParam{
			Model: txModel,
		}
	}

	if td, ok, err := toRealtimeTurnDetection(req.Config.TurnDetection, opts); err != nil {
		return realtime.RealtimeSessionCreateRequestParam{}, "", err
	} else if ok {
		session.Audio.Input.TurnDetection = td
	}

	outMIME := "audio/pcm;rate=24000"
	if outFmt, mime, ok, err := toRealtimeAudioFormatParam(req.Model, req.Config.OutputFormat); err != nil {
		return realtime.RealtimeSessionCreateRequestParam{}, "", err
	} else if ok {
		session.Audio.Output.Format = outFmt
		outMIME = mime
	}

	if opts.VoiceID != "" {
		session.Audio.Output.Voice = realtime.RealtimeAudioConfigOutputVoiceUnionParam{
			OfRealtimeAudioConfigOutputVoiceID: &realtime.RealtimeAudioConfigOutputVoiceIDParam{
				ID: opts.VoiceID,
			},
		}
	} else if req.Config.Voice != "" {
		session.Audio.Output.Voice = realtime.RealtimeAudioConfigOutputVoiceUnionParam{
			OfString: param.NewOpt(req.Config.Voice),
		}
	}

	if opts.Speed != nil {
		session.Audio.Output.Speed = param.NewOpt(*opts.Speed)
	}

	if len(req.Input.Tools) > 0 {
		session.Tools = toRealtimeTools(req.Input.Tools)
	}

	if opts.MaxOutputTokens > 0 {
		session.MaxOutputTokens = realtime.RealtimeSessionCreateRequestMaxOutputTokensUnionParam{
			OfInt: param.NewOpt(int64(opts.MaxOutputTokens)),
		}
	}

	return session, outMIME, nil
}

func toRealtimeOutputModalities(modalities []profile.Modality) []string {
	if len(modalities) == 0 {
		return nil
	}
	var hasAudio, hasText bool
	for _, m := range modalities {
		switch m {
		case profile.ModalityAudio:
			hasAudio = true
		case profile.ModalityText:
			hasText = true
		}
	}
	if hasAudio {
		return []string{"audio"}
	}
	if hasText {
		return []string{"text"}
	}
	return nil
}

func toRealtimeAudioFormatParam(model string, f live.AudioFormat) (realtime.RealtimeAudioFormatsUnionParam, string, bool, error) {
	enc := strings.ToLower(strings.TrimSpace(f.Encoding))
	if enc == "" && f.SampleRate <= 0 {
		return realtime.RealtimeAudioFormatsUnionParam{}, "", false, nil
	}

	switch enc {
	case "", "pcm16", "pcm", "l16", "audio/pcm":
		rate := int64(f.SampleRate)
		if rate <= 0 {
			rate = 24000
		}
		return realtime.RealtimeAudioFormatsUnionParam{
			OfAudioPCM: &realtime.RealtimeAudioFormatsAudioPCMParam{
				Rate: rate,
				Type: "audio/pcm",
			},
		}, fmt.Sprintf("audio/pcm;rate=%d", rate), true, nil

	case "pcmu", "ulaw", "g711_ulaw", "audio/pcmu":
		return realtime.RealtimeAudioFormatsUnionParam{
			OfAudioPCMU: &realtime.RealtimeAudioFormatsAudioPCMUParam{
				Type: "audio/pcmu",
			},
		}, "audio/pcmu", true, nil

	case "pcma", "alaw", "g711_alaw", "audio/pcma":
		return realtime.RealtimeAudioFormatsUnionParam{
			OfAudioPCMA: &realtime.RealtimeAudioFormatsAudioPCMAParam{
				Type: "audio/pcma",
			},
		}, "audio/pcma", true, nil

	default:
		return realtime.RealtimeAudioFormatsUnionParam{}, "", false, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, fmt.Sprintf("unsupported realtime audio encoding %q", f.Encoding))
	}
}

func toRealtimeTurnDetection(td *live.TurnDetection, opts RealtimeOptions) (realtime.RealtimeAudioInputTurnDetectionUnionParam, bool, error) {
	if td == nil {
		if !opts.SemanticVAD {
			return realtime.RealtimeAudioInputTurnDetectionUnionParam{}, false, nil
		}
		sv := &realtime.RealtimeAudioInputTurnDetectionSemanticVadParam{
			CreateResponse: param.NewOpt(true),
		}
		if opts.Eagerness != "" {
			sv.Eagerness = opts.Eagerness
		}
		return realtime.RealtimeAudioInputTurnDetectionUnionParam{
			OfSemanticVad: sv,
		}, true, nil
	}

	mode := strings.ToLower(strings.TrimSpace(td.Mode))
	switch mode {
	case "manual":
		return param.NullStruct[realtime.RealtimeAudioInputTurnDetectionUnionParam](), true, nil
	case "", "auto":
		if opts.SemanticVAD {
			sv := &realtime.RealtimeAudioInputTurnDetectionSemanticVadParam{
				CreateResponse: param.NewOpt(true),
			}
			if opts.Eagerness != "" {
				sv.Eagerness = opts.Eagerness
			}
			if td.Interruptible != nil {
				sv.InterruptResponse = param.NewOpt(*td.Interruptible)
			}
			return realtime.RealtimeAudioInputTurnDetectionUnionParam{
				OfSemanticVad: sv,
			}, true, nil
		}

		sv := &realtime.RealtimeAudioInputTurnDetectionServerVadParam{
			CreateResponse: param.NewOpt(true),
		}
		if td.SilenceDuration > 0 {
			sv.SilenceDurationMs = param.NewOpt(td.SilenceDuration.Milliseconds())
		}
		if td.Interruptible != nil {
			sv.InterruptResponse = param.NewOpt(*td.Interruptible)
		}
		return realtime.RealtimeAudioInputTurnDetectionUnionParam{
			OfServerVad: sv,
		}, true, nil
	default:
		return realtime.RealtimeAudioInputTurnDetectionUnionParam{}, false, fmt.Errorf("openai: unsupported realtime turn detection mode %q", td.Mode)
	}
}

func toRealtimeTools(defs []tool.Definition) realtime.RealtimeToolsConfigParam {
	tools := make(realtime.RealtimeToolsConfigParam, 0, len(defs))
	for _, t := range defs {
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
		}

		tools = append(tools, realtime.RealtimeToolsConfigUnionParam{
			OfFunction: &realtime.RealtimeFunctionToolParam{
				Name:        param.NewOpt(t.Name),
				Description: param.NewOpt(t.Description),
				Parameters:  paramsMap,
				Type:        realtime.RealtimeFunctionToolTypeFunction,
			},
		})
	}
	return tools
}

func sendRealtimeHistoryItem(ctx context.Context, conn *realtime.RealtimeConnection, model string, msg message.Message) error {
	if msg == nil {
		return nil
	}
	switch m := msg.(type) {
	case *message.User:
		parts, _, err := toRealtimeUserParts(model, m)
		if err != nil {
			return err
		}
		if len(parts) == 0 {
			return nil
		}
		item := realtime.RealtimeConversationItemUserMessageParam{Content: parts}
		return conn.Send(ctx, realtime.RealtimeClientEventParamOfConversationItemCreate(item))
	case *message.Assistant:
		return sendRealtimeAssistantItem(ctx, conn, model, m)
	case *message.Tool:
		toolStr, err := toToolStringWithModel(model, m)
		if err != nil {
			return err
		}
		item := realtime.ConversationItemParamOfFunctionCallOutput(m.ToolCallID, ensureValidContent(toolStr))
		return conn.Send(ctx, realtime.RealtimeClientEventUnionParam{
			OfConversationItemCreate: &realtime.ConversationItemCreateEventParam{Item: item},
		})
	case *message.System:
		if err := validateNoMediaBlocks(model, "system messages", m.Content); err != nil {
			return err
		}
		txt := m.Content.Text()
		if txt == "" {
			return nil
		}
		item := realtime.RealtimeConversationItemSystemMessageParam{
			Content: []realtime.RealtimeConversationItemSystemMessageContentParam{
				{
					Type: "input_text",
					Text: param.NewOpt(txt),
				},
			},
		}
		return conn.Send(ctx, realtime.RealtimeClientEventParamOfConversationItemCreate(item))
	default:
		return nil
	}
}

func sendRealtimeAssistantItem(ctx context.Context, conn *realtime.RealtimeConnection, model string, m *message.Assistant) error {
	if m == nil || len(m.Content) == 0 {
		return nil
	}
	var textParts []realtime.RealtimeConversationItemAssistantMessageContentParam
	var toolCalls []*message.ToolCall

	for _, blk := range m.Content {
		switch b := blk.(type) {
		case *message.TextBlock:
			if b != nil && b.Text != "" {
				textParts = append(textParts, realtime.RealtimeConversationItemAssistantMessageContentParam{
					Type: "output_text",
					Text: param.NewOpt(b.Text),
				})
			}
		case *message.ToolCall:
			if b != nil {
				toolCalls = append(toolCalls, b)
			}
		case *message.ImageBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "openai realtime assistant history items do not support image blocks")
		case *message.VideoBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai realtime assistant history items do not support video blocks")
		case *message.DocumentBlock:
			return profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "openai realtime assistant history items do not support document blocks")
		}
	}

	if len(textParts) > 0 {
		item := realtime.RealtimeConversationItemAssistantMessageParam{Content: textParts}
		if err := conn.Send(ctx, realtime.RealtimeClientEventParamOfConversationItemCreate(item)); err != nil {
			return err
		}
	}
	for _, tc := range toolCalls {
		args := "{}"
		if len(tc.Args) > 0 {
			if encoded, err := json.Marshal(tc.Args); err == nil {
				args = string(encoded)
			}
		}
		item := realtime.RealtimeConversationItemFunctionCallParam{
			CallID:    param.NewOpt(tc.ID),
			Name:      tc.Name,
			Arguments: args,
		}
		if err := conn.Send(ctx, realtime.RealtimeClientEventParamOfConversationItemCreate(item)); err != nil {
			return err
		}
	}
	return nil
}

func isAudioOnlyBlocks(content message.Content) bool {
	if len(content) == 0 {
		return false
	}
	var hasAudio bool
	for _, blk := range content {
		if blk == nil {
			continue
		}
		if _, ok := blk.(*message.AudioBlock); !ok {
			return false
		}
		hasAudio = true
	}
	return hasAudio
}

func toRealtimeUserParts(model string, m *message.User) ([]realtime.RealtimeConversationItemUserMessageContentParam, bool, error) {
	if m == nil {
		return nil, false, nil
	}
	var parts []realtime.RealtimeConversationItemUserMessageContentParam
	var hasText bool

	for _, blk := range m.Content {
		switch b := blk.(type) {
		case *message.TextBlock:
			if b != nil {
				hasText = true
				parts = append(parts, realtime.RealtimeConversationItemUserMessageContentParam{
					Type: "input_text",
					Text: param.NewOpt(b.Text),
				})
			}
		case *message.ImageBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0) {
				return nil, false, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing both data and url")
			}
			imgURL := b.URL
			if imgURL == "" {
				mimeType := b.MIMEType
				if mimeType == "" {
					mimeType = "image/jpeg"
				}
				imgURL = fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(b.Data))
			}
			parts = append(parts, realtime.RealtimeConversationItemUserMessageContentParam{
				Type:     "input_image",
				ImageURL: param.NewOpt(imgURL),
			})
		case *message.AudioBlock:
			if b == nil || len(b.Data) == 0 {
				return nil, false, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai realtime audio input requires inline audio bytes and does not support empty or URL-only audio blocks")
			}
			part := realtime.RealtimeConversationItemUserMessageContentParam{
				Type:  "input_audio",
				Audio: param.NewOpt(base64.StdEncoding.EncodeToString(b.Data)),
			}
			if b.Transcript != "" {
				part.Transcript = param.NewOpt(b.Transcript)
			}
			parts = append(parts, part)
		case *message.VideoBlock:
			return nil, false, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai realtime API does not support video inputs")
		case *message.DocumentBlock:
			return nil, false, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "openai realtime API does not support document inputs")
		}
	}

	return parts, hasText, nil
}

func extractRealtimeSessionID(sc realtime.SessionCreatedEvent) string {
	if raw := sc.Session.RawJSON(); raw != "" {
		var meta struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal([]byte(raw), &meta); err == nil && meta.ID != "" {
			return meta.ID
		}
	}
	return ""
}

func toRealtimeTokenMetrics(u realtime.RealtimeResponseUsage) *message.TokenMetrics {
	if u.TotalTokens == 0 && u.InputTokens == 0 && u.OutputTokens == 0 {
		return nil
	}
	total := int(u.TotalTokens)
	if total == 0 {
		total = int(u.InputTokens + u.OutputTokens)
	}
	return &message.TokenMetrics{
		TotalTokens: total,
		Tokens: message.TokenDetails{
			Input:     int(u.InputTokens),
			Output:    int(u.OutputTokens),
			CacheRead: int(u.InputTokenDetails.CachedTokens),
		},
	}
}

func formatRealtimeError(provider, model string, e realtime.RealtimeError) error {
	if overflowErr := classifyErrorCode(provider, model, e.Code, e.Message); overflowErr != nil {
		return overflowErr
	}
	var details []string
	if e.Code != "" {
		details = append(details, e.Code)
	} else if e.Type != "" {
		details = append(details, e.Type)
	}
	if e.Param != "" {
		details = append(details, "param="+e.Param)
	}
	if len(details) > 0 && e.Message != "" {
		return fmt.Errorf("openai realtime error (%s): %s", strings.Join(details, ", "), e.Message)
	}
	if e.Message != "" {
		return fmt.Errorf("openai realtime error: %s", e.Message)
	}
	if len(details) > 0 {
		return fmt.Errorf("openai realtime error (%s)", strings.Join(details, ", "))
	}
	return errors.New("openai realtime error")
}

func isCleanRealtimeClose(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, oaiws.ErrClosed) || errors.Is(err, context.Canceled) {
		return true
	}
	msg := err.Error()
	return strings.Contains(msg, "StatusNormalClosure") || strings.Contains(msg, "StatusGoingAway")
}
