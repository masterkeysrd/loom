package loomgenai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/gorilla/websocket"
	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"
)

var (
	_ live.Provider  = (*Provider)(nil)
	_ live.Extension = (*LiveOptions)(nil)
)

// LiveExtensionID is the extension identifier for [LiveOptions].
const LiveExtensionID = "google-genai.live"

// LiveOptions is a [live.Extension] that configures Google Gemini Live
// bidirectional session parameters.
type LiveOptions struct {
	ResumptionHandle         string
	EnableAffectiveDialog    *bool
	ProactiveAudio           *bool
	Thinking                 *llm.ThinkingConfig
	ContextWindowCompression bool
	MediaResolution          genai.MediaResolution
	Seed                     *int32
	Temperature              *float32
	TopP                     *float32
	TopK                     *float32
	MaxOutputTokens          int32
	LanguageCode             string
	MultiSpeaker             []SpeakerVoice
	ExplicitVADSignal        *bool
}

// ExtensionID returns [LiveExtensionID].
func (LiveOptions) ExtensionID() string { return LiveExtensionID }

// ConnectLive establishes a bidirectional Gemini Live WebSocket session and
// returns a [live.Transport] over the connection.
func (p *Provider) ConnectLive(ctx context.Context, req *live.ConnectRequest) (live.Transport, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("genai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("genai: live connect request cannot be nil")
	}
	if strings.TrimSpace(req.Model) == "" {
		return nil, fmt.Errorf("genai: model cannot be empty")
	}

	opts := extractLiveOptions(req.Extensions)
	cfg, err := buildLiveConnectConfig(req, opts)
	if err != nil {
		return nil, err
	}

	historyTurns, err := buildLiveHistoryTurns(req.Model, req.Input.History, cfg)
	if err != nil {
		return nil, err
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(attribute.String("genai.api.type", "live"))

	session, err := p.client.Live.Connect(ctx, req.Model, cfg)
	if err != nil {
		return nil, fmt.Errorf("genai: connect live: %w", err)
	}

	if len(historyTurns) > 0 {
		if err := session.SendClientContent(genai.LiveClientContentInput{
			Turns:        historyTurns,
			TurnComplete: new(false),
		}); err != nil {
			_ = session.Close()
			return nil, fmt.Errorf("genai: seed live history: %w", err)
		}
	}

	inputMIME := req.Config.InputFormat.MIMEType()
	if inputMIME == "" {
		inputMIME = "audio/pcm;rate=16000"
	}

	manualVAD := req.Config.TurnDetection != nil && strings.EqualFold(strings.TrimSpace(req.Config.TurnDetection.Mode), "manual")

	return &genaiLiveTransport{
		session:   session,
		model:     req.Model,
		inputMIME: inputMIME,
		manualVAD: manualVAD,
	}, nil
}

func extractLiveOptions(extensions map[string]live.Extension) LiveOptions {
	if len(extensions) == 0 {
		return LiveOptions{}
	}
	ext, ok := extensions[LiveExtensionID]
	if !ok || ext == nil {
		return LiveOptions{}
	}
	switch v := ext.(type) {
	case LiveOptions:
		return v
	case *LiveOptions:
		if v != nil {
			return *v
		}
	}
	return LiveOptions{}
}

func buildLiveConnectConfig(req *live.ConnectRequest, opts LiveOptions) (*genai.LiveConnectConfig, error) {
	cfg := &genai.LiveConnectConfig{}

	if len(req.Config.Modalities) > 0 {
		modalities := make([]genai.Modality, 0, len(req.Config.Modalities))
		for _, m := range req.Config.Modalities {
			switch m {
			case profile.ModalityAudio:
				modalities = append(modalities, genai.ModalityAudio)
			case profile.ModalityText:
				modalities = append(modalities, genai.ModalityText)
			case profile.ModalityImage:
				modalities = append(modalities, genai.ModalityImage)
			case profile.ModalityVideo:
				modalities = append(modalities, genai.ModalityVideo)
			default:
				return nil, profile.NewUnsupportedModalityError(providerName, req.Model, m, "unsupported live response modality")
			}
		}
		cfg.ResponseModalities = modalities
	}

	if req.Input.Instructions != "" {
		cfg.SystemInstruction = &genai.Content{
			Parts: []*genai.Part{{Text: req.Input.Instructions}},
		}
	}

	if len(req.Input.Tools) > 0 {
		gt, err := toGenaiTools(req.Input.Tools)
		if err != nil {
			return nil, fmt.Errorf("genai: convert live tools: %w", err)
		}
		cfg.Tools = []*genai.Tool{gt}
	}

	if req.Config.Voice != "" && len(opts.MultiSpeaker) > 0 {
		return nil, fmt.Errorf("genai: live Voice and MultiSpeaker cannot both be set")
	}
	if req.Config.Voice != "" || len(opts.MultiSpeaker) > 0 || opts.LanguageCode != "" {
		speechCfg := &genai.SpeechConfig{
			LanguageCode: opts.LanguageCode,
		}
		if len(opts.MultiSpeaker) > 0 {
			speakerCfgs := make([]*genai.SpeakerVoiceConfig, 0, len(opts.MultiSpeaker))
			for _, sv := range opts.MultiSpeaker {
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
		} else if req.Config.Voice != "" {
			speechCfg.VoiceConfig = &genai.VoiceConfig{
				PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
					VoiceName: req.Config.Voice,
				},
			}
		}
		cfg.SpeechConfig = speechCfg
	}

	if req.Config.TranscribeIn {
		cfg.InputAudioTranscription = &genai.AudioTranscriptionConfig{}
	}
	if req.Config.TranscribeOut {
		cfg.OutputAudioTranscription = &genai.AudioTranscriptionConfig{}
	}

	if td := req.Config.TurnDetection; td != nil {
		ric := &genai.RealtimeInputConfig{}
		aad := &genai.AutomaticActivityDetection{}
		var hasAAD bool

		if strings.EqualFold(strings.TrimSpace(td.Mode), "manual") {
			aad.Disabled = true
			hasAAD = true
		}
		if td.SilenceDuration > 0 {
			aad.SilenceDurationMs = new(int32(td.SilenceDuration.Milliseconds()))
			hasAAD = true
		}
		if hasAAD {
			ric.AutomaticActivityDetection = aad
		}
		if td.Interruptible != nil {
			if *td.Interruptible {
				ric.ActivityHandling = genai.ActivityHandlingStartOfActivityInterrupts
			} else {
				ric.ActivityHandling = genai.ActivityHandlingNoInterruption
			}
		}
		if ric.AutomaticActivityDetection != nil || ric.ActivityHandling != "" {
			cfg.RealtimeInputConfig = ric
		}
	}

	if opts.ResumptionHandle != "" {
		cfg.SessionResumption = &genai.SessionResumptionConfig{
			Handle: opts.ResumptionHandle,
		}
	}
	if opts.EnableAffectiveDialog != nil {
		cfg.EnableAffectiveDialog = new(*opts.EnableAffectiveDialog)
	}
	if opts.ProactiveAudio != nil {
		cfg.Proactivity = &genai.ProactivityConfig{
			ProactiveAudio: new(*opts.ProactiveAudio),
		}
	}
	if opts.Thinking != nil {
		tc := &genai.ThinkingConfig{}
		if opts.Thinking.Enabled {
			tc.IncludeThoughts = true
		}
		if opts.Thinking.Budget > 0 {
			tc.IncludeThoughts = true
			tc.ThinkingBudget = new(int32(opts.Thinking.Budget))
		}
		if opts.Thinking.Effort != "" {
			tc.IncludeThoughts = true
			tc.ThinkingLevel = genai.ThinkingLevel(strings.ToUpper(strings.TrimSpace(opts.Thinking.Effort)))
		}
		cfg.ThinkingConfig = tc
	}
	if opts.ContextWindowCompression {
		cfg.ContextWindowCompression = &genai.ContextWindowCompressionConfig{
			SlidingWindow: &genai.SlidingWindow{},
		}
	}
	if opts.MediaResolution != "" {
		cfg.MediaResolution = opts.MediaResolution
	}
	if opts.Seed != nil {
		cfg.Seed = new(*opts.Seed)
	}
	if opts.Temperature != nil {
		cfg.Temperature = new(*opts.Temperature)
	}
	if opts.TopP != nil {
		cfg.TopP = new(*opts.TopP)
	}
	if opts.TopK != nil {
		cfg.TopK = new(*opts.TopK)
	}
	if opts.MaxOutputTokens > 0 {
		cfg.MaxOutputTokens = opts.MaxOutputTokens
	}
	if opts.ExplicitVADSignal != nil {
		cfg.ExplicitVADSignal = new(*opts.ExplicitVADSignal)
	}

	return cfg, nil
}

func buildLiveHistoryTurns(model string, history message.MessageList, cfg *genai.LiveConnectConfig) ([]*genai.Content, error) {
	if len(history) == 0 {
		return nil, nil
	}

	var turns []*genai.Content
	var activeToolTurn *genai.Content

	for i, msg := range history {
		if msg == nil {
			continue
		}
		switch v := msg.(type) {
		case *message.System:
			activeToolTurn = nil
			text, err := extractSystemText(model, v.Content)
			if err != nil {
				return nil, fmt.Errorf("genai: history system message at index %d: %w", i, err)
			}
			if cfg.SystemInstruction == nil {
				cfg.SystemInstruction = &genai.Content{Parts: []*genai.Part{{Text: text}}}
			} else if text != "" {
				cfg.SystemInstruction.Parts[0].Text += "\n" + text
			}
		case *message.User:
			activeToolTurn = nil
			parts, err := toUserParts(v.GetContent())
			if err != nil {
				return nil, fmt.Errorf("genai: history user message at index %d: %w", i, err)
			}
			if len(parts) > 0 {
				turns = append(turns, &genai.Content{Role: "user", Parts: parts})
			}
		case *message.Assistant:
			activeToolTurn = nil
			parts, err := toModelPartsForModel(model, v.GetContent())
			if err != nil {
				return nil, fmt.Errorf("genai: history assistant message at index %d: %w", i, err)
			}
			if len(parts) > 0 {
				turns = append(turns, &genai.Content{Role: "model", Parts: parts})
			}
		case *message.Tool:
			part, err := toFunctionResponsePart(v)
			if err != nil {
				return nil, fmt.Errorf("genai: history tool message at index %d: %w", i, err)
			}
			if activeToolTurn != nil {
				activeToolTurn.Parts = append(activeToolTurn.Parts, part)
			} else {
				activeToolTurn = &genai.Content{Role: "user", Parts: []*genai.Part{part}}
				turns = append(turns, activeToolTurn)
			}
		default:
			return nil, fmt.Errorf("genai: unsupported history message type at index %d: %T", i, msg)
		}
	}

	return turns, nil
}

type genaiLiveTransport struct {
	session   *genai.Session
	model     string
	inputMIME string
	manualVAD bool

	sendMu    sync.Mutex
	closed    atomic.Bool
	closeOnce sync.Once
	closeErr  error
}

func (t *genaiLiveTransport) Send(ctx context.Context, msgs ...message.Message) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if t.closed.Load() {
		return live.ErrSessionClosed
	}
	if len(msgs) == 0 {
		return nil
	}

	t.sendMu.Lock()
	defer t.sendMu.Unlock()

	if t.closed.Load() {
		return live.ErrSessionClosed
	}

	var pendingTools []*genai.FunctionResponse
	flushTools := func() error {
		if len(pendingTools) == 0 {
			return nil
		}
		frs := pendingTools
		pendingTools = nil
		if err := t.session.SendToolResponse(genai.LiveToolResponseInput{
			FunctionResponses: frs,
		}); err != nil {
			return fmt.Errorf("genai: send tool response: %w", err)
		}
		return nil
	}

	for i, msg := range msgs {
		if msg == nil {
			continue
		}
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return err
			}
		}

		if tm, ok := msg.(*message.Tool); ok {
			part, err := toFunctionResponsePart(tm)
			if err != nil {
				return fmt.Errorf("genai: tool message at index %d: %w", i, err)
			}
			pendingTools = append(pendingTools, part.FunctionResponse)
			continue
		}

		if err := flushTools(); err != nil {
			return err
		}

		switch v := msg.(type) {
		case *message.User:
			if err := t.sendUserMessage(v); err != nil {
				return err
			}
		case *message.System:
			text, err := extractSystemText(t.model, v.Content)
			if err != nil {
				return err
			}
			if err := t.session.SendContextUpdate(genai.LiveClientContextUpdate{
				SystemInstruction: &genai.Content{Parts: []*genai.Part{{Text: text}}},
			}); err != nil {
				return fmt.Errorf("genai: send context update: %w", err)
			}
		case *message.Assistant:
			parts, err := toModelPartsForModel(t.model, v.GetContent())
			if err != nil {
				return fmt.Errorf("genai: convert assistant message: %w", err)
			}
			if len(parts) > 0 {
				if err := t.session.SendClientContent(genai.LiveClientContentInput{
					Turns:        []*genai.Content{{Role: "model", Parts: parts}},
					TurnComplete: new(false),
				}); err != nil {
					return fmt.Errorf("genai: send assistant turn: %w", err)
				}
			}
		default:
			return fmt.Errorf("genai: unsupported live message type at index %d: %T", i, msg)
		}
	}

	return flushTools()
}

func (t *genaiLiveTransport) sendUserMessage(u *message.User) error {
	content := u.GetContent()
	if len(content) == 0 {
		return nil
	}

	if isRealtimeMediaOnly(content) {
		for _, blk := range content {
			switch b := blk.(type) {
			case *message.AudioBlock:
				if b == nil || len(b.Data) == 0 {
					return profile.NewUnsupportedModalityError(providerName, t.model, profile.ModalityAudio, "realtime audio input requires inline bytes; URL-only or empty blocks are not supported")
				}
				mimeType := strings.TrimSpace(b.MIMEType)
				if mimeType == "" {
					mimeType = t.inputMIME
				}
				if err := t.session.SendRealtimeInput(genai.LiveRealtimeInput{
					Audio: &genai.Blob{Data: b.Data, MIMEType: mimeType},
				}); err != nil {
					return fmt.Errorf("genai: send realtime audio: %w", err)
				}
			case *message.ImageBlock:
				if b == nil || len(b.Data) == 0 {
					return profile.NewUnsupportedModalityError(providerName, t.model, profile.ModalityImage, "realtime image input requires inline bytes; URL-only or empty blocks are not supported")
				}
				mimeType := strings.TrimSpace(b.MIMEType)
				if mimeType == "" {
					mimeType = http.DetectContentType(b.Data)
					if !strings.HasPrefix(strings.ToLower(mimeType), "image/") {
						mimeType = "image/jpeg"
					}
				}
				if err := t.session.SendRealtimeInput(genai.LiveRealtimeInput{
					Video: &genai.Blob{Data: b.Data, MIMEType: mimeType},
				}); err != nil {
					return fmt.Errorf("genai: send realtime image: %w", err)
				}
			case *message.VideoBlock:
				if b == nil || len(b.Data) == 0 {
					return profile.NewUnsupportedModalityError(providerName, t.model, profile.ModalityVideo, "realtime video input requires inline bytes; URL-only or empty blocks are not supported")
				}
				mimeType := strings.TrimSpace(b.MIMEType)
				if mimeType == "" {
					mimeType = http.DetectContentType(b.Data)
				}
				var input genai.LiveRealtimeInput
				if strings.HasPrefix(strings.ToLower(mimeType), "image/") {
					input = genai.LiveRealtimeInput{
						Video: &genai.Blob{Data: b.Data, MIMEType: mimeType},
					}
				} else {
					if mimeType == "" || mimeType == "application/octet-stream" {
						mimeType = "video/mp4"
					}
					input = genai.LiveRealtimeInput{
						Media: &genai.Blob{Data: b.Data, MIMEType: mimeType},
					}
				}
				if err := t.session.SendRealtimeInput(input); err != nil {
					return fmt.Errorf("genai: send realtime video: %w", err)
				}
			}
		}
		return nil
	}

	parts, err := toUserParts(content)
	if err != nil {
		return fmt.Errorf("genai: convert user message: %w", err)
	}
	if len(parts) == 0 {
		return nil
	}
	if err := t.session.SendClientContent(genai.LiveClientContentInput{
		Turns:        []*genai.Content{{Role: "user", Parts: parts}},
		TurnComplete: new(true),
	}); err != nil {
		return fmt.Errorf("genai: send client content: %w", err)
	}
	return nil
}

func isRealtimeMediaOnly(content message.Content) bool {
	if len(content) == 0 {
		return false
	}
	for _, blk := range content {
		switch blk.(type) {
		case *message.AudioBlock, *message.ImageBlock, *message.VideoBlock:
		default:
			return false
		}
	}
	return true
}

func (t *genaiLiveTransport) Commit(ctx context.Context) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if t.closed.Load() {
		return live.ErrSessionClosed
	}

	t.sendMu.Lock()
	defer t.sendMu.Unlock()

	if t.closed.Load() {
		return live.ErrSessionClosed
	}

	var input genai.LiveRealtimeInput
	if t.manualVAD {
		input = genai.LiveRealtimeInput{ActivityEnd: &genai.ActivityEnd{}}
	} else {
		input = genai.LiveRealtimeInput{AudioStreamEnd: true}
	}
	if err := t.session.SendRealtimeInput(input); err != nil {
		return fmt.Errorf("genai: commit live turn: %w", err)
	}
	return nil
}

func (t *genaiLiveTransport) Interrupt(ctx context.Context) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if t.closed.Load() {
		return live.ErrSessionClosed
	}
	if !t.manualVAD {
		return nil
	}

	t.sendMu.Lock()
	defer t.sendMu.Unlock()

	if t.closed.Load() {
		return live.ErrSessionClosed
	}

	if err := t.session.SendRealtimeInput(genai.LiveRealtimeInput{
		ActivityStart: &genai.ActivityStart{},
	}); err != nil {
		return fmt.Errorf("genai: interrupt live turn: %w", err)
	}
	return nil
}

func (t *genaiLiveTransport) Events() iter.Seq2[live.Event, error] {
	return func(yield func(live.Event, error) bool) {
		for {
			msg, err := t.session.Receive()
			if err != nil {
				if t.closed.Load() || isLiveCloseErr(err) {
					return
				}
				yield(nil, fmt.Errorf("genai: receive live event: %w", err))
				return
			}
			if msg == nil {
				continue
			}

			if msg.SetupComplete != nil {
				if !yield(&live.ReadyEvent{SessionID: msg.SetupComplete.SessionID}, nil) {
					return
				}
			}

			if sc := msg.ServerContent; sc != nil {
				if sc.InputTranscription != nil && sc.InputTranscription.Text != "" {
					if !yield(&live.TranscriptEvent{
						Role:  message.RoleUser,
						Text:  sc.InputTranscription.Text,
						Final: sc.InputTranscription.Finished,
					}, nil) {
						return
					}
				}
				if sc.OutputTranscription != nil && sc.OutputTranscription.Text != "" {
					if !yield(&live.TranscriptEvent{
						Role:  message.RoleAssistant,
						Text:  sc.OutputTranscription.Text,
						Final: sc.OutputTranscription.Finished,
					}, nil) {
						return
					}
				}
				if sc.ModelTurn != nil && len(sc.ModelTurn.Parts) > 0 {
					blocks := make(message.Content, 0, len(sc.ModelTurn.Parts))
					for _, part := range sc.ModelTurn.Parts {
						if blk := responseBlock(part); blk != nil {
							blocks = append(blocks, blk)
						}
					}
					if len(blocks) > 0 {
						chunk := message.AssistantChunk{
							Content: blocks,
							Done:    sc.TurnComplete,
						}
						if msg.UsageMetadata != nil {
							chunk.Metrics = usageToMetrics(msg.UsageMetadata)
						}
						if !yield(&live.ChunkEvent{Chunk: chunk}, nil) {
							return
						}
					}
				}
				if sc.Interrupted {
					if !yield(&live.InterruptedEvent{}, nil) {
						return
					}
				}
				if sc.TurnComplete {
					if !yield(&live.TurnCompleteEvent{
						Metrics: usageToMetrics(msg.UsageMetadata),
					}, nil) {
						return
					}
				}
			}

			if msg.ToolCall != nil && len(msg.ToolCall.FunctionCalls) > 0 {
				toolBlocks := make(message.Content, 0, len(msg.ToolCall.FunctionCalls))
				for _, fc := range msg.ToolCall.FunctionCalls {
					if fc == nil {
						continue
					}
					toolBlocks = append(toolBlocks, &message.ToolCall{
						ID:   fc.ID,
						Name: fc.Name,
						Args: fc.Args,
					})
				}
				if len(toolBlocks) > 0 {
					chunk := message.AssistantChunk{Content: toolBlocks}
					if msg.ServerContent == nil && msg.UsageMetadata != nil {
						chunk.Metrics = usageToMetrics(msg.UsageMetadata)
					}
					if !yield(&live.ChunkEvent{Chunk: chunk}, nil) {
						return
					}
				}
			}

			if msg.ToolCallCancellation != nil && len(msg.ToolCallCancellation.IDs) > 0 {
				if !yield(&live.ToolCancelEvent{
					IDs: slices.Clone(msg.ToolCallCancellation.IDs),
				}, nil) {
					return
				}
			}

			if msg.SessionResumptionUpdate != nil && msg.SessionResumptionUpdate.NewHandle != "" {
				if !yield(&live.ResumptionEvent{
					Handle: msg.SessionResumptionUpdate.NewHandle,
				}, nil) {
					return
				}
			}

			if msg.GoAway != nil {
				if !yield(&live.GoAwayEvent{
					TimeLeft: msg.GoAway.TimeLeft,
				}, nil) {
					return
				}
			}

			if msg.VoiceActivity != nil {
				switch msg.VoiceActivity.VoiceActivityType {
				case genai.VoiceActivityTypeActivityStart:
					if !yield(&live.VADEvent{Speaking: true}, nil) {
						return
					}
				case genai.VoiceActivityTypeActivityEnd:
					if !yield(&live.VADEvent{Speaking: false}, nil) {
						return
					}
				}
			}
		}
	}
}

func (t *genaiLiveTransport) Close() error {
	t.closeOnce.Do(func() {
		t.closed.Store(true)
		t.closeErr = t.session.Close()
	})
	return t.closeErr
}

func usageToMetrics(u *genai.UsageMetadata) *message.TokenMetrics {
	if u == nil {
		return nil
	}
	return &message.TokenMetrics{
		TotalTokens: int(u.TotalTokenCount),
		Tokens: message.TokenDetails{
			Input:     int(u.PromptTokenCount),
			Output:    int(u.ResponseTokenCount),
			CacheRead: int(u.CachedContentTokenCount),
			Reasoning: int(u.ThoughtsTokenCount),
		},
	}
}

func isLiveCloseErr(err error) bool {
	if err == nil {
		return false
	}
	return errors.Is(err, io.EOF) ||
		errors.Is(err, net.ErrClosed) ||
		websocket.IsCloseError(err, websocket.CloseNormalClosure, websocket.CloseGoingAway)
}
