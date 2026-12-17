package audio

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
)

var (
	_ SpeechProvider        = (*speechLLMProvider)(nil)
	_ profile.Provider      = (*speechLLMProvider)(nil)
	_ TranscriptionProvider = (*transcriptionLLMProvider)(nil)
	_ profile.Provider      = (*transcriptionLLMProvider)(nil)
)

type speechLLMProvider struct {
	model *llm.Model
}

// NewSpeechLLMProvider wraps an audio-capable [*llm.Model] (such as Gemini TTS,
// Lyria, or OpenAI Chat Audio) as a [SpeechProvider].
func NewSpeechLLMProvider(model *llm.Model) (SpeechProvider, error) {
	if model == nil {
		return nil, errors.New("audio: llm model cannot be nil")
	}
	return &speechLLMProvider{model: model}, nil
}

// SpeechFromLLM wraps an audio-capable [*llm.Model] into a [*SpeechModel], preserving
// the underlying model name, provider profile, and optional [SpeechModelConfig].
func SpeechFromLLM(model *llm.Model, cfg ...*SpeechModelConfig) (*SpeechModel, error) {
	provider, err := NewSpeechLLMProvider(model)
	if err != nil {
		return nil, err
	}

	var modelCfg *SpeechModelConfig
	if len(cfg) > 0 {
		modelCfg = cfg[0]
	}

	name := model.Name()
	if name == "" {
		name = "llm"
	}

	m, err := NewSpeechModel(provider, name, modelCfg)
	if err != nil {
		return nil, err
	}
	if prof := model.Profile(); prof != nil {
		m = m.WithProfile(prof)
	}
	return m, nil
}

// Name returns the underlying LLM provider identifier.
func (p *speechLLMProvider) Name() string {
	return llmProviderName(p.model)
}

// GetProfile returns the model profile from the underlying LLM model or provider.
func (p *speechLLMProvider) GetProfile(id string) (profile.Profile, bool) {
	return llmProviderProfile(p.model, id)
}

// SynthesizeSpeech streams synthesized audio from the wrapped [*llm.Model] by
// sending a user message (plus an optional system message for Instructions) and
// emitting a [SpeechChunk] for each non-thought [*message.AudioBlock].
func (p *speechLLMProvider) SynthesizeSpeech(ctx context.Context, req *SpeechRequest) (SpeechStream, error) {
	if req == nil {
		return nil, errors.New("audio: speech request cannot be nil")
	}

	var msgs []message.Message
	if req.Input.Instructions != "" {
		msgs = append(msgs, message.NewSystemText(req.Input.Instructions))
	}
	msgs = append(msgs, message.NewUserText(req.Input.Text))

	callOpts := forwardLLMExtensions(req.Extensions)

	llmStream, err := p.model.Stream(ctx, msgs, callOpts...)
	if err != nil {
		return nil, err
	}

	return func(yield func(SpeechChunk, error) bool) {
		var latestMetrics *message.TokenMetrics

		for chunk, err := range llmStream {
			if err != nil {
				yield(SpeechChunk{}, err)
				return
			}
			if chunk.Metrics != nil {
				mc := *chunk.Metrics
				latestMetrics = &mc
			}

			for _, blk := range chunk.Content {
				switch b := blk.(type) {
				case *message.AudioBlock:
					if b == nil || isThoughtAudio(b) {
						continue
					}
					if !yield(speechChunkFromBlock(b), nil) {
						return
					}
				case *message.ServerToolResult:
					if b == nil {
						continue
					}
					for _, nested := range b.Content {
						aud, ok := nested.(*message.AudioBlock)
						if !ok || aud == nil || isThoughtAudio(aud) {
							continue
						}
						if !yield(speechChunkFromBlock(aud), nil) {
							return
						}
					}
				}
			}
		}

		yield(SpeechChunk{
			Done:    true,
			Metrics: latestMetrics,
		}, nil)
	}, nil
}

type transcriptionLLMProvider struct {
	model *llm.Model
}

// NewTranscriptionLLMProvider wraps an audio-capable [*llm.Model] as a
// [TranscriptionProvider].
func NewTranscriptionLLMProvider(model *llm.Model) (TranscriptionProvider, error) {
	if model == nil {
		return nil, errors.New("audio: llm model cannot be nil")
	}
	return &transcriptionLLMProvider{model: model}, nil
}

// TranscriptionFromLLM wraps an audio-capable [*llm.Model] into a
// [*TranscriptionModel], preserving the underlying model name, provider profile,
// and optional [TranscriptionModelConfig].
func TranscriptionFromLLM(model *llm.Model, cfg ...*TranscriptionModelConfig) (*TranscriptionModel, error) {
	provider, err := NewTranscriptionLLMProvider(model)
	if err != nil {
		return nil, err
	}

	var modelCfg *TranscriptionModelConfig
	if len(cfg) > 0 {
		modelCfg = cfg[0]
	}

	name := model.Name()
	if name == "" {
		name = "llm"
	}

	m, err := NewTranscriptionModel(provider, name, modelCfg)
	if err != nil {
		return nil, err
	}
	if prof := model.Profile(); prof != nil {
		m = m.WithProfile(prof)
	}
	return m, nil
}

// Name returns the underlying LLM provider identifier.
func (p *transcriptionLLMProvider) Name() string {
	return llmProviderName(p.model)
}

// GetProfile returns the model profile from the underlying LLM model or provider.
func (p *transcriptionLLMProvider) GetProfile(id string) (profile.Profile, bool) {
	return llmProviderProfile(p.model, id)
}

// TranscribeAudio streams transcription text from the wrapped [*llm.Model] by
// sending a multimodal user message containing a transcription instruction and
// the input [*message.AudioBlock].
func (p *transcriptionLLMProvider) TranscribeAudio(ctx context.Context, req *TranscriptionRequest) (TranscriptionStream, error) {
	if req == nil {
		return nil, errors.New("audio: transcription request cannot be nil")
	}
	if len(req.Input.Audio.Data) == 0 && strings.TrimSpace(req.Input.Audio.URL) == "" {
		return nil, errors.New("audio: transcription input audio must have data or a URL")
	}

	instruction := buildTranscriptionPrompt(req)
	audioCopy := req.Input.Audio
	audioCopy.Data = slices.Clone(req.Input.Audio.Data)
	audioCopy.Extras = maps.Clone(req.Input.Audio.Extras)

	userMsg := message.NewUser(
		&message.TextBlock{Text: instruction},
		&audioCopy,
	)

	callOpts := forwardLLMExtensions(req.Extensions)

	llmStream, err := p.model.Stream(ctx, []message.Message{userMsg}, callOpts...)
	if err != nil {
		return nil, err
	}

	return func(yield func(TranscriptionChunk, error) bool) {
		var latestMetrics *message.TokenMetrics

		for chunk, err := range llmStream {
			if err != nil {
				yield(TranscriptionChunk{}, err)
				return
			}
			if chunk.Metrics != nil {
				mc := *chunk.Metrics
				latestMetrics = &mc
			}

			for _, blk := range chunk.Content {
				tb, ok := blk.(*message.TextBlock)
				if !ok || tb == nil || tb.Text == "" {
					continue
				}
				var metadata map[string]any
				if len(tb.Extras) > 0 {
					metadata = maps.Clone(tb.Extras)
				}
				if !yield(TranscriptionChunk{
					Text:     tb.Text,
					Language: req.Input.Language,
					Metadata: metadata,
				}, nil) {
					return
				}
			}
		}

		yield(TranscriptionChunk{
			Language: req.Input.Language,
			Done:     true,
			Metrics:  latestMetrics,
		}, nil)
	}, nil
}

func llmProviderName(model *llm.Model) string {
	if model != nil && model.Provider() != nil && model.Provider().Name() != "" {
		return model.Provider().Name()
	}
	return "llm"
}

func llmProviderProfile(model *llm.Model, id string) (profile.Profile, bool) {
	if model == nil {
		return profile.Profile{}, false
	}
	if prof := model.Profile(); prof != nil && (id == "" || id == model.Name() || id == prof.ID || id == prof.Name) {
		return *prof, true
	}
	if lp := model.Provider(); lp != nil {
		return lp.GetProfile(id)
	}
	return profile.Profile{}, false
}

func forwardLLMExtensions(exts map[string]Extension) []llm.CallOption {
	if len(exts) == 0 {
		return nil
	}
	var callOpts []llm.CallOption
	for _, ext := range exts {
		if llmExt, ok := ext.(llm.Extension); ok {
			callOpts = append(callOpts, llm.WithExtensionOption(llmExt))
		}
	}
	return callOpts
}

func isThoughtAudio(aud *message.AudioBlock) bool {
	if aud == nil || aud.Extras == nil {
		return false
	}
	thought, ok := aud.Extras["thought"].(bool)
	return ok && thought
}

func speechChunkFromBlock(aud *message.AudioBlock) SpeechChunk {
	var metadata map[string]any
	if len(aud.Extras) > 0 {
		metadata = maps.Clone(aud.Extras)
	}
	return SpeechChunk{
		Data:     slices.Clone(aud.Data),
		MIMEType: aud.MIMEType,
		Metadata: metadata,
	}
}

func buildTranscriptionPrompt(req *TranscriptionRequest) string {
	var sb strings.Builder
	if req.Config.Translate {
		sb.WriteString("Translate the spoken content in the attached audio into English.")
	} else {
		sb.WriteString("Transcribe the spoken content in the attached audio verbatim.")
	}
	if req.Input.Language != "" {
		sb.WriteString(" Source language: ")
		sb.WriteString(req.Input.Language)
		sb.WriteByte('.')
	}
	if req.Input.Prompt != "" {
		sb.WriteByte(' ')
		sb.WriteString(req.Input.Prompt)
	}
	return sb.String()
}
