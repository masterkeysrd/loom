package audio

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/internal/collection"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
)

// TranscriptionModelConfig holds default transcription options and provider
// extensions for a [TranscriptionModel].
type TranscriptionModelConfig struct {
	// Config specifies default transcription options.
	Config TranscriptionConfig `json:"config"`

	// Extensions captures provider-specific configurations.
	Extensions map[string]Extension `json:"extensions,omitempty"`
}

// TranscriptionModel wraps a [TranscriptionProvider] and specific model name for
// transcribing audio into text.
type TranscriptionModel struct {
	name       string
	provider   TranscriptionProvider
	profile    *profile.Profile
	config     *TranscriptionModelConfig
	middleware []TranscriptionMiddleware
}

// NewTranscriptionModel constructs a [TranscriptionModel] configured with the
// specified provider and model name. If provider implements [profile.Provider],
// its catalog is checked for profile information. [TranscriptionTelemetryMiddleware]
// is attached by default.
func NewTranscriptionModel(provider TranscriptionProvider, name string, config *TranscriptionModelConfig) (*TranscriptionModel, error) {
	if provider == nil {
		return nil, fmt.Errorf("audio: transcription provider cannot be nil")
	}
	if name == "" {
		return nil, fmt.Errorf("audio: model name cannot be empty")
	}

	var prof *profile.Profile
	if pp, ok := provider.(profile.Provider); ok {
		if p, found := pp.GetProfile(name); found {
			prof = &p
		}
	}

	if config == nil {
		config = &TranscriptionModelConfig{}
	} else {
		config = cloneTranscriptionModelConfig(config)
	}

	m := &TranscriptionModel{
		name:       name,
		provider:   provider,
		profile:    prof,
		config:     config,
		middleware: make([]TranscriptionMiddleware, 0, 1),
	}

	// Attach telemetry middleware by default.
	m.middleware = append(m.middleware, TranscriptionTelemetryMiddleware(provider))

	return m, nil
}

// Name returns the configured model identifier.
func (m *TranscriptionModel) Name() string {
	return m.name
}

// Provider returns the underlying [TranscriptionProvider].
func (m *TranscriptionModel) Provider() TranscriptionProvider {
	return m.provider
}

// Profile returns the model profile if available, or nil otherwise.
func (m *TranscriptionModel) Profile() *profile.Profile {
	return m.profile
}

// Config returns the current [TranscriptionModelConfig].
func (m *TranscriptionModel) Config() *TranscriptionModelConfig {
	return m.config
}

// WithConfig returns a clone of the model with the given [TranscriptionModelConfig].
func (m *TranscriptionModel) WithConfig(config TranscriptionModelConfig) *TranscriptionModel {
	clone := m.clone()
	clone.config = cloneTranscriptionModelConfig(&config)
	return clone
}

// WithTranscriptionConfig returns a clone of the model configured with the given
// default [TranscriptionConfig].
func (m *TranscriptionModel) WithTranscriptionConfig(cfg TranscriptionConfig) *TranscriptionModel {
	clone := m.clone()
	if clone.config == nil {
		clone.config = &TranscriptionModelConfig{}
	}
	clone.config.Config = cloneTranscriptionConfig(cfg)
	return clone
}

// WithExtension returns a clone of the model with the given provider-specific extension set.
func (m *TranscriptionModel) WithExtension(ext Extension) *TranscriptionModel {
	clone := m.clone()
	if ext == nil {
		return clone
	}
	if clone.config == nil {
		clone.config = &TranscriptionModelConfig{}
	}
	if clone.config.Extensions == nil {
		clone.config.Extensions = make(map[string]Extension)
	}
	clone.config.Extensions[ext.ExtensionID()] = ext
	return clone
}

// WithMiddleware returns a clone of the model with the given middleware appended
// to the existing chain. Middleware is executed in the order it was added.
func (m *TranscriptionModel) WithMiddleware(mw ...TranscriptionMiddleware) *TranscriptionModel {
	clone := m.clone()
	clone.middleware = append(clone.middleware, mw...)
	return clone
}

// WithProfile returns a clone of the model that uses p for cost estimation and
// profile-driven defaults. Passing nil clears the profile.
func (m *TranscriptionModel) WithProfile(p *profile.Profile) *TranscriptionModel {
	clone := m.clone()
	clone.profile = p
	return clone
}

// Stream executes req through the middleware chain and returns a [TranscriptionStream],
// merging the model's default Config and Extensions underneath req without mutating it.
// Cost is estimated on any chunk carrying non-nil Metrics when a profile is attached.
// When a [stream.Writer] is present in ctx, each yielded chunk is emitted as an
// "on_audio_transcription_chunk" event.
func (m *TranscriptionModel) Stream(ctx context.Context, req *TranscriptionRequest) (TranscriptionStream, error) {
	if req == nil {
		return nil, fmt.Errorf("audio: transcription request cannot be nil")
	}

	eff := m.effectiveRequest(req)

	var streamer TranscriptionStreamer = func(ctx context.Context, r *TranscriptionRequest) (TranscriptionStream, error) {
		return m.provider.TranscribeAudio(ctx, r)
	}

	// Wrap with middleware in reverse order so the first added middleware is the outermost.
	for _, mw := range slices.Backward(m.middleware) {
		streamer = mw(streamer)
	}

	txStream, err := streamer(ctx, eff)
	if err != nil {
		return nil, err
	}

	sw, hasWriter := stream.WriterFromContext(ctx)
	var writeCtx context.Context
	if hasWriter {
		writeCtx = stream.WithMetadata(ctx, stream.Metadata{Source: "audio:" + m.sourceName()})
	}

	return func(yield func(TranscriptionChunk, error) bool) {
		for chunk, err := range txStream {
			if err == nil && chunk.Metrics != nil && m.profile != nil {
				est := m.profile.Estimate(chunk.Metrics.Tokens)
				chunk.Metrics.Cost = est.Details
				chunk.Metrics.TotalCost = est.Total
				chunk.Metrics.CostTier = est.Tier
				chunk.Metrics.Priced = est.Priced
			}
			if hasWriter && err == nil {
				_ = sw.Write(writeCtx, stream.Event{
					Name: "on_audio_transcription_chunk",
					Data: cloneTranscriptionChunk(chunk),
				})
			}
			if !yield(chunk, err) {
				return
			}
		}
	}, nil
}

// Invoke drains [TranscriptionModel.Stream], concatenating incremental [TranscriptionChunk.Text]
// deltas, appending segments and words, keeping non-empty Language and non-zero Duration,
// merging metadata, and keeping the latest non-nil Metrics.
// When a [stream.Writer] is present in ctx, it emits an "on_audio_transcription" event
// in addition to the per-chunk events emitted by [TranscriptionModel.Stream].
func (m *TranscriptionModel) Invoke(ctx context.Context, req *TranscriptionRequest) (*TranscriptionResponse, error) {
	txStream, err := m.Stream(ctx, req)
	if err != nil {
		return nil, err
	}

	modelName := m.name
	if req.Model != "" {
		modelName = req.Model
	}

	resp := &TranscriptionResponse{
		Model: modelName,
	}

	var textBuilder strings.Builder
	for chunk, err := range txStream {
		if err != nil {
			return nil, err
		}
		if chunk.Text != "" {
			textBuilder.WriteString(chunk.Text)
		}
		if len(chunk.Segments) > 0 {
			resp.Segments = append(resp.Segments, chunk.Segments...)
		}
		if len(chunk.Words) > 0 {
			resp.Words = append(resp.Words, chunk.Words...)
		}
		if chunk.Language != "" {
			resp.Language = chunk.Language
		}
		if chunk.Duration > 0 {
			resp.Duration = chunk.Duration
		}
		if len(chunk.Metadata) > 0 {
			resp.Metadata = collection.MergeMap(resp.Metadata, chunk.Metadata)
		}
		if chunk.Metrics != nil {
			mc := *chunk.Metrics
			resp.Metrics = &mc
		}
	}
	resp.Text = textBuilder.String()

	if sw, ok := stream.WriterFromContext(ctx); ok {
		writeCtx := stream.WithMetadata(ctx, stream.Metadata{Source: "audio:" + m.sourceName()})
		_ = sw.Write(writeCtx, stream.Event{
			Name: "on_audio_transcription",
			Data: resp,
		})
	}

	return resp, nil
}

func (m *TranscriptionModel) sourceName() string {
	if m.profile != nil && m.profile.Name != "" {
		return m.profile.Name
	}
	return m.name
}

func cloneTranscriptionChunk(chunk TranscriptionChunk) TranscriptionChunk {
	clone := chunk
	clone.Segments = slices.Clone(chunk.Segments)
	clone.Words = slices.Clone(chunk.Words)
	clone.Metadata = maps.Clone(chunk.Metadata)
	if chunk.Metrics != nil {
		metrics := *chunk.Metrics
		clone.Metrics = &metrics
	}
	return clone
}

func (m *TranscriptionModel) effectiveRequest(req *TranscriptionRequest) *TranscriptionRequest {
	audioCopy := req.Input.Audio
	audioCopy.Data = slices.Clone(req.Input.Audio.Data)
	audioCopy.Extras = maps.Clone(req.Input.Audio.Extras)

	eff := &TranscriptionRequest{
		Model: req.Model,
		Input: TranscriptionInput{
			Audio:    audioCopy,
			Prompt:   req.Input.Prompt,
			Language: req.Input.Language,
		},
	}
	if eff.Model == "" {
		eff.Model = m.name
	}

	if m.config != nil {
		eff.Config = cloneTranscriptionConfig(m.config.Config)
	}
	mergeTranscriptionConfig(&eff.Config, req.Config)

	var configExts map[string]Extension
	if m.config != nil {
		configExts = m.config.Extensions
	}
	eff.Extensions = mergeExtensions(configExts, req.Extensions)

	return eff
}

func (m *TranscriptionModel) clone() *TranscriptionModel {
	cp := *m
	if m.config != nil {
		cp.config = cloneTranscriptionModelConfig(m.config)
	}
	if len(m.middleware) > 0 {
		cp.middleware = make([]TranscriptionMiddleware, len(m.middleware))
		copy(cp.middleware, m.middleware)
	}
	return &cp
}

func cloneTranscriptionModelConfig(config *TranscriptionModelConfig) *TranscriptionModelConfig {
	cfg := *config
	cfg.Config = cloneTranscriptionConfig(config.Config)
	if len(config.Extensions) > 0 {
		cfg.Extensions = make(map[string]Extension, len(config.Extensions))
		maps.Copy(cfg.Extensions, config.Extensions)
	}
	return &cfg
}
