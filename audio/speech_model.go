package audio

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/masterkeysrd/loom/internal/collection"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
)

// SpeechModelConfig holds default output configuration and provider extensions
// for a [SpeechModel].
type SpeechModelConfig struct {
	// Output specifies default output audio parameters.
	Output SpeechOutputConfig `json:"output"`

	// Extensions captures provider-specific configurations.
	Extensions map[string]Extension `json:"extensions,omitempty"`
}

// SpeechModel wraps a [SpeechProvider] and specific model name for synthesizing speech.
type SpeechModel struct {
	name       string
	provider   SpeechProvider
	profile    *profile.Profile
	config     *SpeechModelConfig
	middleware []SpeechMiddleware
}

// NewSpeechModel constructs a [SpeechModel] configured with the specified provider
// and model name. If provider implements [profile.Provider], its catalog is checked
// for profile information. [SpeechTelemetryMiddleware] is attached by default.
func NewSpeechModel(provider SpeechProvider, name string, config *SpeechModelConfig) (*SpeechModel, error) {
	if provider == nil {
		return nil, fmt.Errorf("audio: speech provider cannot be nil")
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
		config = &SpeechModelConfig{}
	} else {
		config = cloneSpeechModelConfig(config)
	}

	m := &SpeechModel{
		name:       name,
		provider:   provider,
		profile:    prof,
		config:     config,
		middleware: make([]SpeechMiddleware, 0, 1),
	}

	// Attach telemetry middleware by default.
	m.middleware = append(m.middleware, SpeechTelemetryMiddleware(provider))

	return m, nil
}

// Name returns the configured model identifier.
func (m *SpeechModel) Name() string {
	return m.name
}

// Provider returns the underlying [SpeechProvider].
func (m *SpeechModel) Provider() SpeechProvider {
	return m.provider
}

// Profile returns the model profile if available, or nil otherwise.
func (m *SpeechModel) Profile() *profile.Profile {
	return m.profile
}

// Config returns the current [SpeechModelConfig].
func (m *SpeechModel) Config() *SpeechModelConfig {
	return m.config
}

// WithConfig returns a clone of the model with the given [SpeechModelConfig].
func (m *SpeechModel) WithConfig(config SpeechModelConfig) *SpeechModel {
	clone := m.clone()
	clone.config = cloneSpeechModelConfig(&config)
	return clone
}

// WithOutput returns a clone of the model configured with the given default [SpeechOutputConfig].
func (m *SpeechModel) WithOutput(output SpeechOutputConfig) *SpeechModel {
	clone := m.clone()
	if clone.config == nil {
		clone.config = &SpeechModelConfig{}
	}
	clone.config.Output = cloneSpeechOutputConfig(output)
	return clone
}

// WithExtension returns a clone of the model with the given provider-specific extension set.
func (m *SpeechModel) WithExtension(ext Extension) *SpeechModel {
	clone := m.clone()
	if ext == nil {
		return clone
	}
	if clone.config == nil {
		clone.config = &SpeechModelConfig{}
	}
	if clone.config.Extensions == nil {
		clone.config.Extensions = make(map[string]Extension)
	}
	clone.config.Extensions[ext.ExtensionID()] = ext
	return clone
}

// WithMiddleware returns a clone of the model with the given middleware appended
// to the existing chain. Middleware is executed in the order it was added.
func (m *SpeechModel) WithMiddleware(mw ...SpeechMiddleware) *SpeechModel {
	clone := m.clone()
	clone.middleware = append(clone.middleware, mw...)
	return clone
}

// WithProfile returns a clone of the model that uses p for cost estimation and
// profile-driven defaults. Passing nil clears the profile.
func (m *SpeechModel) WithProfile(p *profile.Profile) *SpeechModel {
	clone := m.clone()
	clone.profile = p
	return clone
}

// Stream executes req through the middleware chain and returns a [SpeechStream],
// merging the model's default Output and Extensions underneath req without mutating it.
// Cost is estimated on any chunk carrying non-nil Metrics when a profile is attached.
// When a [stream.Writer] is present in ctx, each yielded chunk is emitted as an
// "on_audio_speech_chunk" event.
func (m *SpeechModel) Stream(ctx context.Context, req *SpeechRequest) (SpeechStream, error) {
	if req == nil {
		return nil, fmt.Errorf("audio: speech request cannot be nil")
	}

	eff := m.effectiveRequest(req)

	var streamer SpeechStreamer = func(ctx context.Context, r *SpeechRequest) (SpeechStream, error) {
		return m.provider.SynthesizeSpeech(ctx, r)
	}

	// Wrap with middleware in reverse order so the first added middleware is the outermost.
	for _, mw := range slices.Backward(m.middleware) {
		streamer = mw(streamer)
	}

	audioStream, err := streamer(ctx, eff)
	if err != nil {
		return nil, err
	}

	sw, hasWriter := stream.WriterFromContext(ctx)
	var writeCtx context.Context
	if hasWriter {
		writeCtx = stream.WithMetadata(ctx, stream.Metadata{Source: "audio:" + m.sourceName()})
	}

	return func(yield func(SpeechChunk, error) bool) {
		for chunk, err := range audioStream {
			if err == nil && chunk.Metrics != nil && m.profile != nil {
				est := m.profile.Estimate(chunk.Metrics.Tokens)
				chunk.Metrics.Cost = est.Details
				chunk.Metrics.TotalCost = est.Total
				chunk.Metrics.CostTier = est.Tier
				chunk.Metrics.Priced = est.Priced
			}
			if hasWriter && err == nil {
				_ = sw.Write(writeCtx, stream.Event{
					Name: "on_audio_speech_chunk",
					Data: cloneSpeechChunk(chunk),
				})
			}
			if !yield(chunk, err) {
				return
			}
		}
	}, nil
}

// Invoke drains [SpeechModel.Stream], concatenating audio data, preserving the
// first non-empty MIMEType, merging metadata, and keeping the latest non-nil Metrics.
// When a [stream.Writer] is present in ctx, it emits an "on_audio_speech" event
// in addition to the per-chunk events emitted by [SpeechModel.Stream].
func (m *SpeechModel) Invoke(ctx context.Context, req *SpeechRequest) (*SpeechResponse, error) {
	audioStream, err := m.Stream(ctx, req)
	if err != nil {
		return nil, err
	}

	modelName := m.name
	if req.Model != "" {
		modelName = req.Model
	}

	resp := &SpeechResponse{
		Model: modelName,
	}

	for chunk, err := range audioStream {
		if err != nil {
			return nil, err
		}
		if len(chunk.Data) > 0 {
			resp.Data = append(resp.Data, chunk.Data...)
		}
		if resp.MIMEType == "" && chunk.MIMEType != "" {
			resp.MIMEType = chunk.MIMEType
		}
		if len(chunk.Metadata) > 0 {
			resp.Metadata = collection.MergeMap(resp.Metadata, chunk.Metadata)
		}
		if chunk.Metrics != nil {
			mc := *chunk.Metrics
			resp.Metrics = &mc
		}
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		writeCtx := stream.WithMetadata(ctx, stream.Metadata{Source: "audio:" + m.sourceName()})
		_ = sw.Write(writeCtx, stream.Event{
			Name: "on_audio_speech",
			Data: resp,
		})
	}

	return resp, nil
}

func (m *SpeechModel) sourceName() string {
	if m.profile != nil && m.profile.Name != "" {
		return m.profile.Name
	}
	return m.name
}

func cloneSpeechChunk(chunk SpeechChunk) SpeechChunk {
	clone := chunk
	clone.Data = slices.Clone(chunk.Data)
	clone.Metadata = maps.Clone(chunk.Metadata)
	if chunk.Metrics != nil {
		metrics := *chunk.Metrics
		clone.Metrics = &metrics
	}
	return clone
}

func (m *SpeechModel) effectiveRequest(req *SpeechRequest) *SpeechRequest {
	eff := &SpeechRequest{
		Model: req.Model,
		Input: req.Input,
	}
	if eff.Model == "" {
		eff.Model = m.name
	}

	if m.config != nil {
		eff.Output = cloneSpeechOutputConfig(m.config.Output)
	}
	mergeSpeechOutputConfig(&eff.Output, req.Output)

	var configExts map[string]Extension
	if m.config != nil {
		configExts = m.config.Extensions
	}
	eff.Extensions = mergeExtensions(configExts, req.Extensions)

	return eff
}

func (m *SpeechModel) clone() *SpeechModel {
	cp := *m
	if m.config != nil {
		cp.config = cloneSpeechModelConfig(m.config)
	}
	if len(m.middleware) > 0 {
		cp.middleware = make([]SpeechMiddleware, len(m.middleware))
		copy(cp.middleware, m.middleware)
	}
	return &cp
}

func cloneSpeechModelConfig(config *SpeechModelConfig) *SpeechModelConfig {
	cfg := *config
	cfg.Output = cloneSpeechOutputConfig(config.Output)
	if len(config.Extensions) > 0 {
		cfg.Extensions = make(map[string]Extension, len(config.Extensions))
		maps.Copy(cfg.Extensions, config.Extensions)
	}
	return &cfg
}

func mergeExtensions(base, override map[string]Extension) map[string]Extension {
	extCap := len(base) + len(override)
	if extCap == 0 {
		return nil
	}
	merged := make(map[string]Extension, extCap)
	for k, ext := range base {
		if ext == nil {
			continue
		}
		key := ext.ExtensionID()
		if key == "" {
			key = k
		}
		merged[key] = ext
	}
	for k, ext := range override {
		if ext == nil {
			continue
		}
		key := ext.ExtensionID()
		if key == "" {
			key = k
		}
		merged[key] = ext
	}
	return merged
}
