package image

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
)

// ModelConfig holds default output configuration and provider extensions for an image model.
type ModelConfig struct {
	// Output specifies default output image parameters.
	Output OutputConfig `json:"output"`

	// Extensions captures provider-specific configurations.
	Extensions map[string]Extension `json:"extensions,omitempty"`
}

// Model wraps a [Provider] and specific model name for generating and editing images.
type Model struct {
	name       string
	provider   Provider
	profile    *profile.Profile
	config     *ModelConfig
	middleware []Middleware
}

// NewModel constructs a [Model] configured with the specified provider and model name.
// If provider implements [profile.Provider], its catalog is checked for profile information.
// [TelemetryMiddleware] is attached by default.
func NewModel(provider Provider, name string, config *ModelConfig) (*Model, error) {
	if provider == nil {
		return nil, fmt.Errorf("image: provider cannot be nil")
	}
	if name == "" {
		return nil, fmt.Errorf("image: model name cannot be empty")
	}

	var prof *profile.Profile
	if pp, ok := provider.(profile.Provider); ok {
		if p, found := pp.GetProfile(name); found {
			prof = &p
		}
	}

	if config == nil {
		config = &ModelConfig{}
	} else {
		config = cloneModelConfig(config)
	}

	m := &Model{
		name:       name,
		provider:   provider,
		profile:    prof,
		config:     config,
		middleware: make([]Middleware, 0, 1),
	}

	// Attach telemetry middleware by default.
	m.middleware = append(m.middleware, TelemetryMiddleware(provider))

	return m, nil
}

// Name returns the configured model identifier.
func (m *Model) Name() string {
	return m.name
}

// Provider returns the underlying [Provider].
func (m *Model) Provider() Provider {
	return m.provider
}

// Profile returns the model profile if available, or nil otherwise.
func (m *Model) Profile() *profile.Profile {
	return m.profile
}

// Config returns the current [ModelConfig].
func (m *Model) Config() *ModelConfig {
	return m.config
}

// WithConfig returns a clone of the model with the given [ModelConfig].
func (m *Model) WithConfig(config ModelConfig) *Model {
	clone := m.clone()
	clone.config = cloneModelConfig(&config)
	return clone
}

// WithOutput returns a clone of the model configured with the given default [OutputConfig].
func (m *Model) WithOutput(output OutputConfig) *Model {
	clone := m.clone()
	if clone.config == nil {
		clone.config = &ModelConfig{}
	}
	clone.config.Output = output
	return clone
}

// WithExtension returns a clone of the model with the given provider-specific extension set.
func (m *Model) WithExtension(ext Extension) *Model {
	clone := m.clone()
	if ext == nil {
		return clone
	}
	if clone.config == nil {
		clone.config = &ModelConfig{}
	}
	if clone.config.Extensions == nil {
		clone.config.Extensions = make(map[string]Extension)
	}
	clone.config.Extensions[ext.ExtensionID()] = ext
	return clone
}

// WithMiddleware returns a clone of the model with the given middleware appended
// to the existing chain. Middleware is executed in the order it was added.
func (m *Model) WithMiddleware(mw ...Middleware) *Model {
	clone := m.clone()
	clone.middleware = append(clone.middleware, mw...)
	return clone
}

// WithProfile returns a clone of the model that uses p for cost estimation and
// profile-driven defaults. Passing nil clears the profile.
func (m *Model) WithProfile(p *profile.Profile) *Model {
	clone := m.clone()
	clone.profile = p
	return clone
}

// Invoke executes req through the middleware chain and profile cost estimator,
// merging the model's default Output and Extensions underneath req without mutating it.
func (m *Model) Invoke(ctx context.Context, req *Request) (*Response, error) {
	if req == nil {
		return nil, fmt.Errorf("image: request cannot be nil")
	}

	eff := &Request{
		Model: req.Model,
		Input: Input{
			Prompt:         req.Input.Prompt,
			NegativePrompt: req.Input.NegativePrompt,
			Images:         slices.Clone(req.Input.Images),
		},
	}
	if eff.Model == "" {
		eff.Model = m.name
	}
	if req.Input.Mask != nil {
		maskCopy := *req.Input.Mask
		maskCopy.Data = slices.Clone(req.Input.Mask.Data)
		maskCopy.Extras = maps.Clone(req.Input.Mask.Extras)
		eff.Input.Mask = &maskCopy
	}

	if m.config != nil {
		eff.Output = m.config.Output
	}
	mergeOutputConfig(&eff.Output, req.Output)

	extCap := len(req.Extensions)
	if m.config != nil {
		extCap += len(m.config.Extensions)
	}
	if extCap > 0 {
		eff.Extensions = make(map[string]Extension, extCap)
		if m.config != nil {
			for k, ext := range m.config.Extensions {
				if ext == nil {
					continue
				}
				key := ext.ExtensionID()
				if key == "" {
					key = k
				}
				eff.Extensions[key] = ext
			}
		}
		for k, ext := range req.Extensions {
			if ext == nil {
				continue
			}
			key := ext.ExtensionID()
			if key == "" {
				key = k
			}
			eff.Extensions[key] = ext
		}
	}

	return m.execute(ctx, eff)
}

func (m *Model) execute(ctx context.Context, req *Request) (*Response, error) {
	var gen Generator = func(ctx context.Context, r *Request) (*Response, error) {
		return m.provider.GenerateImages(ctx, r)
	}

	// Wrap with middleware in reverse order so the first added middleware is the outermost.
	for _, mw := range slices.Backward(m.middleware) {
		gen = mw(gen)
	}

	resp, err := gen(ctx, req)
	if err != nil {
		return nil, err
	}

	// Compute token cost if metrics and profile are available.
	if resp != nil && resp.Metrics != nil && m.profile != nil {
		est := m.profile.Estimate(resp.Metrics.Tokens)
		resp.Metrics.Cost = est.Details
		resp.Metrics.TotalCost = est.Total
		resp.Metrics.CostTier = est.Tier
		resp.Metrics.Priced = est.Priced
	}

	// Emit on_image event if stream writer is present.
	if resp != nil {
		if sw, ok := stream.WriterFromContext(ctx); ok {
			sourceName := m.name
			if m.profile != nil && m.profile.Name != "" {
				sourceName = m.profile.Name
			}
			writeCtx := stream.WithMetadata(ctx, stream.Metadata{Source: "image:" + sourceName})
			_ = sw.Write(writeCtx, stream.Event{
				Name: "on_image",
				Data: resp,
			})
		}
	}

	return resp, nil
}

func (m *Model) clone() *Model {
	cp := *m
	if m.config != nil {
		cp.config = cloneModelConfig(m.config)
	}
	if len(m.middleware) > 0 {
		cp.middleware = make([]Middleware, len(m.middleware))
		copy(cp.middleware, m.middleware)
	}
	return &cp
}

func cloneModelConfig(config *ModelConfig) *ModelConfig {
	cfg := *config
	if len(config.Extensions) > 0 {
		cfg.Extensions = make(map[string]Extension, len(config.Extensions))
		maps.Copy(cfg.Extensions, config.Extensions)
	}
	return &cfg
}
