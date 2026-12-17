package live

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
)

// ModelConfig holds default session instructions, configuration, and provider
// extensions for a live [Model].
type ModelConfig struct {
	// Instructions provides default system instructions for live sessions.
	Instructions string `json:"instructions,omitempty"`

	// Config specifies default portable session settings.
	Config SessionConfig `json:"config,omitempty"`

	// Extensions captures provider-specific configurations.
	Extensions map[string]Extension `json:"extensions,omitempty"`
}

// Model wraps a [Provider] and model identifier, managing connection defaults,
// middleware, tool binding, automatic tool execution, and conversation history
// capture across live sessions.
type Model struct {
	name          string
	provider      Provider
	profile       *profile.Profile
	tools         []*tool.Tool
	toolDefs      []tool.Definition
	config        *ModelConfig
	middleware    []Middleware
	autoTools     bool
	recordHistory bool
}

// NewModel constructs a [Model] configured with the specified provider and
// model name. If provider implements [profile.Provider], its catalog is checked
// for profile information. [TelemetryMiddleware] is attached by default.
func NewModel(provider Provider, name string, config *ModelConfig) (*Model, error) {
	if provider == nil {
		return nil, fmt.Errorf("live: provider cannot be nil")
	}
	if name == "" {
		return nil, fmt.Errorf("live: model name cannot be empty")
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

// BindTools returns a clone of the model with the given executable tools
// registered. Both their [tool.Definition] descriptors (advertised on connect)
// and executable handlers (used when [Model.WithAutoTools] is enabled) are kept.
func (m *Model) BindTools(tools ...*tool.Tool) *Model {
	clone := m.clone()
	for _, t := range tools {
		if t == nil {
			continue
		}
		clone.tools = append(clone.tools, t)
		clone.toolDefs = append(clone.toolDefs, t.Definition)
	}
	return clone
}

// BindToolDefs returns a clone of the model with the given tool definitions
// appended to the advertised toolset.
func (m *Model) BindToolDefs(defs ...tool.Definition) *Model {
	clone := m.clone()
	clone.toolDefs = append(clone.toolDefs, defs...)
	return clone
}

// WithConfig returns a clone of the model with the given [ModelConfig].
func (m *Model) WithConfig(config ModelConfig) *Model {
	clone := m.clone()
	clone.config = cloneModelConfig(&config)
	return clone
}

// WithInstructions returns a clone of the model with default session
// instructions set.
func (m *Model) WithInstructions(instructions string) *Model {
	clone := m.clone()
	if clone.config == nil {
		clone.config = &ModelConfig{}
	}
	clone.config.Instructions = instructions
	return clone
}

// WithSessionConfig returns a clone of the model with default [SessionConfig] set.
func (m *Model) WithSessionConfig(cfg SessionConfig) *Model {
	clone := m.clone()
	if clone.config == nil {
		clone.config = &ModelConfig{}
	}
	clone.config.Config = cloneSessionConfig(cfg)
	return clone
}

// WithExtension returns a clone of the model with the given provider-specific
// extension set.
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
	key := ext.ExtensionID()
	clone.config.Extensions[key] = ext
	return clone
}

// WithMiddleware returns a clone of the model with the given middleware
// appended to the existing chain. Middleware is executed in the order it was added.
func (m *Model) WithMiddleware(mw ...Middleware) *Model {
	clone := m.clone()
	for _, item := range mw {
		if item != nil {
			clone.middleware = append(clone.middleware, item)
		}
	}
	return clone
}

// WithProfile returns a clone of the model that uses p for cost estimation and
// source metadata. Passing nil clears the profile.
func (m *Model) WithProfile(p *profile.Profile) *Model {
	clone := m.clone()
	clone.profile = p
	return clone
}

// WithAutoTools returns a clone of the model that enables or disables automatic
// execution of bound [*tool.Tool] calls inside [Session.Events].
func (m *Model) WithAutoTools(enabled bool) *Model {
	clone := m.clone()
	clone.autoTools = enabled
	return clone
}

// WithHistory returns a clone of the model that enables or disables local
// conversation history recording inside [Session].
func (m *Model) WithHistory(enabled bool) *Model {
	clone := m.clone()
	clone.recordHistory = enabled
	return clone
}

// Connect opens a bidirectional live [Session] through the middleware chain,
// merging the model's defaults underneath req without mutating req. If req is
// nil, the model's defaults are used.
func (m *Model) Connect(ctx context.Context, req *ConnectRequest) (*Session, error) {
	eff := &ConnectRequest{
		Model: m.name,
	}
	if req != nil && req.Model != "" {
		eff.Model = req.Model
	}

	if m.config != nil {
		eff.Input.Instructions = m.config.Instructions
		eff.Config = cloneSessionConfig(m.config.Config)
	}

	if req != nil {
		if req.Input.Instructions != "" {
			eff.Input.Instructions = req.Input.Instructions
		}
		if len(req.Input.History) > 0 {
			eff.Input.History = make(message.MessageList, len(req.Input.History))
			for i, msg := range req.Input.History {
				eff.Input.History[i] = message.CloneMessage(msg)
			}
		}
		mergeSessionConfig(&eff.Config, req.Config)
	}

	toolCount := len(m.toolDefs)
	if req != nil {
		toolCount += len(req.Input.Tools)
	}
	if toolCount > 0 {
		eff.Input.Tools = make([]tool.Definition, 0, toolCount)
		eff.Input.Tools = append(eff.Input.Tools, m.toolDefs...)
		if req != nil && len(req.Input.Tools) > 0 {
			eff.Input.Tools = append(eff.Input.Tools, req.Input.Tools...)
		}
	}

	extCap := 0
	if m.config != nil {
		extCap += len(m.config.Extensions)
	}
	if req != nil {
		extCap += len(req.Extensions)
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
		if req != nil {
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
	}

	var conn Connector = func(ctx context.Context, r *ConnectRequest) (Transport, error) {
		return m.provider.ConnectLive(ctx, r)
	}
	for _, mw := range slices.Backward(m.middleware) {
		conn = mw(conn)
	}

	transport, err := conn(ctx, eff)
	if err != nil {
		return nil, err
	}

	sourceName := eff.Model
	if m.profile != nil && m.profile.Name != "" && (req == nil || req.Model == "" || req.Model == m.name) {
		sourceName = m.profile.Name
	}

	return newSession(sessionOptions{
		ctx:           ctx,
		transport:     transport,
		sourceName:    sourceName,
		profile:       m.profile,
		tools:         m.tools,
		autoTools:     m.autoTools,
		recordHistory: m.recordHistory,
		initialHist:   eff.Input.History,
	}), nil
}

func (m *Model) clone() *Model {
	cp := *m
	cp.tools = slices.Clone(m.tools)
	cp.toolDefs = slices.Clone(m.toolDefs)
	if m.config != nil {
		cp.config = cloneModelConfig(m.config)
	}
	cp.middleware = slices.Clone(m.middleware)
	return &cp
}

func cloneModelConfig(config *ModelConfig) *ModelConfig {
	cfg := *config
	cfg.Config = cloneSessionConfig(config.Config)
	if len(config.Extensions) > 0 {
		cfg.Extensions = make(map[string]Extension, len(config.Extensions))
		maps.Copy(cfg.Extensions, config.Extensions)
	}
	return &cfg
}
