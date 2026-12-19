package loomanthropic

import (
	"maps"

	"github.com/masterkeysrd/loom/llm"
)

// Config holds provider-wide defaults applied to every request sent through a
// [Provider]. A request-level (or model-level) extension for the same setting
// always takes precedence over the value configured here.
type Config struct {
	// PromptCaching is the default prompt caching behavior. Nil leaves
	// caching disabled unless a request supplies a [PromptCaching] extension.
	PromptCaching *PromptCaching

	// ToolSearch is the default server-side tool search strategy. Empty
	// disables it unless a request supplies a [ToolSearch] extension. The
	// default is skipped for models that do not support tool search.
	ToolSearch ToolSearchStrategy
}

// Option customizes [Config] when constructing a [Provider].
type Option func(*Config)

// WithPromptCaching sets the provider-wide default prompt caching behavior.
func WithPromptCaching(pc PromptCaching) Option {
	return func(c *Config) { c.PromptCaching = &pc }
}

// WithToolSearch sets the provider-wide default server-side tool search
// strategy.
func WithToolSearch(strategy ToolSearchStrategy) Option {
	return func(c *Config) { c.ToolSearch = strategy }
}

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option {
	return func(c *Config) { *c = cfg }
}

func newConfig(opts []Option) Config {
	var cfg Config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// applyDefaults returns request with the configured defaults merged into its
// extensions. The input request is never mutated.
func (c Config) applyDefaults(request *llm.Request) *llm.Request {
	if request == nil {
		return nil
	}

	_, hasCaching := request.Extensions[PromptCaching{}.ExtensionID()]
	_, hasToolSearch := request.Extensions[ToolSearch{}.ExtensionID()]

	addCaching := c.PromptCaching != nil && !hasCaching
	addToolSearch := c.ToolSearch != "" && !hasToolSearch && modelSupportsToolSearch(request.Model)
	if !addCaching && !addToolSearch {
		return request
	}

	clone := *request
	clone.Extensions = make(map[string]llm.Extension, len(request.Extensions)+2)
	maps.Copy(clone.Extensions, request.Extensions)
	if addCaching {
		clone.Extensions[PromptCaching{}.ExtensionID()] = *c.PromptCaching
	}
	if addToolSearch {
		clone.Extensions[ToolSearch{}.ExtensionID()] = ToolSearch{Strategy: c.ToolSearch}
	}
	return &clone
}
