package loomopenai

import (
	"maps"

	"github.com/masterkeysrd/loom/llm"
)

// Config holds provider-wide settings for an OpenAI [Provider]. Request-level
// extensions always replace the matching defaults configured here.
type Config struct {
	// APIMode selects the default API mode (auto-detected when zero).
	APIMode APIMode

	// PromptCache is the default prompt caching hint. A request that carries
	// its own [PromptCache] extension replaces it entirely.
	PromptCache *PromptCache

	// Responses holds default [ResponsesOptions] such as built-in tools. A
	// request that carries its own [ResponsesOptions] extension replaces it
	// entirely.
	Responses *ResponsesOptions
}

// Option customizes [Config] when constructing a [Provider] with [New] or
// [NewDefault].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

// WithAPIMode sets the default API mode for the Provider (Chat Completions or Responses).
func WithAPIMode(mode APIMode) Option { return func(c *Config) { c.APIMode = mode } }

// WithPromptCache sets the provider-wide default prompt caching hint.
func WithPromptCache(pc PromptCache) Option { return func(c *Config) { c.PromptCache = &pc } }

// WithResponsesOptions sets the provider-wide default [ResponsesOptions]
// (for example built-in web search or strict tools).
func WithResponsesOptions(opts ResponsesOptions) Option {
	return func(c *Config) { c.Responses = &opts }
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

// applyDefaults returns request with configured defaults merged into its
// extensions. The input request is never mutated.
func (c Config) applyDefaults(request *llm.Request) *llm.Request {
	if request == nil {
		return nil
	}
	_, hasCache := request.Extensions[PromptCache{}.ExtensionID()]
	_, hasResponses := request.Extensions[ResponsesExtensionID]

	addCache := c.PromptCache != nil && !hasCache
	addResponses := c.Responses != nil && !hasResponses
	if !addCache && !addResponses {
		return request
	}

	clone := *request
	clone.Extensions = make(map[string]llm.Extension, len(request.Extensions)+2)
	maps.Copy(clone.Extensions, request.Extensions)
	if addCache {
		clone.Extensions[PromptCache{}.ExtensionID()] = *c.PromptCache
	}
	if addResponses {
		clone.Extensions[ResponsesExtensionID] = *c.Responses
	}
	return &clone
}
