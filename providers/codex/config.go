package loomcodex

import (
	"net/http"
	"time"

	loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

// Config configures a Codex [Provider]. Use [Option] helpers with [New] or
// pass a whole Config through [WithConfig].
type Config struct {
	// HTTPClient supplies the HTTP transport and timeouts for Responses and
	// model discovery. Defaults to [http.DefaultClient].
	HTTPClient *http.Client

	// BaseURL overrides the API base URL. Defaults to the public OpenAI API.
	BaseURL string

	// ProfileCacheTTL controls how long model discovery results remain
	// available. Zero uses one hour; a negative value disables caching.
	ProfileCacheTTL time.Duration

	// WebSearch enables OpenAI's built-in web search tool on every request
	// that does not carry its own [loomopenai.ResponsesOptions] extension.
	WebSearch bool

	// ImageGeneration enables OpenAI's built-in image_generation tool on every
	// request that does not carry its own [loomopenai.ResponsesOptions] extension.
	ImageGeneration *loomopenai.ImageGenerationConfig

	// StrictTools enables strict schema validation for function tools on every
	// request that does not carry its own [loomopenai.ResponsesOptions] extension.
	StrictTools bool
}

// Option customizes [Config] when constructing a [Provider] with [New].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

// WithHTTPClient sets the HTTP client used for Responses and model discovery.
func WithHTTPClient(client *http.Client) Option { return func(c *Config) { c.HTTPClient = client } }

// WithBaseURL overrides the API base URL.
func WithBaseURL(url string) Option { return func(c *Config) { c.BaseURL = url } }

// WithProfileCacheTTL sets how long discovery results remain available. The
// default is one hour. A negative duration disables caching.
func WithProfileCacheTTL(ttl time.Duration) Option {
	return func(c *Config) { c.ProfileCacheTTL = ttl }
}

// WithWebSearch sets whether built-in web search is enabled by default.
func WithWebSearch(enabled bool) Option { return func(c *Config) { c.WebSearch = enabled } }

// WithImageGeneration enables the built-in image_generation tool by default.
func WithImageGeneration(cfg loomopenai.ImageGenerationConfig) Option {
	return func(c *Config) { c.ImageGeneration = &cfg }
}

// WithStrictTools sets whether function tools use strict schema validation by default.
func WithStrictTools(strict bool) Option { return func(c *Config) { c.StrictTools = strict } }

func newConfig(opts []Option) Config {
	var cfg Config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

func (c Config) defaultResponses() loomopenai.ResponsesOptions {
	return loomopenai.ResponsesOptions{
		WebSearch:       c.WebSearch,
		ImageGeneration: c.ImageGeneration,
		StrictTools:     c.StrictTools,
	}
}
