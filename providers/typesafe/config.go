package loomtypesafe

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
)

const (
	// APIKeyEnv is the environment variable [NewDefault] reads the API key from.
	APIKeyEnv = "TYPESAFE_API_KEY"

	// BaseURLEnv is the optional environment variable [NewDefault] reads the
	// API base URL from.
	BaseURLEnv = "TYPESAFE_BASE_URL"

	// USBaseURL is the region-locked endpoint that processes requests in the
	// United States only. Requests to it cost 1.1x the model rate.
	USBaseURL = "https://api.us.typesafe.ai"

	// DefaultMaxRetries is how many times a request is retried after the first
	// attempt, matching the TypeSafe SDKs.
	DefaultMaxRetries = 2
)

// Config holds the settings of a TypeSafe AI [Provider]. Use [Option] helpers
// with [New] or pass a whole Config through [WithConfig].
type Config struct {
	// BaseURL overrides the API base URL. Defaults to [DefaultBaseURL]. Use
	// [USBaseURL] for US-only processing.
	BaseURL string

	// HTTPClient supplies the HTTP transport and timeouts. Defaults to
	// [http.DefaultClient].
	HTTPClient *http.Client

	// DisableCompression turns off gzip compression of request bodies, which
	// is otherwise applied to bodies of at least [CompressionThreshold] bytes.
	DisableCompression bool

	// MaxRetries is the number of retries on connection failures and on HTTP
	// 408, 429 and 5xx responses. Nil uses [DefaultMaxRetries]; zero disables
	// retries.
	MaxRetries *int

	// LongContext enables the long-context header on every request that does
	// not carry its own [LongContext] extension.
	LongContext bool
}

// Option customizes [Config] when constructing a [Provider] with [New] or
// [NewDefault].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

// WithBaseURL sets the base URL for the TypeSafe AI service.
func WithBaseURL(rawURL string) Option { return func(c *Config) { c.BaseURL = rawURL } }

// WithHTTPClient sets a custom HTTP client for API requests.
func WithHTTPClient(client *http.Client) Option { return func(c *Config) { c.HTTPClient = client } }

// WithCompression enables or disables gzip compression for requests of at
// least 1 KiB. It is enabled by default.
func WithCompression(enabled bool) Option {
	return func(c *Config) { c.DisableCompression = !enabled }
}

// WithMaxRetries sets the maximum retry attempts on connection failures and HTTP 408, 429 and 5xx
// responses. A negative value disables retries.
func WithMaxRetries(maxRetries int) Option {
	return func(c *Config) {
		n := max(maxRetries, 0)
		c.MaxRetries = &n
	}
}

// WithLongContext sets whether the long-context header is sent by default. A
// request-level [LongContext] extension overrides it.
func WithLongContext(enabled bool) Option { return func(c *Config) { c.LongContext = enabled } }

func newConfig(opts []Option) Config {
	var cfg Config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// New creates a TypeSafe AI decision [Provider] that authenticates with
// apiKey. Use [Option] values such as [WithBaseURL] to customize it.
func New(apiKey string, opts ...Option) (*Provider, error) {
	apiKey = strings.TrimSpace(apiKey)
	if apiKey == "" {
		return nil, errors.New("typesafe: api key is required")
	}
	cfg := newConfig(opts)

	rawURL := strings.TrimSpace(cfg.BaseURL)
	if rawURL == "" {
		rawURL = DefaultBaseURL
	}
	baseURL, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("typesafe: invalid base URL %q: %w", rawURL, err)
	}
	if baseURL.Scheme == "" || baseURL.Host == "" {
		return nil, fmt.Errorf("typesafe: valid base URL is required, got %q", rawURL)
	}

	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	retries := DefaultMaxRetries
	if cfg.MaxRetries != nil {
		retries = max(*cfg.MaxRetries, 0)
	}

	return &Provider{
		apiKey:      apiKey,
		baseURL:     baseURL,
		httpClient:  client,
		compress:    !cfg.DisableCompression,
		maxRetries:  retries,
		longContext: cfg.LongContext,
	}, nil
}

// NewDefault creates a [Provider] reading the API key from [APIKeyEnv] and an
// optional base URL from [BaseURLEnv]. Explicit options override the
// environment.
func NewDefault(opts ...Option) (*Provider, error) {
	apiKey := os.Getenv(APIKeyEnv)
	if apiKey == "" {
		return nil, fmt.Errorf("typesafe: %s environment variable is not set", APIKeyEnv)
	}
	if baseURL := os.Getenv(BaseURLEnv); baseURL != "" {
		opts = append([]Option{WithBaseURL(baseURL)}, opts...)
	}
	return New(apiKey, opts...)
}
