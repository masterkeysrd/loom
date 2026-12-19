package loomollama

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
)

const (
	// HostEnv is the environment variable [NewDefault] reads the server address from.
	HostEnv = "OLLAMA_HOST"

	// DefaultHost is the server URL used by [NewDefault] when [HostEnv] is unset.
	DefaultHost = "http://127.0.0.1:11434"
)

// Config configures an Ollama [Provider]. Use [Option] helpers with [New] or
// pass a whole Config through [WithConfig].
type Config struct {
	// HTTPClient overrides the HTTP client used for API calls. When nil, a
	// client with OpenTelemetry instrumentation is used.
	HTTPClient *http.Client
}

// Option customizes [Config] when constructing a [Provider].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

// WithHTTPClient overrides the HTTP client used for API calls.
func WithHTTPClient(client *http.Client) Option { return func(c *Config) { c.HTTPClient = client } }

func newConfig(opts []Option) Config {
	var cfg Config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// New creates a [Provider] talking to the Ollama server at baseURL
// (for example "http://127.0.0.1:11434").
func New(baseURL string, opts ...Option) (*Provider, error) {
	if baseURL == "" {
		return nil, errors.New("ollama: base URL is required")
	}
	u, err := url.Parse(baseURL)
	if err != nil {
		return nil, fmt.Errorf("ollama: parse base URL: %w", err)
	}
	if u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("ollama: base URL %q must include a scheme and host", baseURL)
	}

	cfg := newConfig(opts)
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Transport: otelhttp.NewTransport(http.DefaultTransport)}
	}

	return &Provider{
		client:  api.NewClient(u, httpClient),
		baseURL: u,
	}, nil
}

// NewDefault creates a [Provider] using the server address from the OLLAMA_HOST
// environment variable, parsed like the Ollama CLI and SDK: the scheme and
// port are optional (for example "localhost", "0.0.0.0:8080" or
// "https://host"), unspecified bind addresses become loopback, and an unset
// variable falls back to [DefaultHost].
func NewDefault(opts ...Option) (*Provider, error) {
	return New(envconfig.ConnectableHost().String(), opts...)
}
