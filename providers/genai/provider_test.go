package loomgenai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"google.golang.org/genai"
)

func clearGenAIEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"GOOGLE_GENAI_API_VERSION",
		"GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_USE_ENTERPRISE",
	} {
		t.Setenv(key, "")
		_ = os.Unsetenv(key)
	}
}

func newAPIVersionTestProvider(t *testing.T, config *genai.ClientConfig, capturedPath *string) *Provider {
	t.Helper()
	httpClient := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			*capturedPath = req.URL.Path
			rec := httptest.NewRecorder()
			rec.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(rec).Encode(map[string]any{"models": []map[string]any{}})
			return rec.Result(), nil
		}),
	}
	config.APIKey = "test-api-key"
	config.HTTPClient = httpClient
	p, err := NewProvider(context.Background(), config)
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}
	return p
}

func TestNewProviderPinsV1BetaAPIVersion(t *testing.T) {
	tests := []struct {
		name           string
		env            map[string]string
		config         *genai.ClientConfig
		wantAPIVersion string
		wantPath       string
	}{
		{
			name:           "gemini backend defaults to v1beta",
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name:           "unspecified backend defaults to v1beta",
			config:         &genai.ClientConfig{},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name:           "explicit v1 is respected",
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI, HTTPOptions: genai.HTTPOptions{APIVersion: "v1"}},
			wantAPIVersion: "v1",
			wantPath:       "/v1/models",
		},
		{
			name: "GOOGLE_GENAI_API_VERSION=v1 is respected",
			env: map[string]string{
				"GOOGLE_GENAI_API_VERSION": "v1",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI},
			wantAPIVersion: "v1",
			wantPath:       "/v1/models",
		},
		{
			name: "GOOGLE_GENAI_USE_VERTEXAI=true with BackendUnspecified does not force v1beta",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta1",
			wantPath:       "/v1beta1/",
		},
		{
			name: "GOOGLE_GENAI_USE_ENTERPRISE=true with BackendUnspecified does not force v1beta",
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta1",
			wantPath:       "/v1beta1/",
		},
		{
			name: "GOOGLE_GENAI_USE_ENTERPRISE=false overrides GOOGLE_GENAI_USE_VERTEXAI=true",
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "false",
				"GOOGLE_GENAI_USE_VERTEXAI":   "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name: "whitespace-padded GOOGLE_GENAI_USE_VERTEXAI is not truthy",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": " true ",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenAIEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			var gotPath string
			p := newAPIVersionTestProvider(t, tt.config, &gotPath)
			if got := p.client.ClientConfig().HTTPOptions.APIVersion; got != tt.wantAPIVersion {
				t.Fatalf("client APIVersion = %q, want %q", got, tt.wantAPIVersion)
			}
			if _, err := p.ListModels(context.Background()); err != nil {
				t.Fatalf("ListModels failed: %v", err)
			}
			if !strings.HasPrefix(gotPath, tt.wantPath) {
				t.Fatalf("request path = %q, want prefix %q", gotPath, tt.wantPath)
			}
		})
	}
}

func TestNewProviderDoesNotMutateConfigAndHandlesNil(t *testing.T) {
	clearGenAIEnv(t)
	t.Setenv("GEMINI_API_KEY", "env-test-key")

	cfg := &genai.ClientConfig{
		APIKey:  "caller-key",
		Backend: genai.BackendGeminiAPI,
	}
	p, err := NewProvider(context.Background(), cfg)
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}
	if cfg.HTTPOptions.APIVersion != "" {
		t.Fatalf("expected caller cfg.HTTPOptions.APIVersion to remain empty, got %q", cfg.HTTPOptions.APIVersion)
	}
	if cfg.HTTPClient != nil {
		t.Fatalf("expected caller cfg.HTTPClient to remain nil")
	}
	if got := p.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Fatalf("client APIVersion = %q, want v1beta", got)
	}

	pNil, err := NewProvider(context.Background(), nil)
	if err != nil {
		t.Fatalf("NewProvider(nil) failed: %v", err)
	}
	if got := pNil.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Fatalf("nil-config client APIVersion = %q, want v1beta", got)
	}
}
