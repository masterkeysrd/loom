package loomollama

import (
	"net/http"
	"testing"
)

func TestNewValidatesBaseURL(t *testing.T) {
	for _, raw := range []string{"", "localhost:11434", "http://", "://bad"} {
		if _, err := New(raw); err == nil {
			t.Errorf("New(%q) expected error", raw)
		}
	}
}

func TestNewStoresBaseURL(t *testing.T) {
	p, err := New("http://example.test:1234")
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	if p.baseURL == nil || p.baseURL.Host != "example.test:1234" || p.client == nil {
		t.Fatalf("unexpected provider: %+v", p)
	}
}

func TestOptionsApply(t *testing.T) {
	hc := &http.Client{}
	cfg := newConfig([]Option{nil, WithHTTPClient(hc)})
	if cfg.HTTPClient != hc {
		t.Fatal("WithHTTPClient not applied")
	}
	if got := newConfig([]Option{WithHTTPClient(hc), WithConfig(Config{})}); got.HTTPClient != nil {
		t.Fatal("WithConfig should replace the config")
	}
}

func TestNewDefaultNormalizesHost(t *testing.T) {
	for raw, want := range map[string]string{
		"localhost":           "http://localhost:11434",
		"gpu-box:8080":        "http://gpu-box:8080",
		"0.0.0.0:9000":        "http://127.0.0.1:9000",
		"https://ollama.test": "https://ollama.test:443",
	} {
		t.Setenv(HostEnv, raw)
		p, err := NewDefault()
		if err != nil {
			t.Fatalf("NewDefault(%q) failed: %v", raw, err)
		}
		if got := p.baseURL.String(); got != want {
			t.Errorf("OLLAMA_HOST=%q => %q, want %q", raw, got, want)
		}
	}
}

func TestNewDefaultReadsEnv(t *testing.T) {
	t.Setenv(HostEnv, "http://env.test:9999")
	p, err := NewDefault()
	if err != nil {
		t.Fatalf("NewDefault failed: %v", err)
	}
	if p.baseURL.Host != "env.test:9999" {
		t.Fatalf("host = %q", p.baseURL.Host)
	}

	t.Setenv(HostEnv, "")
	p, err = NewDefault()
	if err != nil {
		t.Fatalf("NewDefault failed: %v", err)
	}
	if p.baseURL.String() != DefaultHost {
		t.Fatalf("baseURL = %q, want %q", p.baseURL, DefaultHost)
	}
}
