package loomtypesafe_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/masterkeysrd/loom/decision"
	loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

const okBody = `{"model":"jev-1.16.0","answers":{"a":{"type":"noul","noul":0.5}},"usage":{"input_tokens":1,"output_tokens":1}}`

func evaluateOnce(t *testing.T, p *loomtypesafe.Provider, text string, exts ...decision.Extension) error {
	t.Helper()
	req := &decision.Request{
		Model:     loomtypesafe.ModelJev1_16_0,
		Input:     decision.Text(text),
		Questions: []decision.Question{decision.Predicate("a", "?")},
	}
	for _, ext := range exts {
		decision.WithExtensionOption(ext)(req)
	}
	_, err := p.Evaluate(context.Background(), req)
	return err
}

func TestNewRequiresAPIKeyAndValidBaseURL(t *testing.T) {
	for _, key := range []string{"", "   "} {
		if p, err := loomtypesafe.New(key); err == nil || p != nil {
			t.Errorf("New(%q) = %v, %v; want an error", key, p, err)
		}
	}

	for _, bad := range []string{"://bad", "no-scheme.example.com", "https://"} {
		p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(bad))
		if err == nil || p != nil {
			t.Errorf("WithBaseURL(%q) = %v, %v; want an error", bad, p, err)
		}
	}

	if _, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL("")); err != nil {
		t.Errorf("an empty base URL must select the default, got %v", err)
	}
}

func TestNewDefaultsAndProfiles(t *testing.T) {
	p, err := loomtypesafe.New("test-key")
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "typesafe" {
		t.Errorf("Name = %q", p.Name())
	}
	for _, id := range []string{
		loomtypesafe.ModelJevLatest, loomtypesafe.ModelJevPreview, loomtypesafe.ModelJev1_16_0,
		loomtypesafe.ModelJev1_14_0, loomtypesafe.ModelJev1_13_0,
	} {
		prof, ok := p.GetProfile(id)
		if !ok || prof.ID != id || prof.Family != "jev" || !prof.Capabilities.Decision {
			t.Errorf("profile for %q = %+v (ok=%v)", id, prof, ok)
		}
	}
	if _, ok := p.GetProfile("unknown-model"); ok {
		t.Error("expected ok=false for an unknown model")
	}
	if loomtypesafe.USBaseURL != "https://api.us.typesafe.ai" {
		t.Errorf("USBaseURL = %q", loomtypesafe.USBaseURL)
	}
}

func TestNewDefault(t *testing.T) {
	t.Run("missing key", func(t *testing.T) {
		t.Setenv(loomtypesafe.APIKeyEnv, "")
		if p, err := loomtypesafe.NewDefault(); err == nil || p != nil {
			t.Fatalf("NewDefault() = %v, %v; want an error", p, err)
		}
	})

	t.Run("reads key and base URL and lets options override", func(t *testing.T) {
		var gotAuth atomic.Value
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth.Store(r.Header.Get("Authorization"))
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(okBody))
		}))
		t.Cleanup(srv.Close)

		t.Setenv(loomtypesafe.APIKeyEnv, "env-secret")
		t.Setenv(loomtypesafe.BaseURLEnv, srv.URL)
		p, err := loomtypesafe.NewDefault()
		if err != nil {
			t.Fatal(err)
		}
		if err := evaluateOnce(t, p, "hi"); err != nil {
			t.Fatal(err)
		}
		if got, _ := gotAuth.Load().(string); got != "Bearer env-secret" {
			t.Errorf("Authorization = %q", got)
		}

		t.Setenv(loomtypesafe.BaseURLEnv, "http://127.0.0.1:1")
		p, err = loomtypesafe.NewDefault(loomtypesafe.WithBaseURL(srv.URL))
		if err != nil {
			t.Fatal(err)
		}
		if err := evaluateOnce(t, p, "hi"); err != nil {
			t.Errorf("an explicit base URL must override the environment: %v", err)
		}
	})
}

func TestOptionsAreApplied(t *testing.T) {
	var (
		encoding atomic.Value
		hits     atomic.Int32
		status   atomic.Int32
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		encoding.Store(r.Header.Get("Content-Encoding"))
		if code := int(status.Load()); code != 0 {
			w.Header().Set("Retry-After", "0")
			http.Error(w, `{"error":"slow down"}`, code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(okBody))
	}))
	t.Cleanup(srv.Close)
	long := strings.Repeat("x", 4096)

	t.Run("compression is on by default and WithCompression(false) disables it", func(t *testing.T) {
		p, _ := loomtypesafe.New("k", loomtypesafe.WithBaseURL(srv.URL))
		if err := evaluateOnce(t, p, long); err != nil {
			t.Fatal(err)
		}
		if got, _ := encoding.Load().(string); got != "gzip" {
			t.Errorf("default Content-Encoding = %q, want gzip", got)
		}

		p, _ = loomtypesafe.New("k", loomtypesafe.WithBaseURL(srv.URL), loomtypesafe.WithCompression(false))
		if err := evaluateOnce(t, p, long); err != nil {
			t.Fatal(err)
		}
		if got, _ := encoding.Load().(string); got != "" {
			t.Errorf("Content-Encoding with compression off = %q", got)
		}
	})

	t.Run("custom HTTP client is used", func(t *testing.T) {
		var used atomic.Bool
		client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			used.Store(true)
			return http.DefaultTransport.RoundTrip(r)
		})}
		p, _ := loomtypesafe.New("k", loomtypesafe.WithBaseURL(srv.URL), loomtypesafe.WithHTTPClient(client))
		if err := evaluateOnce(t, p, "hi"); err != nil {
			t.Fatal(err)
		}
		if !used.Load() {
			t.Error("the configured HTTP client was not used")
		}
	})

	t.Run("retries", func(t *testing.T) {
		status.Store(http.StatusTooManyRequests)
		t.Cleanup(func() { status.Store(0) })

		for _, tc := range []struct {
			name string
			opts []loomtypesafe.Option
			want int32
		}{
			{"default is 2 retries", nil, 3},
			{"explicit count", []loomtypesafe.Option{loomtypesafe.WithMaxRetries(1)}, 2},
			{"zero disables retries", []loomtypesafe.Option{loomtypesafe.WithMaxRetries(0)}, 1},
			{"negative disables retries", []loomtypesafe.Option{loomtypesafe.WithMaxRetries(-5)}, 1},
		} {
			hits.Store(0)
			opts := append([]loomtypesafe.Option{loomtypesafe.WithBaseURL(srv.URL)}, tc.opts...)
			p, _ := loomtypesafe.New("k", opts...)
			if err := evaluateOnce(t, p, "hi"); err == nil {
				t.Errorf("%s: expected an error after exhausting retries", tc.name)
			}
			if got := hits.Load(); got != tc.want {
				t.Errorf("%s: attempts = %d, want %d", tc.name, got, tc.want)
			}
		}
	})
}

func TestWithConfigReplacesEverything(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(okBody))
	}))
	t.Cleanup(srv.Close)

	p, err := loomtypesafe.New("k",
		loomtypesafe.WithBaseURL("https://ignored.example.com"),
		loomtypesafe.WithConfig(loomtypesafe.Config{BaseURL: srv.URL}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if err := evaluateOnce(t, p, "hi"); err != nil {
		t.Fatalf("WithConfig must replace earlier options: %v", err)
	}
}

func TestLongContextDefaultAndOverride(t *testing.T) {
	var header atomic.Value
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		header.Store(r.Header.Get("TypeSafe-Danger-Zone-Long-Context"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(okBody))
	}))
	t.Cleanup(srv.Close)

	sent := func(p *loomtypesafe.Provider, exts ...decision.Extension) string {
		t.Helper()
		if err := evaluateOnce(t, p, "hi", exts...); err != nil {
			t.Fatal(err)
		}
		got, _ := header.Load().(string)
		return got
	}

	plain, _ := loomtypesafe.New("k", loomtypesafe.WithBaseURL(srv.URL))
	if got := sent(plain); got != "" {
		t.Errorf("no default: header = %q", got)
	}
	if got := sent(plain, loomtypesafe.LongContext{Enabled: true}); got != "true" {
		t.Errorf("request extension must enable it: header = %q", got)
	}

	long, _ := loomtypesafe.New("k", loomtypesafe.WithBaseURL(srv.URL), loomtypesafe.WithLongContext(true))
	if got := sent(long); got != "true" {
		t.Errorf("provider default: header = %q", got)
	}
	if got := sent(long, loomtypesafe.LongContext{Enabled: false}); got != "" {
		t.Errorf("a request extension must switch the default off: header = %q", got)
	}
	if got := sent(long, &loomtypesafe.LongContext{Enabled: true}); got != "true" {
		t.Errorf("pointer extension: header = %q", got)
	}
}
