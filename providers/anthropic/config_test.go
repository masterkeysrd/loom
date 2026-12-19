package loomanthropic

import (
	"testing"

	"github.com/masterkeysrd/loom/llm"
)

func TestConfigApplyDefaults(t *testing.T) {
	const supported = "claude-sonnet-4-5"
	const unsupported = "claude-3-haiku-20240307"

	t.Run("no defaults returns same request", func(t *testing.T) {
		req := &llm.Request{Model: supported}
		if got := (Config{}).applyDefaults(req); got != req {
			t.Fatal("expected the original request when no defaults are configured")
		}
	})

	t.Run("injects defaults without mutating input", func(t *testing.T) {
		cfg := newConfig([]Option{
			WithPromptCaching(PromptCaching{Auto: true}),
			WithToolSearch(ToolSearchBM25),
		})
		req := &llm.Request{Model: supported}
		got := cfg.applyDefaults(req)

		if len(req.Extensions) != 0 {
			t.Fatalf("input request mutated: %v", req.Extensions)
		}
		pc, ok := got.Extensions[PromptCaching{}.ExtensionID()].(PromptCaching)
		if !ok || !pc.Auto {
			t.Fatalf("expected default prompt caching, got %v", got.Extensions)
		}
		ts, ok := got.Extensions[ToolSearch{}.ExtensionID()].(ToolSearch)
		if !ok || ts.Strategy != ToolSearchBM25 {
			t.Fatalf("expected default tool search, got %v", got.Extensions)
		}
	})

	t.Run("request extensions take precedence", func(t *testing.T) {
		cfg := newConfig([]Option{
			WithPromptCaching(PromptCaching{Auto: true}),
			WithToolSearch(ToolSearchBM25),
		})
		req := &llm.Request{
			Model: supported,
			Extensions: map[string]llm.Extension{
				PromptCaching{}.ExtensionID(): PromptCaching{CacheHeader: true},
				ToolSearch{}.ExtensionID():    ToolSearch{Strategy: ToolSearchRegex},
			},
		}
		got := cfg.applyDefaults(req)

		pc := got.Extensions[PromptCaching{}.ExtensionID()].(PromptCaching)
		if pc.Auto || !pc.CacheHeader {
			t.Fatalf("request prompt caching was overridden: %+v", pc)
		}
		ts := got.Extensions[ToolSearch{}.ExtensionID()].(ToolSearch)
		if ts.Strategy != ToolSearchRegex {
			t.Fatalf("request tool search was overridden: %+v", ts)
		}
	})

	t.Run("tool search default skipped for unsupported models", func(t *testing.T) {
		cfg := newConfig([]Option{WithToolSearch(ToolSearchBM25)})
		got := cfg.applyDefaults(&llm.Request{Model: unsupported})
		if _, ok := got.Extensions[ToolSearch{}.ExtensionID()]; ok {
			t.Fatal("tool search default must not apply to unsupported models")
		}
	})

	t.Run("nil request", func(t *testing.T) {
		if got := (Config{}).applyDefaults(nil); got != nil {
			t.Fatal("expected nil")
		}
	})
}

func TestNewProviderOptions(t *testing.T) {
	p := New(nil, WithPromptCaching(PromptCaching{CacheHeader: true}), WithToolSearch(ToolSearchRegex))
	if p.config.PromptCaching == nil || !p.config.PromptCaching.CacheHeader {
		t.Fatalf("prompt caching not configured: %+v", p.config)
	}
	if p.config.ToolSearch != ToolSearchRegex {
		t.Fatalf("tool search not configured: %+v", p.config)
	}
}
