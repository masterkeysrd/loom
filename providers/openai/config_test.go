package loomopenai

import (
	"testing"

	"github.com/masterkeysrd/loom/llm"
)

func TestConfigApplyDefaults(t *testing.T) {
	t.Run("no defaults returns same request", func(t *testing.T) {
		req := &llm.Request{Model: "gpt-5.4"}
		if got := (Config{}).applyDefaults(req); got != req {
			t.Fatal("expected the original request")
		}
	})

	t.Run("injects defaults without mutating input", func(t *testing.T) {
		cfg := newConfig([]Option{
			WithPromptCache(PromptCache{Retention: "24h"}),
			WithResponsesOptions(WithWebSearch()),
		})
		req := &llm.Request{Model: "gpt-5.4"}
		got := cfg.applyDefaults(req)

		if len(req.Extensions) != 0 {
			t.Fatalf("input mutated: %v", req.Extensions)
		}
		if pc, ok := got.Extensions[PromptCache{}.ExtensionID()].(PromptCache); !ok || pc.Retention != "24h" {
			t.Fatalf("prompt cache default missing: %v", got.Extensions)
		}
		if ro, ok := got.Extensions[ResponsesExtensionID].(ResponsesOptions); !ok || !ro.WebSearch {
			t.Fatalf("responses default missing: %v", got.Extensions)
		}
	})

	t.Run("request extensions replace defaults", func(t *testing.T) {
		cfg := newConfig([]Option{
			WithPromptCache(PromptCache{Retention: "24h"}),
			WithResponsesOptions(WithWebSearch()),
		})
		req := &llm.Request{
			Model: "gpt-5.4",
			Extensions: map[string]llm.Extension{
				PromptCache{}.ExtensionID(): PromptCache{Key: "user-1"},
				ResponsesExtensionID:        WithStrictTools(true),
			},
		}
		got := cfg.applyDefaults(req)
		if got != req {
			t.Fatal("request carrying both extensions must be left untouched")
		}
		ro := got.Extensions[ResponsesExtensionID].(ResponsesOptions)
		if ro.WebSearch || !ro.StrictTools {
			t.Fatalf("request ResponsesOptions was merged instead of replacing: %+v", ro)
		}
	})
}

func TestNewOptions(t *testing.T) {
	p := New(nil, WithAPIMode(APIModeResponses))
	if p.config.APIMode != APIModeResponses {
		t.Fatalf("APIMode = %v", p.config.APIMode)
	}
	pc := New(nil, WithConfig(Config{APIMode: APIModeChatCompletions}))
	if pc.config.APIMode != APIModeChatCompletions {
		t.Fatalf("WithConfig not applied: %+v", pc.config)
	}
}
