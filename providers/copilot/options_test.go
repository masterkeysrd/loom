package loomcopilot

import (
	"testing"

	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

func TestNewOptionsPopulateConfig(t *testing.T) {
	models := []copilot.ProviderModelConfig{{}}
	providers := []copilot.NamedProviderConfig{{}}
	info := &copilot.ClientInfo{}

	var cfg Config
	for _, opt := range []Option{
		WithReasoningSummary("concise"),
		WithSkipLargeOutputProcessing(true),
		WithClientInfo(info),
		WithBYOKModels(models...),
		WithBYOKProviders(providers...),
		nil,
	} {
		if opt != nil {
			opt(&cfg)
		}
	}

	if cfg.ReasoningSummary != "concise" {
		t.Errorf("ReasoningSummary = %q", cfg.ReasoningSummary)
	}
	if cfg.SkipLargeOutputProcessing == nil || !*cfg.SkipLargeOutputProcessing {
		t.Errorf("SkipLargeOutputProcessing = %v", cfg.SkipLargeOutputProcessing)
	}
	if cfg.ClientInfo == nil || cfg.ClientInfo == info {
		t.Errorf("ClientInfo must be copied, got %p (orig %p)", cfg.ClientInfo, info)
	}
	if len(cfg.BYOKModels) != 1 || len(cfg.BYOKProviders) != 1 {
		t.Errorf("BYOK lists = %d/%d", len(cfg.BYOKModels), len(cfg.BYOKProviders))
	}
}

func TestWithConfigReplacesAll(t *testing.T) {
	cfg := Config{CLIPath: "/old"}
	WithConfig(Config{LogLevel: "debug"})(&cfg)
	if cfg.CLIPath != "" || cfg.LogLevel != "debug" {
		t.Fatalf("WithConfig should replace everything, got %+v", cfg)
	}
}

func TestNormalizeConfigClonesNewFields(t *testing.T) {
	skip := true
	timeout := int64(45)
	fallback := copilot.ServiceTier("default")
	in := Config{
		SkipLargeOutputProcessing: &skip,
		ClientInfo:                &copilot.ClientInfo{},
		ServiceTier: &copilot.ServiceTierOptions{
			Tier:           copilot.ServiceTier("flex"),
			FallbackTier:   &fallback,
			TimeoutSeconds: &timeout,
		},
	}
	out := normalizeConfig(&in)
	skip = false
	timeout = 99
	fallback = copilot.ServiceTier("flex")
	if out.SkipLargeOutputProcessing == nil || !*out.SkipLargeOutputProcessing {
		t.Fatal("SkipLargeOutputProcessing must be cloned")
	}
	if out.ClientInfo == in.ClientInfo {
		t.Fatal("ClientInfo must be cloned")
	}
	if out.ServiceTier == nil || out.ServiceTier == in.ServiceTier {
		t.Fatal("ServiceTier must be cloned")
	}
	if out.ServiceTier.FallbackTier == nil || *out.ServiceTier.FallbackTier != copilot.ServiceTier("default") {
		t.Fatalf("ServiceTier.FallbackTier must be cloned, got %v", out.ServiceTier.FallbackTier)
	}
	if out.ServiceTier.TimeoutSeconds == nil || *out.ServiceTier.TimeoutSeconds != 45 {
		t.Fatalf("ServiceTier.TimeoutSeconds must be cloned, got %v", out.ServiceTier.TimeoutSeconds)
	}
}
