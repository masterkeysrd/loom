package loomgenai

import (
	"context"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"google.golang.org/genai"
)

func TestNewConfigAppliesOptionsInOrder(t *testing.T) {
	cfg := newConfig([]Option{
		WithMediaResolution(genai.MediaResolutionLow),
		nil,
		WithServiceTier(genai.ServiceTierFlex),
		WithCacheControlMode(genai.RequestCacheControlModeOff),
		WithImageDefaults(ImageGeneration{AspectRatio: "1:1"}),
		WithAudioDefaults(AudioGeneration{Voice: "Kore"}),
	})
	if cfg.MediaResolution != genai.MediaResolutionLow || cfg.ServiceTier != genai.ServiceTierFlex ||
		cfg.CacheControlMode != genai.RequestCacheControlModeOff {
		t.Fatalf("unexpected config: %+v", cfg)
	}
	if cfg.ImageDefaults == nil || cfg.ImageDefaults.AspectRatio != "1:1" {
		t.Fatalf("ImageDefaults = %+v", cfg.ImageDefaults)
	}
	if cfg.AudioDefaults == nil || cfg.AudioDefaults.Voice != "Kore" {
		t.Fatalf("AudioDefaults = %+v", cfg.AudioDefaults)
	}

	replaced := newConfig([]Option{WithServiceTier(genai.ServiceTierFlex), WithConfig(Config{MediaResolution: genai.MediaResolutionHigh})})
	if replaced.ServiceTier != "" || replaced.MediaResolution != genai.MediaResolutionHigh {
		t.Fatalf("WithConfig should replace everything: %+v", replaced)
	}
}

func TestNewStoresDefaults(t *testing.T) {
	p, err := New(context.Background(), &genai.ClientConfig{APIKey: "test-key"}, WithServiceTier(genai.ServiceTierPriority))
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	if p.defaults.ServiceTier != genai.ServiceTierPriority {
		t.Fatalf("defaults not stored: %+v", p.defaults)
	}
}

func TestApplyDefaultsInjectsWithoutMutating(t *testing.T) {
	p := &Provider{defaults: Config{
		MediaResolution:  genai.MediaResolutionLow,
		ServiceTier:      genai.ServiceTierFlex,
		CacheControlMode: genai.RequestCacheControlModeOff,
	}}
	req := &llm.Request{Model: "m"}
	got := p.applyDefaults(req)
	if got == req {
		t.Fatal("expected a cloned request")
	}
	if len(req.Extensions) != 0 {
		t.Fatalf("input request mutated: %v", req.Extensions)
	}
	if mr, _ := got.Extensions[MediaResolutionExtensionID].(MediaResolution); mr.Level != genai.MediaResolutionLow {
		t.Fatalf("media resolution = %+v", got.Extensions[MediaResolutionExtensionID])
	}
	if st, _ := got.Extensions[ServiceTier{}.ExtensionID()].(ServiceTier); st.Tier != genai.ServiceTierFlex {
		t.Fatalf("service tier = %+v", got.Extensions[ServiceTier{}.ExtensionID()])
	}
	if cc, _ := got.Extensions[CacheControl{}.ExtensionID()].(CacheControl); cc.Mode != genai.RequestCacheControlModeOff {
		t.Fatalf("cache control = %+v", got.Extensions[CacheControl{}.ExtensionID()])
	}
}

func TestApplyDefaultsRequestWins(t *testing.T) {
	p := &Provider{defaults: Config{MediaResolution: genai.MediaResolutionLow, ServiceTier: genai.ServiceTierFlex}}
	req := &llm.Request{Extensions: map[string]llm.Extension{
		MediaResolutionExtensionID: MediaResolution{Level: genai.MediaResolutionHigh},
	}}
	got := p.applyDefaults(req)
	if mr := got.Extensions[MediaResolutionExtensionID].(MediaResolution); mr.Level != genai.MediaResolutionHigh {
		t.Fatalf("request value overridden: %+v", mr)
	}
	if _, ok := got.Extensions[ServiceTier{}.ExtensionID()]; !ok {
		t.Fatal("service tier default not injected")
	}
}

func TestApplyDefaultsMergesMediaOnlyWhenRequested(t *testing.T) {
	p := &Provider{defaults: Config{
		ImageDefaults: &ImageGeneration{AspectRatio: "16:9", ImageSize: "2K"},
		AudioDefaults: &AudioGeneration{Voice: "Kore", LanguageCode: "en-US"},
	}}

	plain := &llm.Request{}
	if got := p.applyDefaults(plain); got != plain {
		t.Fatal("defaults must not enable media output on their own")
	}

	req := &llm.Request{Extensions: map[string]llm.Extension{
		ImageGenerationExtensionID: &ImageGeneration{ImageSize: "4K"},
		AudioGenerationExtensionID: AudioGeneration{MultiSpeaker: []SpeakerVoice{{Speaker: "A", Voice: "Puck"}}},
	}}
	got := p.applyDefaults(req)
	img := got.Extensions[ImageGenerationExtensionID].(ImageGeneration)
	if img.AspectRatio != "16:9" || img.ImageSize != "4K" {
		t.Fatalf("image merge = %+v", img)
	}
	aud := got.Extensions[AudioGenerationExtensionID].(AudioGeneration)
	if aud.Voice != "" || len(aud.MultiSpeaker) != 1 || aud.LanguageCode != "en-US" {
		t.Fatalf("audio merge = %+v", aud)
	}
	if req.Extensions[ImageGenerationExtensionID].(*ImageGeneration).AspectRatio != "" {
		t.Fatal("input extension mutated")
	}
}

func TestApplyDefaultsNilRequest(t *testing.T) {
	if got := (&Provider{}).applyDefaults(nil); got != nil {
		t.Fatalf("got %v", got)
	}
}

func TestSplitGenAIEndpoint(t *testing.T) {
	tests := []struct {
		name        string
		cfg         genai.ClientConfig
		env         map[string]string
		wantBase    string
		wantVersion string
	}{
		{
			name: "no base url",
		},
		{
			name: "plain host",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://proxy.example.com",
				},
			},
			wantBase: "https://proxy.example.com",
		},
		{
			name: "v1beta suffix",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://proxy.example.com/v1beta",
				},
			},
			wantBase:    "https://proxy.example.com",
			wantVersion: "v1beta",
		},
		{
			name: "v1 suffix with slash",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://proxy.example.com/gemini/v1/",
				},
			},
			wantBase:    "https://proxy.example.com/gemini",
			wantVersion: "v1",
		},
		{
			name: "numbered beta",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://h/v1beta1",
				},
			},
			wantBase:    "https://h",
			wantVersion: "v1beta1",
		},
		{
			name: "explicit version wins",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    "https://h/v1beta",
					APIVersion: "v1",
				},
			},
			wantBase:    "https://h",
			wantVersion: "v1",
		},
		{
			name: "env version wins",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://h/v1beta",
				},
			},
			env: map[string]string{
				"GOOGLE_GENAI_API_VERSION": "v1alpha",
			},
			wantBase: "https://h",
		},
		{
			name: "non version last segment",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://h/v1/projects/p/locations/l",
				},
			},
			wantBase: "https://h/v1/projects/p/locations/l",
		},
		{
			name: "query is kept",
			cfg: genai.ClientConfig{
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://h/v1beta?key=1",
				},
			},
			wantBase:    "https://h?key=1",
			wantVersion: "v1beta",
		},
		{
			name: "gemini env base url",
			env: map[string]string{
				"GOOGLE_GEMINI_BASE_URL": "https://env.example.com/v1beta",
			},
			wantBase:    "https://env.example.com",
			wantVersion: "v1beta",
		},
		{
			name: "vertex env base url",
			cfg: genai.ClientConfig{
				Backend: genai.BackendVertexAI,
			},
			env: map[string]string{
				"GOOGLE_VERTEX_BASE_URL": "https://v.example.com/v1",
			},
			wantBase:    "https://v.example.com",
			wantVersion: "v1",
		},
		{
			name: "vertex ignores gemini env",
			cfg: genai.ClientConfig{
				Backend: genai.BackendVertexAI,
			},
			env: map[string]string{
				"GOOGLE_GEMINI_BASE_URL": "https://env.example.com/v1beta",
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("GOOGLE_GENAI_API_VERSION", "")
			t.Setenv("GOOGLE_GEMINI_BASE_URL", "")
			t.Setenv("GOOGLE_VERTEX_BASE_URL", "")
			t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")
			t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "")
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			cfg := tt.cfg
			splitGenAIEndpoint(&cfg)
			if cfg.HTTPOptions.BaseURL != tt.wantBase {
				t.Errorf("BaseURL = %q, want %q", cfg.HTTPOptions.BaseURL, tt.wantBase)
			}
			if cfg.HTTPOptions.APIVersion != tt.wantVersion {
				t.Errorf("APIVersion = %q, want %q", cfg.HTTPOptions.APIVersion, tt.wantVersion)
			}
		})
	}
}
