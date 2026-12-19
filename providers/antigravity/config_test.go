package loomantigravity

import (
	"reflect"
	"testing"

	"github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/profile"
)

func newTestProvider(t *testing.T, opts ...Option) *Provider {
	t.Helper()
	p, err := New(auth.StaticTokenSource("tok"), opts...)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestNew_Options(t *testing.T) {
	if _, err := New(nil); err == nil {
		t.Fatal("expected error for nil token source")
	}

	p := newTestProvider(t,
		WithRawProfiles(true),
		WithAliases(map[string]string{"fast": "gemini-3.8-flash-low"}),
		WithMediaResolution(MediaResolutionHigh),
	)
	if !p.RawProfiles() {
		t.Error("WithRawProfiles not applied")
	}
	if p.aliases["fast"] != "gemini-3.8-flash-low" {
		t.Errorf("aliases = %v", p.aliases)
	}
	if p.defaults.MediaResolution != MediaResolutionHigh {
		t.Errorf("media resolution = %q", p.defaults.MediaResolution)
	}

	pc := newTestProvider(t, WithConfig(Config{RawProfiles: true, UserAgent: "ua"}))
	if !pc.RawProfiles() {
		t.Error("WithConfig not applied")
	}
}

func TestApplyDefaults_MediaResolution(t *testing.T) {
	p := newTestProvider(t, WithMediaResolution(MediaResolutionLow))

	got := p.applyDefaults(&llm.Request{Model: "gemini-3.8-flash"})
	if r, ok := got.Extensions[MediaResolutionExtensionID].(MediaResolution); !ok || r.Level != MediaResolutionLow {
		t.Fatalf("expected default media resolution, got %v", got.Extensions)
	}

	req := &llm.Request{
		Model:      "gemini-3.8-flash",
		Extensions: map[string]llm.Extension{MediaResolutionExtensionID: MediaResolution{Level: MediaResolutionHigh}},
	}
	got = p.applyDefaults(req)
	if got != req {
		t.Fatal("request-level media resolution must win and request stay untouched")
	}

	got = p.applyDefaults(&llm.Request{Model: "claude-sonnet-4-6"})
	if _, ok := got.Extensions[MediaResolutionExtensionID]; ok {
		t.Fatal("media resolution must be skipped for Claude models")
	}

	pa := newTestProvider(t,
		WithMediaResolution(MediaResolutionLow),
		WithAliases(map[string]string{"smart": "claude-sonnet-4-6"}),
	)
	got = pa.applyDefaults(&llm.Request{Model: "smart"})
	if _, ok := got.Extensions[MediaResolutionExtensionID]; ok {
		t.Fatal("media resolution must be skipped for aliases resolving to Claude")
	}
}

func TestApplyDefaults_ImageFillsOnlyExistingExtension(t *testing.T) {
	q := int32(80)
	p := newTestProvider(t, WithImageDefaults(ImageGeneration{
		AspectRatio:              "16:9",
		ImageSize:                "2K",
		OutputCompressionQuality: &q,
	}))

	plain := &llm.Request{Model: "gemini-3.8-flash"}
	if got := p.applyDefaults(plain); got != plain {
		t.Fatal("image defaults must not enable image output on their own")
	}

	req := &llm.Request{
		Model: "gemini-3.8-flash",
		Extensions: map[string]llm.Extension{
			ImageGenerationExtensionID: ImageGeneration{ImageSize: "4K", Modalities: []profile.Modality{profile.ModalityImage}},
		},
	}
	got := p.applyDefaults(req)
	img := got.Extensions[ImageGenerationExtensionID].(ImageGeneration)
	if img.ImageSize != "4K" || img.AspectRatio != "16:9" || img.OutputCompressionQuality == nil || *img.OutputCompressionQuality != 80 {
		t.Fatalf("unexpected merge: %+v", img)
	}
	if !reflect.DeepEqual(img.Modalities, []profile.Modality{profile.ModalityImage}) {
		t.Fatalf("request modalities lost: %v", img.Modalities)
	}
	if orig := req.Extensions[ImageGenerationExtensionID].(ImageGeneration); orig.AspectRatio != "" {
		t.Fatal("input request mutated")
	}
}

func TestApplyDefaults_AudioFillsOnlyExistingExtension(t *testing.T) {
	p := newTestProvider(t, WithAudioDefaults(AudioGeneration{Voice: "Kore", LanguageCode: "en-US"}))

	plain := &llm.Request{Model: "gemini-3.8-flash"}
	if got := p.applyDefaults(plain); got != plain {
		t.Fatal("audio defaults must not enable audio output on their own")
	}

	got := p.applyDefaults(&llm.Request{
		Model:      "gemini-3.8-flash",
		Extensions: map[string]llm.Extension{AudioGenerationExtensionID: &AudioGeneration{}},
	})
	aud := got.Extensions[AudioGenerationExtensionID].(AudioGeneration)
	if aud.Voice != "Kore" || aud.LanguageCode != "en-US" {
		t.Fatalf("defaults not applied: %+v", aud)
	}

	got = p.applyDefaults(&llm.Request{
		Model: "gemini-3.8-flash",
		Extensions: map[string]llm.Extension{AudioGenerationExtensionID: AudioGeneration{
			MultiSpeaker: []SpeakerVoice{{Speaker: "Joe", Voice: "Puck"}},
		}},
	})
	aud = got.Extensions[AudioGenerationExtensionID].(AudioGeneration)
	if aud.Voice != "" || len(aud.MultiSpeaker) != 1 {
		t.Fatalf("default voice must not override multi-speaker request: %+v", aud)
	}
}
