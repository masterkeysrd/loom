package loomgenai

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"
)

var (
	_ llm.Provider     = (*Provider)(nil)
	_ profile.Provider = (*Provider)(nil)
	_ llm.ModelLister  = (*Provider)(nil)
)

// ContextCache is an extension that specifies a pre-created context cache
// to use for a request.
type ContextCache struct {
	// ID is the name of the cached content resource.
	ID string
}

func (c ContextCache) ExtensionID() string {
	return "google-genai.context_cache"
}

// CacheCreation is an extension that configures the creation of a new
// context cache.
type CacheCreation struct {
	// DisplayName is a human-readable name for the cache.
	DisplayName string
	// TTL is the time-to-live for the cache.
	TTL time.Duration
}

func (c CacheCreation) ExtensionID() string {
	return "google-genai.cache_creation"
}

// CacheControl is an extension that configures request-level prefix caching
// (for example, [genai.RequestCacheControlModeOff] to disable cache writes
// while still allowing cached-read lookups).
type CacheControl struct {
	Mode genai.RequestCacheControlMode
}

func (c CacheControl) ExtensionID() string {
	return "google-genai.cache_control"
}

// ServiceTier is an extension that selects the processing service tier for a
// Gemini request (for example, [genai.ServiceTierFlex],
// [genai.ServiceTierStandard], or [genai.ServiceTierPriority]).
type ServiceTier struct {
	Tier genai.ServiceTier
}

func (s ServiceTier) ExtensionID() string {
	return "google-genai.service_tier"
}

const ImageGenerationExtensionID = "google-genai.image_generation"

// ImageGeneration is an extension that configures native multimodal image
// output on Gemini models (such as gemini-2.5-flash-image and
// gemini-3.1-flash-image).
type ImageGeneration struct {
	// Modalities specifies the requested response modalities (for example,
	// [profile.ModalityText, profile.ModalityImage] or [profile.ModalityImage]).
	// When empty, defaults to [profile.ModalityText, profile.ModalityImage].
	Modalities []profile.Modality
	// AspectRatio sets the output aspect ratio (for example, "1:1", "16:9", "9:16", "4:3", "3:4").
	AspectRatio string
	// ImageSize sets the output resolution (for example, "1K", "2K", "4K").
	ImageSize string
	// PersonGeneration controls person generation ("ALLOW_ALL", "ALLOW_ADULT", "ALLOW_NONE").
	PersonGeneration string
	// OutputMIMEType sets the generated image MIME type (Vertex AI, e.g. "image/png", "image/jpeg").
	OutputMIMEType string
	// OutputCompressionQuality sets JPEG compression quality 0-100 (Vertex AI).
	OutputCompressionQuality *int32
}

func (ImageGeneration) ExtensionID() string { return ImageGenerationExtensionID }

const AudioGenerationExtensionID = "google-genai.audio_generation"

// SpeakerVoice maps a speaker name in the prompt to a prebuilt voice name
// for multi-speaker speech synthesis.
type SpeakerVoice struct {
	Speaker string
	Voice   string
}

// AudioGeneration configures native multimodal audio output for Gemini TTS
// and Lyria models (such as gemini-3.1-flash-tts-preview,
// lyria-3-clip-preview, and lyria-3-pro-preview).
type AudioGeneration struct {
	// Modalities specifies requested response modalities (for example,
	// [profile.ModalityAudio] or [profile.ModalityText, profile.ModalityAudio]).
	// When empty, defaults to [profile.ModalityAudio].
	Modalities []profile.Modality
	// Voice selects a prebuilt voice name (e.g. "Kore", "Puck", "Zephyr").
	Voice string
	// MultiSpeaker configures distinct voices per speaker (mutually exclusive with Voice).
	MultiSpeaker []SpeakerVoice
	// LanguageCode sets the ISO 639-1 / BCP-47 language code for speech synthesis.
	LanguageCode string
	// TextNormalization controls text normalization before speech synthesis.
	TextNormalization genai.TextNormalization
}

func (AudioGeneration) ExtensionID() string { return AudioGenerationExtensionID }

// Provider is the Google GenAI backend client that implements [llm.Provider].
//
//go:generate loomgen llm-profiles -provider=google -out=profiles.gen.go -pkg=loomgenai
type Provider struct {
	client    *genai.Client
	defaults  Config
	overrides sync.Map
}

// NewDefault creates a Google GenAI provider sourcing credentials from the
// environment. It is equivalent to [New] with a nil client config.
func NewDefault(ctx context.Context, opts ...Option) (*Provider, error) {
	return New(ctx, nil, opts...)
}

// New creates a Google GenAI provider with the given client configuration
// (credentials, timeouts, and other SDK client options; nil sources everything
// from the environment) and provider-wide defaults set through opts.
//
// Unless the config or GOOGLE_GENAI_API_VERSION specifies an API version,
// Gemini Developer API requests are pinned to the v1beta API. The SDK defaults
// API-key clients to v1 from v1.78.0 onward, which drops support for "-latest"
// model aliases; pinning v1beta preserves that behavior. Vertex AI / Enterprise
// clients (explicit or via GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_GENAI_USE_ENTERPRISE)
// keep the SDK default when no version is set.
func New(ctx context.Context, config *genai.ClientConfig, opts ...Option) (*Provider, error) {
	var cfg genai.ClientConfig
	if config != nil {
		cfg = *config
	}
	if cfg.HTTPClient == nil {
		cfg.HTTPClient = &http.Client{
			Transport: otelhttp.NewTransport(http.DefaultTransport),
		}
	}
	splitGenAIEndpoint(&cfg)
	if shouldPinGeminiV1Beta(&cfg) {
		cfg.HTTPOptions.APIVersion = "v1beta"
	}
	client, err := genai.NewClient(ctx, &cfg)
	if err != nil {
		return nil, fmt.Errorf("genai: create client: %w", err)
	}

	return &Provider{client: client, defaults: newConfig(opts)}, nil
}

func shouldPinGeminiV1Beta(cfg *genai.ClientConfig) bool {
	if cfg.HTTPOptions.APIVersion != "" {
		return false
	}
	if os.Getenv("GOOGLE_GENAI_API_VERSION") != "" {
		return false
	}
	return !isVertexBackend(cfg.Backend)
}

func isVertexBackend(backend genai.Backend) bool {
	switch backend {
	case genai.BackendVertexAI, genai.BackendEnterprise:
		return true
	case genai.BackendGeminiAPI:
		return false
	default:
		if v, ok := os.LookupEnv("GOOGLE_GENAI_USE_ENTERPRISE"); ok {
			return isEnvTruthy(v)
		}
		if v, ok := os.LookupEnv("GOOGLE_GENAI_USE_VERTEXAI"); ok {
			return isEnvTruthy(v)
		}
		return false
	}
}

func isEnvTruthy(v string) bool {
	return strings.EqualFold(v, "true") || v == "1"
}

// Name returns "google-genai", uniquely identifying this provider in a [llm.Registry].
func (p *Provider) Name() string {
	return providerName
}

// Stream converts request into a Google GenAI GenerateContent request, initiates the
// streaming call, and returns an iterator that yields [message.AssistantChunk]
// values as tokens arrive from the Google GenAI API.
func (p *Provider) Stream(ctx context.Context, request *llm.Request) (llm.StreamResponse, error) {
	request = p.applyDefaults(request)
	if err := p.validateLLMRequest(request); err != nil {
		return nil, fmt.Errorf("genai: build request: %w", err)
	}

	contents, config, err := toGenerateContentArgs(request)
	if err != nil {
		return nil, fmt.Errorf("genai: build request: %w", err)
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": "google-genai",
				"payload": map[string]any{
					"model":    request.Model,
					"contents": contents,
					"config":   config,
				},
			},
		})
	}

	// Gemini Specific Span Decoration
	span := trace.SpanFromContext(ctx)
	attrs := []attribute.KeyValue{
		attribute.String("genai.api.type", "generate_content"),
	}
	if config.ServiceTier != "" {
		attrs = append(attrs, attribute.String("genai.request.service_tier", string(config.ServiceTier)))
	}
	span.SetAttributes(attrs...)

	return func(yield func(message.AssistantChunk, error) bool) {
		var state citationState
		for resp, err := range p.client.Models.GenerateContentStream(ctx, request.Model, contents, config) {
			if err != nil {
				yield(message.AssistantChunk{}, fmt.Errorf("genai: stream: %w", err))
				return
			}

			chunk, err := state.chunk(resp)
			if err != nil {
				yield(message.AssistantChunk{}, err)
				return
			}

			if !yield(chunk, nil) {
				return
			}
		}
		var tail message.AssistantChunk
		state.finish(&tail)
		if len(tail.Content) > 0 {
			yield(tail, nil)
		}
	}, nil
}

// ListProfiles returns all known Google GenAI model profiles, with overrides
// merged on top of the generated static catalog.
func (p *Provider) ListProfiles() []profile.Profile {
	merged := make(map[string]profile.Profile, len(staticProfiles))
	for k, v := range staticProfiles {
		if override, ok := staticProfileOverrides[k]; ok {
			merged[k] = override(v)
		} else {
			merged[k] = v
		}
	}
	p.overrides.Range(func(k, v any) bool {
		merged[k.(string)] = v.(profile.Profile)
		return true
	})
	result := make([]profile.Profile, 0, len(merged))
	for _, m := range merged {
		result = append(result, m)
	}
	return result
}

// GetProfile returns the profile for the given model ID, checking overrides
// before falling back to the generated static catalog.
func (p *Provider) GetProfile(id string) (profile.Profile, bool) {
	if v, ok := p.overrides.Load(id); ok {
		return v.(profile.Profile), true
	}
	m, ok := staticProfiles[id]
	if ok {
		if override, hasOverride := staticProfileOverrides[id]; hasOverride {
			m = override(m)
		}
	}
	return m, ok
}

// SearchProfiles returns profiles whose ID or DisplayName contains query
// (case-insensitive).
func (p *Provider) SearchProfiles(query string) []profile.Profile {
	return profile.Search(p.ListProfiles(), query)
}

// OverrideProfile stores a custom profile for id, shadowing any static entry.
func (p *Provider) OverrideProfile(id string, prof profile.Profile) {
	p.overrides.Store(id, prof)
}

// CreateCache creates a new Google GenAI context cache resource.
func (p *Provider) CreateCache(ctx context.Context, req *llm.Request) (string, error) {
	if err := p.validateLLMRequest(req); err != nil {
		return "", fmt.Errorf("genai: build cache request: %w", err)
	}

	contents, config, err := toGenerateContentArgs(req)
	if err != nil {
		return "", fmt.Errorf("genai: build cache request: %w", err)
	}

	if p == nil || p.client == nil {
		return "", fmt.Errorf("genai: client is not initialized")
	}

	createConfig := &genai.CreateCachedContentConfig{
		Contents:          contents,
		SystemInstruction: config.SystemInstruction,
		Tools:             config.Tools,
		ToolConfig:        config.ToolConfig,
	}

	if ext, ok := req.Extensions[CacheCreation{}.ExtensionID()]; ok {
		if cc, ok := ext.(CacheCreation); ok {
			createConfig.DisplayName = cc.DisplayName
			createConfig.TTL = cc.TTL
		}
	}

	cache, err := p.client.Caches.Create(ctx, req.Model, createConfig)
	if err != nil {
		return "", fmt.Errorf("genai: create cache: %w", err)
	}

	return cache.Name, nil
}

func (p *Provider) lookupProfile(model string) (profile.Profile, bool) {
	if prof, ok := p.GetProfile(model); ok {
		return prof, true
	}
	if norm := normalizeModelID(model); norm != model {
		return p.GetProfile(norm)
	}
	return profile.Profile{}, false
}

func (p *Provider) validateLLMRequest(req *llm.Request) error {
	if req == nil {
		return fmt.Errorf("request cannot be nil")
	}
	if p == nil {
		return nil
	}
	prof, ok := p.lookupProfile(req.Model)
	if !ok {
		return nil
	}
	if !prof.Capabilities.Completion && (prof.Capabilities.Embedding || prof.Capabilities.Decision) {
		return profile.NewUnsupportedCapabilityError(p.Name(), req.Model, "completion", "model profile does not support completion")
	}
	if err := validateMessagesModalities(p.Name(), req.Model, prof, req.Messages); err != nil {
		return err
	}
	return prof.ValidateToolCallCapability(p.Name(), req.Model, len(req.Tools) > 0)
}

func validateMessagesModalities(provider, model string, prof profile.Profile, msgs message.MessageList) error {
	if !prof.HasInputModalities() {
		return nil
	}
	assistantProf := prof
	if prof.HasOutputModalities() {
		combined := make([]profile.Modality, 0, len(prof.Modalities.Inputs)+len(prof.Modalities.Outputs))
		combined = append(combined, prof.Modalities.Inputs...)
		for _, m := range prof.Modalities.Outputs {
			if !slices.Contains(combined, m) {
				combined = append(combined, m)
			}
		}
		assistantProf.Modalities.Inputs = combined
	}
	for i, msg := range msgs {
		if msg == nil {
			continue
		}
		target := prof
		if msg.Role() == message.RoleAssistant {
			target = assistantProf
		}
		if err := target.ValidateContentModalities(provider, model, msg.GetContent()); err != nil {
			return fmt.Errorf("message[%d] (%s): %w", i, msg.Role(), err)
		}
	}
	return nil
}

// DeleteCache deletes an existing Google GenAI context cache resource.
func (p *Provider) DeleteCache(ctx context.Context, id string) error {
	_, err := p.client.Caches.Delete(ctx, id, nil)
	if err != nil {
		return fmt.Errorf("genai: delete cache: %w", err)
	}
	return nil
}
