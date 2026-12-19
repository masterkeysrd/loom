package loomgenai

import (
	"maps"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/llm"
	"google.golang.org/genai"
)

// Config configures a Google GenAI [Provider]. Use [Option] helpers with [New]
// or pass a whole Config through [WithConfig].
type Config struct {
	// MediaResolution is the default media resolution level applied to every
	// request that does not carry a [MediaResolution] extension.
	MediaResolution genai.MediaResolution

	// ServiceTier is the default processing tier applied to every request that
	// does not carry a [ServiceTier] extension.
	ServiceTier genai.ServiceTier

	// CacheControlMode is the default prefix caching mode applied to every
	// request that does not carry a [CacheControl] extension.
	CacheControlMode genai.RequestCacheControlMode

	// ImageDefaults fills unset fields of an [ImageGeneration] extension that a
	// request already carries. It never enables image output on its own.
	ImageDefaults *ImageGeneration

	// AudioDefaults fills unset fields of an [AudioGeneration] extension that a
	// request already carries. It never enables audio output on its own.
	AudioDefaults *AudioGeneration
}

// Option customizes [Config] when constructing a [Provider] with [New].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

// WithMediaResolution sets the provider-wide default media resolution level.
func WithMediaResolution(level genai.MediaResolution) Option {
	return func(c *Config) { c.MediaResolution = level }
}

// WithServiceTier sets the provider-wide default service tier.
func WithServiceTier(tier genai.ServiceTier) Option {
	return func(c *Config) { c.ServiceTier = tier }
}

// WithCacheControlMode sets the provider-wide default prefix caching mode.
func WithCacheControlMode(mode genai.RequestCacheControlMode) Option {
	return func(c *Config) { c.CacheControlMode = mode }
}

// WithImageDefaults sets provider-wide defaults for [ImageGeneration] fields.
func WithImageDefaults(d ImageGeneration) Option { return func(c *Config) { c.ImageDefaults = &d } }

// WithAudioDefaults sets provider-wide defaults for [AudioGeneration] fields.
func WithAudioDefaults(d AudioGeneration) Option { return func(c *Config) { c.AudioDefaults = &d } }

var genAIVersionSegment = regexp.MustCompile(`^v[0-9]+((alpha|beta)[0-9]*)?$`)

// splitGenAIEndpoint moves a trailing API version segment (such as /v1beta or
// /v1) from the base URL into the API version. The SDK appends the version to
// the base URL itself, so a base URL that already ends with one would produce
// paths like /v1beta/v1beta/models. The base URL comes from the config or,
// when unset, from GOOGLE_GEMINI_BASE_URL / GOOGLE_VERTEX_BASE_URL. An API
// version set in the config or in GOOGLE_GENAI_API_VERSION is kept.
func splitGenAIEndpoint(cfg *genai.ClientConfig) {
	raw := cfg.HTTPOptions.BaseURL
	if raw == "" {
		key := "GOOGLE_GEMINI_BASE_URL"
		if isVertexBackend(cfg.Backend) {
			key = "GOOGLE_VERTEX_BASE_URL"
		}
		raw = os.Getenv(key)
	}
	if raw == "" {
		return
	}
	u, err := url.Parse(raw)
	if err != nil {
		return
	}
	trimmed := strings.TrimRight(u.Path, "/")
	i := strings.LastIndex(trimmed, "/")
	if i < 0 {
		return
	}
	version := trimmed[i+1:]
	if !genAIVersionSegment.MatchString(version) {
		return
	}
	u.Path = trimmed[:i]
	u.RawPath = ""
	cfg.HTTPOptions.BaseURL = u.String()
	if cfg.HTTPOptions.APIVersion == "" && os.Getenv("GOOGLE_GENAI_API_VERSION") == "" {
		cfg.HTTPOptions.APIVersion = version
	}
}

func newConfig(opts []Option) Config {
	var cfg Config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// applyDefaults returns request with the configured defaults merged into its
// extensions. The input request is never mutated. Request-level values always
// win over configured defaults.
func (p *Provider) applyDefaults(request *llm.Request) *llm.Request {
	if request == nil {
		return nil
	}
	d := p.defaults

	var inject map[string]llm.Extension
	set := func(id string, ext llm.Extension) {
		if inject == nil {
			inject = make(map[string]llm.Extension, 5)
		}
		inject[id] = ext
	}

	if d.MediaResolution != "" {
		if _, ok := request.Extensions[MediaResolutionExtensionID]; !ok {
			set(MediaResolutionExtensionID, MediaResolution{Level: d.MediaResolution})
		}
	}
	if d.ServiceTier != "" {
		if _, ok := request.Extensions[ServiceTier{}.ExtensionID()]; !ok {
			set(ServiceTier{}.ExtensionID(), ServiceTier{Tier: d.ServiceTier})
		}
	}
	if d.CacheControlMode != "" {
		if _, ok := request.Extensions[CacheControl{}.ExtensionID()]; !ok {
			set(CacheControl{}.ExtensionID(), CacheControl{Mode: d.CacheControlMode})
		}
	}
	if d.ImageDefaults != nil {
		if img, ok := extractImageGeneration(request); ok {
			set(ImageGenerationExtensionID, mergeImageDefaults(img, *d.ImageDefaults))
		}
	}
	if d.AudioDefaults != nil {
		if aud, ok := extractAudioGeneration(request); ok {
			set(AudioGenerationExtensionID, mergeAudioDefaults(aud, *d.AudioDefaults))
		}
	}
	if inject == nil {
		return request
	}

	clone := *request
	clone.Extensions = make(map[string]llm.Extension, len(request.Extensions)+len(inject))
	maps.Copy(clone.Extensions, request.Extensions)
	maps.Copy(clone.Extensions, inject)
	return &clone
}

func extractImageGeneration(request *llm.Request) (ImageGeneration, bool) {
	switch v := request.Extensions[ImageGenerationExtensionID].(type) {
	case ImageGeneration:
		return v, true
	case *ImageGeneration:
		if v != nil {
			return *v, true
		}
	}
	return ImageGeneration{}, false
}

func extractAudioGeneration(request *llm.Request) (AudioGeneration, bool) {
	switch v := request.Extensions[AudioGenerationExtensionID].(type) {
	case AudioGeneration:
		return v, true
	case *AudioGeneration:
		if v != nil {
			return *v, true
		}
	}
	return AudioGeneration{}, false
}

func mergeImageDefaults(img, d ImageGeneration) ImageGeneration {
	if len(img.Modalities) == 0 {
		img.Modalities = slices.Clone(d.Modalities)
	}
	if img.AspectRatio == "" {
		img.AspectRatio = d.AspectRatio
	}
	if img.ImageSize == "" {
		img.ImageSize = d.ImageSize
	}
	if img.PersonGeneration == "" {
		img.PersonGeneration = d.PersonGeneration
	}
	if img.OutputMIMEType == "" {
		img.OutputMIMEType = d.OutputMIMEType
	}
	if img.OutputCompressionQuality == nil {
		img.OutputCompressionQuality = d.OutputCompressionQuality
	}
	return img
}

func mergeAudioDefaults(aud, d AudioGeneration) AudioGeneration {
	if len(aud.Modalities) == 0 {
		aud.Modalities = slices.Clone(d.Modalities)
	}
	if aud.Voice == "" && len(aud.MultiSpeaker) == 0 {
		aud.Voice = d.Voice
		aud.MultiSpeaker = slices.Clone(d.MultiSpeaker)
	}
	if aud.LanguageCode == "" {
		aud.LanguageCode = d.LanguageCode
	}
	if aud.TextNormalization == "" {
		aud.TextNormalization = d.TextNormalization
	}
	return aud
}
