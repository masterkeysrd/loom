package loomantigravity

import (
	"io"
	"maps"
	"net/http"
	"slices"
	"time"

	"github.com/masterkeysrd/loom/llm"
)

// Config configures an Antigravity [Provider]. Use [Option] helpers with [New]
// or pass a whole Config through [WithConfig].
type Config struct {
	// SignatureTrace optionally receives thought signature trace output.
	SignatureTrace io.Writer

	// BaseURL overrides the Cloud Code API base URL.
	BaseURL string

	// ProjectID sets an explicit Google Cloud user billing project sent via the
	// X-Goog-User-Project HTTP header. Leave empty for standard Antigravity accounts,
	// where CompanionProject is auto-discovered via /v1internal:loadCodeAssist.
	ProjectID string

	// CompanionProject overrides the Cloud AI Companion project sent in the JSON
	// request body ("project" field). When empty, the client automatically discovers
	// it once per token via POST /v1internal:loadCodeAssist without setting
	// X-Goog-User-Project.
	CompanionProject string

	// HTTPClient overrides the HTTP client used for API calls.
	HTTPClient *http.Client

	// UserAgent overrides the emulated client User-Agent.
	UserAgent string

	// ProfileCacheTTL controls how long dynamic models are cached.
	// Defaults to DefaultProfileCacheTTL.
	ProfileCacheTTL time.Duration

	// QuotaCacheTTL controls how long model quotas are cached.
	// Defaults to DefaultQuotaCacheTTL (30 seconds).
	// Set to a negative duration (e.g. -1) to disable caching and always query live.
	QuotaCacheTTL time.Duration

	// RawProfiles, if true, serves raw backend model endpoints and aliases without
	// compacting effort variants into canonical model families.
	// When false (default), ListProfiles() returns a clean, compacted catalog of models
	// with reasoning effort configured dynamically at request time via WithThinkingEffort().
	RawProfiles bool

	// Aliases maps custom model names to backend model IDs (e.g. "fast" -> "gemini-3.8-flash-low").
	Aliases map[string]string

	// Resolver overrides the default heuristic model resolver.
	Resolver ModelResolver

	// MediaResolution is the default media resolution level applied to every
	// request that does not carry a [MediaResolution] extension. It is skipped
	// for Claude models.
	MediaResolution string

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

// WithSignatureTrace sets the writer that receives thought signature traces.
func WithSignatureTrace(w io.Writer) Option { return func(c *Config) { c.SignatureTrace = w } }

// WithBaseURL overrides the Cloud Code API base URL.
func WithBaseURL(url string) Option { return func(c *Config) { c.BaseURL = url } }

// WithProjectID sets the Google Cloud user billing project.
func WithProjectID(id string) Option { return func(c *Config) { c.ProjectID = id } }

// WithCompanionProject overrides the Cloud AI Companion project.
func WithCompanionProject(id string) Option { return func(c *Config) { c.CompanionProject = id } }

// WithHTTPClient overrides the HTTP client used for API calls.
func WithHTTPClient(client *http.Client) Option { return func(c *Config) { c.HTTPClient = client } }

// WithUserAgent overrides the emulated client User-Agent.
func WithUserAgent(userAgent string) Option { return func(c *Config) { c.UserAgent = userAgent } }

// WithProfileCacheTTL sets how long dynamic model profiles are cached.
func WithProfileCacheTTL(ttl time.Duration) Option {
	return func(c *Config) { c.ProfileCacheTTL = ttl }
}

// WithQuotaCacheTTL sets how long model quotas are cached. A negative value
// disables caching.
func WithQuotaCacheTTL(ttl time.Duration) Option {
	return func(c *Config) { c.QuotaCacheTTL = ttl }
}

// WithRawProfiles toggles raw backend model endpoints instead of compacted families.
func WithRawProfiles(raw bool) Option { return func(c *Config) { c.RawProfiles = raw } }

// WithAliases maps custom model names to backend model IDs.
func WithAliases(aliases map[string]string) Option {
	return func(c *Config) { c.Aliases = aliases }
}

// WithResolver overrides the default heuristic model resolver.
func WithResolver(r ModelResolver) Option { return func(c *Config) { c.Resolver = r } }

// WithMediaResolution sets the provider-wide default media resolution level
// ([MediaResolutionLow], [MediaResolutionMedium] or [MediaResolutionHigh]).
func WithMediaResolution(level string) Option {
	return func(c *Config) { c.MediaResolution = level }
}

// WithImageDefaults sets provider-wide defaults for [ImageGeneration] fields.
func WithImageDefaults(d ImageGeneration) Option { return func(c *Config) { c.ImageDefaults = &d } }

// WithAudioDefaults sets provider-wide defaults for [AudioGeneration] fields.
func WithAudioDefaults(d AudioGeneration) Option { return func(c *Config) { c.AudioDefaults = &d } }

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
			inject = make(map[string]llm.Extension, 3)
		}
		inject[id] = ext
	}

	if d.MediaResolution != "" && !isClaudeModel(p.backendModelName(request.Model)) {
		if _, ok := request.Extensions[MediaResolutionExtensionID]; !ok {
			set(MediaResolutionExtensionID, MediaResolution{Level: d.MediaResolution})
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

func (p *Provider) backendModelName(model string) string {
	if target, ok := p.aliases[model]; ok {
		return target
	}
	return model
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
	return aud
}
