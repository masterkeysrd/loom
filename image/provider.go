package image

import (
	"context"
	"slices"

	"github.com/masterkeysrd/loom/message"
)

// Provider is the abstraction over a concrete image generation backend
// (e.g., OpenAI Images, Google Imagen, or an adapted image-capable LLM).
// Implementations translate a [Request] into generated images returned in a [Response].
type Provider interface {
	// Name returns an identifier for the provider (e.g., "openai", "google-genai").
	Name() string

	// GenerateImages generates or edits images according to the given request.
	GenerateImages(ctx context.Context, req *Request) (*Response, error)
}

// Extension is the interface that all provider-specific configurations must
// implement to be passed in a [Request].
type Extension interface {
	// ExtensionID returns a unique identifier for this extension type.
	ExtensionID() string
}

// Input describes the prompt and optional reference images or inpainting mask
// for an image generation or editing request.
type Input struct {
	Prompt         string               `json:"prompt"`
	NegativePrompt string               `json:"negative_prompt,omitempty"`
	Images         []message.ImageBlock `json:"images,omitempty"`
	Mask           *message.ImageBlock  `json:"mask,omitempty"`
}

// OutputConfig specifies portable output parameters for image generation.
// Zero values indicate provider defaults.
type OutputConfig struct {
	Count       int    `json:"count,omitempty"`
	Size        string `json:"size,omitempty"`
	AspectRatio string `json:"aspect_ratio,omitempty"`
	Quality     string `json:"quality,omitempty"`
	Format      string `json:"format,omitempty"`
	Background  string `json:"background,omitempty"`
}

// Request is the provider-agnostic input to an image generation call.
type Request struct {
	Model      string
	Input      Input
	Output     OutputConfig
	Extensions map[string]Extension
}

// Prompt constructs a [*Request] with a text prompt in [Input].
func Prompt(prompt string) *Request {
	return &Request{
		Input: Input{Prompt: prompt},
	}
}

// Generated represents a single generated or edited image produced by a [Provider].
type Generated struct {
	Data          []byte         `json:"data,omitempty"`
	MIMEType      string         `json:"mime_type,omitempty"`
	URL           string         `json:"url,omitempty"`
	RevisedPrompt string         `json:"revised_prompt,omitempty"`
	Metadata      map[string]any `json:"metadata,omitempty"`
}

// Block converts the generated image into a [*message.ImageBlock] with a defensive
// copy of its byte payload.
func (g Generated) Block() *message.ImageBlock {
	return &message.ImageBlock{
		Data:     slices.Clone(g.Data),
		MIMEType: g.MIMEType,
		URL:      g.URL,
	}
}

// Response encapsulates the generated images, token usage metrics, and metadata
// returned by an image generation request.
type Response struct {
	Model    string                `json:"model,omitempty"`
	Images   []Generated           `json:"images,omitempty"`
	Metrics  *message.TokenMetrics `json:"metrics,omitempty"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// First returns a pointer to the first generated image in the response,
// or nil if no images are present.
func (r *Response) First() *Generated {
	if r == nil || len(r.Images) == 0 {
		return nil
	}
	return &r.Images[0]
}

// Blocks converts all generated images in the response into a [message.Content]
// slice of [*message.ImageBlock] values, or returns nil if no images are present.
func (r *Response) Blocks() message.Content {
	if r == nil || len(r.Images) == 0 {
		return nil
	}
	blocks := make(message.Content, len(r.Images))
	for i, img := range r.Images {
		blocks[i] = img.Block()
	}
	return blocks
}

// Generator is the functional execution unit for processing an image [Request].
// It is the core function wrapped by [Middleware].
type Generator func(context.Context, *Request) (*Response, error)

// Middleware is a function that wraps a [Generator], allowing for cross-cutting
// concerns such as logging, telemetry, caching, or rate limiting.
type Middleware func(Generator) Generator

func mergeOutputConfig(dst *OutputConfig, src OutputConfig) {
	if src.Count > 0 {
		dst.Count = src.Count
	}
	if src.Size != "" {
		dst.Size = src.Size
	}
	if src.AspectRatio != "" {
		dst.AspectRatio = src.AspectRatio
	}
	if src.Quality != "" {
		dst.Quality = src.Quality
	}
	if src.Format != "" {
		dst.Format = src.Format
	}
	if src.Background != "" {
		dst.Background = src.Background
	}
}
