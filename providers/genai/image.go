package loomgenai

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/image"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"
)

var _ image.Provider = (*Provider)(nil)

// ImagenExtensionID is the extension identifier for [ImagenOptions].
const ImagenExtensionID = "google-genai.imagen"

// ImagenOptions is an [image.Extension] that configures Google Imagen
// generation and editing parameters.
type ImagenOptions struct {
	Seed                    *int32
	GuidanceScale           *float32
	PersonGeneration        genai.PersonGeneration
	SafetyFilterLevel       genai.SafetyFilterLevel
	OutputGCSURI            string
	Compression             *int32
	AddWatermark            *bool
	EnhancePrompt           bool
	Language                genai.ImagePromptLanguage
	IncludeRAIReason        bool
	IncludeSafetyAttributes bool
	EditMode                genai.EditMode
	MaskMode                genai.MaskReferenceMode
	MaskDilation            *float32
}

// ExtensionID returns [ImagenExtensionID].
func (ImagenOptions) ExtensionID() string { return ImagenExtensionID }

// GenerateImages generates or edits images using Google GenAI's Imagen APIs.
func (p *Provider) GenerateImages(ctx context.Context, req *image.Request) (*image.Response, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("genai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("genai: image request cannot be nil")
	}
	if strings.TrimSpace(req.Input.Prompt) == "" {
		return nil, fmt.Errorf("genai: image prompt cannot be empty")
	}
	if req.Input.Mask != nil && len(req.Input.Images) == 0 {
		return nil, fmt.Errorf("genai: mask requires at least one source image")
	}

	if err := p.validateImageInput(req); err != nil {
		return nil, err
	}

	opts := extractImagenOptions(req.Extensions)

	if len(req.Input.Images) == 0 {
		cfg := toGenerateImagesConfig(req, opts)

		if sw, ok := stream.WriterFromContext(ctx); ok {
			_ = sw.Write(ctx, stream.Event{
				Name: "on_llm_request",
				Data: map[string]any{
					"provider": providerName,
					"payload": map[string]any{
						"model":  req.Model,
						"prompt": req.Input.Prompt,
						"config": cfg,
					},
				},
			})
		}

		span := trace.SpanFromContext(ctx)
		span.SetAttributes(attribute.String("genai.api.type", "generate_images"))

		resp, err := p.client.Models.GenerateImages(ctx, req.Model, req.Input.Prompt, cfg)
		if err != nil {
			return nil, fmt.Errorf("genai: generate images: %w", err)
		}
		if resp == nil {
			return nil, fmt.Errorf("genai: empty generate images response")
		}

		out := toImageResponse(req.Model, resp.GeneratedImages)
		if resp.PositivePromptSafetyAttributes != nil {
			if out.Metadata == nil {
				out.Metadata = make(map[string]any)
			}
			out.Metadata["positive_prompt_safety_attributes"] = resp.PositivePromptSafetyAttributes
		}
		return out, nil
	}

	refs := make([]genai.ReferenceImage, 0, len(req.Input.Images)+1)
	for i, img := range req.Input.Images {
		refs = append(refs, genai.NewRawReferenceImage(toGenAIImage(img), int32(i+1)))
	}
	if req.Input.Mask != nil {
		maskMode := opts.MaskMode
		if maskMode == "" {
			maskMode = genai.MaskReferenceModeMaskModeUserProvided
		}
		maskCfg := &genai.MaskReferenceConfig{
			MaskMode:     maskMode,
			MaskDilation: opts.MaskDilation,
		}
		refs = append(refs, genai.NewMaskReferenceImage(toGenAIImage(*req.Input.Mask), int32(len(req.Input.Images)+1), maskCfg))
	}

	editCfg := toEditImageConfig(req, opts)

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": providerName,
				"payload": map[string]any{
					"model":            req.Model,
					"prompt":           req.Input.Prompt,
					"reference_images": refs,
					"config":           editCfg,
				},
			},
		})
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(attribute.String("genai.api.type", "edit_image"))

	resp, err := p.client.Models.EditImage(ctx, req.Model, req.Input.Prompt, refs, editCfg)
	if err != nil {
		return nil, fmt.Errorf("genai: edit image: %w", err)
	}
	if resp == nil {
		return nil, fmt.Errorf("genai: empty edit image response")
	}

	return toImageResponse(req.Model, resp.GeneratedImages), nil
}

func (p *Provider) validateImageInput(req *image.Request) error {
	if len(req.Input.Images) == 0 && req.Input.Mask == nil {
		return nil
	}

	if prof, ok := p.lookupProfile(req.Model); ok {
		if prof.HasInputModalities() && !prof.SupportsInputModality(profile.ModalityImage) {
			return profile.NewUnsupportedModalityError(p.Name(), req.Model, profile.ModalityImage, "model profile does not list image input modality")
		}
	}

	for _, img := range req.Input.Images {
		if len(img.Data) == 0 && strings.TrimSpace(img.URL) == "" {
			return profile.NewUnsupportedModalityError(providerName, req.Model, profile.ModalityImage, "image block has neither inline data nor URL")
		}
	}
	if req.Input.Mask != nil && len(req.Input.Mask.Data) == 0 && strings.TrimSpace(req.Input.Mask.URL) == "" {
		return profile.NewUnsupportedModalityError(providerName, req.Model, profile.ModalityImage, "image block has neither inline data nor URL")
	}
	return nil
}

func extractImagenOptions(extensions map[string]image.Extension) ImagenOptions {
	if len(extensions) == 0 {
		return ImagenOptions{}
	}
	ext, ok := extensions[ImagenExtensionID]
	if !ok || ext == nil {
		return ImagenOptions{}
	}
	switch v := ext.(type) {
	case ImagenOptions:
		return v
	case *ImagenOptions:
		if v != nil {
			return *v
		}
	}
	return ImagenOptions{}
}

func normalizeImageMIMEType(format string) string {
	trimmed := strings.TrimSpace(format)
	if trimmed == "" {
		return ""
	}
	if strings.Contains(trimmed, "/") {
		return trimmed
	}
	switch strings.ToLower(trimmed) {
	case "png":
		return "image/png"
	case "jpeg", "jpg":
		return "image/jpeg"
	case "webp":
		return "image/webp"
	default:
		return trimmed
	}
}

func toGenerateImagesConfig(req *image.Request, opts ImagenOptions) *genai.GenerateImagesConfig {
	cfg := &genai.GenerateImagesConfig{
		NegativePrompt:           req.Input.NegativePrompt,
		AspectRatio:              req.Output.AspectRatio,
		ImageSize:                req.Output.Size,
		OutputMIMEType:           normalizeImageMIMEType(req.Output.Format),
		Seed:                     opts.Seed,
		GuidanceScale:            opts.GuidanceScale,
		PersonGeneration:         opts.PersonGeneration,
		SafetyFilterLevel:        opts.SafetyFilterLevel,
		OutputGCSURI:             opts.OutputGCSURI,
		OutputCompressionQuality: opts.Compression,
		EnhancePrompt:            opts.EnhancePrompt,
		Language:                 opts.Language,
		IncludeRAIReason:         opts.IncludeRAIReason,
		IncludeSafetyAttributes:  opts.IncludeSafetyAttributes,
	}
	if req.Output.Count > 0 {
		cfg.NumberOfImages = int32(req.Output.Count)
	}
	if opts.AddWatermark != nil {
		cfg.AddWatermark = *opts.AddWatermark
	}
	return cfg
}

func toEditImageConfig(req *image.Request, opts ImagenOptions) *genai.EditImageConfig {
	cfg := &genai.EditImageConfig{
		NegativePrompt:           req.Input.NegativePrompt,
		AspectRatio:              req.Output.AspectRatio,
		OutputMIMEType:           normalizeImageMIMEType(req.Output.Format),
		Seed:                     opts.Seed,
		GuidanceScale:            opts.GuidanceScale,
		PersonGeneration:         opts.PersonGeneration,
		SafetyFilterLevel:        opts.SafetyFilterLevel,
		OutputGCSURI:             opts.OutputGCSURI,
		OutputCompressionQuality: opts.Compression,
		AddWatermark:             opts.AddWatermark,
		Language:                 opts.Language,
		IncludeRAIReason:         opts.IncludeRAIReason,
		IncludeSafetyAttributes:  opts.IncludeSafetyAttributes,
		EditMode:                 opts.EditMode,
	}
	if req.Output.Count > 0 {
		cfg.NumberOfImages = int32(req.Output.Count)
	}
	return cfg
}

func toGenAIImage(block message.ImageBlock) *genai.Image {
	img := &genai.Image{
		MIMEType: block.MIMEType,
	}
	if len(block.Data) > 0 {
		img.ImageBytes = slices.Clone(block.Data)
		if img.MIMEType == "" {
			img.MIMEType = http.DetectContentType(block.Data)
		}
	} else if block.URL != "" {
		img.GCSURI = block.URL
	}
	return img
}

func toImageResponse(model string, generated []*genai.GeneratedImage) *image.Response {
	images := make([]image.Generated, 0, len(generated))
	for _, g := range generated {
		if g == nil {
			continue
		}

		var data []byte
		var mimeType string
		var url string
		if g.Image != nil {
			if len(g.Image.ImageBytes) > 0 {
				data = slices.Clone(g.Image.ImageBytes)
			}
			mimeType = g.Image.MIMEType
			if mimeType == "" && len(data) > 0 {
				mimeType = http.DetectContentType(data)
			}
			url = g.Image.GCSURI
		}

		if len(data) == 0 && url == "" && g.RAIFilteredReason == "" {
			continue
		}

		var meta map[string]any
		if g.RAIFilteredReason != "" || g.SafetyAttributes != nil {
			meta = make(map[string]any)
			if g.RAIFilteredReason != "" {
				meta["rai_filtered_reason"] = g.RAIFilteredReason
			}
			if g.SafetyAttributes != nil {
				meta["safety_attributes"] = g.SafetyAttributes
			}
		}

		images = append(images, image.Generated{
			Data:          data,
			MIMEType:      mimeType,
			URL:           url,
			RevisedPrompt: g.EnhancedPrompt,
			Metadata:      meta,
		})
	}

	return &image.Response{
		Model:  model,
		Images: images,
	}
}
