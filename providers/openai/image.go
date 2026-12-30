package loomopenai

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/masterkeysrd/loom/image"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/openai/openai-go/v4"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var (
	_ image.Provider  = (*Provider)(nil)
	_ image.Extension = (*ImageOptions)(nil)
)

// ImageExtensionID is the unique extension ID for [ImageOptions].
const ImageExtensionID = "openai.image"

// ImageEncryptedEditStateKey is the key stored in [image.Generated.Metadata]
// when OpenAI returns encrypted edit state for multi-turn image editing.
const ImageEncryptedEditStateKey = "encrypted_edit_state"

// ImageOptions configures OpenAI-specific parameters for image generation and
// editing requests via [image.Request.Extensions] or [image.Model.WithExtension].
type ImageOptions struct {
	Compression        *int   `json:"compression,omitempty"`
	Moderation         string `json:"moderation,omitempty"`
	InputFidelity      string `json:"input_fidelity,omitempty"`
	Complexity         string `json:"complexity,omitempty"`
	ResponseFormat     string `json:"response_format,omitempty"` // "b64_json" or "url" (for dall-e models)
	Style              string `json:"style,omitempty"`           // "vivid" or "natural" (dall-e-3)
	SafetyIdentifier   string `json:"safety_identifier,omitempty"`
	EncryptedEditState string `json:"encrypted_edit_state,omitempty"`
	FrameCount         *int   `json:"frame_count,omitempty"`
	FrameDurationMs    *int   `json:"frame_duration_ms,omitempty"`
}

// ExtensionID returns [ImageExtensionID].
func (ImageOptions) ExtensionID() string { return ImageExtensionID }

// GenerateImages generates or edits images using OpenAI's Images API.
func (p *Provider) GenerateImages(ctx context.Context, req *image.Request) (*image.Response, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("openai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("image: request cannot be nil")
	}
	if strings.TrimSpace(req.Input.Prompt) == "" {
		return nil, fmt.Errorf("openai: image prompt cannot be empty")
	}
	if req.Input.Mask != nil && len(req.Input.Images) == 0 {
		return nil, fmt.Errorf("openai: mask requires at least one source image")
	}

	if err := p.validateImageInputs(req); err != nil {
		return nil, err
	}

	opts := extractImageOptions(req)
	span := trace.SpanFromContext(ctx)

	var (
		res *openai.ImagesResponse
		err error
	)

	if len(req.Input.Images) == 0 {
		params := toImageGenerateParams(req, opts)
		if sw, ok := stream.WriterFromContext(ctx); ok {
			_ = sw.Write(ctx, stream.Event{
				Name: "on_llm_request",
				Data: map[string]any{
					"provider": p.Name(),
					"payload":  params,
				},
			})
		}
		span.SetAttributes(attribute.String("openai.api.type", "images.generate"))
		res, err = p.client.Images.Generate(ctx, params)
	} else {
		params := toImageEditParams(req, opts)
		if sw, ok := stream.WriterFromContext(ctx); ok {
			_ = sw.Write(ctx, stream.Event{
				Name: "on_llm_request",
				Data: map[string]any{
					"provider": p.Name(),
					"payload":  params,
				},
			})
		}
		span.SetAttributes(attribute.String("openai.api.type", "images.edit"))
		res, err = p.client.Images.Edit(ctx, params)
	}

	if err != nil {
		return nil, classifyError(p.Name(), req.Model, err)
	}
	if res == nil {
		return nil, fmt.Errorf("openai: empty image response")
	}

	return toImageResponse(req, res)
}

func (p *Provider) validateImageInputs(req *image.Request) error {
	if len(req.Input.Images) == 0 && req.Input.Mask == nil {
		return nil
	}

	if prof, ok := p.GetProfile(req.Model); ok {
		if prof.HasInputModalities() && !prof.SupportsInputModality(profile.ModalityImage) {
			return profile.NewUnsupportedModalityError(
				p.Name(),
				req.Model,
				profile.ModalityImage,
				"model profile does not list image input modality",
			)
		}
	}

	for _, img := range req.Input.Images {
		if err := validateOpenAIImageBlock(req.Model, img); err != nil {
			return err
		}
	}
	if req.Input.Mask != nil {
		if err := validateOpenAIImageBlock(req.Model, *req.Input.Mask); err != nil {
			return err
		}
	}
	return nil
}

func validateOpenAIImageBlock(model string, img message.ImageBlock) error {
	if len(img.Data) > 0 {
		return nil
	}
	if img.URL != "" {
		return profile.NewUnsupportedModalityError(
			"openai",
			model,
			profile.ModalityImage,
			"openai images edit API requires inline image data, not URLs",
		)
	}
	return profile.NewUnsupportedModalityError(
		"openai",
		model,
		profile.ModalityImage,
		"image block is empty: missing both data and url",
	)
}

func extractImageOptions(req *image.Request) ImageOptions {
	if req == nil || req.Extensions == nil {
		return ImageOptions{}
	}
	ext, ok := req.Extensions[ImageExtensionID]
	if !ok || ext == nil {
		return ImageOptions{}
	}
	switch o := ext.(type) {
	case ImageOptions:
		return o
	case *ImageOptions:
		if o != nil {
			return *o
		}
	}
	return ImageOptions{}
}

func toImageGenerateParams(req *image.Request, opts ImageOptions) openai.ImageGenerateParams {
	params := openai.ImageGenerateParams{
		Prompt: req.Input.Prompt,
	}
	if req.Model != "" {
		params.Model = openai.ImageModel(req.Model)
	}
	if req.Output.Count > 0 {
		params.N = openai.Int(int64(req.Output.Count))
	}
	if req.Output.Size != "" {
		params.Size = openai.ImageGenerateParamsSize(req.Output.Size)
	}
	if req.Output.Quality != "" {
		params.Quality = openai.ImageGenerateParamsQuality(req.Output.Quality)
	}
	if format := normalizeImageOutputFormat(req.Output.Format); format != "" {
		params.OutputFormat = openai.ImageGenerateParamsOutputFormat(format)
	}
	if req.Output.Background != "" {
		params.Background = openai.ImageGenerateParamsBackground(req.Output.Background)
	}

	if opts.Compression != nil {
		params.OutputCompression = openai.Int(int64(*opts.Compression))
	}
	if opts.Moderation != "" {
		params.Moderation = openai.ImageGenerateParamsModeration(opts.Moderation)
	}
	if opts.Complexity != "" {
		params.Complexity = openai.ImageGenerateParamsComplexity(opts.Complexity)
	}
	if opts.ResponseFormat != "" {
		params.ResponseFormat = openai.ImageGenerateParamsResponseFormat(opts.ResponseFormat)
	}
	if opts.Style != "" {
		params.Style = openai.ImageGenerateParamsStyle(opts.Style)
	}
	if opts.SafetyIdentifier != "" {
		params.SafetyIdentifier = openai.String(opts.SafetyIdentifier)
	}
	if opts.FrameCount != nil {
		params.FrameCount = openai.Int(int64(*opts.FrameCount))
	}
	if opts.FrameDurationMs != nil {
		params.FrameDurationMs = openai.Int(int64(*opts.FrameDurationMs))
	}

	return params
}

func toImageEditParams(req *image.Request, opts ImageOptions) openai.ImageEditParams {
	params := openai.ImageEditParams{
		Prompt: req.Input.Prompt,
	}
	if req.Model != "" {
		params.Model = openai.ImageModel(req.Model)
	}

	if len(req.Input.Images) == 1 {
		params.Image = openai.ImageEditParamsImageUnion{
			OfFile: toOpenAIImageFile(req.Input.Images[0], "image"),
		}
	} else if len(req.Input.Images) > 1 {
		files := make([]io.Reader, len(req.Input.Images))
		for i, img := range req.Input.Images {
			files[i] = toOpenAIImageFile(img, fmt.Sprintf("image_%d", i))
		}
		params.Image = openai.ImageEditParamsImageUnion{
			OfFileArray: files,
		}
	}

	if req.Input.Mask != nil {
		params.Mask = toOpenAIImageFile(*req.Input.Mask, "mask")
	}

	if req.Output.Count > 0 {
		params.N = openai.Int(int64(req.Output.Count))
	}
	if req.Output.Size != "" {
		params.Size = openai.ImageEditParamsSize(req.Output.Size)
	}
	if req.Output.Quality != "" {
		params.Quality = openai.ImageEditParamsQuality(req.Output.Quality)
	}
	if format := normalizeImageOutputFormat(req.Output.Format); format != "" {
		params.OutputFormat = openai.ImageEditParamsOutputFormat(format)
	}
	if req.Output.Background != "" {
		params.Background = openai.ImageEditParamsBackground(req.Output.Background)
	}

	if opts.Compression != nil {
		params.OutputCompression = openai.Int(int64(*opts.Compression))
	}
	if opts.Moderation != "" {
		params.Moderation = openai.ImageEditParamsModeration(opts.Moderation)
	}
	if opts.InputFidelity != "" {
		params.InputFidelity = openai.ImageEditParamsInputFidelity(opts.InputFidelity)
	}
	if opts.Complexity != "" {
		params.Complexity = openai.ImageEditParamsComplexity(opts.Complexity)
	}
	if opts.ResponseFormat != "" {
		params.ResponseFormat = openai.ImageEditParamsResponseFormat(opts.ResponseFormat)
	}
	if opts.SafetyIdentifier != "" {
		params.SafetyIdentifier = openai.String(opts.SafetyIdentifier)
	}
	if opts.EncryptedEditState != "" {
		params.EncryptedEditState = openai.String(opts.EncryptedEditState)
	}
	if opts.FrameCount != nil {
		params.FrameCount = openai.Int(int64(*opts.FrameCount))
	}
	if opts.FrameDurationMs != nil {
		params.FrameDurationMs = openai.Int(int64(*opts.FrameDurationMs))
	}

	return params
}

func toOpenAIImageFile(img message.ImageBlock, baseName string) io.Reader {
	mimeType := resolveImageMIMEType(img)
	filename := baseName + imageExtensionFromMIME(mimeType)
	return openai.File(bytes.NewReader(img.Data), filename, mimeType)
}

func resolveImageMIMEType(img message.ImageBlock) string {
	if mimeType := strings.TrimSpace(img.MIMEType); mimeType != "" {
		return mimeType
	}
	if len(img.Data) > 0 {
		if detected := http.DetectContentType(img.Data); strings.HasPrefix(detected, "image/") {
			return detected
		}
	}
	return "image/png"
}

func imageExtensionFromMIME(mimeType string) string {
	mediaType := strings.ToLower(strings.TrimSpace(mimeType))
	if idx := strings.IndexByte(mediaType, ';'); idx >= 0 {
		mediaType = strings.TrimSpace(mediaType[:idx])
	}
	switch mediaType {
	case "image/png":
		return ".png"
	case "image/jpeg", "image/jpg":
		return ".jpg"
	case "image/webp":
		return ".webp"
	case "image/gif":
		return ".gif"
	case "image/svg+xml":
		return ".svg"
	default:
		return ".png"
	}
}

func normalizeImageOutputFormat(format string) string {
	f := strings.ToLower(strings.TrimSpace(format))
	if idx := strings.IndexByte(f, ';'); idx >= 0 {
		f = strings.TrimSpace(f[:idx])
	}
	switch f {
	case "":
		return ""
	case "image/png", "png":
		return "png"
	case "image/jpeg", "image/jpg", "jpeg", "jpg":
		return "jpeg"
	case "image/webp", "webp":
		return "webp"
	case "image/gif", "gif":
		return "gif"
	case "image/svg+xml", "svg":
		return "svg"
	default:
		return strings.TrimPrefix(f, "image/")
	}
}

func toImageResponse(req *image.Request, res *openai.ImagesResponse) (*image.Response, error) {
	model := res.Model
	if model == "" && req != nil {
		model = req.Model
	}

	reqFormat := ""
	if req != nil {
		reqFormat = normalizeImageOutputFormat(req.Output.Format)
	}
	resFormat := string(res.OutputFormat)

	images := make([]image.Generated, len(res.Data))
	for i, item := range res.Data {
		gen := image.Generated{
			URL:           item.URL,
			RevisedPrompt: item.RevisedPrompt,
		}
		if item.B64JSON != "" {
			decoded, err := base64.StdEncoding.DecodeString(item.B64JSON)
			if err != nil {
				return nil, fmt.Errorf("openai: decode image %d: %w", i, err)
			}
			format := resFormat
			if format == "" {
				format = reqFormat
			}
			gen.Data = decoded
			gen.MIMEType = imageFormatToMIMEType(format, decoded)
		}
		if item.EncryptedEditState != "" {
			gen.Metadata = map[string]any{
				ImageEncryptedEditStateKey: item.EncryptedEditState,
			}
		}
		images[i] = gen
	}

	var metrics *message.TokenMetrics
	if res.Usage.TotalTokens > 0 || res.Usage.InputTokens > 0 || res.Usage.OutputTokens > 0 {
		total := int(res.Usage.TotalTokens)
		if total == 0 {
			total = int(res.Usage.InputTokens + res.Usage.OutputTokens)
		}
		metrics = &message.TokenMetrics{
			TotalTokens: total,
			Tokens: message.TokenDetails{
				Input:  int(res.Usage.InputTokens),
				Output: int(res.Usage.OutputTokens),
			},
		}
	}

	metadata := make(map[string]any)
	if res.Created > 0 {
		metadata["created"] = res.Created
	}
	if res.Size != "" {
		metadata["size"] = string(res.Size)
	}
	if res.Quality != "" {
		metadata["quality"] = string(res.Quality)
	}
	if res.Background != "" {
		metadata["background"] = string(res.Background)
	}
	if res.OutputFormat != "" {
		metadata["output_format"] = string(res.OutputFormat)
	}
	if len(metadata) == 0 {
		metadata = nil
	}

	return &image.Response{
		Model:    model,
		Images:   images,
		Metrics:  metrics,
		Metadata: metadata,
	}, nil
}
