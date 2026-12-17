package loomgenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/image"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"
)

type testStreamWriter struct {
	events []stream.Event
}

func (w *testStreamWriter) Write(_ context.Context, data any) error {
	if evt, ok := data.(stream.Event); ok {
		w.events = append(w.events, evt)
	}
	return nil
}

func newTestVertexGenAIProvider(t *testing.T, handler http.HandlerFunc) (*Provider, *httptest.Server) {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)

	p, err := NewProvider(context.Background(), &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		HTTPClient: server.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: server.URL,
		},
	})
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}
	return p, server
}

func TestImageInterfaceCompliance(t *testing.T) {
	p := &Provider{}
	var _ image.Provider = p

	if got := (ImagenOptions{}).ExtensionID(); got != ImagenExtensionID {
		t.Fatalf("ExtensionID() = %q, want %q", got, ImagenExtensionID)
	}
}

func TestNormalizeImageMIMEType(t *testing.T) {
	cases := map[string]string{
		"":            "",
		"  ":          "",
		"png":         "image/png",
		"PNG":         "image/png",
		"jpeg":        "image/jpeg",
		"jpg":         "image/jpeg",
		"JPG":         "image/jpeg",
		"webp":        "image/webp",
		"image/png":   "image/png",
		"image/avif":  "image/avif",
		"custom-type": "custom-type",
	}
	for in, want := range cases {
		if got := normalizeImageMIMEType(in); got != want {
			t.Errorf("normalizeImageMIMEType(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestProviderGenerateImages_RoundTrip(t *testing.T) {
	pngBytes := []byte("\x89PNG\r\n\x1a\nfake-png-bytes")
	jpegBytes := []byte("\xff\xd8\xff\xe0\x00\x10JFIFfake-jpeg")

	var capturedPath string
	var capturedBody map[string]any

	p, _ := newTestVertexGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		capturedPath = r.URL.Path
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read request body: %v", err)
		}
		if err := json.Unmarshal(raw, &capturedBody); err != nil {
			t.Fatalf("unmarshal request body: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"predictions": []map[string]any{
				{
					"bytesBase64Encoded": base64.StdEncoding.EncodeToString(pngBytes),
					"mimeType":           "image/png",
					"prompt":             "A serene watercolor mountain lake at dawn",
					"safetyAttributes": map[string]any{
						"categories": []string{"Violence"},
						"scores":     []float32{0.01},
					},
				},
				{
					"bytesBase64Encoded": base64.StdEncoding.EncodeToString(jpegBytes),
					"gcsUri":             "gs://my-bucket/out/img2.jpg",
				},
				{
					"raiFilteredReason": "Safety filter triggered",
				},
				{},
			},
		})
	})

	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	defer func() { _ = tp.Shutdown(context.Background()) }()

	ctx, span := tp.Tracer("test").Start(context.Background(), "genai-generate-images-test")
	sw := &testStreamWriter{}
	ctx = stream.WithWriter(ctx, sw)

	seed := int32(42)
	guidance := float32(7.5)
	compression := int32(90)
	addWatermark := true

	req := &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{
			Prompt:         "Mountain lake at dawn",
			NegativePrompt: "people, text",
		},
		Output: image.OutputConfig{
			Count:       2,
			AspectRatio: "16:9",
			Size:        "2K",
			Format:      "png",
		},
		Extensions: map[string]image.Extension{
			ImagenExtensionID: ImagenOptions{
				Seed:                    &seed,
				GuidanceScale:           &guidance,
				PersonGeneration:        genai.PersonGenerationDontAllow,
				SafetyFilterLevel:       genai.SafetyFilterLevelBlockMediumAndAbove,
				OutputGCSURI:            "gs://my-bucket/out/",
				Compression:             &compression,
				AddWatermark:            &addWatermark,
				EnhancePrompt:           true,
				Language:                genai.ImagePromptLanguageEn,
				IncludeRAIReason:        true,
				IncludeSafetyAttributes: true,
			},
		},
	}

	resp, err := p.GenerateImages(ctx, req)
	span.End()

	if err != nil {
		t.Fatalf("GenerateImages failed: %v", err)
	}

	if !strings.HasSuffix(capturedPath, "/publishers/google/models/imagen-4.0-generate-001:predict") {
		t.Errorf("unexpected request path: %q", capturedPath)
	}

	instances, ok := capturedBody["instances"].([]any)
	if !ok || len(instances) != 1 {
		t.Fatalf("expected 1 instance, got %#v", capturedBody["instances"])
	}
	inst0, _ := instances[0].(map[string]any)
	if inst0["prompt"] != "Mountain lake at dawn" {
		t.Errorf("prompt = %#v, want %q", inst0["prompt"], "Mountain lake at dawn")
	}

	params, ok := capturedBody["parameters"].(map[string]any)
	if !ok {
		t.Fatalf("expected parameters map, got %#v", capturedBody["parameters"])
	}
	if params["negativePrompt"] != "people, text" {
		t.Errorf("negativePrompt = %#v", params["negativePrompt"])
	}
	if params["sampleCount"] != float64(2) {
		t.Errorf("sampleCount = %#v, want 2", params["sampleCount"])
	}
	if params["aspectRatio"] != "16:9" {
		t.Errorf("aspectRatio = %#v, want 16:9", params["aspectRatio"])
	}
	if params["sampleImageSize"] != "2K" {
		t.Errorf("sampleImageSize = %#v, want 2K", params["sampleImageSize"])
	}
	if params["seed"] != float64(42) {
		t.Errorf("seed = %#v, want 42", params["seed"])
	}
	if params["guidanceScale"] != float64(7.5) {
		t.Errorf("guidanceScale = %#v, want 7.5", params["guidanceScale"])
	}
	if params["personGeneration"] != string(genai.PersonGenerationDontAllow) {
		t.Errorf("personGeneration = %#v", params["personGeneration"])
	}
	if params["safetySetting"] != string(genai.SafetyFilterLevelBlockMediumAndAbove) {
		t.Errorf("safetySetting = %#v", params["safetySetting"])
	}
	if params["storageUri"] != "gs://my-bucket/out/" {
		t.Errorf("storageUri = %#v", params["storageUri"])
	}
	if params["addWatermark"] != true {
		t.Errorf("addWatermark = %#v, want true", params["addWatermark"])
	}
	if params["enhancePrompt"] != true {
		t.Errorf("enhancePrompt = %#v, want true", params["enhancePrompt"])
	}
	if params["language"] != string(genai.ImagePromptLanguageEn) {
		t.Errorf("language = %#v", params["language"])
	}
	if params["includeRaiReason"] != true {
		t.Errorf("includeRaiReason = %#v", params["includeRaiReason"])
	}
	if params["includeSafetyAttributes"] != true {
		t.Errorf("includeSafetyAttributes = %#v", params["includeSafetyAttributes"])
	}
	outputOpts, _ := params["outputOptions"].(map[string]any)
	if outputOpts["mimeType"] != "image/png" || outputOpts["compressionQuality"] != float64(90) {
		t.Errorf("unexpected outputOptions: %#v", outputOpts)
	}

	if resp.Model != "imagen-4.0-generate-001" {
		t.Errorf("resp.Model = %q, want %q", resp.Model, "imagen-4.0-generate-001")
	}
	if len(resp.Images) != 3 {
		t.Fatalf("expected 3 non-empty images, got %d", len(resp.Images))
	}

	img0 := resp.Images[0]
	if !reflect.DeepEqual(img0.Data, pngBytes) || img0.MIMEType != "image/png" {
		t.Errorf("unexpected img0: %+v", img0)
	}
	if img0.RevisedPrompt != "A serene watercolor mountain lake at dawn" {
		t.Errorf("img0.RevisedPrompt = %q", img0.RevisedPrompt)
	}
	if _, ok := img0.Metadata["safety_attributes"]; !ok {
		t.Errorf("expected safety_attributes in img0.Metadata, got %#v", img0.Metadata)
	}

	img1 := resp.Images[1]
	if !reflect.DeepEqual(img1.Data, jpegBytes) {
		t.Errorf("unexpected img1.Data: %v", img1.Data)
	}
	if img1.MIMEType != "image/jpeg" {
		t.Errorf("expected http.DetectContentType fallback to image/jpeg, got %q", img1.MIMEType)
	}
	if img1.URL != "gs://my-bucket/out/img2.jpg" {
		t.Errorf("img1.URL = %q", img1.URL)
	}

	img2 := resp.Images[2]
	if img2.Metadata["rai_filtered_reason"] != "Safety filter triggered" {
		t.Errorf("unexpected img2.Metadata: %#v", img2.Metadata)
	}

	var sawStreamEvent bool
	for _, ev := range sw.events {
		if ev.Name == "on_llm_request" {
			sawStreamEvent = true
		}
	}
	if !sawStreamEvent {
		t.Error("expected on_llm_request stream event")
	}

	spans := exporter.GetSpans()
	if len(spans) == 0 {
		t.Fatal("expected at least 1 span")
	}
	var foundType bool
	for _, attr := range spans[0].Attributes {
		if attr.Key == "genai.api.type" && attr.Value.AsString() == "generate_images" {
			foundType = true
		}
	}
	if !foundType {
		t.Errorf("expected genai.api.type='generate_images', got %v", spans[0].Attributes)
	}
}

func TestProviderEditImage_RoundTrip(t *testing.T) {
	sourceBytes := []byte("\x89PNG\r\n\x1a\nsource-png")
	maskBytes := []byte("\x89PNG\r\n\x1a\nmask-png")
	editedBytes := []byte("RIFF\x00\x00\x00\x00WEBPVP8 ")

	var capturedBody map[string]any

	p, _ := newTestVertexGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}
		if err := json.Unmarshal(raw, &capturedBody); err != nil {
			t.Fatalf("unmarshal body: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"predictions": []map[string]any{
				{
					"bytesBase64Encoded": base64.StdEncoding.EncodeToString(editedBytes),
					"mimeType":           "image/webp",
					"prompt":             "Edited prompt",
				},
			},
		})
	})

	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	defer func() { _ = tp.Shutdown(context.Background()) }()

	ctx, span := tp.Tracer("test").Start(context.Background(), "genai-edit-image-test")
	dilation := float32(0.05)
	addWatermark := true

	req := &image.Request{
		Model: "imagen-3.0-capability-001",
		Input: image.Input{
			Prompt:         "Replace the sky with aurora borealis",
			NegativePrompt: "clouds",
			Images: []message.ImageBlock{
				{Data: sourceBytes, MIMEType: "image/png"},
				{URL: "gs://bucket/ref2.png", MIMEType: "image/png"},
			},
			Mask: &message.ImageBlock{Data: maskBytes, MIMEType: "image/png"},
		},
		Output: image.OutputConfig{
			Count:       1,
			AspectRatio: "4:3",
			Format:      "webp",
		},
		Extensions: map[string]image.Extension{
			ImagenExtensionID: &ImagenOptions{
				EditMode:         genai.EditModeInpaintInsertion,
				MaskMode:         genai.MaskReferenceModeMaskModeUserProvided,
				MaskDilation:     &dilation,
				AddWatermark:     &addWatermark,
				IncludeRAIReason: true,
			},
		},
	}

	resp, err := p.GenerateImages(ctx, req)
	span.End()
	if err != nil {
		t.Fatalf("GenerateImages (edit) failed: %v", err)
	}

	instances, _ := capturedBody["instances"].([]any)
	if len(instances) != 1 {
		t.Fatalf("expected 1 instance, got %#v", capturedBody["instances"])
	}
	inst0, _ := instances[0].(map[string]any)
	if inst0["prompt"] != "Replace the sky with aurora borealis" {
		t.Errorf("unexpected prompt: %#v", inst0["prompt"])
	}

	refs, _ := inst0["referenceImages"].([]any)
	if len(refs) != 3 {
		t.Fatalf("expected 3 referenceImages, got %d (%#v)", len(refs), inst0["referenceImages"])
	}

	ref0, _ := refs[0].(map[string]any)
	if ref0["referenceType"] != "REFERENCE_TYPE_RAW" || ref0["referenceId"] != float64(1) {
		t.Errorf("unexpected ref0: %#v", ref0)
	}
	ref0Img, _ := ref0["referenceImage"].(map[string]any)
	if ref0Img["bytesBase64Encoded"] != base64.StdEncoding.EncodeToString(sourceBytes) || ref0Img["mimeType"] != "image/png" {
		t.Errorf("unexpected ref0 image: %#v", ref0Img)
	}

	ref1, _ := refs[1].(map[string]any)
	if ref1["referenceType"] != "REFERENCE_TYPE_RAW" || ref1["referenceId"] != float64(2) {
		t.Errorf("unexpected ref1: %#v", ref1)
	}
	ref1Img, _ := ref1["referenceImage"].(map[string]any)
	if ref1Img["gcsUri"] != "gs://bucket/ref2.png" {
		t.Errorf("unexpected ref1 image: %#v", ref1Img)
	}

	ref2, _ := refs[2].(map[string]any)
	if ref2["referenceType"] != "REFERENCE_TYPE_MASK" || ref2["referenceId"] != float64(3) {
		t.Errorf("unexpected ref2: %#v", ref2)
	}
	maskCfg, _ := ref2["maskImageConfig"].(map[string]any)
	if maskCfg["maskMode"] != string(genai.MaskReferenceModeMaskModeUserProvided) {
		t.Errorf("unexpected maskMode: %#v", maskCfg)
	}
	if maskCfg["dilation"] != float64(0.05) {
		t.Errorf("unexpected mask dilation: %#v", maskCfg)
	}

	params, _ := capturedBody["parameters"].(map[string]any)
	if params["editMode"] != string(genai.EditModeInpaintInsertion) {
		t.Errorf("editMode = %#v", params["editMode"])
	}
	if params["sampleCount"] != float64(1) || params["aspectRatio"] != "4:3" {
		t.Errorf("unexpected params: %#v", params)
	}
	if params["addWatermark"] != true || params["includeRaiReason"] != true {
		t.Errorf("unexpected watermark/rai params: %#v", params)
	}
	outputOpts, _ := params["outputOptions"].(map[string]any)
	if outputOpts["mimeType"] != "image/webp" {
		t.Errorf("unexpected outputOptions: %#v", outputOpts)
	}

	if len(resp.Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(resp.Images))
	}
	if !reflect.DeepEqual(resp.Images[0].Data, editedBytes) || resp.Images[0].MIMEType != "image/webp" || resp.Images[0].RevisedPrompt != "Edited prompt" {
		t.Errorf("unexpected response image: %+v", resp.Images[0])
	}

	spans := exporter.GetSpans()
	if len(spans) == 0 {
		t.Fatal("expected span")
	}
	var foundType bool
	for _, attr := range spans[0].Attributes {
		if attr.Key == "genai.api.type" && attr.Value.AsString() == "edit_image" {
			foundType = true
		}
	}
	if !foundType {
		t.Errorf("expected genai.api.type='edit_image', got %v", spans[0].Attributes)
	}
}

func TestProviderGenerateImages_ValidationErrors(t *testing.T) {
	var nilProvider *Provider
	if _, err := nilProvider.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{Prompt: "a cat"},
	}); err == nil {
		t.Error("expected error for nil provider")
	}

	emptyProvider := &Provider{}
	if _, err := emptyProvider.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{Prompt: "a cat"},
	}); err == nil {
		t.Error("expected error for nil client")
	}

	p, _ := newTestVertexGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"predictions": []map[string]any{
				{
					"bytesBase64Encoded": base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\nok")),
					"mimeType":           "image/png",
				},
			},
		})
	})

	if _, err := p.GenerateImages(context.Background(), nil); err == nil {
		t.Error("expected error for nil request")
	}

	if _, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{Prompt: "   "},
	}); err == nil {
		t.Error("expected error for empty prompt")
	}

	if _, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{
			Prompt: "inpaint",
			Mask:   &message.ImageBlock{Data: []byte("mask"), MIMEType: "image/png"},
		},
	}); err == nil || !strings.Contains(err.Error(), "mask requires at least one source image") {
		t.Errorf("expected mask-without-source error, got %v", err)
	}

	_, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{
			Prompt: "edit",
			Images: []message.ImageBlock{{MIMEType: "image/png"}},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected ErrUnsupportedModality for empty source image block, got %v", err)
	}

	_, err = p.GenerateImages(context.Background(), &image.Request{
		Model: "imagen-4.0-generate-001",
		Input: image.Input{
			Prompt: "edit",
			Images: []message.ImageBlock{{Data: []byte("src"), MIMEType: "image/png"}},
			Mask:   &message.ImageBlock{MIMEType: "image/png"},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected ErrUnsupportedModality for empty mask image block, got %v", err)
	}

	// Text-only profile rejects edit images, but does not block text-to-image generation client-side.
	_, err = p.GenerateImages(context.Background(), &image.Request{
		Model: "gemini-embedding-001",
		Input: image.Input{
			Prompt: "edit",
			Images: []message.ImageBlock{{Data: []byte("src"), MIMEType: "image/png"}},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected ErrUnsupportedModality for text-only profile with edit images, got %v", err)
	}

	resp, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "gemini-embedding-001",
		Input: image.Input{Prompt: "text-only prompt should not be blocked client-side"},
	})
	if err != nil {
		t.Fatalf("expected text-only prompt not to be blocked client-side, got %v", err)
	}
	if len(resp.Images) != 1 {
		t.Errorf("expected 1 image, got %d", len(resp.Images))
	}
}

func TestProviderGenerateImages_ImageModelIntegration(t *testing.T) {
	pngOut := []byte("\x89PNG\r\n\x1a\nmodel-integration")
	p, _ := newTestVertexGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"predictions": []map[string]any{
				{
					"bytesBase64Encoded": base64.StdEncoding.EncodeToString(pngOut),
					"mimeType":           "image/png",
				},
			},
		})
	})

	model, err := image.NewModel(p, "imagen-4.0-generate-001", &image.ModelConfig{
		Output: image.OutputConfig{
			Count:       1,
			AspectRatio: "1:1",
			Format:      "png",
		},
	})
	if err != nil {
		t.Fatalf("image.NewModel failed: %v", err)
	}

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	resp, err := model.Invoke(ctx, &image.Request{
		Input: image.Input{Prompt: "Isometric ceramic workshop"},
		Extensions: map[string]image.Extension{
			ImagenExtensionID: ImagenOptions{EnhancePrompt: true},
		},
	})

	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}
	if first := resp.First(); first == nil || !reflect.DeepEqual(first.Data, pngOut) {
		t.Fatalf("unexpected resp.First(): %+v", first)
	}

	var sawLLMReq, sawOnImage bool
	for _, ev := range sw.events {
		switch ev.Name {
		case "on_llm_request":
			sawLLMReq = true
		case "on_image":
			sawOnImage = true
		}
	}
	if !sawLLMReq || !sawOnImage {
		t.Errorf("expected both on_llm_request (%v) and on_image (%v) events", sawLLMReq, sawOnImage)
	}
}

func TestToGenerateAndEditImageConfig_AddWatermark(t *testing.T) {
	wmFalse := false
	req := &image.Request{
		Model:  "imagen-4.0-generate-001",
		Input:  image.Input{Prompt: "test"},
		Output: image.OutputConfig{Format: "jpg", Size: "1K", Count: 3},
	}
	genCfg := toGenerateImagesConfig(req, ImagenOptions{AddWatermark: &wmFalse})
	if genCfg.AddWatermark {
		t.Errorf("expected genCfg.AddWatermark = false")
	}
	if genCfg.OutputMIMEType != "image/jpeg" || genCfg.ImageSize != "1K" || genCfg.NumberOfImages != 3 {
		t.Errorf("unexpected genCfg: %+v", genCfg)
	}

	editCfg := toEditImageConfig(req, ImagenOptions{AddWatermark: &wmFalse, EditMode: genai.EditModeInpaintRemoval})
	if editCfg.AddWatermark == nil || *editCfg.AddWatermark {
		t.Errorf("expected editCfg.AddWatermark = &false, got %v", editCfg.AddWatermark)
	}
	if editCfg.EditMode != genai.EditModeInpaintRemoval || editCfg.NumberOfImages != 3 {
		t.Errorf("unexpected editCfg: %+v", editCfg)
	}
}
