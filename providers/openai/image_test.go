package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/image"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

type testStreamWriter struct {
	events []stream.Event
}

func (w *testStreamWriter) Write(_ context.Context, data any) error {
	if ev, ok := data.(stream.Event); ok {
		w.events = append(w.events, ev)
	}
	return nil
}

func TestImageInterfaceCompliance(t *testing.T) {
	p := &Provider{}
	var _ image.Provider = p
	var _ image.Extension = ImageOptions{}
	var _ image.Extension = (*ImageOptions)(nil)
}

func TestNormalizeImageOutputFormat(t *testing.T) {
	cases := map[string]string{
		"":              "",
		"png":           "png",
		"PNG":           "png",
		"image/png":     "png",
		"jpeg":          "jpeg",
		"jpg":           "jpeg",
		"image/jpeg":    "jpeg",
		"image/jpg":     "jpeg",
		"webp":          "webp",
		"image/webp":    "webp",
		"gif":           "gif",
		"image/gif":     "gif",
		"svg":           "svg",
		"image/svg+xml": "svg",
	}
	for in, want := range cases {
		if got := normalizeImageOutputFormat(in); got != want {
			t.Errorf("normalizeImageOutputFormat(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestProvider_GenerateImages_GenerateRoundTrip(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	otel.SetTracerProvider(tp)
	tracer := tp.Tracer("test")

	pngBytes := []byte("\x89PNG\r\n\x1a\nfake-webp-payload")
	b64 := base64.StdEncoding.EncodeToString(pngBytes)

	var captured map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		if !strings.HasSuffix(r.URL.Path, "/images/generations") {
			t.Errorf("expected /images/generations, got %s", r.URL.Path)
		}

		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("failed to read body: %v", err)
		}
		if err := json.Unmarshal(body, &captured); err != nil {
			t.Fatalf("failed to unmarshal body: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created":       1710000000,
			"model":         "gpt-image-2-2026-04-21",
			"background":    "transparent",
			"output_format": "webp",
			"quality":       "high",
			"size":          "1024x1024",
			"data": []map[string]any{
				{
					"b64_json":       b64,
					"revised_prompt": "A crisp minimalist mountain emblem",
				},
			},
			"usage": map[string]any{
				"input_tokens":  18,
				"output_tokens": 120,
				"total_tokens":  138,
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	compression := 85
	frameCount := 6
	frameDurationMs := 150

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)
	ctx, span := tracer.Start(ctx, "images_generate_test")

	resp, err := p.GenerateImages(ctx, &image.Request{
		Model: "gpt-image-2",
		Input: image.Input{Prompt: "minimalist mountain logo"},
		Output: image.OutputConfig{
			Count:      2,
			Size:       "1024x1024",
			Quality:    "high",
			Format:     "image/webp",
			Background: "transparent",
		},
		Extensions: map[string]image.Extension{
			ImageExtensionID: ImageOptions{
				Compression:      &compression,
				Moderation:       "low",
				Complexity:       "high",
				ResponseFormat:   "b64_json",
				Style:            "vivid",
				SafetyIdentifier: "safety-hash-1",
				FrameCount:       &frameCount,
				FrameDurationMs:  &frameDurationMs,
			},
		},
	})
	span.End()

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Verify outgoing JSON request payload
	wantPayload := map[string]any{
		"model":              "gpt-image-2",
		"prompt":             "minimalist mountain logo",
		"n":                  float64(2),
		"size":               "1024x1024",
		"quality":            "high",
		"output_format":      "webp",
		"background":         "transparent",
		"output_compression": float64(85),
		"moderation":         "low",
		"complexity":         "high",
		"response_format":    "b64_json",
		"style":              "vivid",
		"safety_identifier":  "safety-hash-1",
		"frame_count":        float64(6),
		"frame_duration_ms":  float64(150),
	}
	for k, want := range wantPayload {
		if got, ok := captured[k]; !ok || !reflect.DeepEqual(got, want) {
			t.Errorf("request[%q] = %#v, want %#v", k, got, want)
		}
	}

	// Verify response conversion
	if resp.Model != "gpt-image-2-2026-04-21" {
		t.Errorf("resp.Model = %q, want %q", resp.Model, "gpt-image-2-2026-04-21")
	}
	if len(resp.Images) != 1 {
		t.Fatalf("len(resp.Images) = %d, want 1", len(resp.Images))
	}
	img := resp.Images[0]
	if !reflect.DeepEqual(img.Data, pngBytes) {
		t.Errorf("decoded bytes mismatch: got %v, want %v", img.Data, pngBytes)
	}
	if img.MIMEType != "image/webp" {
		t.Errorf("img.MIMEType = %q, want %q", img.MIMEType, "image/webp")
	}
	if img.RevisedPrompt != "A crisp minimalist mountain emblem" {
		t.Errorf("img.RevisedPrompt = %q", img.RevisedPrompt)
	}

	if resp.Metrics == nil || resp.Metrics.TotalTokens != 138 ||
		resp.Metrics.Tokens.Input != 18 || resp.Metrics.Tokens.Output != 120 {
		t.Errorf("unexpected metrics: %+v", resp.Metrics)
	}

	if resp.Metadata["created"] != int64(1710000000) ||
		resp.Metadata["size"] != "1024x1024" ||
		resp.Metadata["quality"] != "high" ||
		resp.Metadata["background"] != "transparent" ||
		resp.Metadata["output_format"] != "webp" {
		t.Errorf("unexpected metadata: %#v", resp.Metadata)
	}

	// Verify stream event emitted
	if len(sw.events) != 1 || sw.events[0].Name != "on_llm_request" {
		t.Errorf("expected on_llm_request event, got %+v", sw.events)
	}

	// Verify OTel span attribute
	foundAttr := false
	for _, s := range spanRecorder.Ended() {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "openai.api.type" && attr.Value.AsString() == "images.generate" {
				foundAttr = true
			}
		}
	}
	if !foundAttr {
		t.Error("expected span attribute openai.api.type=images.generate")
	}
}

func TestProvider_GenerateImages_URLResponse(t *testing.T) {
	var captured map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &captured)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created": 1710000001,
			"data": []map[string]any{
				{
					"url":            "https://example.com/generated.png",
					"revised_prompt": "Revised prompt",
				},
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	resp, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "dall-e-3",
		Input: image.Input{Prompt: "a sunset over fjords"},
		Extensions: map[string]image.Extension{
			ImageExtensionID: &ImageOptions{
				ResponseFormat: "url",
				Style:          "natural",
			},
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if captured["response_format"] != "url" || captured["style"] != "natural" {
		t.Errorf("unexpected captured params: %#v", captured)
	}
	if resp.Model != "dall-e-3" {
		t.Errorf("expected fallback model dall-e-3, got %q", resp.Model)
	}
	if len(resp.Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(resp.Images))
	}
	if resp.Images[0].URL != "https://example.com/generated.png" {
		t.Errorf("unexpected URL: %q", resp.Images[0].URL)
	}
	if len(resp.Images[0].Data) != 0 {
		t.Errorf("expected empty data for URL response, got %d bytes", len(resp.Images[0].Data))
	}
	if resp.Images[0].RevisedPrompt != "Revised prompt" {
		t.Errorf("unexpected revised prompt: %q", resp.Images[0].RevisedPrompt)
	}
	if resp.Metrics != nil {
		t.Errorf("expected nil metrics when usage is absent, got %+v", resp.Metrics)
	}
}

func readMultipartParts(t *testing.T, r *http.Request) (fields map[string][]string, files map[string][]struct {
	Filename    string
	ContentType string
	Data        []byte
}) {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		t.Fatalf("invalid content-type %q: %v", r.Header.Get("Content-Type"), err)
	}
	if !strings.HasPrefix(mediaType, "multipart/") {
		t.Fatalf("expected multipart content-type, got %q", mediaType)
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	fields = make(map[string][]string)
	files = make(map[string][]struct {
		Filename    string
		ContentType string
		Data        []byte
	})
	for {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("failed reading multipart part: %v", err)
		}
		data, err := io.ReadAll(part)
		if err != nil {
			t.Fatalf("failed reading part %q: %v", part.FormName(), err)
		}
		name := part.FormName()
		if part.FileName() != "" {
			files[name] = append(files[name], struct {
				Filename    string
				ContentType string
				Data        []byte
			}{
				Filename:    part.FileName(),
				ContentType: part.Header.Get("Content-Type"),
				Data:        data,
			})
		} else {
			fields[name] = append(fields[name], string(data))
		}
	}
	return fields, files
}

func TestProvider_GenerateImages_EditSingleAndMask(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	otel.SetTracerProvider(tp)
	tracer := tp.Tracer("test")

	srcBytes := []byte("source-png-bytes")
	maskBytes := []byte("mask-png-bytes")
	outBytes := []byte("edited-output-bytes")

	var gotFields map[string][]string
	var gotFiles map[string][]struct {
		Filename    string
		ContentType string
		Data        []byte
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		if !strings.HasSuffix(r.URL.Path, "/images/edits") {
			t.Errorf("expected /images/edits, got %s", r.URL.Path)
		}
		gotFields, gotFiles = readMultipartParts(t, r)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created":       1710000123,
			"output_format": "png",
			"data": []map[string]any{
				{
					"b64_json":             base64.StdEncoding.EncodeToString(outBytes),
					"encrypted_edit_state": "enc_state_out",
				},
			},
			"usage": map[string]any{
				"input_tokens":  30,
				"output_tokens": 50,
				"total_tokens":  80,
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	compression := 90
	ctx, span := tracer.Start(context.Background(), "images_edit_test")
	resp, err := p.GenerateImages(ctx, &image.Request{
		Model: "gpt-image-2",
		Input: image.Input{
			Prompt: "replace the sky with aurora",
			Images: []message.ImageBlock{{Data: srcBytes, MIMEType: "image/jpeg"}},
			Mask:   &message.ImageBlock{Data: maskBytes, MIMEType: "image/png"},
		},
		Output: image.OutputConfig{
			Count:      1,
			Size:       "1024x1536",
			Quality:    "high",
			Format:     "image/png",
			Background: "opaque",
		},
		Extensions: map[string]image.Extension{
			ImageExtensionID: ImageOptions{
				Compression:        &compression,
				Moderation:         "auto",
				InputFidelity:      "high",
				Complexity:         "medium",
				SafetyIdentifier:   "safety-2",
				EncryptedEditState: "enc_state_in",
			},
		},
	})
	span.End()

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	wantFields := map[string]string{
		"model":                "gpt-image-2",
		"prompt":               "replace the sky with aurora",
		"n":                    "1",
		"size":                 "1024x1536",
		"quality":              "high",
		"output_format":        "png",
		"background":           "opaque",
		"output_compression":   "90",
		"moderation":           "auto",
		"input_fidelity":       "high",
		"complexity":           "medium",
		"safety_identifier":    "safety-2",
		"encrypted_edit_state": "enc_state_in",
	}
	for k, want := range wantFields {
		if vals := gotFields[k]; len(vals) != 1 || vals[0] != want {
			t.Errorf("field %q = %v, want [%q]", k, vals, want)
		}
	}
	if len(resp.Images) != 1 || resp.Images[0].Metadata[ImageEncryptedEditStateKey] != "enc_state_out" {
		t.Errorf("expected encrypted_edit_state metadata %q, got %#v", "enc_state_out", resp.Images)
	}

	if imgParts := gotFiles["image"]; len(imgParts) != 1 {
		t.Fatalf("expected 1 image file part, got %d", len(imgParts))
	} else {
		if !reflect.DeepEqual(imgParts[0].Data, srcBytes) {
			t.Errorf("image bytes mismatch")
		}
		if imgParts[0].ContentType != "image/jpeg" {
			t.Errorf("image content-type = %q, want image/jpeg", imgParts[0].ContentType)
		}
		if !strings.HasSuffix(imgParts[0].Filename, ".jpg") {
			t.Errorf("image filename = %q, expected .jpg suffix", imgParts[0].Filename)
		}
	}

	if maskParts := gotFiles["mask"]; len(maskParts) != 1 {
		t.Fatalf("expected 1 mask file part, got %d", len(maskParts))
	} else {
		if !reflect.DeepEqual(maskParts[0].Data, maskBytes) {
			t.Errorf("mask bytes mismatch")
		}
		if maskParts[0].ContentType != "image/png" {
			t.Errorf("mask content-type = %q, want image/png", maskParts[0].ContentType)
		}
	}

	if len(resp.Images) != 1 || !reflect.DeepEqual(resp.Images[0].Data, outBytes) {
		t.Errorf("unexpected response images: %+v", resp.Images)
	}
	if resp.Images[0].MIMEType != "image/png" {
		t.Errorf("expected image/png, got %q", resp.Images[0].MIMEType)
	}

	foundAttr := false
	for _, s := range spanRecorder.Ended() {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "openai.api.type" && attr.Value.AsString() == "images.edit" {
				foundAttr = true
			}
		}
	}
	if !foundAttr {
		t.Error("expected span attribute openai.api.type=images.edit")
	}
}

func TestProvider_GenerateImages_EditMultipleImages(t *testing.T) {
	img1 := []byte("first-image-bytes")
	img2 := []byte("second-image-bytes")

	var gotFileBytes [][]byte
	var gotFileTypes []string

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, files := readMultipartParts(t, r)
		for key, parts := range files {
			if strings.HasPrefix(key, "image") {
				for _, p := range parts {
					gotFileBytes = append(gotFileBytes, p.Data)
					gotFileTypes = append(gotFileTypes, p.ContentType)
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created": 1710000200,
			"data": []map[string]any{
				{"b64_json": base64.StdEncoding.EncodeToString([]byte("combined"))},
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	resp, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "gpt-image-2",
		Input: image.Input{
			Prompt: "combine these two images",
			Images: []message.ImageBlock{
				{Data: img1, MIMEType: "image/png"},
				{Data: img2, MIMEType: "image/webp"},
			},
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(resp.Images) != 1 {
		t.Fatalf("expected 1 output image, got %d", len(resp.Images))
	}
	if len(gotFileBytes) != 2 {
		t.Fatalf("expected 2 uploaded image parts, got %d", len(gotFileBytes))
	}
	if !reflect.DeepEqual(gotFileBytes[0], img1) || !reflect.DeepEqual(gotFileBytes[1], img2) {
		t.Errorf("uploaded image payloads mismatch: %v", gotFileBytes)
	}
	if gotFileTypes[0] != "image/png" || gotFileTypes[1] != "image/webp" {
		t.Errorf("uploaded image content types mismatch: %v", gotFileTypes)
	}
}

func TestProvider_GenerateImages_ValidationErrors(t *testing.T) {
	client := openai.NewClient(option.WithAPIKey("test-key"))
	p := New(&client)
	ctx := context.Background()

	t.Run("nil provider", func(t *testing.T) {
		var nilProv *Provider
		if _, err := nilProv.GenerateImages(ctx, &image.Request{}); err == nil {
			t.Fatal("expected error for nil provider")
		}
	})

	t.Run("nil client", func(t *testing.T) {
		if _, err := (&Provider{}).GenerateImages(ctx, &image.Request{}); err == nil {
			t.Fatal("expected error for nil client")
		}
	})

	t.Run("nil request", func(t *testing.T) {
		if _, err := p.GenerateImages(ctx, nil); err == nil {
			t.Fatal("expected error for nil request")
		}
	})

	t.Run("empty prompt", func(t *testing.T) {
		if _, err := p.GenerateImages(ctx, &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{Prompt: "   "},
		}); err == nil {
			t.Fatal("expected error for empty prompt")
		}
	})

	t.Run("mask without source image", func(t *testing.T) {
		_, err := p.GenerateImages(ctx, &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{
				Prompt: "edit",
				Mask:   &message.ImageBlock{Data: []byte("mask"), MIMEType: "image/png"},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "mask requires at least one source image") {
			t.Fatalf("unexpected error: %v", err)
		}
	})

	t.Run("empty image block", func(t *testing.T) {
		_, err := p.GenerateImages(ctx, &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{
				Prompt: "edit",
				Images: []message.ImageBlock{{}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("url-only image block", func(t *testing.T) {
		_, err := p.GenerateImages(ctx, &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{
				Prompt: "edit",
				Images: []message.ImageBlock{{URL: "https://example.com/a.png"}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("url-only mask block", func(t *testing.T) {
		_, err := p.GenerateImages(ctx, &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{
				Prompt: "edit",
				Images: []message.ImageBlock{{Data: []byte("img"), MIMEType: "image/png"}},
				Mask:   &message.ImageBlock{URL: "https://example.com/mask.png"},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("text-only model profile rejects edit images", func(t *testing.T) {
		p.OverrideProfile("text-only-image-test", profile.Profile{
			ID: "text-only-image-test",
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})
		_, err := p.GenerateImages(ctx, &image.Request{
			Model: "text-only-image-test",
			Input: image.Input{
				Prompt: "edit",
				Images: []message.ImageBlock{{Data: []byte("img"), MIMEType: "image/png"}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})
}

func TestProvider_GenerateImages_DoesNotBlockOutputModalityClientSide(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created": 1710000300,
			"data": []map[string]any{
				{"b64_json": base64.StdEncoding.EncodeToString([]byte("ok"))},
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	// gpt-4o profile only lists ModalityText in Outputs; client-side validation must not reject it.
	resp, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "gpt-4o",
		Input: image.Input{Prompt: "draw a triangle"},
	})
	if err != nil {
		t.Fatalf("expected request not to be blocked client-side, got: %v", err)
	}
	if len(resp.Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(resp.Images))
	}
}

func TestProvider_GenerateImages_APIError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": "Your request was rejected as a result of our safety system.",
				"type":    "invalid_request_error",
				"code":    "content_policy_violation",
				"param":   "prompt",
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
		option.WithMaxRetries(0),
	)
	p := New(&client)

	_, err := p.GenerateImages(context.Background(), &image.Request{
		Model: "gpt-image-2",
		Input: image.Input{Prompt: "bad prompt"},
	})
	if err == nil {
		t.Fatal("expected error")
	}

	if _, ok := errors.AsType[*openai.Error](err); !ok {
		t.Fatalf("expected *openai.Error in chain, got %T: %v", err, err)
	}
	if !strings.Contains(err.Error(), "Your request was rejected as a result of our safety system.") {
		t.Errorf("expected server message in error, got: %v", err)
	}
	if !strings.Contains(err.Error(), "content_policy_violation") {
		t.Errorf("expected error code in error, got: %v", err)
	}
}

func TestProvider_ImageNewModelIntegration(t *testing.T) {
	imgBytes := []byte("\x89PNG\r\n\x1a\nmodel-integration-test")
	var captured map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &captured)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"created":       1710000400,
			"model":         "gpt-image-2",
			"output_format": "png",
			"data": []map[string]any{
				{"b64_json": base64.StdEncoding.EncodeToString(imgBytes)},
			},
			"usage": map[string]any{
				"input_tokens":  10,
				"output_tokens": 40,
				"total_tokens":  50,
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := New(&client)

	model, err := image.NewModel(p, "gpt-image-2", &image.ModelConfig{
		Output: image.OutputConfig{
			Size:   "1024x1024",
			Format: "png",
		},
	})
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}
	if model.Profile() == nil || model.Profile().ID != "gpt-image-2" {
		t.Fatalf("expected gpt-image-2 profile attached, got %+v", model.Profile())
	}

	model = model.WithExtension(ImageOptions{
		Moderation: "low",
	})

	resp, err := model.Invoke(context.Background(), image.Prompt("a ceramic mug"))
	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}

	if captured["model"] != "gpt-image-2" || captured["moderation"] != "low" {
		t.Errorf("unexpected captured request: %#v", captured)
	}
	first := resp.First()
	if first == nil || !reflect.DeepEqual(first.Data, imgBytes) || first.MIMEType != "image/png" {
		t.Fatalf("unexpected first image: %+v", first)
	}
}
