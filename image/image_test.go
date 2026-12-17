package image_test

import (
	"bytes"
	"context"
	"errors"
	"maps"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/image"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/telemetry"
	"github.com/masterkeysrd/loom/tool"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

type mockExtension struct {
	id string
}

func (m mockExtension) ExtensionID() string {
	return m.id
}

type mockLLMExtension struct {
	id string
}

func (m mockLLMExtension) ExtensionID() string {
	return m.id
}

type mockStreamWriter struct {
	events []stream.Event
}

func (w *mockStreamWriter) Write(ctx context.Context, data any) error {
	if evt, ok := data.(stream.Event); ok {
		w.events = append(w.events, evt)
	}
	return nil
}

type mockImageProvider struct {
	name     string
	genFunc  func(ctx context.Context, req *image.Request) (*image.Response, error)
	profiles map[string]profile.Profile
}

func (m *mockImageProvider) Name() string {
	return m.name
}

func (m *mockImageProvider) GenerateImages(ctx context.Context, req *image.Request) (*image.Response, error) {
	if m.genFunc != nil {
		return m.genFunc(ctx, req)
	}
	return &image.Response{
		Model: req.Model,
		Images: []image.Generated{
			{
				Data:     []byte("png-data"),
				MIMEType: "image/png",
			},
		},
	}, nil
}

func (m *mockImageProvider) GetProfile(id string) (profile.Profile, bool) {
	if m.profiles == nil {
		return profile.Profile{}, false
	}
	p, ok := m.profiles[id]
	return p, ok
}

type simpleImageProvider struct {
	name string
}

func (s *simpleImageProvider) Name() string { return s.name }
func (s *simpleImageProvider) GenerateImages(ctx context.Context, req *image.Request) (*image.Response, error) {
	return &image.Response{
		Model: req.Model,
		Images: []image.Generated{
			{Data: []byte("img"), MIMEType: "image/png"},
		},
	}, nil
}

type mockLLMProvider struct {
	name     string
	profiles map[string]profile.Profile
	lastReq  *llm.Request
	handler  func(ctx context.Context, req *llm.Request) (message.Content, *message.TokenMetrics, error)
}

func (m *mockLLMProvider) Name() string {
	if m.name != "" {
		return m.name
	}
	return "mock-llm"
}

func (m *mockLLMProvider) Stream(ctx context.Context, req *llm.Request) (llm.StreamResponse, error) {
	m.lastReq = req
	var content message.Content
	var metrics *message.TokenMetrics
	if m.handler != nil {
		c, met, err := m.handler(ctx, req)
		if err != nil {
			return nil, err
		}
		content = c
		metrics = met
	}
	return func(yield func(message.AssistantChunk, error) bool) {
		yield(message.AssistantChunk{
			Content: content,
			Metrics: metrics,
			Done:    true,
		}, nil)
	}, nil
}

func (m *mockLLMProvider) ListProfiles() []profile.Profile {
	var list []profile.Profile
	for _, p := range m.profiles {
		list = append(list, p)
	}
	return list
}

func (m *mockLLMProvider) GetProfile(id string) (profile.Profile, bool) {
	if m.profiles == nil {
		return profile.Profile{}, false
	}
	p, ok := m.profiles[id]
	return p, ok
}

func (m *mockLLMProvider) SearchProfiles(query string) []profile.Profile { return nil }
func (m *mockLLMProvider) OverrideProfile(id string, p profile.Profile) {
	if m.profiles == nil {
		m.profiles = make(map[string]profile.Profile)
	}
	m.profiles[id] = p
}

func TestPromptHelper(t *testing.T) {
	req := image.Prompt("A watercolor red fox")
	if req == nil {
		t.Fatal("expected non-nil *Request")
	}
	if req.Model != "" || req.Input.Prompt != "A watercolor red fox" || req.Input.NegativePrompt != "" || len(req.Input.Images) != 0 || req.Input.Mask != nil {
		t.Fatalf("unexpected Request from Prompt: %+v", req)
	}
}

func TestResponseHelpersAndDefensiveCopy(t *testing.T) {
	var nilResp *image.Response
	if nilResp.First() != nil {
		t.Error("expected nil First() on nil Response")
	}
	if nilResp.Blocks() != nil {
		t.Error("expected nil Blocks() on nil Response")
	}

	emptyResp := &image.Response{}
	if emptyResp.First() != nil {
		t.Error("expected nil First() on empty Response")
	}
	if emptyResp.Blocks() != nil {
		t.Error("expected nil Blocks() on empty Response")
	}

	orig := []byte("secret-png")
	gen := image.Generated{
		Data:          orig,
		MIMEType:      "image/png",
		URL:           "https://example.com/1.png",
		RevisedPrompt: "A detailed lighthouse",
	}

	blk := gen.Block()
	if !bytes.Equal(blk.Data, []byte("secret-png")) || blk.MIMEType != "image/png" || blk.URL != "https://example.com/1.png" {
		t.Fatalf("unexpected block: %+v", blk)
	}
	blk.Data[0] = 'Z'
	if string(gen.Data) != "secret-png" {
		t.Fatalf("Generated.Data was mutated through Block(): %q", gen.Data)
	}

	resp := &image.Response{
		Images: []image.Generated{
			gen,
			{Data: []byte("second"), MIMEType: "image/webp"},
		},
	}
	if resp.First() == nil || !bytes.Equal(resp.First().Data, []byte("secret-png")) {
		t.Fatalf("unexpected First(): %+v", resp.First())
	}

	blocks := resp.Blocks()
	if len(blocks) != 2 {
		t.Fatalf("expected 2 blocks, got %d", len(blocks))
	}
	for i, b := range blocks {
		if b.Kind() != message.BlockKindImage {
			t.Errorf("block %d has unexpected kind %q", i, b.Kind())
		}
	}
}

func TestModelCreationCloningAndOptions(t *testing.T) {
	t.Run("nil provider or empty name", func(t *testing.T) {
		if _, err := image.NewModel(nil, "gpt-image-1", nil); err == nil {
			t.Fatal("expected error for nil provider")
		}
		if _, err := image.NewModel(&simpleImageProvider{name: "openai"}, "", nil); err == nil {
			t.Fatal("expected error for empty model name")
		}
	})

	t.Run("profile lookup and immutable fluent clones", func(t *testing.T) {
		p := &mockImageProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-image-1": {
					ID:   "gpt-image-1",
					Name: "GPT Image 1",
					Pricing: profile.Pricing{
						Input:  5.0,
						Output: 40.0,
					},
				},
			},
		}

		ext1 := mockExtension{id: "ext-1"}
		initCfg := &image.ModelConfig{
			Output: image.OutputConfig{
				Count: 1,
				Size:  "1024x1024",
			},
			Extensions: map[string]image.Extension{
				ext1.ExtensionID(): ext1,
			},
		}

		m1, err := image.NewModel(p, "gpt-image-1", initCfg)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Mutate initCfg externally to verify defensive cloning
		initCfg.Output.Size = "512x512"
		delete(initCfg.Extensions, "ext-1")
		if m1.Config().Output.Size != "1024x1024" || m1.Config().Extensions["ext-1"] != ext1 {
			t.Fatal("model config mutated externally")
		}

		if m1.Name() != "gpt-image-1" {
			t.Errorf("expected name 'gpt-image-1', got %q", m1.Name())
		}
		if m1.Provider() != p {
			t.Error("provider mismatch")
		}
		if m1.Profile() == nil || m1.Profile().ID != "gpt-image-1" {
			t.Errorf("expected profile lookup to succeed, got %+v", m1.Profile())
		}

		ext2 := mockExtension{id: "ext-2"}
		customProf := &profile.Profile{ID: "custom", Name: "Custom"}
		m2 := m1.WithOutput(image.OutputConfig{
			Count:   2,
			Quality: "high",
			Format:  "webp",
		}).WithExtension(ext2).WithProfile(customProf)

		// m1 remains unchanged
		if m1.Config().Output.Count != 1 || m1.Config().Output.Quality != "" || m1.Config().Extensions["ext-2"] != nil {
			t.Fatalf("m1 was mutated by fluent clones: %+v", m1.Config())
		}
		if m1.Profile().ID != "gpt-image-1" {
			t.Fatalf("m1 profile was mutated: %+v", m1.Profile())
		}
		if m2.Config().Output.Count != 2 || m2.Config().Output.Quality != "high" || m2.Config().Extensions["ext-2"] != ext2 {
			t.Fatalf("unexpected m2 config: %+v", m2.Config())
		}
		if m2.Profile() != customProf {
			t.Fatalf("unexpected m2 profile: %+v", m2.Profile())
		}

		m3 := m2.WithConfig(image.ModelConfig{
			Output: image.OutputConfig{AspectRatio: "16:9"},
		})
		if m3.Config().Output.AspectRatio != "16:9" || m3.Config().Output.Count != 0 || len(m3.Config().Extensions) != 0 {
			t.Fatalf("unexpected m3 config after WithConfig: %+v", m3.Config())
		}
	})

	t.Run("Invoke merges ModelConfig defaults without mutating caller Request and estimates cost", func(t *testing.T) {
		var capturedReq *image.Request
		p := &mockImageProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-image-1": {
					ID:   "gpt-image-1",
					Name: "GPT Image 1",
					Pricing: profile.Pricing{
						Input:  2.0,  // $2 / 1M => 2000 nano-dollars/token
						Output: 10.0, // $10 / 1M => 10000 nano-dollars/token
					},
				},
			},
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				capturedReq = &image.Request{
					Model: req.Model,
					Input: image.Input{
						Prompt:         req.Input.Prompt,
						NegativePrompt: req.Input.NegativePrompt,
						Images:         append([]message.ImageBlock(nil), req.Input.Images...),
					},
					Output:     req.Output,
					Extensions: make(map[string]image.Extension, len(req.Extensions)),
				}
				maps.Copy(capturedReq.Extensions, req.Extensions)
				if req.Input.Mask != nil {
					mc := *req.Input.Mask
					mc.Data = append([]byte(nil), req.Input.Mask.Data...)
					capturedReq.Input.Mask = &mc
				}

				// Mutate effective request inside provider to ensure caller's Request is isolated.
				req.Model = "mutated-model"
				req.Output.Count = 99
				req.Extensions["provider-injected"] = mockExtension{id: "provider-injected"}
				if len(req.Input.Images) > 0 {
					req.Input.Images[0].MIMEType = "mutated/type"
				}
				if req.Input.Mask != nil {
					req.Input.Mask.Data[0] = 'X'
				}

				return &image.Response{
					Model: capturedReq.Model,
					Images: []image.Generated{
						{Data: []byte("img1"), MIMEType: "image/png"},
					},
					Metrics: &message.TokenMetrics{
						TotalTokens: 150,
						Tokens: message.TokenDetails{
							Input:  50,
							Output: 100,
						},
					},
				}, nil
			},
		}

		baseExt := mockExtension{id: "base-ext"}
		sharedDefault := mockExtension{id: "shared-ext"}
		sharedOverride := mockExtension{id: "shared-ext"}
		callExt := mockExtension{id: "call-ext"}

		m, err := image.NewModel(p, "gpt-image-1", &image.ModelConfig{
			Output: image.OutputConfig{
				Count:       2,
				Size:        "1024x1024",
				AspectRatio: "1:1",
				Quality:     "standard",
				Format:      "png",
				Background:  "opaque",
			},
			Extensions: map[string]image.Extension{
				baseExt.ExtensionID():       baseExt,
				sharedDefault.ExtensionID(): sharedDefault,
			},
		})
		if err != nil {
			t.Fatal(err)
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		callerReq := &image.Request{
			Input: image.Input{
				Prompt: "a glowing lantern",
				Images: []message.ImageBlock{{Data: []byte("ref"), MIMEType: "image/png"}},
				Mask:   &message.ImageBlock{Data: []byte("mask"), MIMEType: "image/png"},
			},
			Output: image.OutputConfig{
				Quality: "hd",
				Format:  "webp",
			},
			Extensions: map[string]image.Extension{
				callExt.ExtensionID():        callExt,
				sharedOverride.ExtensionID(): sharedOverride,
			},
		}

		resp, err := m.Invoke(ctx, callerReq)
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		// Non-zero fields merged, zero fields preserved from ModelConfig
		if capturedReq.Model != "gpt-image-1" ||
			capturedReq.Output.Count != 2 ||
			capturedReq.Output.Size != "1024x1024" ||
			capturedReq.Output.AspectRatio != "1:1" ||
			capturedReq.Output.Background != "opaque" ||
			capturedReq.Output.Quality != "hd" ||
			capturedReq.Output.Format != "webp" {
			t.Fatalf("unexpected merged OutputConfig: %+v", capturedReq.Output)
		}
		if capturedReq.Extensions["base-ext"] != baseExt {
			t.Fatalf("expected base-ext from ModelConfig, got %+v", capturedReq.Extensions)
		}
		if capturedReq.Extensions["call-ext"] != callExt {
			t.Fatalf("expected call-ext from Request, got %+v", capturedReq.Extensions)
		}
		if capturedReq.Extensions["shared-ext"] != sharedOverride {
			t.Fatalf("expected req.Extensions to override ModelConfig extension on matching ExtensionID")
		}

		// Verify callerReq and m.Config() were never mutated
		if callerReq.Model != "" ||
			callerReq.Output.Count != 0 ||
			callerReq.Output.Size != "" ||
			callerReq.Output.Quality != "hd" ||
			callerReq.Extensions["base-ext"] != nil ||
			callerReq.Extensions["provider-injected"] != nil ||
			callerReq.Input.Images[0].MIMEType != "image/png" ||
			string(callerReq.Input.Mask.Data) != "mask" {
			t.Fatalf("caller Request was mutated: %+v", callerReq)
		}
		if m.Config().Extensions["call-ext"] != nil || m.Config().Extensions["provider-injected"] != nil {
			t.Fatalf("ModelConfig.Extensions was mutated: %+v", m.Config().Extensions)
		}

		// 50 * 2000 + 100 * 10000 = 100,000 + 1,000,000 = 1,100,000 nano-dollars
		wantCost := message.Cost(1_100_000)
		if resp.Metrics == nil || resp.Metrics.TotalCost != wantCost || !resp.Metrics.Priced {
			t.Fatalf("expected cost %v (priced=true), got %+v", wantCost, resp.Metrics)
		}

		if len(writer.events) != 1 || writer.events[0].Name != "on_image" || writer.events[0].Data != resp {
			t.Fatalf("unexpected stream events: %+v", writer.events)
		}
	})

	t.Run("Invoke defaults empty model, preserves explicit model, and rejects nil request", func(t *testing.T) {
		var capturedModel string
		p := &mockImageProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-image-1": {
					ID:      "gpt-image-1",
					Pricing: profile.Pricing{Output: 1.0},
				},
			},
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				capturedModel = req.Model
				return &image.Response{
					Model:  req.Model,
					Images: []image.Generated{{Data: []byte("ok"), MIMEType: "image/png"}},
					Metrics: &message.TokenMetrics{
						TotalTokens: 10,
						Tokens:      message.TokenDetails{Output: 10},
					},
				}, nil
			},
		}

		m, _ := image.NewModel(p, "gpt-image-1", nil)
		if _, err := m.Invoke(context.Background(), nil); err == nil {
			t.Fatal("expected error for nil request")
		}

		preBuilt := &image.Request{
			Input:  image.Input{Prompt: "sunset"},
			Output: image.OutputConfig{Count: 1},
		}
		resp, err := m.Invoke(context.Background(), preBuilt)
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}
		if capturedModel != "gpt-image-1" {
			t.Fatalf("expected defaulted model name 'gpt-image-1', got %q", capturedModel)
		}
		if preBuilt.Model != "" {
			t.Fatalf("expected caller Request.Model not to be mutated, got %q", preBuilt.Model)
		}
		if resp.Metrics == nil || resp.Metrics.TotalCost != message.Cost(10_000) {
			t.Fatalf("expected cost estimation on Invoke, got %+v", resp.Metrics)
		}

		if _, err := m.Invoke(context.Background(), &image.Request{
			Model: "gpt-image-2",
			Input: image.Input{Prompt: "sunrise"},
		}); err != nil {
			t.Fatalf("Invoke with explicit model failed: %v", err)
		}
		if capturedModel != "gpt-image-2" {
			t.Fatalf("expected explicit model 'gpt-image-2', got %q", capturedModel)
		}
	})
}

func TestMiddlewareExecutionOrder(t *testing.T) {
	p := &simpleImageProvider{name: "test"}
	m, _ := image.NewModel(p, "img-model", nil)

	var order []string
	mw1 := func(next image.Generator) image.Generator {
		return func(ctx context.Context, req *image.Request) (*image.Response, error) {
			order = append(order, "mw1_before")
			resp, err := next(ctx, req)
			order = append(order, "mw1_after")
			return resp, err
		}
	}
	mw2 := func(next image.Generator) image.Generator {
		return func(ctx context.Context, req *image.Request) (*image.Response, error) {
			order = append(order, "mw2_before")
			resp, err := next(ctx, req)
			order = append(order, "mw2_after")
			return resp, err
		}
	}

	m = m.WithMiddleware(mw1, mw2)
	if _, err := m.Invoke(context.Background(), image.Prompt("test")); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	want := []string{"mw1_before", "mw2_before", "mw2_after", "mw1_after"}
	if !reflect.DeepEqual(order, want) {
		t.Fatalf("expected middleware order %v, got %v", want, order)
	}
}

func TestTelemetryMiddleware(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	defer otel.SetTracerProvider(prevTP)

	t.Run("records span attributes and respects content opt-in", func(t *testing.T) {
		p := &mockImageProvider{
			name: "google-genai",
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				return &image.Response{
					Model: req.Model,
					Images: []image.Generated{
						{Data: []byte("img1"), MIMEType: "image/png"},
						{Data: []byte("img2"), MIMEType: "image/png"},
					},
					Metrics: &message.TokenMetrics{
						TotalTokens: 45,
						Tokens: message.TokenDetails{
							Input:  15,
							Output: 30,
						},
					},
				}, nil
			},
		}

		m, _ := image.NewModel(p, "imagen-3", nil)
		in := image.Input{
			Prompt:         "red panda painting",
			NegativePrompt: "lowres",
			Images:         []message.ImageBlock{{Data: []byte("ref"), MIMEType: "image/png"}},
			Mask:           &message.ImageBlock{Data: []byte("mask"), MIMEType: "image/png"},
		}

		// 1. Without content recording
		ctxNoContent := context.WithValue(context.Background(), telemetry.KeyLoomThreadID, "thread-123")
		_, err := m.Invoke(ctxNoContent, &image.Request{
			Input: in,
			Output: image.OutputConfig{
				Count:       2,
				Size:        "1024x1024",
				AspectRatio: "1:1",
				Quality:     "high",
				Format:      "png",
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// 2. With content recording
		ctxWithContent := telemetry.WithContentRecording(context.Background())
		_, err = m.Invoke(ctxWithContent, image.Prompt("secret prompt"))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		spans := spanRecorder.Ended()
		if len(spans) < 2 {
			t.Fatalf("expected at least 2 spans, got %d", len(spans))
		}

		first := spans[len(spans)-2]
		if first.Name() != "generate_images imagen-3" {
			t.Errorf("unexpected span name %q", first.Name())
		}

		attrs := attrMap(first.Attributes())
		checks := map[string]any{
			string(telemetry.KeyGenAIOperation):         string(telemetry.OpGenerateContent),
			string(telemetry.KeyGenAIProvider):          string(telemetry.ProviderGCPGemini),
			string(telemetry.KeyGenAIRequestModel):      "imagen-3",
			string(telemetry.KeyGenAIConversationID):    "thread-123",
			"image.count":                               int64(2),
			"image.size":                                "1024x1024",
			"image.aspect_ratio":                        "1:1",
			"image.quality":                             "high",
			"image.format":                              "png",
			"image.input_image_count":                   int64(1),
			"image.has_mask":                            true,
			"image.output_count":                        int64(2),
			string(telemetry.KeyGenAIUsageInputTokens):  int64(15),
			string(telemetry.KeyGenAIUsageOutputTokens): int64(30),
		}
		for k, want := range checks {
			got, ok := attrs[k]
			if !ok {
				t.Errorf("missing attribute %q", k)
				continue
			}
			if got != want {
				t.Errorf("attribute %q = %v (%T), want %v (%T)", k, got, got, want, want)
			}
		}
		if _, exists := attrs["image.prompt"]; exists {
			t.Errorf("expected image.prompt not to be recorded without content opt-in")
		}

		second := spans[len(spans)-1]
		secondAttrs := attrMap(second.Attributes())
		if secondAttrs["image.prompt"] != "secret prompt" {
			t.Errorf("expected image.prompt to be recorded with content opt-in, got %v", secondAttrs["image.prompt"])
		}
	})

	t.Run("records error on span", func(t *testing.T) {
		beforeCount := len(spanRecorder.Ended())
		expectedErr := errors.New("backend failure")
		p := &mockImageProvider{
			name: "openai",
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				return nil, expectedErr
			},
		}

		m, _ := image.NewModel(p, "gpt-image-1", nil)
		_, err := m.Invoke(context.Background(), image.Prompt("fail"))
		if !errors.Is(err, expectedErr) {
			t.Fatalf("expected error %v, got %v", expectedErr, err)
		}

		spans := spanRecorder.Ended()
		if len(spans) != beforeCount+1 {
			t.Fatalf("expected 1 new span, got %d", len(spans)-beforeCount)
		}
		errSpan := spans[len(spans)-1]
		if errSpan.Status().Code != codes.Error {
			t.Errorf("expected Error span status, got %v", errSpan.Status().Code)
		}
		attrs := attrMap(errSpan.Attributes())
		if _, ok := attrs[string(telemetry.KeyErrorType)]; !ok {
			t.Errorf("expected error.type attribute on failed span")
		}
	})
}

func TestFromLLMAdapter(t *testing.T) {
	t.Run("nil model error", func(t *testing.T) {
		if _, err := image.NewLLMProvider(nil); err == nil {
			t.Fatal("expected error from NewLLMProvider(nil)")
		}
		if _, err := image.FromLLM(nil); err == nil {
			t.Fatal("expected error from FromLLM(nil)")
		}
	})

	t.Run("Gemini-style top-level ImageBlock skipping thought images and preserving profile cost", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "google-genai",
			profiles: map[string]profile.Profile{
				"gemini-2.5-flash-image": {
					ID:   "gemini-2.5-flash-image",
					Name: "Gemini 2.5 Flash Image",
					Pricing: profile.Pricing{
						Input:  0.30, // 300 nano-dollars/token
						Output: 30.0, // 30,000 nano-dollars/token
					},
				},
			},
			handler: func(ctx context.Context, req *llm.Request) (message.Content, *message.TokenMetrics, error) {
				return message.Content{
					&message.TextBlock{Text: "Here is your image."},
					&message.ImageBlock{
						Data:     []byte("interim-sketch"),
						MIMEType: "image/png",
						Extras:   map[string]any{"thought": true},
					},
					&message.ImageBlock{
						Data:     []byte("final-render"),
						MIMEType: "image/png",
					},
				}, &message.TokenMetrics{
					TotalTokens: 110,
					Tokens: message.TokenDetails{
						Input:  10,
						Output: 100,
					},
				}, nil
			},
		}

		llmModel, err := llm.NewModel(lp, "gemini-2.5-flash-image", nil)
		if err != nil {
			t.Fatal(err)
		}
		// Attach a custom profile to verify FromLLM forwards model.Profile()
		customProf := &profile.Profile{
			ID:   "gemini-2.5-flash-image",
			Name: "Custom Flash Image",
			Pricing: profile.Pricing{
				Input:  1.0,  // 1000 nano/tok
				Output: 20.0, // 20000 nano/tok
			},
		}
		llmModel = llmModel.WithProfile(customProf)

		imgModel, err := image.FromLLM(llmModel)
		if err != nil {
			t.Fatalf("FromLLM failed: %v", err)
		}

		resp, err := imgModel.Invoke(context.Background(), image.Prompt("a neon fox"))
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if resp.Model != "gemini-2.5-flash-image" {
			t.Errorf("expected model 'gemini-2.5-flash-image', got %q", resp.Model)
		}
		if len(resp.Images) != 1 {
			t.Fatalf("expected 1 final image (thought skipped), got %d", len(resp.Images))
		}
		if !bytes.Equal(resp.Images[0].Data, []byte("final-render")) {
			t.Errorf("unexpected image data: %q", resp.Images[0].Data)
		}
		// Verify custom profile cost: 10*1000 + 100*20000 = 2,010,000
		if resp.Metrics == nil || resp.Metrics.TotalCost != message.Cost(2_010_000) || !resp.Metrics.Priced {
			t.Fatalf("expected preserved profile cost 2010000, got %+v", resp.Metrics)
		}
	})

	t.Run("OpenAI-style ServerToolResult with revised_prompt", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "openai",
			handler: func(ctx context.Context, req *llm.Request) (message.Content, *message.TokenMetrics, error) {
				return message.Content{
					&message.ServerToolCall{ID: "ig_1", Name: "image_generation"},
					&message.ServerToolResult{
						ToolCallID: "ig_1",
						Name:       "image_generation",
						Content: message.Content{
							&message.ImageBlock{
								Data:     []byte("openai-png"),
								MIMEType: "image/png",
								Extras:   map[string]any{"response_id": "resp_1"},
							},
						},
						Output: map[string]any{
							"status":         "completed",
							"revised_prompt": "A cinematic red fox under neon rain",
						},
					},
				}, &message.TokenMetrics{TotalTokens: 50, Tokens: message.TokenDetails{Input: 20, Output: 30}}, nil
			},
		}

		llmModel, _ := llm.NewModel(lp, "gpt-5", nil)
		imgModel, err := image.FromLLM(llmModel)
		if err != nil {
			t.Fatal(err)
		}

		resp, err := imgModel.Invoke(context.Background(), image.Prompt("a neon fox"))
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if len(resp.Images) != 1 {
			t.Fatalf("expected 1 image, got %d", len(resp.Images))
		}
		got := resp.Images[0]
		if !bytes.Equal(got.Data, []byte("openai-png")) {
			t.Errorf("unexpected image data: %q", got.Data)
		}
		if got.RevisedPrompt != "A cinematic red fox under neon rain" {
			t.Errorf("expected revised_prompt, got %q", got.RevisedPrompt)
		}
		if got.Metadata["response_id"] != "resp_1" {
			t.Errorf("expected metadata response_id=resp_1, got %+v", got.Metadata)
		}
	})

	t.Run("editing with reference Images, Mask, NegativePrompt, and llm.Extension", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "google-genai",
			handler: func(ctx context.Context, req *llm.Request) (message.Content, *message.TokenMetrics, error) {
				return message.Content{
					&message.ImageBlock{Data: []byte("edited-img"), MIMEType: "image/png"},
				}, nil, nil
			},
		}

		llmModel, _ := llm.NewModel(lp, "gemini-2.5-flash-image", nil)
		imgModel, err := image.FromLLM(llmModel)
		if err != nil {
			t.Fatal(err)
		}

		in := image.Input{
			Prompt:         "replace the sky with aurora borealis",
			NegativePrompt: "clouds, fog",
			Images: []message.ImageBlock{
				{Data: []byte("src-1"), MIMEType: "image/png"},
				{URL: "https://example.com/src-2.jpg", MIMEType: "image/jpeg"},
			},
			Mask: &message.ImageBlock{Data: []byte("mask-png"), MIMEType: "image/png"},
		}

		llmExt := mockLLMExtension{id: "google-genai.image_generation"}
		resp, err := imgModel.Invoke(context.Background(), &image.Request{
			Input: in,
			Extensions: map[string]image.Extension{
				llmExt.ExtensionID(): llmExt,
			},
		})
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}
		if len(resp.Images) != 1 || !bytes.Equal(resp.Images[0].Data, []byte("edited-img")) {
			t.Fatalf("unexpected response: %+v", resp)
		}

		if lp.lastReq == nil || len(lp.lastReq.Messages) != 1 {
			t.Fatalf("expected 1 user message, got %+v", lp.lastReq)
		}
		userMsg, ok := lp.lastReq.Messages[0].(*message.User)
		if !ok {
			t.Fatalf("expected *message.User, got %T", lp.lastReq.Messages[0])
		}
		// Expect: 1 text block + 2 reference image blocks + 1 mask image block = 4 blocks
		if len(userMsg.Content) != 4 {
			t.Fatalf("expected 4 content blocks, got %d", len(userMsg.Content))
		}
		txt, ok := userMsg.Content[0].(*message.TextBlock)
		if !ok || !strings.Contains(txt.Text, "replace the sky with aurora borealis") || !strings.Contains(txt.Text, "clouds, fog") {
			t.Fatalf("unexpected prompt text block: %+v", userMsg.Content[0])
		}
		img0, ok := userMsg.Content[1].(*message.ImageBlock)
		if !ok || !bytes.Equal(img0.Data, []byte("src-1")) {
			t.Fatalf("unexpected ref image 0: %+v", userMsg.Content[1])
		}
		img1, ok := userMsg.Content[2].(*message.ImageBlock)
		if !ok || img1.URL != "https://example.com/src-2.jpg" {
			t.Fatalf("unexpected ref image 1: %+v", userMsg.Content[2])
		}
		maskBlk, ok := userMsg.Content[3].(*message.ImageBlock)
		if !ok || !bytes.Equal(maskBlk.Data, []byte("mask-png")) {
			t.Fatalf("unexpected mask block: %+v", userMsg.Content[3])
		}
		if lp.lastReq.Extensions["google-genai.image_generation"] != llmExt {
			t.Errorf("expected llm.Extension to be forwarded")
		}
	})

	t.Run("OpenAI failed ServerToolResult returns error when no images", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "openai",
			handler: func(ctx context.Context, req *llm.Request) (message.Content, *message.TokenMetrics, error) {
				return message.Content{
					&message.ServerToolResult{
						ToolCallID: "ig_fail",
						Name:       "image_generation",
						IsError:    true,
						Output: map[string]any{
							"status": "failed",
							"error": map[string]any{
								"code":    "moderation_blocked",
								"message": "Safety policy violation",
							},
						},
					},
				}, nil, nil
			},
		}

		llmModel, _ := llm.NewModel(lp, "gpt-5", nil)
		imgModel, _ := image.FromLLM(llmModel)
		_, err := imgModel.Invoke(context.Background(), image.Prompt("bad prompt"))
		if err == nil || !strings.Contains(err.Error(), "Safety policy violation") {
			t.Fatalf("expected safety error, got %v", err)
		}
	})
}

func TestAsTool(t *testing.T) {
	t.Run("nil model error", func(t *testing.T) {
		var m *image.Model
		if _, err := m.AsTool(); err == nil {
			t.Fatal("expected error when calling AsTool on nil model")
		}
	})

	t.Run("executes generation and returns image blocks and revised prompt", func(t *testing.T) {
		var capturedReq *image.Request
		p := &mockImageProvider{
			name: "openai",
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				capturedReq = req
				return &image.Response{
					Model: req.Model,
					Images: []image.Generated{
						{
							Data:          []byte("generated-png"),
							MIMEType:      "image/png",
							RevisedPrompt: "A photorealistic golden retriever in a park",
						},
					},
				}, nil
			},
		}

		m, _ := image.NewModel(p, "gpt-image-1", nil)
		imgTool, err := m.AsTool()
		if err != nil {
			t.Fatalf("AsTool failed: %v", err)
		}
		if imgTool.Definition.Name != "generate_image" ||
			imgTool.Definition.Title != "Image Generator" ||
			imgTool.Definition.Description != "Generate images from a text prompt." {
			t.Fatalf("unexpected default tool definition: %+v", imgTool.Definition)
		}

		c := tool.NewContainer(imgTool)
		toolMsg, err := c.Call(context.Background(), &message.ToolCall{
			ID:   "call_1",
			Name: "generate_image",
			Args: map[string]any{
				"prompt":       "golden retriever",
				"count":        1,
				"size":         "1024x1024",
				"aspect_ratio": "1:1",
				"quality":      "high",
				"format":       "png",
			},
		})
		if err != nil {
			t.Fatalf("tool Call failed: %v", err)
		}

		if capturedReq.Input.Prompt != "golden retriever" ||
			capturedReq.Output.Count != 1 ||
			capturedReq.Output.Size != "1024x1024" ||
			capturedReq.Output.AspectRatio != "1:1" ||
			capturedReq.Output.Quality != "high" ||
			capturedReq.Output.Format != "png" {
			t.Fatalf("unexpected forwarded request: %+v", capturedReq)
		}

		if len(toolMsg.Content) != 2 {
			t.Fatalf("expected 2 content blocks (image + revised prompt text), got %d", len(toolMsg.Content))
		}
		imgBlk, ok := toolMsg.Content[0].(*message.ImageBlock)
		if !ok || !bytes.Equal(imgBlk.Data, []byte("generated-png")) || imgBlk.MIMEType != "image/png" {
			t.Fatalf("unexpected image block: %+v", toolMsg.Content[0])
		}
		txtBlk, ok := toolMsg.Content[1].(*message.TextBlock)
		if !ok || !strings.Contains(txtBlk.Text, "A photorealistic golden retriever in a park") {
			t.Fatalf("unexpected revised prompt text block: %+v", toolMsg.Content[1])
		}
	})

	t.Run("custom ToolConfig, validation error, and provider error", func(t *testing.T) {
		expectedErr := errors.New("quota exceeded")
		p := &mockImageProvider{
			name: "openai",
			genFunc: func(ctx context.Context, req *image.Request) (*image.Response, error) {
				return nil, expectedErr
			},
		}

		m, _ := image.NewModel(p, "gpt-image-1", nil)
		imgTool, err := m.AsTool(image.ToolConfig{
			Name:        "draw_art",
			Title:       "Art Drawer",
			Description: "Draws custom artwork.",
			ToolOptions: []tool.Option{
				tool.WithAnnotation(tool.Annotation{IsOpenWorld: true}),
			},
		})
		if err != nil {
			t.Fatalf("AsTool failed: %v", err)
		}
		if imgTool.Definition.Name != "draw_art" || !imgTool.Annotation.IsOpenWorld {
			t.Fatalf("unexpected custom tool definition/annotation: %+v", imgTool.Definition)
		}

		c := tool.NewContainer(imgTool)
		_, err = c.Call(context.Background(), &message.ToolCall{
			ID:   "call_empty",
			Name: "draw_art",
			Args: map[string]any{"prompt": "   "},
		})
		if !errors.Is(err, tool.ErrInvalidInput) {
			t.Fatalf("expected tool.ErrInvalidInput for blank prompt, got %v", err)
		}

		_, err = c.Call(context.Background(), &message.ToolCall{
			ID:   "call_err",
			Name: "draw_art",
			Args: map[string]any{"prompt": "valid prompt"},
		})
		if !errors.Is(err, expectedErr) {
			t.Fatalf("expected provider error %v, got %v", expectedErr, err)
		}
	})
}

func attrMap(attrs []attribute.KeyValue) map[string]any {
	m := make(map[string]any, len(attrs))
	for _, a := range attrs {
		m[string(a.Key)] = a.Value.AsInterface()
	}
	return m
}
