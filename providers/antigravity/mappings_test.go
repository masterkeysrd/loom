package loomantigravity

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
	"github.com/masterkeysrd/loom/tool"
)

func TestToFunctionResponsePart_StructuredContent(t *testing.T) {
	for _, tc := range []struct {
		name    string
		result  any
		isError bool
		want    string
	}{
		{"string", "sunny", false, `{"output":"sunny"}`},
		{"string error", "unavailable", true, `{"error":"unavailable"}`},
		{"object", map[string]any{"temperature": 21}, false, `{"temperature":21}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			part, err := toFunctionResponsePart(&message.Tool{Name: "weather", StructuredContent: tc.result, IsError: tc.isError}, "")
			if err != nil {
				t.Fatal(err)
			}
			wire, err := json.Marshal(part.FunctionResponse.Response)
			if err != nil {
				t.Fatal(err)
			}
			if string(wire) != tc.want {
				t.Errorf("serialized response = %s, want %s", wire, tc.want)
			}
		})
	}
}

func TestToGenerateContentRequest_RejectsMediaInSystemAndToolAndAssistant(t *testing.T) {
	mediaBlocks := []struct {
		name  string
		block message.Block
	}{
		{"image", &message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"}},
		{"audio", &message.AudioBlock{Data: []byte{1, 2, 3}, MIMEType: "audio/mp3"}},
		{"video", &message.VideoBlock{Data: []byte{1, 2, 3}, MIMEType: "video/mp4"}},
		{"document", &message.DocumentBlock{Data: []byte("%PDF"), MIMEType: "application/pdf"}},
	}

	for _, mb := range mediaBlocks {
		t.Run("system_"+mb.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-pro",
				Messages: []message.Message{
					&message.System{Content: message.Content{
						&message.TextBlock{Text: "Be concise."},
						mb.block,
					}},
					message.NewUserText("hi"),
				},
			}
			_, err := toGenerateContentRequest(req)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for system %s, got: %v", mb.name, err)
			}
		})

		if mb.name != "image" && mb.name != "audio" {
			t.Run("assistant_"+mb.name, func(t *testing.T) {
				req := &llm.Request{
					Model: "gemini-2.5-pro",
					Messages: []message.Message{
						message.NewUserText("hi"),
						&message.Assistant{Content: message.Content{mb.block}},
					},
				}
				_, err := toGenerateContentRequest(req)
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality for assistant %s, got: %v", mb.name, err)
				}
			})
		}

		t.Run("tool_"+mb.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-pro",
				Messages: []message.Message{
					message.NewUserText("hi"),
					&message.Tool{
						ToolCallID: "call-1",
						Name:       "read_file",
						Content: message.Content{
							&message.TextBlock{Text: "ok"},
							mb.block,
						},
					},
				},
			}
			wire, err := toGenerateContentRequest(req)
			if err != nil {
				t.Fatalf("expected tool %s result to be sent as a function response part, got: %v", mb.name, err)
			}
			var fr *sdk.FunctionResponse
			for _, c := range wire.Contents {
				for _, p := range c.Parts {
					if p.FunctionResponse != nil {
						fr = p.FunctionResponse
					}
				}
			}
			if fr == nil || len(fr.Parts) != 1 || (fr.Parts[0].InlineData == nil && fr.Parts[0].FileData == nil) {
				t.Fatalf("expected one media part in the function response, got %+v", fr)
			}
			if fr.Response["output"] != "ok" {
				t.Errorf("text output = %v, want ok", fr.Response["output"])
			}

			req.Model = "claude-sonnet-4-6"
			if _, err := toGenerateContentRequest(req); !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for Claude tool %s, got: %v", mb.name, err)
			}
		})
	}

	// Non-media unsupported blocks in System and Tool must also error (not silently drop).
	if _, err := toGenerateContentRequest(&llm.Request{
		Model: "gemini-2.5-pro",
		Messages: []message.Message{
			&message.System{Content: message.Content{&message.ToolCall{ID: "1", Name: "fn"}}},
		},
	}); err == nil {
		t.Fatal("expected error for ToolCall in System message")
	}

	if _, err := toGenerateContentRequest(&llm.Request{
		Model: "gemini-2.5-pro",
		Messages: []message.Message{
			&message.Tool{
				ToolCallID: "call-1",
				Name:       "fn",
				Content:    message.Content{&message.ToolCall{ID: "2", Name: "fn2"}},
			},
		},
	}); err == nil {
		t.Fatal("expected error for ToolCall in Tool message")
	}

	// Claude models reject ImageBlock and AudioBlock in assistant messages.
	for _, tc := range []struct {
		name  string
		block message.Block
	}{
		{"image", &message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"}},
		{"audio", &message.AudioBlock{Data: []byte{1, 2, 3}, MIMEType: "audio/mp3"}},
	} {
		t.Run("claude_assistant_"+tc.name, func(t *testing.T) {
			_, err := toGenerateContentRequest(&llm.Request{
				Model: "claude-sonnet-4-5",
				Messages: []message.Message{
					message.NewUserText("hi"),
					&message.Assistant{Content: message.Content{tc.block}},
				},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for claude assistant %s, got: %v", tc.name, err)
			}
		})
	}

	// Gemini rejects empty/nil ImageBlock and AudioBlock in assistant messages.
	for _, tc := range []struct {
		name  string
		block message.Block
	}{
		{"empty_image", &message.ImageBlock{MIMEType: "image/png"}},
		{"nil_image", (*message.ImageBlock)(nil)},
		{"empty_audio", &message.AudioBlock{MIMEType: "audio/pcm"}},
		{"nil_audio", (*message.AudioBlock)(nil)},
	} {
		t.Run("gemini_assistant_"+tc.name, func(t *testing.T) {
			_, err := toGenerateContentRequest(&llm.Request{
				Model: "gemini-2.5-pro",
				Messages: []message.Message{
					message.NewUserText("hi"),
					&message.Assistant{Content: message.Content{tc.block}},
				},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for %s, got: %v", tc.name, err)
			}
		})
	}
}

func TestToGenerateContentRequest_UserMediaEmptyAndValid(t *testing.T) {
	emptyCases := []struct {
		name  string
		block message.Block
	}{
		{"empty_image", &message.ImageBlock{MIMEType: "image/png"}},
		{"empty_audio", &message.AudioBlock{MIMEType: "audio/wav"}},
		{"empty_video", &message.VideoBlock{MIMEType: "video/mp4"}},
		{"empty_document", &message.DocumentBlock{MIMEType: "application/pdf"}},
		{"nil_image", (*message.ImageBlock)(nil)},
		{"nil_audio", (*message.AudioBlock)(nil)},
		{"nil_video", (*message.VideoBlock)(nil)},
		{"nil_document", (*message.DocumentBlock)(nil)},
	}

	for _, tc := range emptyCases {
		t.Run(tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-pro",
				Messages: []message.Message{
					message.NewUser(tc.block),
				},
			}
			_, err := toGenerateContentRequest(req)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for %s, got: %v", tc.name, err)
			}
		})
	}

	// Valid inline Data and URL FileData pass through.
	req := &llm.Request{
		Model: "gemini-2.5-pro",
		Messages: []message.Message{
			message.NewUser(
				&message.TextBlock{Text: "inspect these"},
				&message.ImageBlock{Data: []byte("png-bytes"), MIMEType: "image/png"},
				&message.AudioBlock{URL: "gs://bucket/audio.mp3", MIMEType: "audio/mp3"},
				&message.VideoBlock{URL: "https://example.com/clip.mp4", MIMEType: "video/mp4"},
				&message.DocumentBlock{Data: []byte("%PDF-1.4"), MIMEType: "application/pdf"},
			),
		},
	}
	wire, err := toGenerateContentRequest(req)
	if err != nil {
		t.Fatalf("expected valid multimodal request to succeed, got: %v", err)
	}
	if len(wire.Contents) != 1 || len(wire.Contents[0].Parts) != 5 {
		t.Fatalf("expected 5 parts in user turn, got %+v", wire.Contents)
	}
	if wire.Contents[0].Parts[1].InlineData == nil || wire.Contents[0].Parts[2].FileData == nil ||
		wire.Contents[0].Parts[3].FileData == nil || wire.Contents[0].Parts[4].InlineData == nil {
		t.Fatalf("unexpected media part mapping: %+v", wire.Contents[0].Parts)
	}
}

func TestToCountTokensRequest_RejectsMediaInSystemAndTool(t *testing.T) {
	_, err := ToCountTokensRequest(message.MessageList{
		&message.System{Content: message.Content{&message.ImageBlock{Data: []byte{1}, MIMEType: "image/png"}}},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality in ToCountTokensRequest system, got: %v", err)
	}

	_, err = ToCountTokensRequest(message.MessageList{
		&message.Tool{ToolCallID: "1", Name: "t", Content: message.Content{&message.DocumentBlock{URL: "https://example.com/a.pdf"}}},
	})
	if err != nil {
		t.Fatalf("expected a tool result with a document to be counted, got: %v", err)
	}

	_, err = ToCountTokensRequest(message.MessageList{
		&message.Tool{ToolCallID: "1", Name: "t", Content: message.Content{&message.VideoBlock{URL: "https://example.com/a.mp4"}}},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for a tool result video without a MIME type, got: %v", err)
	}
}

func TestToGenerateContentRequest_ZeroArgToolCallSerializesEmptyArgs(t *testing.T) {
	for _, tc := range []struct {
		name string
		args map[string]any
	}{
		{"nil args", nil},
		{"empty args", map[string]any{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "claude-sonnet-4-5",
				Messages: []message.Message{
					message.NewUserText("plan"),
					&message.Assistant{Content: message.Content{
						&message.ToolCall{ID: "call-1", Name: "enter_plan_mode", Args: tc.args},
					}},
				},
			}
			wire, err := toGenerateContentRequest(req)
			if err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(wire.Contents[1].Parts[0])
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(data), `"args":{}`) {
				t.Errorf("zero-arg function call wire JSON = %s, want \"args\":{}", data)
			}
		})
	}
}

func TestToGenerateContentRequest_PreservesAssistantThinkingBlock(t *testing.T) {
	req := &llm.Request{
		Model: "gemini-2.5-pro",
		Messages: []message.Message{
			message.NewUserText("solve 2+2"),
			&message.Assistant{
				Content: message.Content{
					&message.ThinkingBlock{
						Thinking: "2+2 is 4",
						Extras:   map[string]any{ThoughtSignatureKey: "sig-thought"},
					},
					&message.TextBlock{Text: "4"},
				},
			},
			message.NewUserText("thanks"),
		},
	}

	wire, err := toGenerateContentRequest(req)
	if err != nil {
		t.Fatalf("expected ThinkingBlock in assistant history to be preserved, got: %v", err)
	}
	if len(wire.Contents) != 3 || len(wire.Contents[1].Parts) != 2 {
		t.Fatalf("unexpected contents: %+v", wire.Contents)
	}
	if !wire.Contents[1].Parts[0].Thought || wire.Contents[1].Parts[0].ThoughtSignature != "sig-thought" {
		t.Errorf("expected Thought=true and ThoughtSignature='sig-thought', got %+v", wire.Contents[1].Parts[0])
	}
}

func TestValidateModalityAndCapability_StreamProfileAndWireChecks(t *testing.T) {
	var fetchModelsCalls atomic.Int32
	var streamCalls atomic.Int32

	httpClient := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			rec := httptest.NewRecorder()
			switch req.URL.Path {
			case "/v1internal:loadCodeAssist":
				rec.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(rec).Encode(map[string]any{
					"cloudaicompanionProject": "test-proj",
				})
			case "/v1internal:fetchAvailableModels":
				fetchModelsCalls.Add(1)
				rec.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(rec).Encode(map[string]any{
					"models": map[string]any{
						"gemini-3.8-flash-tiered": map[string]any{
							"displayName":      "Gemini 3.8 Flash",
							"maxTokens":        1048576,
							"maxOutputTokens":  65536,
							"supportsImages":   true,
							"supportsVideo":    false,
							"supportsThinking": true,
						},
					},
				})
			case "/v1internal:streamGenerateContent":
				streamCalls.Add(1)
				rec.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(rec, "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}}\n\n")
			default:
				http.NotFound(rec, req)
			}
			return rec.Result(), nil
		}),
	}

	// 1. Cold cache: no override / no SyncProfiles -> must NOT call fetchAvailableModels for profile validation.
	// Unlisted model with valid wire image + tools passes through.
	pCold, err := New(auth.StaticTokenSource("tok"), WithConfig(Config{
		BaseURL:    "https://antigravity.test",
		HTTPClient: httpClient,
		// Custom resolver avoids ensureAvailableModels network dependency checks.
		Resolver: func(model string, req sdk.GenerateContentRequest, _ map[string]bool) (string, sdk.GenerateContentRequest) {
			return model, req
		},
	}))
	if err != nil {
		t.Fatalf("NewProvider failed: %v", err)
	}

	// Simulate already-populated availableModels so ensureAvailableModels doesn't fetch either,
	// verifying Stream profile validation itself never fetches on cold p.cached.
	pCold.recordAvailableModels([]sdk.AvailableModel{{ID: "unlisted-model"}}, "tok")

	stream, err := pCold.Stream(context.Background(), &llm.Request{
		Model: "unlisted-model",
		Messages: []message.Message{
			message.NewUser(&message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"}),
		},
		Tools: []tool.Definition{{Name: "ping"}},
	})
	if err != nil {
		t.Fatalf("expected cold/unlisted model with valid wire media to pass through, got: %v", err)
	}
	for _, err := range stream {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
	}
	if fetchModelsCalls.Load() != 0 {
		t.Fatalf("expected 0 fetchAvailableModels calls on cold profile cache, got %d", fetchModelsCalls.Load())
	}
	if streamCalls.Load() != 1 {
		t.Fatalf("expected 1 stream call, got %d", streamCalls.Load())
	}

	// 2. OverrideProfile: text-only and no-tool profile rejects image & tools before HTTP call.
	pCold.OverrideProfile("text-only-no-tools", profile.Profile{
		ID: "text-only-no-tools",
		Capabilities: profile.Capabilities{
			Completion: true,
			ToolCall:   false,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})

	_, err = pCold.Stream(context.Background(), &llm.Request{
		Model: "text-only-no-tools",
		Messages: []message.Message{
			message.NewUser(&message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"}),
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for text-only override, got: %v", err)
	}

	_, err = pCold.Stream(context.Background(), &llm.Request{
		Model:    "text-only-no-tools",
		Messages: []message.Message{message.NewUserText("hello")},
		Tools:    []tool.Definition{{Name: "get_weather"}},
	})
	if !errors.Is(err, profile.ErrUnsupportedCapability) {
		t.Fatalf("expected ErrUnsupportedCapability for ToolCall=false override, got: %v", err)
	}

	// Embedding-only override rejects Stream completion.
	pCold.OverrideProfile("embed-only", profile.Profile{
		ID: "embed-only",
		Capabilities: profile.Capabilities{
			Completion: false,
			Embedding:  true,
		},
	})
	_, err = pCold.Stream(context.Background(), &llm.Request{
		Model:    "embed-only",
		Messages: []message.Message{message.NewUserText("hello")},
	})
	if !errors.Is(err, profile.ErrUnsupportedCapability) {
		t.Fatalf("expected ErrUnsupportedCapability for non-completion override, got: %v", err)
	}

	// Minimal empty override (no declared modalities/capabilities) passes through cleanly.
	pCold.OverrideProfile("minimal-override", profile.Profile{
		ID:   "minimal-override",
		Name: "Minimal",
	})
	streamMin, err := pCold.Stream(context.Background(), &llm.Request{
		Model:    "minimal-override",
		Messages: []message.Message{message.NewUserText("hello")},
	})
	if err != nil {
		t.Fatalf("expected minimal override to pass through, got: %v", err)
	}
	for _, err := range streamMin {
		if err != nil {
			t.Fatalf("streamMin error: %v", err)
		}
	}

	if streamCalls.Load() != 2 {
		t.Fatalf("expected failed profile checks not to reach streamGenerateContent (got %d calls)", streamCalls.Load())
	}

	// 3. Discovered profiles via SyncProfiles + Alias resolution:
	//    gemini-3.8-flash supports images (true) but NOT video (false).
	pSynced, err := New(auth.StaticTokenSource("tok"), WithConfig(Config{
		BaseURL:    "https://antigravity.test",
		HTTPClient: httpClient,
		Aliases: map[string]string{
			"fast": "gemini-3.8-flash-low",
		},
	}))
	if err != nil {
		t.Fatalf("NewProvider synced failed: %v", err)
	}
	if err := pSynced.SyncProfiles(context.Background()); err != nil {
		t.Fatalf("SyncProfiles failed: %v", err)
	}

	// Image allowed on gemini-3.8-flash (and via alias "fast")
	streamImg, err := pSynced.Stream(context.Background(), &llm.Request{
		Model: "fast",
		Messages: []message.Message{
			message.NewUser(&message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"}),
		},
	})
	if err != nil {
		t.Fatalf("expected image on synced model via alias to succeed, got: %v", err)
	}
	for _, err := range streamImg {
		if err != nil {
			t.Fatalf("streamImg error: %v", err)
		}
	}

	// Video rejected on gemini-3.8-flash (and via alias "fast")
	_, err = pSynced.Stream(context.Background(), &llm.Request{
		Model: "fast",
		Messages: []message.Message{
			message.NewUser(&message.VideoBlock{Data: []byte{1, 2, 3}, MIMEType: "video/mp4"}),
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for video on synced image-only model, got: %v", err)
	}

	// Unknown model after SyncProfiles still skips profile check and passes valid wire video through.
	streamUnlisted, err := pSynced.Stream(context.Background(), &llm.Request{
		Model: "brand-new-unlisted-model",
		Messages: []message.Message{
			message.NewUser(&message.VideoBlock{URL: "gs://bucket/video.mp4", MIMEType: "video/mp4"}),
		},
	})
	if err != nil {
		t.Fatalf("expected unlisted model to bypass profile check and pass wire video, got: %v", err)
	}
	for _, err := range streamUnlisted {
		if err != nil {
			t.Fatalf("streamUnlisted error: %v", err)
		}
	}

	// Wire-level rejection in Stream also wraps profile.ErrUnsupportedModality.
	_, err = pSynced.Stream(context.Background(), &llm.Request{
		Model: "brand-new-unlisted-model",
		Messages: []message.Message{
			&message.System{Content: message.Content{&message.ImageBlock{Data: []byte{1}, MIMEType: "image/png"}}},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected Stream wire-level rejection to wrap ErrUnsupportedModality, got: %v", err)
	}
	if !strings.Contains(err.Error(), "antigravity") {
		t.Errorf("expected error to mention provider name, got: %v", err)
	}
}

func TestToGenerateContentRequest_ImageGenerationExtension(t *testing.T) {
	quality := int32(85)

	t.Run("default_modalities_by_value", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-image",
			Messages: []message.Message{message.NewUserText("draw a sunset")},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: ImageGeneration{},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig == nil {
			t.Fatal("expected GenerationConfig to be populated")
		}
		want := []string{"TEXT", "IMAGE"}
		if !reflect.DeepEqual(wire.GenerationConfig.ResponseModalities, want) {
			t.Errorf("ResponseModalities = %v, want %v", wire.GenerationConfig.ResponseModalities, want)
		}
		if wire.GenerationConfig.ImageConfig != nil {
			t.Errorf("expected nil ImageConfig when no image parameters set, got %+v", wire.GenerationConfig.ImageConfig)
		}
	})

	t.Run("explicit_modalities_and_image_config_by_pointer", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-image",
			Messages: []message.Message{message.NewUserText("draw a mountain")},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: &ImageGeneration{
					Modalities:               []profile.Modality{profile.ModalityImage},
					AspectRatio:              "16:9",
					ImageSize:                "2K",
					PersonGeneration:         "ALLOW_ADULT",
					OutputMIMEType:           "image/jpeg",
					OutputCompressionQuality: &quality,
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig == nil {
			t.Fatal("expected GenerationConfig to be populated")
		}
		wantModalities := []string{"IMAGE"}
		if !reflect.DeepEqual(wire.GenerationConfig.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", wire.GenerationConfig.ResponseModalities, wantModalities)
		}
		ic := wire.GenerationConfig.ImageConfig
		if ic == nil {
			t.Fatal("expected ImageConfig to be populated")
		}
		if ic.AspectRatio != "16:9" || ic.ImageSize != "2K" || ic.PersonGeneration != "ALLOW_ADULT" ||
			ic.OutputMIMEType != "image/jpeg" || ic.OutputCompressionQuality == nil || *ic.OutputCompressionQuality != 85 {
			t.Errorf("unexpected ImageConfig: %+v", ic)
		}
	})

	t.Run("nil_pointer_ignored", func(t *testing.T) {
		var nilExt *ImageGeneration
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-image",
			Messages: []message.Message{message.NewUserText("hi")},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: nilExt,
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig != nil {
			t.Errorf("expected nil GenerationConfig for nil *ImageGeneration, got %+v", wire.GenerationConfig)
		}
	})
}

func TestResponseBlockAndChunk_MediaOutputs(t *testing.T) {
	// Minimal valid PNG header so http.DetectContentType returns image/png
	pngBytes := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x0d}
	pngB64 := base64.StdEncoding.EncodeToString(pngBytes)
	jpegBytes := []byte{0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F'}
	jpegB64 := base64.RawStdEncoding.EncodeToString(jpegBytes)

	t.Run("inline_png_and_thought_signature", func(t *testing.T) {
		chunk, err := toAssistantChunk(&sdk.GenerateContentResponse{
			Candidates: []*sdk.Candidate{{
				Content: &sdk.Content{
					Role: "model",
					Parts: []sdk.Part{
						{Text: "Here is your image:"},
						{
							InlineData:       &sdk.Blob{MIMEType: "image/png", Data: pngB64},
							ThoughtSignature: "sig-img-1",
						},
					},
				},
			}},
		}, "gemini-2.5-flash-image")
		if err != nil {
			t.Fatalf("toAssistantChunk failed: %v", err)
		}
		if len(chunk.Content) != 2 {
			t.Fatalf("expected 2 blocks, got %d", len(chunk.Content))
		}
		img, ok := chunk.Content[1].(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", chunk.Content[1])
		}
		if !bytes.Equal(img.Data, pngBytes) || img.MIMEType != "image/png" {
			t.Errorf("unexpected image data/mime: %q / %v", img.MIMEType, img.Data)
		}
		if img.Extras[ThoughtSignatureKey] != "sig-img-1" {
			t.Errorf("expected ThoughtSignature 'sig-img-1', got %v", img.Extras[ThoughtSignatureKey])
		}
		if _, hasThought := img.Extras[ThoughtKey]; hasThought {
			t.Errorf("did not expect ThoughtKey on non-thought image")
		}
	})

	t.Run("inline_missing_mime_detected_and_thought_image", func(t *testing.T) {
		callerExtras := map[string]any{ThoughtSignatureKey: "sig-interim"}
		blk := responseBlock(sdk.Part{
			Thought:    true,
			InlineData: &sdk.Blob{MIMEType: "", Data: jpegB64},
		}, callerExtras)

		img, ok := blk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", blk)
		}
		if img.MIMEType != "image/jpeg" {
			t.Errorf("expected detected MIMEType image/jpeg, got %q", img.MIMEType)
		}
		if !bytes.Equal(img.Data, jpegBytes) {
			t.Errorf("unexpected decoded bytes: %v", img.Data)
		}
		if img.Extras[ThoughtKey] != true || img.Extras[ThoughtSignatureKey] != "sig-interim" {
			t.Errorf("unexpected extras: %+v", img.Extras)
		}
		if _, mutated := callerExtras[ThoughtKey]; mutated {
			t.Errorf("expected caller extras map not to be mutated")
		}
	})

	t.Run("inline_media_types_and_invalid_data", func(t *testing.T) {
		audioB64 := base64.StdEncoding.EncodeToString([]byte("audio-bytes"))
		if blk := responseBlock(sdk.Part{InlineData: &sdk.Blob{MIMEType: "audio/mp3", Data: audioB64}}, nil); blk == nil {
			t.Fatal("expected AudioBlock, got nil")
		} else if _, ok := blk.(*message.AudioBlock); !ok {
			t.Fatalf("expected *message.AudioBlock, got %T", blk)
		}

		videoB64 := base64.StdEncoding.EncodeToString([]byte("video-bytes"))
		if blk := responseBlock(sdk.Part{InlineData: &sdk.Blob{MIMEType: "video/mp4", Data: videoB64}}, nil); blk == nil {
			t.Fatal("expected VideoBlock, got nil")
		} else if _, ok := blk.(*message.VideoBlock); !ok {
			t.Fatalf("expected *message.VideoBlock, got %T", blk)
		}

		pdfB64 := base64.StdEncoding.EncodeToString([]byte("%PDF-1.4"))
		if blk := responseBlock(sdk.Part{InlineData: &sdk.Blob{MIMEType: "application/pdf", Data: pdfB64}}, nil); blk == nil {
			t.Fatal("expected DocumentBlock, got nil")
		} else if _, ok := blk.(*message.DocumentBlock); !ok {
			t.Fatalf("expected *message.DocumentBlock, got %T", blk)
		}

		if blk := responseBlock(sdk.Part{InlineData: &sdk.Blob{MIMEType: "image/png", Data: "!!!not-base64!!!"}}, nil); blk != nil {
			t.Errorf("expected nil for invalid base64 inlineData, got %#v", blk)
		}
		if blk := responseBlock(sdk.Part{InlineData: &sdk.Blob{MIMEType: "image/png", Data: ""}}, nil); blk != nil {
			t.Errorf("expected nil for empty inlineData with no extras, got %#v", blk)
		}
	})

	t.Run("file_data_variants", func(t *testing.T) {
		blk := responseBlock(sdk.Part{
			Thought:  true,
			FileData: &sdk.FileData{MIMEType: "image/webp", FileURI: "gs://bucket/out.webp"},
		}, map[string]any{ThoughtSignatureKey: "sig-file"})
		img, ok := blk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", blk)
		}
		if img.URL != "gs://bucket/out.webp" || img.MIMEType != "image/webp" {
			t.Errorf("unexpected FileData image: %+v", img)
		}
		if img.Extras[ThoughtKey] != true || img.Extras[ThoughtSignatureKey] != "sig-file" {
			t.Errorf("unexpected extras on FileData image: %+v", img.Extras)
		}

		if blk := responseBlock(sdk.Part{FileData: &sdk.FileData{MIMEType: "audio/ogg", FileURI: "gs://b/a.ogg"}}, nil); blk == nil {
			t.Fatal("expected AudioBlock")
		} else if _, ok := blk.(*message.AudioBlock); !ok {
			t.Fatalf("expected *message.AudioBlock, got %T", blk)
		}
		if blk := responseBlock(sdk.Part{FileData: &sdk.FileData{MIMEType: "video/webm", FileURI: "gs://b/v.webm"}}, nil); blk == nil {
			t.Fatal("expected VideoBlock")
		} else if _, ok := blk.(*message.VideoBlock); !ok {
			t.Fatalf("expected *message.VideoBlock, got %T", blk)
		}
		if blk := responseBlock(sdk.Part{FileData: &sdk.FileData{MIMEType: "application/pdf", FileURI: "gs://b/d.pdf"}}, nil); blk == nil {
			t.Fatal("expected DocumentBlock")
		} else if _, ok := blk.(*message.DocumentBlock); !ok {
			t.Fatalf("expected *message.DocumentBlock, got %T", blk)
		}
	})
}

func TestToAssistantParts_GeminiImageReplay(t *testing.T) {
	imgBytes := []byte("img-bytes")
	parts, err := toAssistantPartsForModel(message.Content{
		&message.TextBlock{Text: "", Extras: map[string]any{ThoughtSignatureKey: "sig-pending"}},
		&message.ImageBlock{
			Data:     imgBytes,
			MIMEType: "image/png",
			Extras:   map[string]any{ThoughtKey: true},
		},
		&message.ImageBlock{
			URL:      "gs://bucket/final.png",
			MIMEType: "image/png",
			Extras:   map[string]any{ThoughtSignatureKey: "sig-explicit"},
		},
	}, "gemini-2.5-flash-image")
	if err != nil {
		t.Fatalf("toAssistantPartsForModel failed: %v", err)
	}
	if len(parts) != 2 {
		t.Fatalf("expected 2 parts, got %d (%+v)", len(parts), parts)
	}

	if parts[0].InlineData == nil || parts[0].InlineData.MIMEType != "image/png" ||
		parts[0].InlineData.Data != base64.StdEncoding.EncodeToString(imgBytes) {
		t.Errorf("unexpected inline part 0: %+v", parts[0])
	}
	if parts[0].ThoughtSignature != "sig-pending" || !parts[0].Thought {
		t.Errorf("expected pending signature and Thought=true on part 0, got sig=%q thought=%v", parts[0].ThoughtSignature, parts[0].Thought)
	}

	if parts[1].FileData == nil || parts[1].FileData.FileURI != "gs://bucket/final.png" || parts[1].FileData.MIMEType != "image/png" {
		t.Errorf("unexpected fileData part 1: %+v", parts[1])
	}
	if parts[1].ThoughtSignature != "sig-explicit" || parts[1].Thought {
		t.Errorf("expected explicit signature and Thought=false on part 1, got sig=%q thought=%v", parts[1].ThoughtSignature, parts[1].Thought)
	}
}

func TestToGenerateContentRequest_AudioGenerationExtension(t *testing.T) {
	t.Run("default_modalities_by_value", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-preview-tts",
			Messages: []message.Message{message.NewUserText("say hello")},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig == nil {
			t.Fatal("expected GenerationConfig to be populated")
		}
		want := []string{"AUDIO"}
		if !reflect.DeepEqual(wire.GenerationConfig.ResponseModalities, want) {
			t.Errorf("ResponseModalities = %v, want %v", wire.GenerationConfig.ResponseModalities, want)
		}
		if wire.GenerationConfig.SpeechConfig != nil {
			t.Errorf("expected nil SpeechConfig when no speech parameters set, got %+v", wire.GenerationConfig.SpeechConfig)
		}
	})

	t.Run("single_voice_and_language_by_pointer", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-preview-tts",
			Messages: []message.Message{message.NewUserText("read this aloud")},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: &AudioGeneration{
					Modalities:   []profile.Modality{profile.ModalityText, profile.ModalityAudio},
					Voice:        "Kore",
					LanguageCode: "en-US",
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig == nil {
			t.Fatal("expected GenerationConfig to be populated")
		}
		wantModalities := []string{"TEXT", "AUDIO"}
		if !reflect.DeepEqual(wire.GenerationConfig.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", wire.GenerationConfig.ResponseModalities, wantModalities)
		}
		sc := wire.GenerationConfig.SpeechConfig
		if sc == nil || sc.LanguageCode != "en-US" || sc.VoiceConfig == nil ||
			sc.VoiceConfig.PrebuiltVoiceConfig == nil || sc.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Kore" {
			t.Fatalf("unexpected SpeechConfig: %+v", sc)
		}
		if sc.MultiSpeakerVoiceConfig != nil {
			t.Errorf("expected nil MultiSpeakerVoiceConfig, got %+v", sc.MultiSpeakerVoiceConfig)
		}
	})

	t.Run("multi_speaker_config", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-pro-preview-tts",
			Messages: []message.Message{message.NewUserText("Joe: Hi!\nJane: Hello!")},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{
					MultiSpeaker: []SpeakerVoice{
						{Speaker: "Joe", Voice: "Kore"},
						{Speaker: "Jane", Voice: "Puck"},
					},
					LanguageCode: "en-GB",
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		sc := wire.GenerationConfig.SpeechConfig
		if sc == nil || sc.LanguageCode != "en-GB" || sc.MultiSpeakerVoiceConfig == nil {
			t.Fatalf("expected MultiSpeakerVoiceConfig, got %+v", sc)
		}
		got := sc.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs
		if len(got) != 2 ||
			got[0].Speaker != "Joe" || got[0].VoiceConfig == nil || got[0].VoiceConfig.PrebuiltVoiceConfig == nil || got[0].VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Kore" ||
			got[1].Speaker != "Jane" || got[1].VoiceConfig == nil || got[1].VoiceConfig.PrebuiltVoiceConfig == nil || got[1].VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Puck" {
			t.Fatalf("unexpected SpeakerVoiceConfigs: %+v", got)
		}
	})

	t.Run("combined_with_image_generation", func(t *testing.T) {
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash",
			Messages: []message.Message{message.NewUserText("illustrate and narrate")},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: ImageGeneration{
					Modalities:  []profile.Modality{profile.ModalityText, profile.ModalityImage},
					AspectRatio: "16:9",
				},
				AudioGenerationExtensionID: AudioGeneration{
					Modalities: []profile.Modality{profile.ModalityText, profile.ModalityAudio},
					Voice:      "Puck",
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		wantModalities := []string{"TEXT", "IMAGE", "AUDIO"}
		if !reflect.DeepEqual(wire.GenerationConfig.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", wire.GenerationConfig.ResponseModalities, wantModalities)
		}
		if wire.GenerationConfig.ImageConfig == nil || wire.GenerationConfig.ImageConfig.AspectRatio != "16:9" {
			t.Errorf("expected ImageConfig preserved, got %+v", wire.GenerationConfig.ImageConfig)
		}
		if wire.GenerationConfig.SpeechConfig == nil || wire.GenerationConfig.SpeechConfig.VoiceConfig == nil ||
			wire.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Puck" {
			t.Errorf("expected SpeechConfig populated, got %+v", wire.GenerationConfig.SpeechConfig)
		}
	})

	t.Run("nil_pointer_ignored", func(t *testing.T) {
		var nilExt *AudioGeneration
		wire, err := toGenerateContentRequest(&llm.Request{
			Model:    "gemini-2.5-flash-preview-tts",
			Messages: []message.Message{message.NewUserText("hi")},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: nilExt,
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wire.GenerationConfig != nil {
			t.Errorf("expected nil GenerationConfig for nil *AudioGeneration, got %+v", wire.GenerationConfig)
		}
	})
}

func TestToAssistantParts_GeminiAudioReplay(t *testing.T) {
	audioBytes := []byte("pcm-bytes")
	parts, err := toAssistantPartsForModel(message.Content{
		&message.TextBlock{Text: "", Extras: map[string]any{ThoughtSignatureKey: "sig-pending"}},
		&message.AudioBlock{
			Data:     audioBytes,
			MIMEType: "audio/L16;codec=pcm;rate=24000",
			Extras:   map[string]any{ThoughtKey: true},
		},
		&message.AudioBlock{
			URL:      "gs://bucket/final.wav",
			MIMEType: "audio/wav",
			Extras:   map[string]any{ThoughtSignatureKey: "sig-explicit"},
		},
	}, "gemini-2.5-flash-preview-tts")
	if err != nil {
		t.Fatalf("toAssistantPartsForModel failed: %v", err)
	}
	if len(parts) != 2 {
		t.Fatalf("expected 2 parts, got %d (%+v)", len(parts), parts)
	}

	if parts[0].InlineData == nil || parts[0].InlineData.MIMEType != "audio/L16;codec=pcm;rate=24000" ||
		parts[0].InlineData.Data != base64.StdEncoding.EncodeToString(audioBytes) {
		t.Errorf("unexpected inline part 0: %+v", parts[0])
	}
	if parts[0].ThoughtSignature != "sig-pending" || !parts[0].Thought {
		t.Errorf("expected pending signature and Thought=true on part 0, got sig=%q thought=%v", parts[0].ThoughtSignature, parts[0].Thought)
	}

	if parts[1].FileData == nil || parts[1].FileData.FileURI != "gs://bucket/final.wav" || parts[1].FileData.MIMEType != "audio/wav" {
		t.Errorf("unexpected fileData part 1: %+v", parts[1])
	}
	if parts[1].ThoughtSignature != "sig-explicit" || parts[1].Thought {
		t.Errorf("expected explicit signature and Thought=false on part 1, got sig=%q thought=%v", parts[1].ThoughtSignature, parts[1].Thought)
	}

	// Empty audio block on Gemini is rejected.
	if _, err := toAssistantPartsForModel(message.Content{
		&message.AudioBlock{MIMEType: "audio/pcm"},
	}, "gemini-2.5-flash-preview-tts"); !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected ErrUnsupportedModality for empty audio block on Gemini, got %v", err)
	}

	// Audio block on Claude is rejected.
	if _, err := toAssistantPartsForModel(message.Content{
		&message.AudioBlock{Data: audioBytes, MIMEType: "audio/pcm"},
	}, "claude-sonnet-4-5"); !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected ErrUnsupportedModality for audio block on Claude, got %v", err)
	}
}

func TestToGenerateContentRequest_VideoRequiresMIMEType(t *testing.T) {
	cases := []struct {
		name  string
		block *message.VideoBlock
	}{
		{"inline_without_mime", &message.VideoBlock{Data: []byte("vid")}},
		{"url_without_mime", &message.VideoBlock{URL: "gs://bucket/clip.mp4"}},
		{"blank_mime", &message.VideoBlock{Data: []byte("vid"), MIMEType: "  "}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := toGenerateContentRequest(&llm.Request{
				Model:    "gemini-2.5-pro",
				Messages: []message.Message{message.NewUser(tc.block)},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got: %v", err)
			}
			if !strings.Contains(err.Error(), "MIME type") {
				t.Errorf("expected error to mention the MIME type, got: %v", err)
			}
		})
	}

	_, err := toGenerateContentRequest(&llm.Request{
		Model:    "gemini-2.5-pro",
		Messages: []message.Message{message.NewUser(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"})},
	})
	if err != nil {
		t.Fatalf("expected video with MIME type to succeed, got: %v", err)
	}
}

func TestToGenerateContentRequestOmitsMaxOutputTokensForImageModels(t *testing.T) {
	tests := []struct {
		model string
		want  int32
	}{
		{model: "gemini-2.5-pro", want: 256},
		{model: "gemini-3-pro-image"},
		{model: "gemini-nano-banana-3"},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			wire, err := toGenerateContentRequest(&llm.Request{
				Model:     tt.model,
				MaxTokens: 256,
				Messages:  []message.Message{message.NewUserText("hi")},
			})
			if err != nil {
				t.Fatal(err)
			}
			var got int32
			if wire.GenerationConfig != nil {
				got = wire.GenerationConfig.MaxOutputTokens
			}
			if got != tt.want {
				t.Errorf("MaxOutputTokens = %d, want %d", got, tt.want)
			}
		})
	}
}
