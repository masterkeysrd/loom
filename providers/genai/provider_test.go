package loomgenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"google.golang.org/genai"
)

func clearGenAIEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"GOOGLE_GENAI_API_VERSION",
		"GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_USE_ENTERPRISE",
	} {
		t.Setenv(key, "")
		_ = os.Unsetenv(key)
	}
}

func newAPIVersionTestProvider(t *testing.T, config *genai.ClientConfig, capturedPath *string) *Provider {
	t.Helper()
	httpClient := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			*capturedPath = req.URL.Path
			rec := httptest.NewRecorder()
			rec.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(rec).Encode(map[string]any{"models": []map[string]any{}})
			return rec.Result(), nil
		}),
	}
	config.APIKey = "test-api-key"
	config.HTTPClient = httpClient
	p, err := New(context.Background(), config)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	return p
}

func TestNewPinsV1BetaAPIVersion(t *testing.T) {
	tests := []struct {
		name           string
		env            map[string]string
		config         *genai.ClientConfig
		wantAPIVersion string
		wantPath       string
	}{
		{
			name:           "gemini backend defaults to v1beta",
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name:           "unspecified backend defaults to v1beta",
			config:         &genai.ClientConfig{},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name:           "explicit v1 is respected",
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI, HTTPOptions: genai.HTTPOptions{APIVersion: "v1"}},
			wantAPIVersion: "v1",
			wantPath:       "/v1/models",
		},
		{
			name: "GOOGLE_GENAI_API_VERSION=v1 is respected",
			env: map[string]string{
				"GOOGLE_GENAI_API_VERSION": "v1",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendGeminiAPI},
			wantAPIVersion: "v1",
			wantPath:       "/v1/models",
		},
		{
			name: "GOOGLE_GENAI_USE_VERTEXAI=true with BackendUnspecified does not force v1beta",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta1",
			wantPath:       "/v1beta1/",
		},
		{
			name: "GOOGLE_GENAI_USE_ENTERPRISE=true with BackendUnspecified does not force v1beta",
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta1",
			wantPath:       "/v1beta1/",
		},
		{
			name: "GOOGLE_GENAI_USE_ENTERPRISE=false overrides GOOGLE_GENAI_USE_VERTEXAI=true",
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "false",
				"GOOGLE_GENAI_USE_VERTEXAI":   "true",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
		{
			name: "whitespace-padded GOOGLE_GENAI_USE_VERTEXAI is not truthy",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": " true ",
			},
			config:         &genai.ClientConfig{Backend: genai.BackendUnspecified},
			wantAPIVersion: "v1beta",
			wantPath:       "/v1beta/models",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenAIEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			var gotPath string
			p := newAPIVersionTestProvider(t, tt.config, &gotPath)
			if got := p.client.ClientConfig().HTTPOptions.APIVersion; got != tt.wantAPIVersion {
				t.Fatalf("client APIVersion = %q, want %q", got, tt.wantAPIVersion)
			}
			if _, err := p.ListModels(context.Background()); err != nil {
				t.Fatalf("ListModels failed: %v", err)
			}
			if !strings.HasPrefix(gotPath, tt.wantPath) {
				t.Fatalf("request path = %q, want prefix %q", gotPath, tt.wantPath)
			}
		})
	}
}

func TestNewDoesNotMutateConfigAndHandlesNil(t *testing.T) {
	clearGenAIEnv(t)
	t.Setenv("GEMINI_API_KEY", "env-test-key")

	cfg := &genai.ClientConfig{
		APIKey:  "caller-key",
		Backend: genai.BackendGeminiAPI,
	}
	p, err := New(context.Background(), cfg)
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	if cfg.HTTPOptions.APIVersion != "" {
		t.Fatalf("expected caller cfg.HTTPOptions.APIVersion to remain empty, got %q", cfg.HTTPOptions.APIVersion)
	}
	if cfg.HTTPClient != nil {
		t.Fatalf("expected caller cfg.HTTPClient to remain nil")
	}
	if got := p.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Fatalf("client APIVersion = %q, want v1beta", got)
	}

	pNil, err := New(context.Background(), nil)
	if err != nil {
		t.Fatalf("New(nil) failed: %v", err)
	}
	if got := pNil.client.ClientConfig().HTTPOptions.APIVersion; got != "v1beta" {
		t.Fatalf("nil-config client APIVersion = %q, want v1beta", got)
	}
}

func TestImageGeneration_ExtensionAndStreamRoundTrip(t *testing.T) {
	if got := (ImageGeneration{}).ExtensionID(); got != ImageGenerationExtensionID {
		t.Fatalf("ExtensionID() = %q, want %q", got, ImageGenerationExtensionID)
	}

	var capturedBody map[string]any
	generatedBytes := []byte("\x89PNG\r\n\x1a\nfake-png-output")
	sig := []byte("gen-sig")

	p := newTestGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read request body: %v", err)
		}
		if err := json.Unmarshal(raw, &capturedBody); err != nil {
			t.Fatalf("unmarshal request body: %v", err)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		payload, _ := json.Marshal(map[string]any{
			"candidates": []map[string]any{
				{
					"content": map[string]any{
						"role": "model",
						"parts": []map[string]any{
							{"text": "Updated image:"},
							{
								"inlineData": map[string]any{
									"mimeType": "image/png",
									"data":     base64.StdEncoding.EncodeToString(generatedBytes),
								},
								"thoughtSignature": base64.StdEncoding.EncodeToString(sig),
							},
						},
					},
					"finishReason": "STOP",
				},
			},
		})
		_, _ = w.Write([]byte("data: " + string(payload) + "\n\n"))
	})

	priorImg := []byte("prior-image-bytes")
	priorSig := encodeThoughtSignature([]byte("prior-sig"))

	req := &llm.Request{
		Model: "gemini-2.5-flash-image",
		Messages: message.MessageList{
			message.NewUser(&message.TextBlock{Text: "Draw a lighthouse"}),
			&message.Assistant{
				Content: message.Content{
					&message.ImageBlock{
						Data:     priorImg,
						MIMEType: "image/png",
						Extras:   map[string]any{ThoughtSignatureKey: priorSig},
					},
				},
			},
			message.NewUser(&message.TextBlock{Text: "Add a storm behind it"}),
		},
		Extensions: map[string]llm.Extension{
			ImageGenerationExtensionID: ImageGeneration{
				Modalities:  []profile.Modality{profile.ModalityText, profile.ModalityImage},
				AspectRatio: "16:9",
				ImageSize:   "2K",
			},
		},
	}

	streamResp, err := p.Stream(context.Background(), req)
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}

	agg := message.NewAssistantAggregator()
	for chunk, err := range streamResp {
		if err != nil {
			t.Fatalf("stream chunk error: %v", err)
		}
		agg.Add(&chunk)
	}
	asst, err := agg.Build()
	if err != nil {
		t.Fatalf("Build failed: %v", err)
	}

	imgs := asst.Images()
	if len(imgs) != 1 {
		t.Fatalf("expected 1 generated image, got %d", len(imgs))
	}
	if !reflect.DeepEqual(imgs[0].Data, generatedBytes) || imgs[0].MIMEType != "image/png" {
		t.Errorf("unexpected generated image: %+v", imgs[0])
	}
	if imgs[0].Extras[ThoughtSignatureKey] != encodeThoughtSignature(sig) {
		t.Errorf("unexpected ThoughtSignature: %#v", imgs[0].Extras)
	}

	genCfg, ok := capturedBody["generationConfig"].(map[string]any)
	if !ok {
		t.Fatalf("expected generationConfig in request body, got %#v", capturedBody)
	}
	if want := []any{"TEXT", "IMAGE"}; !reflect.DeepEqual(genCfg["responseModalities"], want) {
		t.Errorf("responseModalities = %#v, want %#v", genCfg["responseModalities"], want)
	}
	imgCfg, ok := genCfg["imageConfig"].(map[string]any)
	if !ok {
		t.Fatalf("expected imageConfig in generationConfig, got %#v", genCfg)
	}
	if imgCfg["aspectRatio"] != "16:9" || imgCfg["imageSize"] != "2K" {
		t.Errorf("unexpected imageConfig: %#v", imgCfg)
	}

	contents, ok := capturedBody["contents"].([]any)
	if !ok || len(contents) != 3 {
		t.Fatalf("expected 3 contents in request body, got %#v", capturedBody["contents"])
	}
	modelTurn, _ := contents[1].(map[string]any)
	if modelTurn["role"] != "model" {
		t.Errorf("expected role=model for assistant replay turn, got %#v", modelTurn["role"])
	}
	parts, _ := modelTurn["parts"].([]any)
	if len(parts) != 1 {
		t.Fatalf("expected 1 part in assistant replay turn, got %#v", modelTurn["parts"])
	}
	part0, _ := parts[0].(map[string]any)
	if part0["thoughtSignature"] != priorSig {
		t.Errorf("expected thoughtSignature=%q in assistant replay part, got %#v", priorSig, part0["thoughtSignature"])
	}
	if _, hasInline := part0["inlineData"]; !hasInline {
		t.Errorf("expected inlineData in assistant replay part, got %#v", part0)
	}
}

func TestAudioGeneration_ExtensionAndStreamRoundTrip(t *testing.T) {
	if got := (AudioGeneration{}).ExtensionID(); got != AudioGenerationExtensionID {
		t.Fatalf("ExtensionID() = %q, want %q", got, AudioGenerationExtensionID)
	}

	t.Run("streaming PCM audio chunks coalesced via AssistantAggregator and read via Audio", func(t *testing.T) {
		var capturedBody map[string]any
		pcmChunk1 := []byte{1, 2, 3, 4}
		pcmChunk2 := []byte{5, 6, 7, 8}

		p := newTestGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
			raw, err := io.ReadAll(r.Body)
			if err != nil {
				t.Fatalf("read request body: %v", err)
			}
			if err := json.Unmarshal(raw, &capturedBody); err != nil {
				t.Fatalf("unmarshal request body: %v", err)
			}

			w.Header().Set("Content-Type", "text/event-stream")
			p1, _ := json.Marshal(map[string]any{
				"candidates": []map[string]any{{
					"content": map[string]any{
						"role": "model",
						"parts": []map[string]any{{
							"inlineData": map[string]any{
								"mimeType": "audio/L16;codec=pcm;rate=24000",
								"data":     base64.StdEncoding.EncodeToString(pcmChunk1),
							},
						}},
					},
				}},
			})
			p2, _ := json.Marshal(map[string]any{
				"candidates": []map[string]any{{
					"content": map[string]any{
						"role": "model",
						"parts": []map[string]any{{
							"inlineData": map[string]any{
								"mimeType": "audio/L16;codec=pcm;rate=24000",
								"data":     base64.StdEncoding.EncodeToString(pcmChunk2),
							},
						}},
					},
					"finishReason": "STOP",
				}},
			})
			_, _ = w.Write([]byte("data: " + string(p1) + "\n\n"))
			_, _ = w.Write([]byte("data: " + string(p2) + "\n\n"))
		})

		req := &llm.Request{
			Model: "gemini-3.1-flash-tts-preview",
			Messages: message.MessageList{
				message.NewUser(&message.TextBlock{Text: "Say hello in a warm voice."}),
			},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{
					Voice:             "Kore",
					LanguageCode:      "en-US",
					TextNormalization: genai.TextNormalizationEnabled,
				},
			},
		}

		streamResp, err := p.Stream(context.Background(), req)
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		agg := message.NewAssistantAggregator()
		for chunk, err := range streamResp {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			agg.Add(&chunk)
		}
		asst, err := agg.Build()
		if err != nil {
			t.Fatalf("Build failed: %v", err)
		}

		audios := asst.Audio()
		if len(audios) != 1 {
			t.Fatalf("expected 1 coalesced audio block, got %d", len(audios))
		}
		wantPCM := append(append([]byte(nil), pcmChunk1...), pcmChunk2...)
		if !reflect.DeepEqual(audios[0].Data, wantPCM) {
			t.Errorf("coalesced audio Data = %v, want %v", audios[0].Data, wantPCM)
		}
		if audios[0].MIMEType != "audio/L16;codec=pcm;rate=24000" {
			t.Errorf("MIMEType = %q, want %q", audios[0].MIMEType, "audio/L16;codec=pcm;rate=24000")
		}

		genCfg, ok := capturedBody["generationConfig"].(map[string]any)
		if !ok {
			t.Fatalf("expected generationConfig in request body, got %#v", capturedBody)
		}
		if want := []any{"AUDIO"}; !reflect.DeepEqual(genCfg["responseModalities"], want) {
			t.Errorf("responseModalities = %#v, want %#v", genCfg["responseModalities"], want)
		}
		speechCfg, ok := genCfg["speechConfig"].(map[string]any)
		if !ok {
			t.Fatalf("expected speechConfig in generationConfig, got %#v", genCfg)
		}
		if speechCfg["languageCode"] != "en-US" || speechCfg["textNormalization"] != "ENABLED" {
			t.Errorf("unexpected speechConfig fields: %#v", speechCfg)
		}
		voiceCfg, _ := speechCfg["voiceConfig"].(map[string]any)
		prebuilt, _ := voiceCfg["prebuiltVoiceConfig"].(map[string]any)
		if prebuilt["voiceName"] != "Kore" {
			t.Errorf("voiceName = %#v, want %q", prebuilt["voiceName"], "Kore")
		}
	})

	t.Run("Lyria text lyrics plus MP3 audio stream and multi-turn replay", func(t *testing.T) {
		var capturedBody map[string]any
		mp3Bytes := []byte("ID3-fake-mp3-output")
		sig := []byte("lyria-sig")

		p := newTestGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
			raw, err := io.ReadAll(r.Body)
			if err != nil {
				t.Fatalf("read request body: %v", err)
			}
			if err := json.Unmarshal(raw, &capturedBody); err != nil {
				t.Fatalf("unmarshal request body: %v", err)
			}

			w.Header().Set("Content-Type", "text/event-stream")
			p1, _ := json.Marshal(map[string]any{
				"candidates": []map[string]any{{
					"content": map[string]any{
						"role":  "model",
						"parts": []map[string]any{{"text": "[Verse 1]\nNeon lights "}},
					},
				}},
			})
			p2, _ := json.Marshal(map[string]any{
				"candidates": []map[string]any{{
					"content": map[string]any{
						"role": "model",
						"parts": []map[string]any{
							{"text": "in the rain\n"},
							{
								"inlineData": map[string]any{
									"mimeType": "audio/mpeg",
									"data":     base64.StdEncoding.EncodeToString(mp3Bytes),
								},
								"thoughtSignature": base64.StdEncoding.EncodeToString(sig),
							},
						},
					},
					"finishReason": "STOP",
				}},
			})
			_, _ = w.Write([]byte("data: " + string(p1) + "\n\n"))
			_, _ = w.Write([]byte("data: " + string(p2) + "\n\n"))
		})

		priorAudio := []byte("prior-mp3-bytes")
		priorSig := encodeThoughtSignature([]byte("prior-audio-sig"))

		req := &llm.Request{
			Model: "lyria-3-clip-preview",
			Messages: message.MessageList{
				message.NewUser(&message.TextBlock{Text: "Write a synthwave chorus."}),
				&message.Assistant{
					Content: message.Content{
						&message.TextBlock{Text: "[Chorus]\nNight drive"},
						&message.AudioBlock{
							Data:     priorAudio,
							MIMEType: "audio/mpeg",
							Extras:   map[string]any{ThoughtSignatureKey: priorSig},
						},
					},
				},
				message.NewUser(&message.TextBlock{Text: "Make the tempo faster."}),
			},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{
					Modalities: []profile.Modality{profile.ModalityText, profile.ModalityAudio},
				},
			},
		}

		streamResp, err := p.Stream(context.Background(), req)
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		agg := message.NewAssistantAggregator()
		for chunk, err := range streamResp {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			agg.Add(&chunk)
		}
		asst, err := agg.Build()
		if err != nil {
			t.Fatalf("Build failed: %v", err)
		}

		if gotText, wantText := asst.Content.Text(), "[Verse 1]\nNeon lights in the rain\n"; gotText != wantText {
			t.Errorf("asst.Content.Text() = %q, want %q", gotText, wantText)
		}
		audios := asst.Audio()
		if len(audios) != 1 {
			t.Fatalf("expected 1 audio block, got %d", len(audios))
		}
		if !reflect.DeepEqual(audios[0].Data, mp3Bytes) || audios[0].MIMEType != "audio/mpeg" {
			t.Errorf("unexpected audio block: %+v", audios[0])
		}
		if audios[0].Extras[ThoughtSignatureKey] != encodeThoughtSignature(sig) {
			t.Errorf("unexpected ThoughtSignature: %#v", audios[0].Extras)
		}

		genCfg, ok := capturedBody["generationConfig"].(map[string]any)
		if !ok {
			t.Fatalf("expected generationConfig in request body, got %#v", capturedBody)
		}
		if want := []any{"TEXT", "AUDIO"}; !reflect.DeepEqual(genCfg["responseModalities"], want) {
			t.Errorf("responseModalities = %#v, want %#v", genCfg["responseModalities"], want)
		}

		contents, ok := capturedBody["contents"].([]any)
		if !ok || len(contents) != 3 {
			t.Fatalf("expected 3 contents in request body, got %#v", capturedBody["contents"])
		}
		modelTurn, _ := contents[1].(map[string]any)
		if modelTurn["role"] != "model" {
			t.Errorf("expected role=model for assistant replay turn, got %#v", modelTurn["role"])
		}
		parts, _ := modelTurn["parts"].([]any)
		if len(parts) != 2 {
			t.Fatalf("expected 2 parts in assistant replay turn, got %#v", modelTurn["parts"])
		}
		audioPart, _ := parts[1].(map[string]any)
		if audioPart["thoughtSignature"] != priorSig {
			t.Errorf("expected thoughtSignature=%q in assistant replay audio part, got %#v", priorSig, audioPart["thoughtSignature"])
		}
		inlineData, ok := audioPart["inlineData"].(map[string]any)
		if !ok || inlineData["mimeType"] != "audio/mpeg" {
			t.Errorf("expected audio/mpeg inlineData in assistant replay part, got %#v", audioPart)
		}
	})
}

func TestNewSplitsVersionSuffixFromBaseURL(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_API_VERSION", "")
	t.Setenv("GOOGLE_GEMINI_BASE_URL", "")
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")
	t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "")
	cfg := &genai.ClientConfig{APIKey: "k", HTTPOptions: genai.HTTPOptions{BaseURL: "https://proxy.example.com/v1"}}
	p, err := New(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	got := p.client.ClientConfig().HTTPOptions
	if got.BaseURL != "https://proxy.example.com" || got.APIVersion != "v1" {
		t.Fatalf("client options = %+v", got)
	}
	if cfg.HTTPOptions.BaseURL != "https://proxy.example.com/v1" {
		t.Error("the caller's config must not be modified")
	}
}
