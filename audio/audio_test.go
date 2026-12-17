package audio_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/audio"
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
	metas  []stream.Metadata
}

func (w *mockStreamWriter) Write(ctx context.Context, data any) error {
	if evt, ok := data.(stream.Event); ok {
		w.events = append(w.events, evt)
		md, _ := stream.MetadataFromContext(ctx)
		w.metas = append(w.metas, md)
	}
	return nil
}

type mockSpeechProvider struct {
	name       string
	streamFunc func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error)
	profiles   map[string]profile.Profile
}

func (m *mockSpeechProvider) Name() string {
	return m.name
}

func (m *mockSpeechProvider) SynthesizeSpeech(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
	if m.streamFunc != nil {
		return m.streamFunc(ctx, req)
	}
	return func(yield func(audio.SpeechChunk, error) bool) {
		if !yield(audio.SpeechChunk{Data: []byte("audio-bytes"), MIMEType: "audio/mpeg", Done: true}, nil) {
			return
		}
	}, nil
}

func (m *mockSpeechProvider) GetProfile(id string) (profile.Profile, bool) {
	if m.profiles == nil {
		return profile.Profile{}, false
	}
	p, ok := m.profiles[id]
	return p, ok
}

type simpleSpeechProvider struct {
	name string
}

func (s *simpleSpeechProvider) Name() string { return s.name }
func (s *simpleSpeechProvider) SynthesizeSpeech(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
	return func(yield func(audio.SpeechChunk, error) bool) {
		yield(audio.SpeechChunk{Data: []byte("pcm"), MIMEType: "audio/pcm", Done: true}, nil)
	}, nil
}

type mockTranscriptionProvider struct {
	name       string
	streamFunc func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error)
	profiles   map[string]profile.Profile
}

func (m *mockTranscriptionProvider) Name() string {
	return m.name
}

func (m *mockTranscriptionProvider) TranscribeAudio(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
	if m.streamFunc != nil {
		return m.streamFunc(ctx, req)
	}
	return func(yield func(audio.TranscriptionChunk, error) bool) {
		yield(audio.TranscriptionChunk{Text: "hello world", Done: true}, nil)
	}, nil
}

func (m *mockTranscriptionProvider) GetProfile(id string) (profile.Profile, bool) {
	if m.profiles == nil {
		return profile.Profile{}, false
	}
	p, ok := m.profiles[id]
	return p, ok
}

type simpleTranscriptionProvider struct {
	name string
}

func (s *simpleTranscriptionProvider) Name() string { return s.name }
func (s *simpleTranscriptionProvider) TranscribeAudio(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
	return func(yield func(audio.TranscriptionChunk, error) bool) {
		yield(audio.TranscriptionChunk{Text: "ok", Done: true}, nil)
	}, nil
}

type mockLLMProvider struct {
	name     string
	profiles map[string]profile.Profile
	lastReq  *llm.Request
	streamer func(ctx context.Context, req *llm.Request) (llm.StreamResponse, error)
}

func (m *mockLLMProvider) Name() string {
	if m.name != "" {
		return m.name
	}
	return "mock-llm"
}

func (m *mockLLMProvider) Stream(ctx context.Context, req *llm.Request) (llm.StreamResponse, error) {
	m.lastReq = req
	if m.streamer != nil {
		return m.streamer(ctx, req)
	}
	return func(yield func(message.AssistantChunk, error) bool) {
		yield(message.AssistantChunk{Done: true}, nil)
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

func TestRequestHelpersAndSpeechResponseBlock(t *testing.T) {
	sReq := audio.Text("Hello Loom")
	if sReq == nil || sReq.Input.Text != "Hello Loom" || sReq.Model != "" || sReq.Input.Instructions != "" {
		t.Fatalf("unexpected SpeechRequest from Text: %+v", sReq)
	}

	raw := []byte("wav-bytes")
	cReq := audio.Clip(raw, "audio/wav")
	raw[0] = 'X'
	if cReq == nil || string(cReq.Input.Audio.Data) != "wav-bytes" || cReq.Input.Audio.MIMEType != "audio/wav" || cReq.Input.Audio.URL != "" {
		t.Fatalf("unexpected TranscriptionRequest from Clip (or not defensively cloned): %+v", cReq)
	}

	uReq := audio.ClipURL("https://example.com/clip.mp3", "audio/mpeg")
	if uReq == nil || uReq.Input.Audio.URL != "https://example.com/clip.mp3" || uReq.Input.Audio.MIMEType != "audio/mpeg" || len(uReq.Input.Audio.Data) != 0 {
		t.Fatalf("unexpected TranscriptionRequest from ClipURL: %+v", uReq)
	}

	var nilResp *audio.SpeechResponse
	if nilResp.Block() != nil {
		t.Fatal("expected nil Block() on nil SpeechResponse")
	}

	orig := []byte("mp3-secret")
	resp := &audio.SpeechResponse{
		Data:     orig,
		MIMEType: "audio/mpeg",
	}
	blk := resp.Block()
	if !bytes.Equal(blk.Data, []byte("mp3-secret")) || blk.MIMEType != "audio/mpeg" {
		t.Fatalf("unexpected AudioBlock: %+v", blk)
	}
	blk.Data[0] = 'Z'
	if string(resp.Data) != "mp3-secret" {
		t.Fatalf("SpeechResponse.Data mutated through Block(): %q", resp.Data)
	}
}

func TestSpeechModelLifecycleConfigMergingAndInvoke(t *testing.T) {
	t.Run("nil provider or empty name", func(t *testing.T) {
		if _, err := audio.NewSpeechModel(nil, "tts-1", nil); err == nil {
			t.Fatal("expected error for nil speech provider")
		}
		if _, err := audio.NewSpeechModel(&simpleSpeechProvider{name: "openai"}, "", nil); err == nil {
			t.Fatal("expected error for empty model name")
		}
	})

	t.Run("profile lookup and immutable fluent clones", func(t *testing.T) {
		p := &mockSpeechProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-4o-mini-tts": {
					ID:   "gpt-4o-mini-tts",
					Name: "GPT-4o Mini TTS",
					Pricing: profile.Pricing{
						Input:  0.60,
						Output: 12.0,
					},
				},
			},
		}

		spd := 1.1
		ext1 := mockExtension{id: "ext-1"}
		initCfg := &audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{
				Voice:      "alloy",
				Format:     "mp3",
				Speed:      &spd,
				SampleRate: 24000,
			},
			Extensions: map[string]audio.Extension{
				ext1.ExtensionID(): ext1,
			},
		}

		m1, err := audio.NewSpeechModel(p, "gpt-4o-mini-tts", initCfg)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Mutate initCfg externally to verify defensive cloning
		spd = 2.0
		initCfg.Output.Voice = "echo"
		delete(initCfg.Extensions, "ext-1")
		if m1.Config().Output.Voice != "alloy" || *m1.Config().Output.Speed != 1.1 || m1.Config().Extensions["ext-1"] != ext1 {
			t.Fatalf("SpeechModelConfig mutated externally: %+v", m1.Config())
		}

		if m1.Name() != "gpt-4o-mini-tts" || m1.Provider() != p {
			t.Fatalf("unexpected Name/Provider accessors")
		}
		if m1.Profile() == nil || m1.Profile().ID != "gpt-4o-mini-tts" {
			t.Fatalf("expected profile lookup to succeed, got %+v", m1.Profile())
		}

		newSpeed := 1.25
		ext2 := mockExtension{id: "ext-2"}
		customProf := &profile.Profile{ID: "custom-tts", Name: "Custom TTS"}
		m2 := m1.WithOutput(audio.SpeechOutputConfig{
			Voice:  "nova",
			Format: "opus",
			Speed:  &newSpeed,
		}).WithExtension(ext2).WithProfile(customProf)

		if m1.Config().Output.Voice != "alloy" || *m1.Config().Output.Speed != 1.1 || m1.Config().Extensions["ext-2"] != nil {
			t.Fatalf("m1 was mutated by fluent clones: %+v", m1.Config())
		}
		if m1.Profile().ID != "gpt-4o-mini-tts" {
			t.Fatalf("m1 profile mutated: %+v", m1.Profile())
		}
		if m2.Config().Output.Voice != "nova" || *m2.Config().Output.Speed != 1.25 || m2.Config().Extensions["ext-2"] != ext2 {
			t.Fatalf("unexpected m2 config: %+v", m2.Config())
		}
		if m2.Profile() != customProf {
			t.Fatalf("unexpected m2 profile: %+v", m2.Profile())
		}

		m3 := m2.WithConfig(audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{Language: "es-ES"},
		})
		if m3.Config().Output.Language != "es-ES" || m3.Config().Output.Voice != "" || len(m3.Config().Extensions) != 0 {
			t.Fatalf("unexpected m3 config after WithConfig: %+v", m3.Config())
		}
	})

	t.Run("Stream and Invoke merge config without caller mutation, estimate cost, and emit event", func(t *testing.T) {
		var capturedReq *audio.SpeechRequest
		p := &mockSpeechProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-4o-mini-tts": {
					ID:   "gpt-4o-mini-tts",
					Name: "GPT-4o Mini TTS",
					Pricing: profile.Pricing{
						Input:  2.0,  // 2000 nano/tok
						Output: 10.0, // 10000 nano/tok
					},
				},
			},
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				capturedReq = &audio.SpeechRequest{
					Model:      req.Model,
					Input:      req.Input,
					Output:     req.Output,
					Extensions: maps.Clone(req.Extensions),
				}
				if req.Output.Speed != nil {
					s := *req.Output.Speed
					capturedReq.Output.Speed = &s
				}

				// Mutate effective request inside provider to prove caller isolation
				req.Model = "mutated"
				req.Output.Voice = "mutated-voice"
				if req.Output.Speed != nil {
					*req.Output.Speed = 9.9
				}
				req.Extensions["injected"] = mockExtension{id: "injected"}

				return func(yield func(audio.SpeechChunk, error) bool) {
					if !yield(audio.SpeechChunk{
						Data:     []byte("chunk1-"),
						MIMEType: "audio/opus",
						Metadata: map[string]any{"chunk": 1},
					}, nil) {
						return
					}
					if !yield(audio.SpeechChunk{
						Data:     []byte("chunk2"),
						MIMEType: "audio/mpeg",
						Done:     true,
						Metadata: map[string]any{"final": true},
						Metrics: &message.TokenMetrics{
							TotalTokens: 150,
							Tokens: message.TokenDetails{
								Input:  50,
								Output: 100,
							},
						},
					}, nil) {
						return
					}
				}, nil
			},
		}

		defaultSpeed := 1.0
		overrideSpeed := 1.5
		baseExt := mockExtension{id: "base-ext"}
		sharedDefault := mockExtension{id: "shared-ext"}
		sharedOverride := mockExtension{id: "shared-ext"}
		callExt := mockExtension{id: "call-ext"}

		m, err := audio.NewSpeechModel(p, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{
				Voice:      "alloy",
				Format:     "mp3",
				Speed:      &defaultSpeed,
				Language:   "en-US",
				SampleRate: 24000,
			},
			Extensions: map[string]audio.Extension{
				baseExt.ExtensionID():       baseExt,
				sharedDefault.ExtensionID(): sharedDefault,
			},
		})
		if err != nil {
			t.Fatal(err)
		}

		if _, err := m.Stream(context.Background(), nil); err == nil {
			t.Fatal("expected error for nil SpeechRequest")
		}

		callerReq := &audio.SpeechRequest{
			Input: audio.SpeechInput{
				Text:         "Welcome to Loom",
				Instructions: "Speak warmly",
			},
			Output: audio.SpeechOutputConfig{
				Format: "opus",
				Speed:  &overrideSpeed,
			},
			Extensions: map[string]audio.Extension{
				callExt.ExtensionID():        callExt,
				sharedOverride.ExtensionID(): sharedOverride,
			},
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		resp, err := m.Invoke(ctx, callerReq)
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if capturedReq.Model != "gpt-4o-mini-tts" ||
			capturedReq.Output.Voice != "alloy" ||
			capturedReq.Output.Format != "opus" ||
			capturedReq.Output.Language != "en-US" ||
			capturedReq.Output.SampleRate != 24000 ||
			capturedReq.Output.Speed == nil || *capturedReq.Output.Speed != 1.5 {
			t.Fatalf("unexpected merged SpeechRequest: %+v", capturedReq)
		}
		if capturedReq.Extensions["base-ext"] != baseExt ||
			capturedReq.Extensions["call-ext"] != callExt ||
			capturedReq.Extensions["shared-ext"] != sharedOverride {
			t.Fatalf("unexpected merged Extensions: %+v", capturedReq.Extensions)
		}

		// Caller request must remain untouched
		if callerReq.Model != "" ||
			callerReq.Output.Voice != "" ||
			*callerReq.Output.Speed != 1.5 ||
			callerReq.Extensions["base-ext"] != nil ||
			callerReq.Extensions["injected"] != nil {
			t.Fatalf("caller SpeechRequest was mutated: %+v", callerReq)
		}

		if resp.Model != "gpt-4o-mini-tts" {
			t.Errorf("expected response model 'gpt-4o-mini-tts', got %q", resp.Model)
		}
		if string(resp.Data) != "chunk1-chunk2" {
			t.Errorf("expected concatenated audio 'chunk1-chunk2', got %q", resp.Data)
		}
		if resp.MIMEType != "audio/opus" {
			t.Errorf("expected first non-empty MIMEType 'audio/opus', got %q", resp.MIMEType)
		}
		if resp.Metadata["chunk"] != 1 || resp.Metadata["final"] != true {
			t.Errorf("unexpected merged metadata: %+v", resp.Metadata)
		}
		wantCost := message.Cost(1_100_000) // 50*2000 + 100*10000
		if resp.Metrics == nil || resp.Metrics.TotalCost != wantCost || !resp.Metrics.Priced {
			t.Fatalf("expected cost %v (priced=true), got %+v", wantCost, resp.Metrics)
		}
		if len(writer.events) != 3 ||
			writer.events[0].Name != "on_audio_speech_chunk" ||
			writer.events[1].Name != "on_audio_speech_chunk" ||
			writer.events[2].Name != "on_audio_speech" ||
			writer.events[2].Data != resp {
			t.Fatalf("unexpected stream events: %+v", writer.events)
		}
		for i, md := range writer.metas {
			if md.Source != "audio:GPT-4o Mini TTS" {
				t.Fatalf("event %d unexpected source %q", i, md.Source)
			}
		}
	})
}

func TestTranscriptionModelLifecycleConfigMergingAndInvoke(t *testing.T) {
	t.Run("nil provider or empty name", func(t *testing.T) {
		if _, err := audio.NewTranscriptionModel(nil, "whisper-1", nil); err == nil {
			t.Fatal("expected error for nil transcription provider")
		}
		if _, err := audio.NewTranscriptionModel(&simpleTranscriptionProvider{name: "openai"}, "", nil); err == nil {
			t.Fatal("expected error for empty model name")
		}
	})

	t.Run("profile lookup and immutable fluent clones", func(t *testing.T) {
		p := &mockTranscriptionProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-4o-transcribe": {
					ID:   "gpt-4o-transcribe",
					Name: "GPT-4o Transcribe",
					Pricing: profile.Pricing{
						Input:  2.5,
						Output: 10.0,
					},
				},
			},
		}

		ext1 := mockExtension{id: "ext-1"}
		ts := []audio.TimestampGranularity{audio.TimestampWord}
		initCfg := &audio.TranscriptionModelConfig{
			Config: audio.TranscriptionConfig{
				Timestamps: ts,
				Diarize:    true,
			},
			Extensions: map[string]audio.Extension{
				ext1.ExtensionID(): ext1,
			},
		}

		m1, err := audio.NewTranscriptionModel(p, "gpt-4o-transcribe", initCfg)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Mutate initCfg externally
		ts[0] = audio.TimestampSegment
		initCfg.Config.Diarize = false
		delete(initCfg.Extensions, "ext-1")
		if m1.Config().Config.Timestamps[0] != audio.TimestampWord || !m1.Config().Config.Diarize || m1.Config().Extensions["ext-1"] != ext1 {
			t.Fatalf("TranscriptionModelConfig mutated externally: %+v", m1.Config())
		}

		if m1.Name() != "gpt-4o-transcribe" || m1.Provider() != p {
			t.Fatalf("unexpected Name/Provider accessors")
		}
		if m1.Profile() == nil || m1.Profile().ID != "gpt-4o-transcribe" {
			t.Fatalf("expected profile lookup to succeed, got %+v", m1.Profile())
		}

		ext2 := mockExtension{id: "ext-2"}
		customProf := &profile.Profile{ID: "custom-stt", Name: "Custom STT"}
		m2 := m1.WithTranscriptionConfig(audio.TranscriptionConfig{
			Timestamps: []audio.TimestampGranularity{audio.TimestampSegment},
			Translate:  true,
		}).WithExtension(ext2).WithProfile(customProf)

		if m1.Config().Config.Translate || m1.Config().Extensions["ext-2"] != nil {
			t.Fatalf("m1 mutated by fluent clones: %+v", m1.Config())
		}
		if !m2.Config().Config.Translate || m2.Config().Config.Timestamps[0] != audio.TimestampSegment || m2.Config().Extensions["ext-2"] != ext2 {
			t.Fatalf("unexpected m2 config: %+v", m2.Config())
		}
		if m2.Profile() != customProf {
			t.Fatalf("unexpected m2 profile: %+v", m2.Profile())
		}

		m3 := m2.WithConfig(audio.TranscriptionModelConfig{
			Config: audio.TranscriptionConfig{Diarize: true},
		})
		if !m3.Config().Config.Diarize || m3.Config().Config.Translate || len(m3.Config().Extensions) != 0 {
			t.Fatalf("unexpected m3 config after WithConfig: %+v", m3.Config())
		}
	})

	t.Run("Stream and Invoke merge config without caller mutation, concatenate deltas, and estimate cost", func(t *testing.T) {
		var capturedReq *audio.TranscriptionRequest
		p := &mockTranscriptionProvider{
			name: "openai",
			profiles: map[string]profile.Profile{
				"gpt-4o-transcribe": {
					ID:   "gpt-4o-transcribe",
					Name: "GPT-4o Transcribe",
					Pricing: profile.Pricing{
						Input:  2.0,  // 2000 nano/tok
						Output: 10.0, // 10000 nano/tok
					},
				},
			},
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				audioCopy := req.Input.Audio
				audioCopy.Data = slices.Clone(req.Input.Audio.Data)
				audioCopy.Extras = maps.Clone(req.Input.Audio.Extras)
				capturedReq = &audio.TranscriptionRequest{
					Model: req.Model,
					Input: audio.TranscriptionInput{
						Audio:    audioCopy,
						Prompt:   req.Input.Prompt,
						Language: req.Input.Language,
					},
					Config: audio.TranscriptionConfig{
						Timestamps: slices.Clone(req.Config.Timestamps),
						Diarize:    req.Config.Diarize,
						Translate:  req.Config.Translate,
					},
					Extensions: maps.Clone(req.Extensions),
				}

				// Mutate effective request inside provider
				req.Model = "mutated"
				req.Input.Audio.Data[0] = 'X'
				req.Input.Audio.Extras["k"] = "mutated"
				req.Extensions["injected"] = mockExtension{id: "injected"}

				return func(yield func(audio.TranscriptionChunk, error) bool) {
					if !yield(audio.TranscriptionChunk{
						Text:     "Hello ",
						Language: "en",
						Segments: []audio.Segment{{ID: "s1", Start: 0, End: time.Second, Text: "Hello", Speaker: "A"}},
						Words:    []audio.Word{{Start: 0, End: 500 * time.Millisecond, Word: "Hello"}},
						Metadata: map[string]any{"part": 1},
					}, nil) {
						return
					}
					if !yield(audio.TranscriptionChunk{
						Text:     "world!",
						Duration: 2 * time.Second,
						Done:     true,
						Segments: []audio.Segment{{ID: "s2", Start: time.Second, End: 2 * time.Second, Text: "world!", Speaker: "A"}},
						Words:    []audio.Word{{Start: time.Second, End: 2 * time.Second, Word: "world!"}},
						Metadata: map[string]any{"done": true},
						Metrics: &message.TokenMetrics{
							TotalTokens: 150,
							Tokens: message.TokenDetails{
								Input:  50,
								Output: 100,
							},
						},
					}, nil) {
						return
					}
				}, nil
			},
		}

		baseExt := mockExtension{id: "base-ext"}
		callExt := mockExtension{id: "call-ext"}

		m, err := audio.NewTranscriptionModel(p, "gpt-4o-transcribe", &audio.TranscriptionModelConfig{
			Config: audio.TranscriptionConfig{
				Timestamps: []audio.TimestampGranularity{audio.TimestampSegment},
				Diarize:    true,
			},
			Extensions: map[string]audio.Extension{
				baseExt.ExtensionID(): baseExt,
			},
		})
		if err != nil {
			t.Fatal(err)
		}

		if _, err := m.Stream(context.Background(), nil); err == nil {
			t.Fatal("expected error for nil TranscriptionRequest")
		}

		callerReq := &audio.TranscriptionRequest{
			Input: audio.TranscriptionInput{
				Audio: message.AudioBlock{
					Data:     []byte("wav-payload"),
					MIMEType: "audio/wav",
					Extras:   map[string]any{"k": "orig"},
				},
				Prompt:   "technical terms",
				Language: "en",
			},
			Config: audio.TranscriptionConfig{
				Translate: true,
			},
			Extensions: map[string]audio.Extension{
				callExt.ExtensionID(): callExt,
			},
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		resp, err := m.Invoke(ctx, callerReq)
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if capturedReq.Model != "gpt-4o-transcribe" ||
			!capturedReq.Config.Diarize ||
			!capturedReq.Config.Translate ||
			len(capturedReq.Config.Timestamps) != 1 ||
			capturedReq.Config.Timestamps[0] != audio.TimestampSegment {
			t.Fatalf("unexpected merged TranscriptionRequest: %+v", capturedReq)
		}
		if capturedReq.Extensions["base-ext"] != baseExt || capturedReq.Extensions["call-ext"] != callExt {
			t.Fatalf("unexpected merged Extensions: %+v", capturedReq.Extensions)
		}

		// Verify callerReq untouched
		if callerReq.Model != "" ||
			string(callerReq.Input.Audio.Data) != "wav-payload" ||
			callerReq.Input.Audio.Extras["k"] != "orig" ||
			callerReq.Extensions["base-ext"] != nil ||
			callerReq.Extensions["injected"] != nil {
			t.Fatalf("caller TranscriptionRequest was mutated: %+v", callerReq)
		}

		if resp.Model != "gpt-4o-transcribe" ||
			resp.Text != "Hello world!" ||
			resp.Language != "en" ||
			resp.Duration != 2*time.Second ||
			len(resp.Segments) != 2 ||
			len(resp.Words) != 2 {
			t.Fatalf("unexpected TranscriptionResponse: %+v", resp)
		}
		if resp.Metadata["part"] != 1 || resp.Metadata["done"] != true {
			t.Errorf("unexpected merged metadata: %+v", resp.Metadata)
		}
		wantCost := message.Cost(1_100_000)
		if resp.Metrics == nil || resp.Metrics.TotalCost != wantCost || !resp.Metrics.Priced {
			t.Fatalf("expected cost %v (priced=true), got %+v", wantCost, resp.Metrics)
		}
		if len(writer.events) != 3 ||
			writer.events[0].Name != "on_audio_transcription_chunk" ||
			writer.events[1].Name != "on_audio_transcription_chunk" ||
			writer.events[2].Name != "on_audio_transcription" ||
			writer.events[2].Data != resp {
			t.Fatalf("unexpected stream events: %+v", writer.events)
		}
		for i, md := range writer.metas {
			if md.Source != "audio:GPT-4o Transcribe" {
				t.Fatalf("event %d unexpected source %q", i, md.Source)
			}
		}
	})
}

func TestMiddlewareExecutionOrder(t *testing.T) {
	t.Run("speech middleware order", func(t *testing.T) {
		p := &simpleSpeechProvider{name: "test"}
		m, _ := audio.NewSpeechModel(p, "tts-model", nil)

		var order []string
		mw1 := func(next audio.SpeechStreamer) audio.SpeechStreamer {
			return func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				order = append(order, "mw1_before")
				s, err := next(ctx, req)
				order = append(order, "mw1_after")
				return s, err
			}
		}
		mw2 := func(next audio.SpeechStreamer) audio.SpeechStreamer {
			return func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				order = append(order, "mw2_before")
				s, err := next(ctx, req)
				order = append(order, "mw2_after")
				return s, err
			}
		}

		m = m.WithMiddleware(mw1, mw2)
		if _, err := m.Invoke(context.Background(), audio.Text("hi")); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		want := []string{"mw1_before", "mw2_before", "mw2_after", "mw1_after"}
		if !reflect.DeepEqual(order, want) {
			t.Fatalf("expected middleware order %v, got %v", want, order)
		}
	})

	t.Run("transcription middleware order", func(t *testing.T) {
		p := &simpleTranscriptionProvider{name: "test"}
		m, _ := audio.NewTranscriptionModel(p, "stt-model", nil)

		var order []string
		mw1 := func(next audio.TranscriptionStreamer) audio.TranscriptionStreamer {
			return func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				order = append(order, "mw1_before")
				s, err := next(ctx, req)
				order = append(order, "mw1_after")
				return s, err
			}
		}
		mw2 := func(next audio.TranscriptionStreamer) audio.TranscriptionStreamer {
			return func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				order = append(order, "mw2_before")
				s, err := next(ctx, req)
				order = append(order, "mw2_after")
				return s, err
			}
		}

		m = m.WithMiddleware(mw1, mw2)
		if _, err := m.Invoke(context.Background(), audio.Clip([]byte("wav"), "audio/wav")); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		want := []string{"mw1_before", "mw2_before", "mw2_after", "mw1_after"}
		if !reflect.DeepEqual(order, want) {
			t.Fatalf("expected middleware order %v, got %v", want, order)
		}
	})
}

func TestTelemetryMiddleware(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	defer otel.SetTracerProvider(prevTP)

	t.Run("speech telemetry records span attributes, TTFC, output bytes, content opt-in, and errors", func(t *testing.T) {
		p := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return func(yield func(audio.SpeechChunk, error) bool) {
					time.Sleep(2 * time.Millisecond)
					if !yield(audio.SpeechChunk{Data: []byte("1234"), MIMEType: "audio/mp3"}, nil) {
						return
					}
					yield(audio.SpeechChunk{
						Data: []byte("56"),
						Done: true,
						Metrics: &message.TokenMetrics{
							TotalTokens: 30,
							Tokens: message.TokenDetails{
								Input:  10,
								Output: 20,
							},
						},
					}, nil)
				}, nil
			},
		}

		m, _ := audio.NewSpeechModel(p, "tts-1", nil)
		ctxNoContent := context.WithValue(context.Background(), telemetry.KeyLoomThreadID, "thread-speech-1")
		_, err := m.Invoke(ctxNoContent, &audio.SpeechRequest{
			Input: audio.SpeechInput{
				Text:         "Hello world",
				Instructions: "Cheerful",
			},
			Output: audio.SpeechOutputConfig{
				Voice:  "alloy",
				Format: "mp3",
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		ctxWithContent := telemetry.WithContentRecording(context.Background())
		_, err = m.Invoke(ctxWithContent, audio.Text("Secret speech"))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		spans := spanRecorder.Ended()
		if len(spans) < 2 {
			t.Fatalf("expected at least 2 spans, got %d", len(spans))
		}

		first := spans[len(spans)-2]
		if first.Name() != "synthesize_speech tts-1" {
			t.Errorf("unexpected span name %q", first.Name())
		}
		attrs := attrMap(first.Attributes())
		checks := map[string]any{
			string(telemetry.KeyGenAIOperation):         string(telemetry.OpGenerateContent),
			string(telemetry.KeyGenAIProvider):          string(telemetry.ProviderOpenAI),
			string(telemetry.KeyGenAIRequestModel):      "tts-1",
			string(telemetry.KeyGenAIConversationID):    "thread-speech-1",
			"audio.voice":                               "alloy",
			"audio.format":                              "mp3",
			"audio.output_bytes":                        int64(6),
			string(telemetry.KeyGenAIUsageInputTokens):  int64(10),
			string(telemetry.KeyGenAIUsageOutputTokens): int64(20),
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
		if ttfc, ok := attrs[string(telemetry.KeyGenAIResponseTimeToFirst)].(float64); !ok || ttfc <= 0 {
			t.Errorf("expected positive time_to_first_chunk, got %v", attrs[string(telemetry.KeyGenAIResponseTimeToFirst)])
		}
		if _, exists := attrs["audio.input_text"]; exists {
			t.Errorf("expected audio.input_text not recorded without opt-in")
		}

		secondAttrs := attrMap(spans[len(spans)-1].Attributes())
		if secondAttrs["audio.input_text"] != "Secret speech" {
			t.Errorf("expected audio.input_text recorded with opt-in, got %v", secondAttrs["audio.input_text"])
		}

		// Mid-stream error and immediate error
		beforeErrCount := len(spanRecorder.Ended())
		streamErr := errors.New("stream broken")
		errProv := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return func(yield func(audio.SpeechChunk, error) bool) {
					yield(audio.SpeechChunk{}, streamErr)
				}, nil
			},
		}
		errModel, _ := audio.NewSpeechModel(errProv, "tts-1", nil)
		if _, err := errModel.Invoke(context.Background(), audio.Text("fail")); !errors.Is(err, streamErr) {
			t.Fatalf("expected streamErr, got %v", err)
		}

		initErr := errors.New("connect failed")
		initErrProv := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return nil, initErr
			},
		}
		initErrModel, _ := audio.NewSpeechModel(initErrProv, "tts-1", nil)
		if _, err := initErrModel.Invoke(context.Background(), audio.Text("fail")); !errors.Is(err, initErr) {
			t.Fatalf("expected initErr, got %v", err)
		}

		spans = spanRecorder.Ended()
		if len(spans) != beforeErrCount+2 {
			t.Fatalf("expected 2 error spans, got %d", len(spans)-beforeErrCount)
		}
		for _, s := range spans[beforeErrCount:] {
			if s.Status().Code != codes.Error {
				t.Errorf("expected Error status on span %q", s.Name())
			}
			if _, ok := attrMap(s.Attributes())[string(telemetry.KeyErrorType)]; !ok {
				t.Errorf("expected error.type on span %q", s.Name())
			}
		}
	})

	t.Run("transcription telemetry records span attributes, TTFC, input bytes, content opt-in, and errors", func(t *testing.T) {
		beforeCount := len(spanRecorder.Ended())
		p := &mockTranscriptionProvider{
			name: "google-genai",
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				return func(yield func(audio.TranscriptionChunk, error) bool) {
					time.Sleep(2 * time.Millisecond)
					if !yield(audio.TranscriptionChunk{Text: "hello ", Language: "fr"}, nil) {
						return
					}
					yield(audio.TranscriptionChunk{
						Text: "world",
						Done: true,
						Metrics: &message.TokenMetrics{
							TotalTokens: 45,
							Tokens: message.TokenDetails{
								Input:  25,
								Output: 20,
							},
						},
					}, nil)
				}, nil
			},
		}

		m, _ := audio.NewTranscriptionModel(p, "gemini-2.5-flash", nil)
		ctxNoContent := context.WithValue(context.Background(), telemetry.KeyLoomThreadID, "thread-stt-1")
		_, err := m.Invoke(ctxNoContent, &audio.TranscriptionRequest{
			Input: audio.TranscriptionInput{
				Audio:    message.AudioBlock{Data: []byte("12345678"), MIMEType: "audio/wav"},
				Prompt:   "medical",
				Language: "fr",
			},
			Config: audio.TranscriptionConfig{
				Translate: true,
				Diarize:   true,
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		ctxWithContent := telemetry.WithContentRecording(context.Background())
		_, err = m.Invoke(ctxWithContent, &audio.TranscriptionRequest{
			Input: audio.TranscriptionInput{
				Audio:  message.AudioBlock{Data: []byte("1234"), MIMEType: "audio/mp3"},
				Prompt: "secret prompt",
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		spans := spanRecorder.Ended()
		if len(spans) != beforeCount+2 {
			t.Fatalf("expected 2 new spans, got %d", len(spans)-beforeCount)
		}

		first := spans[beforeCount]
		if first.Name() != "transcribe_audio gemini-2.5-flash" {
			t.Errorf("unexpected span name %q", first.Name())
		}
		attrs := attrMap(first.Attributes())
		checks := map[string]any{
			string(telemetry.KeyGenAIOperation):         string(telemetry.OpGenerateContent),
			string(telemetry.KeyGenAIProvider):          string(telemetry.ProviderGCPGemini),
			string(telemetry.KeyGenAIRequestModel):      "gemini-2.5-flash",
			string(telemetry.KeyGenAIConversationID):    "thread-stt-1",
			"audio.language":                            "fr",
			"audio.detected_language":                   "fr",
			"audio.translate":                           true,
			"audio.diarize":                             true,
			"audio.input_bytes":                         int64(8),
			string(telemetry.KeyGenAIUsageInputTokens):  int64(25),
			string(telemetry.KeyGenAIUsageOutputTokens): int64(20),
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
		if ttfc, ok := attrs[string(telemetry.KeyGenAIResponseTimeToFirst)].(float64); !ok || ttfc <= 0 {
			t.Errorf("expected positive time_to_first_chunk, got %v", attrs[string(telemetry.KeyGenAIResponseTimeToFirst)])
		}
		if _, exists := attrs["audio.prompt"]; exists {
			t.Errorf("expected audio.prompt not recorded without opt-in")
		}

		secondAttrs := attrMap(spans[beforeCount+1].Attributes())
		if secondAttrs["audio.prompt"] != "secret prompt" || secondAttrs["audio.transcript"] != "hello world" {
			t.Errorf("expected opt-in prompt and transcript recorded, got prompt=%v transcript=%v", secondAttrs["audio.prompt"], secondAttrs["audio.transcript"])
		}

		// Mid-stream and initial errors
		beforeErr := len(spanRecorder.Ended())
		sttErr := errors.New("stt failure")
		errProv := &mockTranscriptionProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				return nil, sttErr
			},
		}
		errModel, _ := audio.NewTranscriptionModel(errProv, "whisper-1", nil)
		if _, err := errModel.Invoke(context.Background(), audio.Clip([]byte("wav"), "audio/wav")); !errors.Is(err, sttErr) {
			t.Fatalf("expected sttErr, got %v", err)
		}
		spans = spanRecorder.Ended()
		if len(spans) != beforeErr+1 || spans[beforeErr].Status().Code != codes.Error {
			t.Fatalf("expected error span recorded")
		}
	})
}

func TestFromLLMAdapters(t *testing.T) {
	t.Run("nil model errors", func(t *testing.T) {
		if _, err := audio.NewSpeechLLMProvider(nil); err == nil {
			t.Fatal("expected error from NewSpeechLLMProvider(nil)")
		}
		if _, err := audio.SpeechFromLLM(nil); err == nil {
			t.Fatal("expected error from SpeechFromLLM(nil)")
		}
		if _, err := audio.NewTranscriptionLLMProvider(nil); err == nil {
			t.Fatal("expected error from NewTranscriptionLLMProvider(nil)")
		}
		if _, err := audio.TranscriptionFromLLM(nil); err == nil {
			t.Fatal("expected error from TranscriptionFromLLM(nil)")
		}
	})

	t.Run("SpeechFromLLM streams audio chunks, skips thought audio, forwards extensions, and preserves profile", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "google-genai",
			streamer: func(ctx context.Context, req *llm.Request) (llm.StreamResponse, error) {
				return func(yield func(message.AssistantChunk, error) bool) {
					if !yield(message.AssistantChunk{
						Content: message.Content{
							&message.TextBlock{Text: "speaking..."},
							&message.AudioBlock{
								Data:     []byte("thought-audio"),
								MIMEType: "audio/pcm",
								Extras:   map[string]any{"thought": true},
							},
							&message.AudioBlock{
								Data:     []byte("part1-"),
								MIMEType: "audio/pcm",
								Extras:   map[string]any{"sample_rate": 24000},
							},
						},
					}, nil) {
						return
					}
					yield(message.AssistantChunk{
						Content: message.Content{
							&message.AudioBlock{
								Data:     []byte("part2"),
								MIMEType: "audio/pcm",
							},
						},
						Metrics: &message.TokenMetrics{
							TotalTokens: 110,
							Tokens: message.TokenDetails{
								Input:  10,
								Output: 100,
							},
						},
						Done: true,
					}, nil)
				}, nil
			},
		}

		llmModel, err := llm.NewModel(lp, "gemini-2.5-flash-preview-tts", nil)
		if err != nil {
			t.Fatal(err)
		}
		customProf := &profile.Profile{
			ID:   "gemini-2.5-flash-preview-tts",
			Name: "Gemini TTS",
			Pricing: profile.Pricing{
				Input:  1.0,  // 1000 nano/tok
				Output: 20.0, // 20000 nano/tok
			},
		}
		llmModel = llmModel.WithProfile(customProf)

		speechModel, err := audio.SpeechFromLLM(llmModel)
		if err != nil {
			t.Fatalf("SpeechFromLLM failed: %v", err)
		}

		llmExt := mockLLMExtension{id: "google-genai.speech"}
		req := &audio.SpeechRequest{
			Input: audio.SpeechInput{
				Text:         "Hello from Loom",
				Instructions: "Speak cheerfully",
			},
			Extensions: map[string]audio.Extension{
				llmExt.ExtensionID(): llmExt,
			},
		}

		// Verify Stream yields 2 audio chunks + 1 Done chunk with cost estimated
		s, err := speechModel.Stream(context.Background(), req)
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}
		var chunks []audio.SpeechChunk
		for c, err := range s {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			chunks = append(chunks, c)
		}
		if len(chunks) != 3 {
			t.Fatalf("expected 3 speech chunks (2 data + 1 done), got %d", len(chunks))
		}
		if string(chunks[0].Data) != "part1-" || string(chunks[1].Data) != "part2" || !chunks[2].Done {
			t.Fatalf("unexpected chunks: %+v", chunks)
		}
		if chunks[2].Metrics == nil || chunks[2].Metrics.TotalCost != message.Cost(2_010_000) || !chunks[2].Metrics.Priced {
			t.Fatalf("expected preserved profile cost 2010000 on Done chunk, got %+v", chunks[2].Metrics)
		}

		// Verify Invoke aggregates properly and check forwarded LLM messages & extensions
		resp, err := speechModel.Invoke(context.Background(), req)
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}
		if string(resp.Data) != "part1-part2" || resp.MIMEType != "audio/pcm" {
			t.Fatalf("unexpected SpeechResponse: %+v", resp)
		}
		if lp.lastReq == nil || len(lp.lastReq.Messages) != 2 {
			t.Fatalf("expected 2 messages (system + user), got %+v", lp.lastReq)
		}
		sysMsg, ok := lp.lastReq.Messages[0].(*message.System)
		if !ok || sysMsg.Content.Text() != "Speak cheerfully" {
			t.Fatalf("unexpected system message: %+v", lp.lastReq.Messages[0])
		}
		usrMsg, ok := lp.lastReq.Messages[1].(*message.User)
		if !ok || usrMsg.Content.Text() != "Hello from Loom" {
			t.Fatalf("unexpected user message: %+v", lp.lastReq.Messages[1])
		}
		if lp.lastReq.Extensions["google-genai.speech"] != llmExt {
			t.Errorf("expected llm.Extension to be forwarded")
		}
	})

	t.Run("TranscriptionFromLLM validates input, streams text deltas, forwards extensions, and preserves profile", func(t *testing.T) {
		lp := &mockLLMProvider{
			name: "google-genai",
			streamer: func(ctx context.Context, req *llm.Request) (llm.StreamResponse, error) {
				return func(yield func(message.AssistantChunk, error) bool) {
					if !yield(message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "Good "}},
					}, nil) {
						return
					}
					yield(message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "morning."}},
						Metrics: &message.TokenMetrics{
							TotalTokens: 60,
							Tokens: message.TokenDetails{
								Input:  40,
								Output: 20,
							},
						},
						Done: true,
					}, nil)
				}, nil
			},
		}

		llmModel, _ := llm.NewModel(lp, "gemini-2.5-flash", nil)
		customProf := &profile.Profile{
			ID:   "gemini-2.5-flash",
			Name: "Gemini 2.5 Flash",
			Pricing: profile.Pricing{
				Input:  1.0,
				Output: 5.0,
			},
		}
		llmModel = llmModel.WithProfile(customProf)

		sttModel, err := audio.TranscriptionFromLLM(llmModel)
		if err != nil {
			t.Fatalf("TranscriptionFromLLM failed: %v", err)
		}

		// Empty audio rejected
		if _, err := sttModel.Invoke(context.Background(), &audio.TranscriptionRequest{}); err == nil {
			t.Fatal("expected error for empty AudioBlock")
		}

		llmExt := mockLLMExtension{id: "google-genai.stt"}
		resp, err := sttModel.Invoke(context.Background(), &audio.TranscriptionRequest{
			Input: audio.TranscriptionInput{
				Audio: message.AudioBlock{
					Data:     []byte("mp3-bytes"),
					MIMEType: "audio/mpeg",
				},
				Prompt:   "Proper nouns: Loom",
				Language: "es",
			},
			Config: audio.TranscriptionConfig{
				Translate: true,
			},
			Extensions: map[string]audio.Extension{
				llmExt.ExtensionID(): llmExt,
			},
		})
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if resp.Text != "Good morning." || resp.Language != "es" {
			t.Fatalf("unexpected TranscriptionResponse: %+v", resp)
		}
		// 40*1000 + 20*5000 = 140,000
		if resp.Metrics == nil || resp.Metrics.TotalCost != message.Cost(140_000) || !resp.Metrics.Priced {
			t.Fatalf("expected preserved profile cost 140000, got %+v", resp.Metrics)
		}

		if lp.lastReq == nil || len(lp.lastReq.Messages) != 1 {
			t.Fatalf("expected 1 user message, got %+v", lp.lastReq)
		}
		usrMsg, ok := lp.lastReq.Messages[0].(*message.User)
		if !ok || len(usrMsg.Content) != 2 {
			t.Fatalf("expected *message.User with 2 blocks, got %+v", lp.lastReq.Messages[0])
		}
		txtBlk, ok := usrMsg.Content[0].(*message.TextBlock)
		if !ok || !strings.Contains(txtBlk.Text, "Translate") || !strings.Contains(txtBlk.Text, "es") || !strings.Contains(txtBlk.Text, "Proper nouns: Loom") {
			t.Fatalf("unexpected transcription instruction block: %+v", usrMsg.Content[0])
		}
		audBlk, ok := usrMsg.Content[1].(*message.AudioBlock)
		if !ok || !bytes.Equal(audBlk.Data, []byte("mp3-bytes")) || audBlk.MIMEType != "audio/mpeg" {
			t.Fatalf("unexpected audio block: %+v", usrMsg.Content[1])
		}
		if lp.lastReq.Extensions["google-genai.stt"] != llmExt {
			t.Errorf("expected llm.Extension to be forwarded")
		}
	})
}

func TestAsTool(t *testing.T) {
	t.Run("SpeechModel.AsTool nil check, defaults, execution, validation, and errors", func(t *testing.T) {
		var nilModel *audio.SpeechModel
		if _, err := nilModel.AsTool(); err == nil {
			t.Fatal("expected error calling AsTool on nil SpeechModel")
		}

		var capturedReq *audio.SpeechRequest
		p := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				capturedReq = req
				return func(yield func(audio.SpeechChunk, error) bool) {
					yield(audio.SpeechChunk{
						Data:     []byte("synthesized-mp3"),
						MIMEType: "audio/mpeg",
						Done:     true,
					}, nil)
				}, nil
			},
		}

		m, _ := audio.NewSpeechModel(p, "gpt-4o-mini-tts", nil)
		ttsTool, err := m.AsTool()
		if err != nil {
			t.Fatalf("AsTool failed: %v", err)
		}
		if ttsTool.Definition.Name != "synthesize_speech" ||
			ttsTool.Definition.Title != "Speech Synthesizer" ||
			ttsTool.Definition.Description != "Convert text into spoken audio." {
			t.Fatalf("unexpected default speech tool definition: %+v", ttsTool.Definition)
		}

		c := tool.NewContainer(ttsTool)
		toolMsg, err := c.Call(context.Background(), &message.ToolCall{
			ID:   "call_tts",
			Name: "synthesize_speech",
			Args: map[string]any{
				"text":         "Hello world",
				"instructions": "Slowly",
				"voice":        "alloy",
				"format":       "mp3",
				"language":     "en-US",
			},
		})
		if err != nil {
			t.Fatalf("tool Call failed: %v", err)
		}

		if capturedReq.Input.Text != "Hello world" ||
			capturedReq.Input.Instructions != "Slowly" ||
			capturedReq.Output.Voice != "alloy" ||
			capturedReq.Output.Format != "mp3" ||
			capturedReq.Output.Language != "en-US" {
			t.Fatalf("unexpected forwarded SpeechRequest: %+v", capturedReq)
		}

		if len(toolMsg.Content) != 1 {
			t.Fatalf("expected 1 audio block, got %d", len(toolMsg.Content))
		}
		audBlk, ok := toolMsg.Content[0].(*message.AudioBlock)
		if !ok || !bytes.Equal(audBlk.Data, []byte("synthesized-mp3")) || audBlk.MIMEType != "audio/mpeg" {
			t.Fatalf("unexpected AudioBlock in tool output: %+v", toolMsg.Content[0])
		}

		// Blank text validation error & custom ToolConfig & provider error
		expectedErr := errors.New("tts quota exceeded")
		errProv := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return nil, expectedErr
			},
		}
		errModel, _ := audio.NewSpeechModel(errProv, "tts-1", nil)
		customTool, err := errModel.AsTool(audio.ToolConfig{
			Name:        "speak_text",
			Title:       "Speaker",
			Description: "Speaks text aloud.",
			ToolOptions: []tool.Option{
				tool.WithAnnotation(tool.Annotation{IsOpenWorld: true}),
			},
		})
		if err != nil {
			t.Fatalf("AsTool failed: %v", err)
		}
		if customTool.Definition.Name != "speak_text" || !customTool.Annotation.IsOpenWorld {
			t.Fatalf("unexpected custom speech tool: %+v", customTool.Definition)
		}

		c2 := tool.NewContainer(customTool)
		_, err = c2.Call(context.Background(), &message.ToolCall{
			ID:   "call_blank",
			Name: "speak_text",
			Args: map[string]any{"text": "   "},
		})
		if !errors.Is(err, tool.ErrInvalidInput) {
			t.Fatalf("expected tool.ErrInvalidInput for blank text, got %v", err)
		}

		_, err = c2.Call(context.Background(), &message.ToolCall{
			ID:   "call_err",
			Name: "speak_text",
			Args: map[string]any{"text": "valid"},
		})
		if !errors.Is(err, expectedErr) {
			t.Fatalf("expected provider error %v, got %v", expectedErr, err)
		}
	})

	t.Run("TranscriptionModel.AsTool nil check, defaults, base64/URL execution, validation, and errors", func(t *testing.T) {
		var nilModel *audio.TranscriptionModel
		if _, err := nilModel.AsTool(); err == nil {
			t.Fatal("expected error calling AsTool on nil TranscriptionModel")
		}

		var capturedReq *audio.TranscriptionRequest
		p := &mockTranscriptionProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				capturedReq = req
				return func(yield func(audio.TranscriptionChunk, error) bool) {
					yield(audio.TranscriptionChunk{
						Text:     "Transcribed speech",
						Language: "en",
						Duration: 3 * time.Second,
						Segments: []audio.Segment{{ID: "0", Text: "Transcribed speech"}},
						Done:     true,
						Metadata: map[string]any{"confidence": 0.98},
					}, nil)
				}, nil
			},
		}

		m, _ := audio.NewTranscriptionModel(p, "whisper-1", nil)
		sttTool, err := m.AsTool()
		if err != nil {
			t.Fatalf("AsTool failed: %v", err)
		}
		if sttTool.Definition.Name != "transcribe_audio" ||
			sttTool.Definition.Title != "Audio Transcriber" ||
			sttTool.Definition.Description != "Transcribe audio from a URL or base64 payload into text." {
			t.Fatalf("unexpected default transcription tool definition: %+v", sttTool.Definition)
		}

		c := tool.NewContainer(sttTool)
		payloadB64 := base64.StdEncoding.EncodeToString([]byte("raw-audio-data"))
		toolMsg, err := c.Call(context.Background(), &message.ToolCall{
			ID:   "call_stt_b64",
			Name: "transcribe_audio",
			Args: map[string]any{
				"audio_base64": payloadB64,
				"mime_type":    "audio/wav",
				"prompt":       "Loom",
				"language":     "en",
				"translate":    true,
			},
		})
		if err != nil {
			t.Fatalf("base64 tool Call failed: %v", err)
		}

		if string(capturedReq.Input.Audio.Data) != "raw-audio-data" ||
			capturedReq.Input.Audio.MIMEType != "audio/wav" ||
			capturedReq.Input.Prompt != "Loom" ||
			capturedReq.Input.Language != "en" ||
			!capturedReq.Config.Translate {
			t.Fatalf("unexpected forwarded TranscriptionRequest: %+v", capturedReq)
		}
		if toolMsg.Content.Text() != "Transcribed speech" {
			t.Fatalf("expected transcribed text in Content, got %q", toolMsg.Content.Text())
		}
		out, ok := toolMsg.StructuredContent.(audio.TranscriptionToolOutput)
		if !ok || out.Language != "en" || out.DurationSeconds != 3.0 || len(out.Segments) != 1 || out.Metadata["confidence"] != 0.98 {
			t.Fatalf("unexpected StructuredContent: %+v", toolMsg.StructuredContent)
		}

		// URL execution
		_, err = c.Call(context.Background(), &message.ToolCall{
			ID:   "call_stt_url",
			Name: "transcribe_audio",
			Args: map[string]any{
				"audio_url": "https://example.com/meeting.mp3",
				"mime_type": "audio/mpeg",
			},
		})
		if err != nil {
			t.Fatalf("URL tool Call failed: %v", err)
		}
		if capturedReq.Input.Audio.URL != "https://example.com/meeting.mp3" || capturedReq.Input.Audio.MIMEType != "audio/mpeg" {
			t.Fatalf("unexpected URL TranscriptionRequest: %+v", capturedReq)
		}

		// Validation errors
		_, err = c.Call(context.Background(), &message.ToolCall{
			ID:   "call_empty",
			Name: "transcribe_audio",
			Args: map[string]any{},
		})
		if !errors.Is(err, tool.ErrInvalidInput) {
			t.Fatalf("expected tool.ErrInvalidInput when neither URL nor base64 provided, got %v", err)
		}

		_, err = c.Call(context.Background(), &message.ToolCall{
			ID:   "call_bad_b64",
			Name: "transcribe_audio",
			Args: map[string]any{"audio_base64": "!!!not-base64!!!"},
		})
		if !errors.Is(err, tool.ErrInvalidInput) {
			t.Fatalf("expected tool.ErrInvalidInput for invalid base64, got %v", err)
		}
	})
}

func TestStreamWriterChunkForwarding(t *testing.T) {
	t.Run("SpeechModel.Stream emits on_audio_speech_chunk with source and defensive copies", func(t *testing.T) {
		streamErr := errors.New("trailing stream error")
		p := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return func(yield func(audio.SpeechChunk, error) bool) {
					if !yield(audio.SpeechChunk{
						Data:     []byte("part1"),
						MIMEType: "audio/mpeg",
						Metadata: map[string]any{"seq": 1},
						Metrics: &message.TokenMetrics{
							TotalTokens: 15,
							Tokens:      message.TokenDetails{Input: 5, Output: 10},
						},
					}, nil) {
						return
					}
					if !yield(audio.SpeechChunk{
						Data:     []byte("part2"),
						MIMEType: "audio/mpeg",
						Done:     true,
					}, nil) {
						return
					}
					yield(audio.SpeechChunk{Data: []byte("ignored")}, streamErr)
				}, nil
			},
		}

		m, err := audio.NewSpeechModel(p, "tts-1", nil)
		if err != nil {
			t.Fatal(err)
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		s, err := m.Stream(ctx, audio.Text("hello"))
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		var gotErr error
		var yielded []audio.SpeechChunk
		for chunk, err := range s {
			if err != nil {
				gotErr = err
				break
			}
			chunk.Data[0] = 'X'
			if chunk.Metadata != nil {
				chunk.Metadata["seq"] = 999
			}
			if chunk.Metrics != nil {
				chunk.Metrics.TotalTokens = 999
			}
			yielded = append(yielded, chunk)
		}

		if !errors.Is(gotErr, streamErr) {
			t.Fatalf("expected streamErr, got %v", gotErr)
		}
		if len(yielded) != 2 {
			t.Fatalf("expected 2 non-error chunks, got %d", len(yielded))
		}
		if len(writer.events) != 2 {
			t.Fatalf("expected 2 stream events (error chunk must not be emitted), got %d", len(writer.events))
		}

		for i, md := range writer.metas {
			if md.Source != "audio:tts-1" {
				t.Errorf("event %d source = %q, want %q", i, md.Source, "audio:tts-1")
			}
		}

		ev0, ok := writer.events[0].Data.(audio.SpeechChunk)
		if !ok {
			t.Fatalf("expected audio.SpeechChunk event data, got %T", writer.events[0].Data)
		}
		if writer.events[0].Name != "on_audio_speech_chunk" || string(ev0.Data) != "part1" || ev0.Metadata["seq"] != 1 || ev0.Metrics == nil || ev0.Metrics.TotalTokens != 15 {
			t.Fatalf("first event mutated or unexpected: %+v", ev0)
		}

		ev1, ok := writer.events[1].Data.(audio.SpeechChunk)
		if !ok {
			t.Fatalf("expected audio.SpeechChunk event data, got %T", writer.events[1].Data)
		}
		if writer.events[1].Name != "on_audio_speech_chunk" || string(ev1.Data) != "part2" || !ev1.Done {
			t.Fatalf("second event unexpected: %+v", ev1)
		}
	})

	t.Run("SpeechModel.Invoke emits per-chunk events and final on_audio_speech", func(t *testing.T) {
		p := &mockSpeechProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
				return func(yield func(audio.SpeechChunk, error) bool) {
					if !yield(audio.SpeechChunk{Data: []byte("ab"), MIMEType: "audio/mp3"}, nil) {
						return
					}
					yield(audio.SpeechChunk{Data: []byte("cd"), MIMEType: "audio/mp3", Done: true}, nil)
				}, nil
			},
		}

		m, err := audio.NewSpeechModel(p, "tts-1-hd", nil)
		if err != nil {
			t.Fatal(err)
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		resp, err := m.Invoke(ctx, audio.Text("hi"))
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if len(writer.events) != 3 {
			t.Fatalf("expected 3 events (2 chunks + 1 final), got %d", len(writer.events))
		}
		if writer.events[0].Name != "on_audio_speech_chunk" || writer.events[1].Name != "on_audio_speech_chunk" {
			t.Fatalf("expected first two events to be on_audio_speech_chunk, got %+v", writer.events[:2])
		}
		if writer.events[2].Name != "on_audio_speech" || writer.events[2].Data != resp {
			t.Fatalf("expected final on_audio_speech event with resp, got %+v", writer.events[2])
		}
		for i, md := range writer.metas {
			if md.Source != "audio:tts-1-hd" {
				t.Errorf("event %d source = %q, want %q", i, md.Source, "audio:tts-1-hd")
			}
		}
	})

	t.Run("TranscriptionModel.Stream emits on_audio_transcription_chunk with source and defensive copies", func(t *testing.T) {
		streamErr := errors.New("trailing transcription error")
		p := &mockTranscriptionProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				return func(yield func(audio.TranscriptionChunk, error) bool) {
					if !yield(audio.TranscriptionChunk{
						Text:     "hello ",
						Language: "en",
						Segments: []audio.Segment{{ID: "s1", Text: "hello", Speaker: "spk0"}},
						Words:    []audio.Word{{Word: "hello", Start: 0, End: 500 * time.Millisecond}},
						Metadata: map[string]any{"idx": 0},
						Metrics: &message.TokenMetrics{
							TotalTokens: 30,
							Tokens:      message.TokenDetails{Input: 20, Output: 10},
						},
					}, nil) {
						return
					}
					if !yield(audio.TranscriptionChunk{
						Text: "world",
						Done: true,
					}, nil) {
						return
					}
					yield(audio.TranscriptionChunk{Text: "ignored"}, streamErr)
				}, nil
			},
		}

		m, err := audio.NewTranscriptionModel(p, "whisper-1", nil)
		if err != nil {
			t.Fatal(err)
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		s, err := m.Stream(ctx, audio.Clip([]byte("wav"), "audio/wav"))
		if err != nil {
			t.Fatalf("Stream failed: %v", err)
		}

		var gotErr error
		var yielded []audio.TranscriptionChunk
		for chunk, err := range s {
			if err != nil {
				gotErr = err
				break
			}
			if len(chunk.Segments) > 0 {
				chunk.Segments[0].Text = "mutated-seg"
			}
			if len(chunk.Words) > 0 {
				chunk.Words[0].Word = "mutated-word"
			}
			if chunk.Metadata != nil {
				chunk.Metadata["idx"] = 999
			}
			if chunk.Metrics != nil {
				chunk.Metrics.TotalTokens = 999
			}
			yielded = append(yielded, chunk)
		}

		if !errors.Is(gotErr, streamErr) {
			t.Fatalf("expected streamErr, got %v", gotErr)
		}
		if len(yielded) != 2 {
			t.Fatalf("expected 2 non-error chunks, got %d", len(yielded))
		}
		if len(writer.events) != 2 {
			t.Fatalf("expected 2 stream events (error chunk must not be emitted), got %d", len(writer.events))
		}

		for i, md := range writer.metas {
			if md.Source != "audio:whisper-1" {
				t.Errorf("event %d source = %q, want %q", i, md.Source, "audio:whisper-1")
			}
		}

		ev0, ok := writer.events[0].Data.(audio.TranscriptionChunk)
		if !ok {
			t.Fatalf("expected audio.TranscriptionChunk event data, got %T", writer.events[0].Data)
		}
		if writer.events[0].Name != "on_audio_transcription_chunk" ||
			ev0.Text != "hello " ||
			len(ev0.Segments) != 1 || ev0.Segments[0].Text != "hello" ||
			len(ev0.Words) != 1 || ev0.Words[0].Word != "hello" ||
			ev0.Metadata["idx"] != 0 ||
			ev0.Metrics == nil || ev0.Metrics.TotalTokens != 30 {
			t.Fatalf("first event mutated or unexpected: %+v", ev0)
		}

		ev1, ok := writer.events[1].Data.(audio.TranscriptionChunk)
		if !ok {
			t.Fatalf("expected audio.TranscriptionChunk event data, got %T", writer.events[1].Data)
		}
		if writer.events[1].Name != "on_audio_transcription_chunk" || ev1.Text != "world" || !ev1.Done {
			t.Fatalf("second event unexpected: %+v", ev1)
		}
	})

	t.Run("TranscriptionModel.Invoke emits per-chunk events and final on_audio_transcription", func(t *testing.T) {
		p := &mockTranscriptionProvider{
			name: "openai",
			streamFunc: func(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
				return func(yield func(audio.TranscriptionChunk, error) bool) {
					if !yield(audio.TranscriptionChunk{Text: "hi "}, nil) {
						return
					}
					yield(audio.TranscriptionChunk{Text: "there", Done: true}, nil)
				}, nil
			},
		}

		m, err := audio.NewTranscriptionModel(p, "gpt-transcribe", nil)
		if err != nil {
			t.Fatal(err)
		}

		writer := &mockStreamWriter{}
		ctx := stream.WithWriter(context.Background(), writer)

		resp, err := m.Invoke(ctx, audio.Clip([]byte("wav"), "audio/wav"))
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}

		if len(writer.events) != 3 {
			t.Fatalf("expected 3 events (2 chunks + 1 final), got %d", len(writer.events))
		}
		if writer.events[0].Name != "on_audio_transcription_chunk" || writer.events[1].Name != "on_audio_transcription_chunk" {
			t.Fatalf("expected first two events to be on_audio_transcription_chunk, got %+v", writer.events[:2])
		}
		if writer.events[2].Name != "on_audio_transcription" || writer.events[2].Data != resp {
			t.Fatalf("expected final on_audio_transcription event with resp, got %+v", writer.events[2])
		}
		for i, md := range writer.metas {
			if md.Source != "audio:gpt-transcribe" {
				t.Errorf("event %d source = %q, want %q", i, md.Source, "audio:gpt-transcribe")
			}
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
