package loomopenai

import (
	"bytes"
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
	"time"

	"github.com/masterkeysrd/loom/audio"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func TestAudioInterfaceCompliance(t *testing.T) {
	p := &Provider{}
	var _ audio.SpeechProvider = p
	var _ audio.TranscriptionProvider = p
	var _ audio.Extension = SpeechOptions{}
	var _ audio.Extension = (*SpeechOptions)(nil)
	var _ audio.Extension = TranscriptionOptions{}
	var _ audio.Extension = (*TranscriptionOptions)(nil)
}

func TestNormalizeSpeechFormat(t *testing.T) {
	cases := []struct {
		in         string
		wantFormat openai.AudioSpeechNewParamsResponseFormat
		wantMIME   string
	}{
		{"", openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"},
		{"mp3", openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"},
		{"MP3", openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"},
		{"audio/mpeg", openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"},
		{"audio/mp3", openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"},
		{"opus", openai.AudioSpeechNewParamsResponseFormatOpus, "audio/opus"},
		{"audio/opus", openai.AudioSpeechNewParamsResponseFormatOpus, "audio/opus"},
		{"aac", openai.AudioSpeechNewParamsResponseFormatAAC, "audio/aac"},
		{"audio/aac", openai.AudioSpeechNewParamsResponseFormatAAC, "audio/aac"},
		{"flac", openai.AudioSpeechNewParamsResponseFormatFLAC, "audio/flac"},
		{"audio/flac", openai.AudioSpeechNewParamsResponseFormatFLAC, "audio/flac"},
		{"wav", openai.AudioSpeechNewParamsResponseFormatWAV, "audio/wav"},
		{"audio/wav", openai.AudioSpeechNewParamsResponseFormatWAV, "audio/wav"},
		{"pcm", openai.AudioSpeechNewParamsResponseFormatPCM, "audio/pcm"},
		{"pcm16", openai.AudioSpeechNewParamsResponseFormatPCM, "audio/pcm"},
		{"audio/pcm", openai.AudioSpeechNewParamsResponseFormatPCM, "audio/pcm"},
		{"audio/pcm;rate=24000", openai.AudioSpeechNewParamsResponseFormatPCM, "audio/pcm"},
	}

	for _, tc := range cases {
		gotFormat, gotMIME := normalizeSpeechFormat(tc.in)
		if gotFormat != tc.wantFormat || gotMIME != tc.wantMIME {
			t.Errorf("normalizeSpeechFormat(%q) = (%q, %q), want (%q, %q)", tc.in, gotFormat, gotMIME, tc.wantFormat, tc.wantMIME)
		}
	}
}

func TestFilenameFromAudioMIME(t *testing.T) {
	cases := map[string]string{
		"audio/wav":        "audio.wav",
		"audio/x-wav":      "audio.wav",
		"audio/mpeg":       "audio.mp3",
		"audio/mp3":        "audio.mp3",
		"audio/webm":       "audio.webm",
		"audio/ogg":        "audio.ogg",
		"audio/flac":       "audio.flac",
		"audio/mp4":        "audio.m4a",
		"audio/m4a":        "audio.m4a",
		"audio/aac":        "audio.m4a",
		"audio/wav;rate=8": "audio.wav",
		"":                 "audio.wav",
	}
	for in, want := range cases {
		if got := filenameFromAudioMIME(in); got != want {
			t.Errorf("filenameFromAudioMIME(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestProvider_SynthesizeSpeech_RawStreamingAndInvoke(t *testing.T) {
	part1 := []byte("RIFF-chunk-one-")
	part2 := []byte("WAVE-chunk-two")

	var captured map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		if !strings.HasSuffix(r.URL.Path, "/audio/speech") {
			t.Errorf("expected /audio/speech, got %s", r.URL.Path)
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}
		if err := json.Unmarshal(body, &captured); err != nil {
			t.Fatalf("unmarshal body: %v", err)
		}

		w.Header().Set("Content-Type", "audio/wav")
		flusher, _ := w.(http.Flusher)
		_, _ = w.Write(part1)
		if flusher != nil {
			flusher.Flush()
		}
		_, _ = w.Write(part2)
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	speed := 1.25
	model, err := audio.NewSpeechModel(p, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
		Output: audio.SpeechOutputConfig{
			Voice:  "coral",
			Format: "audio/wav",
			Speed:  &speed,
		},
	})
	if err != nil {
		t.Fatalf("NewSpeechModel failed: %v", err)
	}

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	req := &audio.SpeechRequest{
		Input: audio.SpeechInput{
			Text:         "Hello from Loom!",
			Instructions: "Speak warmly and clearly.",
		},
	}

	resp, err := model.Invoke(ctx, req)
	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}

	wantPayload := map[string]any{
		"model":           "gpt-4o-mini-tts",
		"input":           "Hello from Loom!",
		"instructions":    "Speak warmly and clearly.",
		"voice":           "coral",
		"response_format": "wav",
		"speed":           1.25,
	}
	for k, want := range wantPayload {
		if got, ok := captured[k]; !ok || !reflect.DeepEqual(got, want) {
			t.Errorf("request[%q] = %#v, want %#v", k, got, want)
		}
	}

	wantAudio := append(append([]byte{}, part1...), part2...)
	if !bytes.Equal(resp.Data, wantAudio) {
		t.Errorf("resp.Data = %q, want %q", resp.Data, wantAudio)
	}
	if resp.MIMEType != "audio/wav" {
		t.Errorf("resp.MIMEType = %q, want %q", resp.MIMEType, "audio/wav")
	}

	blk := resp.Block()
	if blk == nil || !bytes.Equal(blk.Data, wantAudio) || blk.MIMEType != "audio/wav" {
		t.Errorf("unexpected resp.Block(): %+v", blk)
	}

	var sawLLMReq, sawSpeechEvent bool
	for _, ev := range sw.events {
		switch ev.Name {
		case "on_llm_request":
			sawLLMReq = true
		case "on_audio_speech":
			sawSpeechEvent = true
		}
	}
	if !sawLLMReq || !sawSpeechEvent {
		t.Errorf("expected on_llm_request and on_audio_speech events, got %+v", sw.events)
	}
}

func TestProvider_SynthesizeSpeech_MultiChunkStreamCopySafety(t *testing.T) {
	chunkPayload := bytes.Repeat([]byte("A"), 20*1024)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "audio/mpeg")
		_, _ = w.Write(chunkPayload)
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	spStream, err := p.SynthesizeSpeech(context.Background(), &audio.SpeechRequest{
		Model: "tts-1",
		Input: audio.SpeechInput{Text: "Stream chunks"},
	})
	if err != nil {
		t.Fatalf("SynthesizeSpeech failed: %v", err)
	}

	var chunks []audio.SpeechChunk
	for ch, err := range spStream {
		if err != nil {
			t.Fatalf("stream chunk error: %v", err)
		}
		chunks = append(chunks, ch)
	}

	if len(chunks) < 2 {
		t.Fatalf("expected at least 2 chunks (data + done), got %d", len(chunks))
	}
	last := chunks[len(chunks)-1]
	if !last.Done || last.MIMEType != "audio/mpeg" {
		t.Errorf("expected final done chunk with audio/mpeg, got %+v", last)
	}
	var assembled []byte
	for _, ch := range chunks {
		assembled = append(assembled, ch.Data...)
	}
	if !bytes.Equal(assembled, chunkPayload) {
		t.Errorf("assembled length = %d, want %d", len(assembled), len(chunkPayload))
	}
}

func TestProvider_SynthesizeSpeech_SSEWithVoiceID(t *testing.T) {
	delta1 := []byte("hello-")
	delta2 := []byte("speech")

	var captured map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &captured)

		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		_, _ = io.WriteString(w, "event: speech.audio.delta\n")
		_, _ = io.WriteString(w, `data: {"type":"speech.audio.delta","audio":"`+base64.StdEncoding.EncodeToString(delta1)+`"}`+"\n\n")
		_, _ = io.WriteString(w, "event: speech.audio.delta\n")
		_, _ = io.WriteString(w, `data: {"type":"speech.audio.delta","audio":"`+base64.StdEncoding.EncodeToString(delta2)+`"}`+"\n\n")
		_, _ = io.WriteString(w, "event: speech.audio.done\n")
		_, _ = io.WriteString(w, `data: {"type":"speech.audio.done","usage":{"input_tokens":12,"output_tokens":34,"total_tokens":46}}`+"\n\n")
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	model, err := audio.NewSpeechModel(p, "gpt-4o-mini-tts", nil)
	if err != nil {
		t.Fatalf("NewSpeechModel failed: %v", err)
	}
	model = model.WithExtension(SpeechOptions{
		VoiceID:      "voice_123",
		StreamFormat: "sse",
	})

	resp, err := model.Invoke(context.Background(), audio.Text("Custom voice SSE"))
	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}

	voiceMap, ok := captured["voice"].(map[string]any)
	if !ok || voiceMap["id"] != "voice_123" {
		t.Errorf("captured voice = %#v, want {id: voice_123}", captured["voice"])
	}
	if captured["stream_format"] != "sse" {
		t.Errorf("captured stream_format = %#v, want sse", captured["stream_format"])
	}
	if captured["response_format"] != "mp3" {
		t.Errorf("captured response_format = %#v, want mp3", captured["response_format"])
	}

	wantAudio := append(append([]byte{}, delta1...), delta2...)
	if !bytes.Equal(resp.Data, wantAudio) {
		t.Errorf("resp.Data = %q, want %q", resp.Data, wantAudio)
	}
	if resp.MIMEType != "audio/mpeg" {
		t.Errorf("resp.MIMEType = %q, want audio/mpeg", resp.MIMEType)
	}
	if resp.Metrics == nil || resp.Metrics.TotalTokens != 46 ||
		resp.Metrics.Tokens.Input != 12 || resp.Metrics.Tokens.Output != 34 {
		t.Errorf("unexpected metrics: %+v", resp.Metrics)
	}
}

func TestProvider_TranscribeAudio_Streaming(t *testing.T) {
	var gotFields map[string][]string
	var gotFileName, gotFileCT string
	var gotFileBytes []byte

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/audio/transcriptions") {
			t.Errorf("expected /audio/transcriptions, got %s", r.URL.Path)
		}

		var err error
		gotFields, gotFileName, gotFileCT, gotFileBytes, err = readMultipartUpload(r)
		if err != nil {
			t.Fatalf("read multipart: %v", err)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: transcript.text.delta\n")
		_, _ = io.WriteString(w, `data: {"type":"transcript.text.delta","delta":"Hello "}`+"\n\n")
		_, _ = io.WriteString(w, "event: transcript.text.delta\n")
		_, _ = io.WriteString(w, `data: {"type":"transcript.text.delta","delta":"Loom!"}`+"\n\n")
		_, _ = io.WriteString(w, "event: transcript.text.segment\n")
		_, _ = io.WriteString(w, `data: {"type":"transcript.text.segment","id":"seg_1","start":0.0,"end":1.5,"text":"Hello Loom!","speaker":"speaker_a"}`+"\n\n")
		_, _ = io.WriteString(w, "event: transcript.text.done\n")
		_, _ = io.WriteString(w, `data: {"type":"transcript.text.done","text":"Hello Loom!","languages":[{"code":"en"}],"usage":{"type":"tokens","input_tokens":20,"output_tokens":7,"total_tokens":27}}`+"\n\n")
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	temp := 0.2
	model, err := audio.NewTranscriptionModel(p, "gpt-4o-transcribe", nil)
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}
	model = model.WithExtension(&TranscriptionOptions{
		Temperature:      &temp,
		ChunkingStrategy: "auto",
		Keywords:         []string{"Loom"},
		Languages:        []string{"en"},
		Include:          []string{"logprobs"},
	})

	audioBytes := []byte("fake-mp3-audio")
	req := audio.Clip(audioBytes, "audio/mpeg")
	req.Input.Prompt = "Tech podcast"

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	resp, err := model.Invoke(ctx, req)
	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}

	if gotFileName != "audio.mp3" {
		t.Errorf("uploaded filename = %q, want audio.mp3", gotFileName)
	}
	if gotFileCT != "audio/mpeg" {
		t.Errorf("uploaded content-type = %q, want audio/mpeg", gotFileCT)
	}
	if !bytes.Equal(gotFileBytes, audioBytes) {
		t.Errorf("uploaded audio bytes mismatch")
	}
	if got := gotFields["stream"]; len(got) != 1 || got[0] != "true" {
		t.Errorf("expected stream=true, got %v", got)
	}
	if got := gotFields["model"]; len(got) != 1 || got[0] != "gpt-4o-transcribe" {
		t.Errorf("expected model=gpt-4o-transcribe, got %v", got)
	}
	if got := gotFields["chunking_strategy"]; len(got) != 1 || got[0] != "auto" {
		t.Errorf("expected chunking_strategy=auto, got %v", got)
	}
	if got := gotFields["prompt"]; len(got) != 1 || got[0] != "Tech podcast" {
		t.Errorf("expected prompt, got %v", got)
	}

	// Verify deltas were NOT duplicated by transcript.text.done
	if resp.Text != "Hello Loom!" {
		t.Errorf("resp.Text = %q, want %q", resp.Text, "Hello Loom!")
	}
	if resp.Language != "en" {
		t.Errorf("resp.Language = %q, want en", resp.Language)
	}
	if len(resp.Segments) != 1 {
		t.Fatalf("len(resp.Segments) = %d, want 1", len(resp.Segments))
	}
	seg := resp.Segments[0]
	if seg.ID != "seg_1" || seg.Start != 0 || seg.End != 1500*time.Millisecond || seg.Text != "Hello Loom!" || seg.Speaker != "speaker_a" {
		t.Errorf("unexpected segment: %+v", seg)
	}
	if resp.Metrics == nil || resp.Metrics.TotalTokens != 27 ||
		resp.Metrics.Tokens.Input != 20 || resp.Metrics.Tokens.Output != 7 {
		t.Errorf("unexpected metrics: %+v", resp.Metrics)
	}
}

func TestProvider_TranscribeAudio_StreamingDoneWithoutDeltas(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: transcript.text.done\n")
		_, _ = io.WriteString(w, `data: {"type":"transcript.text.done","text":"Complete without deltas"}`+"\n\n")
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)
	model, err := audio.NewTranscriptionModel(p, "gpt-transcribe", nil)
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}

	resp, err := model.Invoke(context.Background(), audio.Clip([]byte("wav"), "audio/wav"))
	if err != nil {
		t.Fatalf("Invoke failed: %v", err)
	}
	if resp.Text != "Complete without deltas" {
		t.Errorf("resp.Text = %q, want %q", resp.Text, "Complete without deltas")
	}
}

func TestProvider_TranscribeAudio_NonStreamingVerboseJSON(t *testing.T) {
	var gotFields map[string][]string
	var gotFileName string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var err error
		gotFields, gotFileName, _, _, err = readMultipartUpload(r)
		if err != nil {
			t.Fatalf("read multipart: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"text":     "Good morning.",
			"language": "english",
			"duration": 2.5,
			"segments": []map[string]any{
				{
					"id":                0,
					"seek":              0,
					"start":             0.0,
					"end":               2.5,
					"text":              "Good morning.",
					"tokens":            []int{1, 2},
					"temperature":       0.0,
					"avg_logprob":       -0.2,
					"compression_ratio": 1.1,
					"no_speech_prob":    0.01,
				},
			},
			"words": []map[string]any{
				{"word": "Good", "start": 0.0, "end": 0.8},
				{"word": "morning", "start": 0.9, "end": 2.4},
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	model, err := audio.NewTranscriptionModel(p, "gpt-transcribe", &audio.TranscriptionModelConfig{
		Config: audio.TranscriptionConfig{
			Timestamps: []audio.TimestampGranularity{audio.TimestampSegment, audio.TimestampWord},
		},
	})
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}

	req := audio.Clip([]byte("wav-data"), "audio/wav")
	req.Input.Language = "en"
	resp, err := model.Invoke(context.Background(), req)
	if err != nil {
		t.Fatalf("model.Invoke failed: %v", err)
	}

	if gotFileName != "audio.wav" {
		t.Errorf("uploaded filename = %q, want audio.wav", gotFileName)
	}
	if got := gotFields["response_format"]; len(got) != 1 || got[0] != "verbose_json" {
		t.Errorf("expected response_format=verbose_json, got %v", got)
	}
	if got := gotFields["stream"]; len(got) != 0 {
		t.Errorf("did not expect stream field for verbose_json, got %v", got)
	}
	if got := gotFields["timestamp_granularities[]"]; !reflect.DeepEqual(got, []string{"segment", "word"}) {
		t.Errorf("timestamp_granularities[] = %v, want [segment word]", got)
	}

	if resp.Text != "Good morning." || resp.Language != "english" || resp.Duration != 2500*time.Millisecond {
		t.Errorf("unexpected response metadata: %+v", resp)
	}
	if len(resp.Segments) != 1 || resp.Segments[0].ID != "0" || resp.Segments[0].End != 2500*time.Millisecond {
		t.Errorf("unexpected segments: %+v", resp.Segments)
	}
	if len(resp.Words) != 2 || resp.Words[0].Word != "Good" || resp.Words[1].End != 2400*time.Millisecond {
		t.Errorf("unexpected words: %+v", resp.Words)
	}
}

func TestProvider_TranscribeAudio_DiarizedJSON(t *testing.T) {
	var gotFields map[string][]string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var err error
		gotFields, _, _, _, err = readMultipartUpload(r)
		if err != nil {
			t.Fatalf("read multipart: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"task":     "transcribe",
			"duration": 5.2,
			"text":     "Hi Alice. Hi Bob.",
			"segments": []map[string]any{
				{"id": "seg_0", "start": 0.0, "end": 2.1, "text": "Hi Alice.", "speaker": "Bob"},
				{"id": "seg_1", "start": 2.2, "end": 5.2, "text": "Hi Bob.", "speaker": "Alice"},
			},
			"usage": map[string]any{
				"type":          "tokens",
				"input_tokens":  30,
				"output_tokens": 12,
				"total_tokens":  42,
			},
		})
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	model, err := audio.NewTranscriptionModel(p, "gpt-4o-transcribe-diarize", &audio.TranscriptionModelConfig{
		Config: audio.TranscriptionConfig{
			Diarize: true,
		},
	})
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}
	model = model.WithExtension(TranscriptionOptions{
		ChunkingStrategy:       "auto",
		KnownSpeakerNames:      []string{"Alice", "Bob"},
		KnownSpeakerReferences: []string{"data:audio/wav;base64,QUJD", "data:audio/wav;base64,REVF"},
	})

	resp, err := model.Invoke(context.Background(), audio.Clip([]byte("ogg"), "audio/ogg"))
	if err != nil {
		t.Fatalf("Invoke failed: %v", err)
	}

	if got := gotFields["response_format"]; len(got) != 1 || got[0] != "diarized_json" {
		t.Errorf("expected response_format=diarized_json, got %v", got)
	}
	if len(resp.Segments) != 2 {
		t.Fatalf("len(resp.Segments) = %d, want 2", len(resp.Segments))
	}
	if resp.Segments[0].Speaker != "Bob" || resp.Segments[1].Speaker != "Alice" {
		t.Errorf("unexpected speakers: %+v", resp.Segments)
	}
	if resp.Segments[0].ID != "seg_0" || resp.Duration != 5200*time.Millisecond {
		t.Errorf("unexpected diarized fields: %+v (duration=%v)", resp.Segments[0], resp.Duration)
	}
	if resp.Metrics == nil || resp.Metrics.TotalTokens != 42 {
		t.Errorf("unexpected metrics: %+v", resp.Metrics)
	}
}

func TestProvider_TranscribeAudio_PlainTextFormat(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(w, "1\n00:00:00,000 --> 00:00:02,000\nHello SRT\n")
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)
	model, err := audio.NewTranscriptionModel(p, "gpt-transcribe", nil)
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}
	model = model.WithExtension(TranscriptionOptions{ResponseFormat: "srt"})

	resp, err := model.Invoke(context.Background(), audio.Clip([]byte("wav"), "audio/wav"))
	if err != nil {
		t.Fatalf("Invoke failed: %v", err)
	}
	if !strings.Contains(resp.Text, "Hello SRT") {
		t.Errorf("unexpected SRT text: %q", resp.Text)
	}
}

func TestProvider_TranscribeAudio_TranslationDeprecated(t *testing.T) {
	called := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called = true
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	model, err := audio.NewTranscriptionModel(p, "gpt-transcribe", &audio.TranscriptionModelConfig{
		Config: audio.TranscriptionConfig{
			Translate: true,
		},
	})
	if err != nil {
		t.Fatalf("NewTranscriptionModel failed: %v", err)
	}

	_, err = model.Invoke(context.Background(), audio.Clip([]byte("flac-bytes"), "audio/flac"))
	if err == nil {
		t.Fatal("expected error for deprecated audio translation")
	}
	if !strings.Contains(err.Error(), "deprecated") || !strings.Contains(err.Error(), "audio.TranscriptionFromLLM") {
		t.Errorf("unexpected error message: %v", err)
	}
	if called {
		t.Error("expected no HTTP call to deprecated translation endpoint")
	}
}

func TestProvider_AudioSpanAttributes(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	tracer := tp.Tracer("test")

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/audio/speech"):
			w.Header().Set("Content-Type", "audio/mpeg")
			_, _ = w.Write([]byte("ok"))
		case strings.HasSuffix(r.URL.Path, "/audio/transcriptions"):
			fields, _, _, _, _ := readMultipartUpload(r)
			if len(fields["stream"]) > 0 && fields["stream"][0] == "true" {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"type\":\"transcript.text.done\",\"text\":\"streamed\"}\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"text":"sync"}`)
		}
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)

	runSpan := func(name string, fn func(context.Context)) {
		ctx, span := tracer.Start(context.Background(), name)
		fn(ctx)
		span.End()
	}

	runSpan("speech", func(ctx context.Context) {
		s, err := p.SynthesizeSpeech(ctx, &audio.SpeechRequest{
			Model: "gpt-4o-mini-tts",
			Input: audio.SpeechInput{Text: "hi"},
		})
		if err != nil {
			t.Fatalf("SynthesizeSpeech: %v", err)
		}
		for _, err := range s {
			if err != nil {
				t.Fatalf("speech chunk: %v", err)
			}
		}
	})

	runSpan("transcribe_stream", func(ctx context.Context) {
		req := audio.Clip([]byte("wav"), "audio/wav")
		req.Model = "gpt-4o-transcribe"
		s, err := p.TranscribeAudio(ctx, req)
		if err != nil {
			t.Fatalf("TranscribeAudio stream: %v", err)
		}
		for _, err := range s {
			if err != nil {
				t.Fatalf("tx chunk: %v", err)
			}
		}
	})

	runSpan("transcribe_sync", func(ctx context.Context) {
		req := audio.Clip([]byte("wav"), "audio/wav")
		req.Model = "gpt-transcribe"
		req.Config.Timestamps = []audio.TimestampGranularity{audio.TimestampSegment}
		s, err := p.TranscribeAudio(ctx, req)
		if err != nil {
			t.Fatalf("TranscribeAudio sync: %v", err)
		}
		for _, err := range s {
			if err != nil {
				t.Fatalf("tx chunk: %v", err)
			}
		}
	})

	seen := make(map[string]bool)
	for _, s := range spanRecorder.Ended() {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "openai.api.type" {
				seen[attr.Value.AsString()] = true
			}
		}
	}
	for _, want := range []string{"audio.speech", "audio.transcriptions.stream", "audio.transcriptions"} {
		if !seen[want] {
			t.Errorf("missing span attribute openai.api.type=%q (seen: %v)", want, seen)
		}
	}
}

func TestProvider_AudioValidationAndErrors(t *testing.T) {
	client := openai.NewClient(option.WithAPIKey("test-key"))
	p := NewProvider(&client)
	ctx := context.Background()

	t.Run("nil provider speech", func(t *testing.T) {
		var nilProv *Provider
		if _, err := nilProv.SynthesizeSpeech(ctx, audio.Text("hi")); err == nil {
			t.Fatal("expected error for nil provider")
		}
	})

	t.Run("nil client speech", func(t *testing.T) {
		if _, err := (&Provider{}).SynthesizeSpeech(ctx, audio.Text("hi")); err == nil {
			t.Fatal("expected error for nil client")
		}
	})

	t.Run("nil speech request", func(t *testing.T) {
		if _, err := p.SynthesizeSpeech(ctx, nil); err == nil {
			t.Fatal("expected error for nil request")
		}
	})

	t.Run("empty speech text", func(t *testing.T) {
		if _, err := p.SynthesizeSpeech(ctx, &audio.SpeechRequest{
			Model: "gpt-4o-mini-tts",
			Input: audio.SpeechInput{Text: "   "},
		}); err == nil {
			t.Fatal("expected error for empty speech text")
		}
	})

	t.Run("nil provider transcription", func(t *testing.T) {
		var nilProv *Provider
		if _, err := nilProv.TranscribeAudio(ctx, audio.Clip([]byte("x"), "audio/wav")); err == nil {
			t.Fatal("expected error for nil provider")
		}
	})

	t.Run("nil client transcription", func(t *testing.T) {
		if _, err := (&Provider{}).TranscribeAudio(ctx, audio.Clip([]byte("x"), "audio/wav")); err == nil {
			t.Fatal("expected error for nil client")
		}
	})

	t.Run("nil transcription request", func(t *testing.T) {
		if _, err := p.TranscribeAudio(ctx, nil); err == nil {
			t.Fatal("expected error for nil request")
		}
	})

	t.Run("empty audio block", func(t *testing.T) {
		_, err := p.TranscribeAudio(ctx, &audio.TranscriptionRequest{
			Model: "gpt-4o-transcribe",
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("url-only audio block", func(t *testing.T) {
		_, err := p.TranscribeAudio(ctx, audio.ClipURL("https://example.com/clip.mp3", "audio/mpeg"))
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("text-only profile rejects audio input", func(t *testing.T) {
		p.OverrideProfile("text-only-audio-test", profile.Profile{
			ID: "text-only-audio-test",
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})
		req := audio.Clip([]byte("wav"), "audio/wav")
		req.Model = "text-only-audio-test"
		_, err := p.TranscribeAudio(ctx, req)
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})
}

func TestProvider_SynthesizeSpeech_DoesNotBlockOutputModalityClientSide(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "audio/mpeg")
		_, _ = w.Write([]byte("ok"))
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	p := NewProvider(&client)
	p.OverrideProfile("text-only-output-profile", profile.Profile{
		ID: "text-only-output-profile",
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})

	spStream, err := p.SynthesizeSpeech(context.Background(), &audio.SpeechRequest{
		Model: "text-only-output-profile",
		Input: audio.SpeechInput{Text: "hello"},
	})
	if err != nil {
		t.Fatalf("expected no client-side output modality blocking, got %v", err)
	}
	for _, err := range spStream {
		if err != nil {
			t.Fatalf("unexpected stream err: %v", err)
		}
	}
}

func TestProvider_AudioAPIErrorClassification(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": "Invalid audio file format.",
				"type":    "invalid_request_error",
				"code":    "invalid_audio_format",
				"param":   "file",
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
	p := NewProvider(&client)

	t.Run("speech api error", func(t *testing.T) {
		_, err := p.SynthesizeSpeech(context.Background(), &audio.SpeechRequest{
			Model: "gpt-4o-mini-tts",
			Input: audio.SpeechInput{Text: "hi"},
		})
		if err == nil {
			t.Fatal("expected error")
		}
		if _, ok := errors.AsType[*openai.Error](err); !ok {
			t.Fatalf("expected *openai.Error in chain, got %T: %v", err, err)
		}
		if !strings.Contains(err.Error(), "Invalid audio file format.") || !strings.Contains(err.Error(), "invalid_audio_format") {
			t.Errorf("expected detailed error message and code, got: %v", err)
		}
	})

	t.Run("transcription sync api error", func(t *testing.T) {
		req := audio.Clip([]byte("bad"), "audio/wav")
		req.Model = "gpt-transcribe"
		req.Config.Timestamps = []audio.TimestampGranularity{audio.TimestampSegment}
		_, err := p.TranscribeAudio(context.Background(), req)
		if err == nil {
			t.Fatal("expected error")
		}
		if _, ok := errors.AsType[*openai.Error](err); !ok {
			t.Fatalf("expected *openai.Error in chain, got %T: %v", err, err)
		}
		if !strings.Contains(err.Error(), "Invalid audio file format.") || !strings.Contains(err.Error(), "param=file") {
			t.Errorf("expected detailed error message and param, got: %v", err)
		}
	})

	t.Run("transcription streaming api error", func(t *testing.T) {
		req := audio.Clip([]byte("bad"), "audio/wav")
		req.Model = "gpt-4o-transcribe"
		_, err := p.TranscribeAudio(context.Background(), req)
		if err == nil {
			t.Fatal("expected error")
		}
		if _, ok := errors.AsType[*openai.Error](err); !ok {
			t.Fatalf("expected *openai.Error in chain, got %T: %v", err, err)
		}
		if !strings.Contains(err.Error(), "Invalid audio file format.") {
			t.Errorf("expected detailed error message, got: %v", err)
		}
	})
}

func readMultipartUpload(r *http.Request) (fields map[string][]string, fileName string, fileCT string, fileBytes []byte, err error) {
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		return nil, "", "", nil, err
	}
	if !strings.HasPrefix(mediaType, "multipart/") {
		return nil, "", "", nil, errors.New("expected multipart content-type")
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	fields = make(map[string][]string)
	for {
		part, partErr := mr.NextPart()
		if partErr == io.EOF {
			break
		}
		if partErr != nil {
			return nil, "", "", nil, partErr
		}
		data, readErr := io.ReadAll(part)
		if readErr != nil {
			return nil, "", "", nil, readErr
		}
		if part.FormName() == "file" {
			fileName = part.FileName()
			fileCT = part.Header.Get("Content-Type")
			fileBytes = data
		} else {
			fields[part.FormName()] = append(fields[part.FormName()], string(data))
		}
	}
	return fields, fileName, fileCT, fileBytes, nil
}
