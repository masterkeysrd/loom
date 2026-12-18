package loomantigravity

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
)

func TestFormatJSONDuration(t *testing.T) {
	tests := []struct {
		in   time.Duration
		want string
	}{
		{0, "0s"},
		{10 * time.Second, "10s"},
		{90 * time.Second, "90s"},
		{1500 * time.Millisecond, "1.5s"},
		{time.Second + time.Nanosecond, "1.000000001s"},
		{250 * time.Millisecond, "0.25s"},
	}
	for _, tc := range tests {
		if got := formatJSONDuration(tc.in); got != tc.want {
			t.Errorf("formatJSONDuration(%v) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestToGenerateContentRequest_VideoMetadata(t *testing.T) {
	fps := 4.0
	req := &llm.Request{
		Model: "gemini-2.5-pro",
		Messages: []message.Message{message.NewUser(
			&message.VideoBlock{
				URL:      "gs://bucket/clip.mp4",
				MIMEType: "video/mp4",
				Extras: map[string]any{VideoMetadataKey: VideoMetadata{
					StartOffset: 10 * time.Second,
					EndOffset:   1500*time.Millisecond + 40*time.Second,
					FPS:         &fps,
				}},
			},
			&message.TextBlock{Text: "summarize"},
		)},
	}
	wire, err := toGenerateContentRequest(req)
	if err != nil {
		t.Fatalf("toGenerateContentRequest: %v", err)
	}
	raw, err := json.Marshal(wire)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	for _, want := range []string{
		`"videoMetadata":{"startOffset":"10s","endOffset":"41.5s","fps":4}`,
		`"fileUri":"gs://bucket/clip.mp4"`,
	} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("expected %s in %s", want, raw)
		}
	}
}

func TestToGenerateContentRequest_NoVideoMetadataOmitted(t *testing.T) {
	wire, err := toGenerateContentRequest(&llm.Request{
		Model:    "gemini-2.5-pro",
		Messages: []message.Message{message.NewUser(&message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4"})},
	})
	if err != nil {
		t.Fatalf("toGenerateContentRequest: %v", err)
	}
	raw, _ := json.Marshal(wire)
	if strings.Contains(string(raw), "videoMetadata") {
		t.Errorf("did not expect videoMetadata in %s", raw)
	}
}

func TestToGenerateContentRequest_VideoMetadataErrors(t *testing.T) {
	bad := 30.0
	zero := 0.0
	tests := []struct {
		name  string
		extra any
		want  string
	}{
		{"negative", VideoMetadata{StartOffset: -time.Second}, "negative"},
		{"end before start", VideoMetadata{StartOffset: 5 * time.Second, EndOffset: 2 * time.Second}, "after start"},
		{"fps too high", VideoMetadata{FPS: &bad}, "fps"},
		{"fps zero", VideoMetadata{FPS: &zero}, "fps"},
		{"wrong type", "10s", "must be a VideoMetadata"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := toGenerateContentRequest(&llm.Request{
				Model: "gemini-2.5-pro",
				Messages: []message.Message{message.NewUser(&message.VideoBlock{
					Data: []byte("v"), MIMEType: "video/mp4",
					Extras: map[string]any{VideoMetadataKey: tc.extra},
				})},
			})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q, got %v", tc.want, err)
			}
		})
	}
}

func TestToGenerateContentRequest_MediaResolution(t *testing.T) {
	build := func(ext llm.Extension) (*llm.Request, map[string]llm.Extension) {
		exts := map[string]llm.Extension{MediaResolutionExtensionID: ext}
		return &llm.Request{
			Model:      "gemini-2.5-pro",
			Messages:   []message.Message{message.NewUserText("hi")},
			Extensions: exts,
		}, exts
	}

	for name, ext := range map[string]llm.Extension{
		"value":   MediaResolution{Level: MediaResolutionLow},
		"pointer": &MediaResolution{Level: MediaResolutionLow},
	} {
		req, _ := build(ext)
		wire, err := toGenerateContentRequest(req)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if wire.GenerationConfig == nil || wire.GenerationConfig.MediaResolution != MediaResolutionLow {
			t.Errorf("%s: expected low media resolution, got %+v", name, wire.GenerationConfig)
		}
	}

	req, _ := build(MediaResolution{Level: "ULTRA"})
	if _, err := toGenerateContentRequest(req); err == nil || !strings.Contains(err.Error(), "unsupported media resolution") {
		t.Errorf("expected unsupported media resolution error, got %v", err)
	}

	req, _ = build(MediaResolution{})
	wire, err := toGenerateContentRequest(req)
	if err != nil {
		t.Fatalf("empty level: %v", err)
	}
	if wire.GenerationConfig != nil {
		t.Errorf("expected no generation config for empty level, got %+v", wire.GenerationConfig)
	}
}
