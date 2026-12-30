package loomgenai

import (
	"strings"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"google.golang.org/genai"
)

func TestVideoBlockToPart(t *testing.T) {
	fps := 5.0

	t.Run("inline with metadata", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{
			Data:     []byte("vid"),
			MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{
				StartOffset: 10 * time.Second,
				EndOffset:   40 * time.Second,
				FPS:         &fps,
			}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.InlineData == nil || part.VideoMetadata == nil {
			t.Fatalf("expected inline data with metadata, got %+v", part)
		}
		md := part.VideoMetadata
		if md.StartOffset != 10*time.Second || md.EndOffset != 40*time.Second || md.FPS == nil || *md.FPS != 5 {
			t.Errorf("unexpected metadata: %+v", md)
		}
		if md.FPS == &fps {
			t.Error("expected FPS to be copied, not aliased")
		}
	})

	t.Run("pointer metadata on file URI", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{
			URL:      "gs://bucket/v.mp4",
			MIMEType: "video/mp4",
			Extras:   map[string]any{VideoMetadataKey: &VideoMetadata{StartOffset: time.Second}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.FileData == nil || part.VideoMetadata == nil || part.VideoMetadata.StartOffset != time.Second {
			t.Errorf("unexpected part: %+v", part)
		}
	})

	t.Run("no metadata", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.VideoMetadata != nil {
			t.Errorf("expected nil metadata, got %+v", part.VideoMetadata)
		}
	})

	t.Run("empty metadata is omitted", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{
			Data:     []byte("vid"),
			MIMEType: "video/mp4",
			Extras:   map[string]any{VideoMetadataKey: VideoMetadata{}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.VideoMetadata != nil {
			t.Errorf("expected nil metadata, got %+v", part.VideoMetadata)
		}
	})

	t.Run("youtube url without mime", func(t *testing.T) {
		for _, u := range []string{
			"https://www.youtube.com/watch?v=9hE5-98ZeCg",
			"https://youtu.be/9hE5-98ZeCg",
		} {
			part, err := videoBlockToPart(&message.VideoBlock{URL: u})
			if err != nil {
				t.Fatalf("%s: %v", u, err)
			}
			if part.FileData == nil || part.FileData.FileURI != u {
				t.Errorf("%s: unexpected part %+v", u, part)
			}
		}
	})
}

func TestVideoBlockToPartErrors(t *testing.T) {
	bad := 30.0
	zero := 0.0
	tests := []struct {
		name  string
		block *message.VideoBlock
		want  string
	}{
		{"nil", nil, "cannot be nil"},
		{"inline without mime", &message.VideoBlock{Data: []byte("vid")}, "MIME type"},
		{"non-youtube url without mime", &message.VideoBlock{URL: "gs://b/v.mp4"}, "MIME type"},
		{"lookalike host without mime", &message.VideoBlock{URL: "https://notyoutube.com/v"}, "MIME type"},
		{"empty", &message.VideoBlock{MIMEType: "video/mp4"}, "neither inline data nor URL"},
		{"negative offset", &message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{StartOffset: -time.Second}}}, "negative"},
		{"end before start", &message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{StartOffset: 5 * time.Second, EndOffset: 2 * time.Second}}}, "after start"},
		{"fps too high", &message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{FPS: &bad}}}, "fps"},
		{"fps zero", &message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{FPS: &zero}}}, "fps"},
		{"wrong metadata type", &message.VideoBlock{Data: []byte("v"), MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: "10s"}}, "must be a VideoMetadata"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := videoBlockToPart(tc.block)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q, got %v", tc.want, err)
			}
		})
	}
}

func TestToGenerateContentArgsVideoAndMediaResolution(t *testing.T) {
	fps := 2.0
	req := &llm.Request{
		Model: "gemini-helium",
		Messages: []message.Message{
			message.NewUser(
				&message.VideoBlock{
					URL:      "gs://bucket/v.mp4",
					MIMEType: "video/mp4",
					Extras:   map[string]any{VideoMetadataKey: VideoMetadata{EndOffset: time.Minute, FPS: &fps}},
				},
				&message.TextBlock{Text: "summarize"},
			),
		},
		Extensions: map[string]llm.Extension{
			MediaResolutionExtensionID: MediaResolution{Level: genai.MediaResolutionLow},
		},
	}
	contents, config, err := toGenerateContentArgs(req)
	if err != nil {
		t.Fatalf("toGenerateContentArgs: %v", err)
	}
	if config.MediaResolution != genai.MediaResolutionLow {
		t.Errorf("expected low media resolution, got %q", config.MediaResolution)
	}
	if len(contents) != 1 || len(contents[0].Parts) != 2 {
		t.Fatalf("unexpected contents: %+v", contents)
	}
	if md := contents[0].Parts[0].VideoMetadata; md == nil || md.EndOffset != time.Minute || md.FPS == nil || *md.FPS != 2 {
		t.Errorf("unexpected video metadata: %+v", md)
	}

	req.Extensions[MediaResolutionExtensionID] = &MediaResolution{Level: genai.MediaResolutionHigh}
	_, config, err = toGenerateContentArgs(req)
	if err != nil {
		t.Fatalf("toGenerateContentArgs: %v", err)
	}
	if config.MediaResolution != genai.MediaResolutionHigh {
		t.Errorf("expected high media resolution from pointer extension, got %q", config.MediaResolution)
	}
}

func TestVideoBlockToPartProcessingAndLayers(t *testing.T) {
	t.Run("processing only", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{
			Data:     []byte("vid"),
			MIMEType: "video/mp4",
			Extras:   map[string]any{VideoMetadataKey: VideoMetadata{Processing: genai.MediaProcessingAgentic}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.MediaProcessing != genai.MediaProcessingAgentic {
			t.Errorf("expected agentic processing, got %q", part.MediaProcessing)
		}
		if part.VideoMetadata != nil {
			t.Errorf("expected no video metadata, got %+v", part.VideoMetadata)
		}
	})

	t.Run("auto processing", func(t *testing.T) {
		part, err := videoBlockToPart(&message.VideoBlock{
			Data:     []byte("vid"),
			MIMEType: "video/mp4",
			Extras:   map[string]any{VideoMetadataKey: VideoMetadata{Processing: genai.MediaProcessingAuto}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.MediaProcessing != genai.MediaProcessingAuto {
			t.Errorf("expected auto processing, got %q", part.MediaProcessing)
		}
		if part.VideoMetadata != nil {
			t.Errorf("expected no video metadata, got %+v", part.VideoMetadata)
		}
	})

	t.Run("content layers are copied", func(t *testing.T) {
		layers := []genai.VideoMetadataContentLayer{
			genai.VideoMetadataContentLayerFrames,
			genai.VideoMetadataContentLayerTranscript,
		}
		part, err := videoBlockToPart(&message.VideoBlock{
			Data:     []byte("vid"),
			MIMEType: "video/mp4",
			Extras: map[string]any{VideoMetadataKey: VideoMetadata{
				Processing:    genai.MediaProcessingStatic,
				ContentLayers: layers,
			}},
		})
		if err != nil {
			t.Fatalf("videoBlockToPart: %v", err)
		}
		if part.MediaProcessing != genai.MediaProcessingStatic {
			t.Errorf("expected static processing, got %q", part.MediaProcessing)
		}
		if part.VideoMetadata == nil || len(part.VideoMetadata.ContentLayers) != 2 {
			t.Fatalf("expected two content layers, got %+v", part.VideoMetadata)
		}
		layers[0] = genai.VideoMetadataContentLayerAudio
		if part.VideoMetadata.ContentLayers[0] != genai.VideoMetadataContentLayerFrames {
			t.Error("expected content layers to be cloned, not aliased")
		}
	})
}
