package message

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestMultimodalBlocksRoundTrip(t *testing.T) {
	original := MessageList{
		&User{
			Content: Content{
				&TextBlock{Text: "Look at this image:"},
				&ImageBlock{
					Data:     []byte("fake-image-data"),
					MIMEType: "image/png",
				},
			},
		},
		&Assistant{
			Content: Content{
				&TextBlock{Text: "I see it. Here is a document:"},
				&DocumentBlock{
					URL:      "https://example.com/doc.pdf",
					MIMEType: "application/pdf",
				},
			},
		},
	}

	data, err := json.Marshal(original)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded MessageList
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if len(decoded) != len(original) {
		t.Fatalf("length mismatch: got %d, want %d", len(decoded), len(original))
	}

	for i := range original {
		if original[i].Role() != decoded[i].Role() {
			t.Errorf("role mismatch at index %d: got %s, want %s", i, decoded[i].Role(), original[i].Role())
		}

		origContent := original[i].GetContent()
		decContent := decoded[i].GetContent()

		if len(origContent) != len(decContent) {
			t.Errorf("content length mismatch at index %d: got %d, want %d", i, len(decContent), len(origContent))
			continue
		}

		for j := range origContent {
			if origContent[j].Kind() != decContent[j].Kind() {
				t.Errorf("block kind mismatch at index %d,%d: got %s, want %s", i, j, decContent[j].Kind(), origContent[j].Kind())
			}

			// Deep equal check for the blocks
			if !reflect.DeepEqual(origContent[j], decContent[j]) {
				t.Errorf("block content mismatch at index %d,%d", i, j)
			}
		}
	}
}

func TestCloneMultimodal(t *testing.T) {
	img := &ImageBlock{
		Data:     []byte("data"),
		MIMEType: "image/png",
		Extras:   map[string]any{"key": "value"},
	}

	cloned := CloneBlock(img).(*ImageBlock)

	if cloned == img {
		t.Fatal("clone returned same pointer")
	}

	if !reflect.DeepEqual(cloned.Data, img.Data) {
		t.Error("data mismatch")
	}

	// Ensure data is deeply cloned
	cloned.Data[0] = 'X'
	if img.Data[0] == 'X' {
		t.Error("data not deeply cloned")
	}

	if !reflect.DeepEqual(cloned.Extras, img.Extras) {
		t.Error("extras mismatch")
	}

	cloned.Extras["key"] = "new"
	if img.Extras["key"] == "new" {
		t.Error("extras not deeply cloned")
	}
}

func TestFormatMultimodal(t *testing.T) {
	msg := &User{
		Content: Content{
			&ImageBlock{URL: "http://img.jpg", MIMEType: "image/jpeg"},
			&AudioBlock{Data: []byte("audio"), MIMEType: "audio/mpeg"},
		},
	}

	prefix, _ := FormatMessages(MessageList{msg}, nil)
	if !reflect.DeepEqual(prefix, "User: [Image: http://img.jpg]\n[Audio: audio/mpeg (5 bytes)]\n") {
		t.Errorf("prefix format mismatch: %q", prefix)
	}

	xml, _ := FormatMessages(MessageList{msg}, &FormatOptions{FormatType: FormatTypeXML})
	if !reflect.DeepEqual(xml, "<message role=\"User\">\n  <content>\n<image url=\"http://img.jpg\" mime_type=\"image/jpeg\" /><audio mime_type=\"audio/mpeg\" data_length=\"5\" />  </content>\n</message>\n") {
		t.Errorf("xml format mismatch: %q", xml)
	}
}

func TestAssistantImages(t *testing.T) {
	t.Run("empty when no images", func(t *testing.T) {
		msg := &Assistant{
			Content: Content{
				&TextBlock{Text: "hello"},
				&ServerToolResult{
					ToolCallID: "search_1",
					Name:       "web_search",
					Content:    Content{&TextBlock{Text: "results"}},
				},
			},
		}
		if imgs := msg.Images(); len(imgs) != 0 {
			t.Fatalf("expected 0 images, got %d", len(imgs))
		}
	})

	t.Run("collects top-level and nested server tool result images in order", func(t *testing.T) {
		img1 := &ImageBlock{Data: []byte("top-1"), MIMEType: "image/png"}
		img2 := &ImageBlock{Data: []byte("nested-1"), MIMEType: "image/jpeg"}
		img3 := &ImageBlock{URL: "https://example.com/nested-2.png", MIMEType: "image/png"}
		img4 := &ImageBlock{Data: []byte("top-2"), MIMEType: "image/webp"}

		var nilImage *ImageBlock
		var nilResult *ServerToolResult

		msg := &Assistant{
			Content: Content{
				nil,
				nilImage,
				nilResult,
				&TextBlock{Text: "intro"},
				img1,
				&ServerToolResult{
					ToolCallID: "img_1",
					Name:       "image_generation",
					Content: Content{
						nil,
						nilImage,
						&TextBlock{Text: "caption"},
						img2,
						img3,
					},
				},
				img4,
			},
		}

		imgs := msg.Images()
		if len(imgs) != 4 {
			t.Fatalf("expected 4 images, got %d", len(imgs))
		}
		if imgs[0] != img1 || imgs[1] != img2 || imgs[2] != img3 || imgs[3] != img4 {
			t.Fatalf("images out of order or mismatched: %#v", imgs)
		}
	})
}

func TestAssistantAudio(t *testing.T) {
	t.Run("nil assistant", func(t *testing.T) {
		var msg *Assistant
		if audio := msg.Audio(); len(audio) != 0 {
			t.Fatalf("expected 0 audio blocks, got %d", len(audio))
		}
	})

	t.Run("empty when no audio", func(t *testing.T) {
		msg := &Assistant{
			Content: Content{
				&TextBlock{Text: "hello"},
				&ServerToolResult{
					ToolCallID: "search_1",
					Name:       "web_search",
					Content:    Content{&TextBlock{Text: "results"}},
				},
			},
		}
		if audio := msg.Audio(); len(audio) != 0 {
			t.Fatalf("expected 0 audio blocks, got %d", len(audio))
		}
	})

	t.Run("collects top-level and nested server tool result audio in order", func(t *testing.T) {
		aud1 := &AudioBlock{ID: "a1", Data: []byte("top-1"), MIMEType: "audio/wav", Transcript: "one"}
		aud2 := &AudioBlock{ID: "a2", Data: []byte("nested-1"), MIMEType: "audio/mpeg"}
		aud3 := &AudioBlock{URL: "https://example.com/nested-2.ogg", MIMEType: "audio/ogg"}
		aud4 := &AudioBlock{Data: []byte("top-2"), MIMEType: "audio/pcm"}

		var nilAudio *AudioBlock
		var nilResult *ServerToolResult

		msg := &Assistant{
			Content: Content{
				nil,
				nilAudio,
				nilResult,
				&TextBlock{Text: "intro"},
				aud1,
				&ServerToolResult{
					ToolCallID: "tts_1",
					Name:       "text_to_speech",
					Content: Content{
						nil,
						nilAudio,
						&TextBlock{Text: "caption"},
						aud2,
						aud3,
					},
				},
				aud4,
			},
		}

		audio := msg.Audio()
		if len(audio) != 4 {
			t.Fatalf("expected 4 audio blocks, got %d", len(audio))
		}
		if audio[0] != aud1 || audio[1] != aud2 || audio[2] != aud3 || audio[3] != aud4 {
			t.Fatalf("audio blocks out of order or mismatched: %#v", audio)
		}
	})
}
