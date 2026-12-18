package message

import (
	"encoding/json"
	"strings"
	"testing"
)

func fileIDBlocks() map[string]Block {
	return map[string]Block{
		"image":    &ImageBlock{FileID: "file-img", MIMEType: "image/png"},
		"audio":    &AudioBlock{FileID: "file-aud", MIMEType: "audio/wav"},
		"video":    &VideoBlock{FileID: "file-vid", MIMEType: "video/mp4"},
		"document": &DocumentBlock{FileID: "file-doc", MIMEType: "application/pdf"},
	}
}

func fileIDOf(b Block) string {
	switch v := b.(type) {
	case *ImageBlock:
		return v.FileID
	case *AudioBlock:
		return v.FileID
	case *VideoBlock:
		return v.FileID
	case *DocumentBlock:
		return v.FileID
	}
	return ""
}

func TestFileIDCloneBlock(t *testing.T) {
	for name, block := range fileIDBlocks() {
		t.Run(name, func(t *testing.T) {
			clone := CloneBlock(block)
			if got, want := fileIDOf(clone), fileIDOf(block); got != want || got == "" {
				t.Fatalf("expected cloned file id %q, got %q", want, got)
			}
		})
	}
}

func TestFileIDJSONRoundTrip(t *testing.T) {
	for name, block := range fileIDBlocks() {
		t.Run(name, func(t *testing.T) {
			raw, err := json.Marshal(Content{block})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if !strings.Contains(string(raw), `"file_id":"`+fileIDOf(block)+`"`) {
				t.Fatalf("expected file_id in %s", raw)
			}
			var decoded Content
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if len(decoded) != 1 || fileIDOf(decoded[0]) != fileIDOf(block) {
				t.Fatalf("expected file id %q after round trip, got %+v", fileIDOf(block), decoded)
			}
		})
	}
}

func TestFileIDOmittedWhenEmpty(t *testing.T) {
	raw, err := json.Marshal(Content{&VideoBlock{URL: "https://example.com/v.mp4"}})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(raw), "file_id") {
		t.Errorf("did not expect file_id in %s", raw)
	}
}

func TestFileIDFormatting(t *testing.T) {
	msgs := MessageList{NewUser(
		&ImageBlock{FileID: "file-img"},
		&AudioBlock{FileID: "file-aud"},
		&VideoBlock{FileID: "file-vid"},
		&DocumentBlock{FileID: "file-doc"},
	)}

	text, err := FormatMessages(msgs, nil)
	if err != nil {
		t.Fatalf("FormatMessages: %v", err)
	}
	for _, want := range []string{"[Image: file file-img]", "[Audio: file file-aud]", "[Video: file file-vid]", "[Document: file file-doc]"} {
		if !strings.Contains(text, want) {
			t.Errorf("expected %q in %q", want, text)
		}
	}

	var sb strings.Builder
	formatContentAsXML(&sb, msgs[0].GetContent())
	for _, want := range []string{`<image file_id="file-img"`, `<audio file_id="file-aud"`, `<video file_id="file-vid"`, `<document file_id="file-doc"`} {
		if !strings.Contains(sb.String(), want) {
			t.Errorf("expected %q in %q", want, sb.String())
		}
	}
}
