package loomopenai

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/openai/openai-go/v4/responses"
)

func videoUserMessage(fileID string) message.Message {
	return message.NewUser(&message.TextBlock{Text: "what happens?"}, &message.VideoBlock{MIMEType: "video/mp4", FileID: fileID})
}

func TestEncodeResponsesRequest_VideoReference(t *testing.T) {
	params, err := EncodeResponsesRequest(&llm.Request{
		Model: "gpt-6.3-astra",
		Messages: []message.Message{
			message.NewSystem(&message.TextBlock{Text: "be brief"}),
			message.NewUserText("hello"),
			videoUserMessage("file-abc123"),
		},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("EncodeResponsesRequest: %v", err)
	}
	if len(params.Input.OfMediaInputItemList) == 0 || len(params.Input.OfInputItemList) != 0 {
		t.Fatalf("expected media input list, got %+v", params.Input)
	}

	raw, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	body := string(raw)
	for _, want := range []string{
		`"type":"input_video_reference"`,
		`"file_id":"file-abc123"`,
		`"execution":"server"`,
		`"type":"video_read"`,
		`"what happens?"`,
		`"hello"`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("expected request JSON to contain %s, got %s", want, body)
		}
	}
}

func TestEncodeResponsesRequest_VideoWithoutFileID(t *testing.T) {
	_, err := EncodeResponsesRequest(&llm.Request{
		Model:    "gpt-6.3-astra",
		Messages: []message.Message{videoUserMessage("")},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality, got %v", err)
	}
	if !strings.Contains(err.Error(), "VideoBlock.FileID") {
		t.Errorf("expected error to mention VideoBlock.FileID, got %v", err)
	}
}

func TestEncodeResponsesRequest_NoVideoOmitsVideoRead(t *testing.T) {
	params, err := EncodeResponsesRequest(&llm.Request{
		Model:    "gpt-6.3-astra",
		Messages: []message.Message{message.NewUserText("hi")},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("EncodeResponsesRequest: %v", err)
	}
	raw, _ := json.Marshal(params)
	if strings.Contains(string(raw), "video_read") {
		t.Errorf("did not expect video_read tool without video input: %s", raw)
	}
	if len(params.Input.OfMediaInputItemList) != 0 {
		t.Errorf("did not expect media input list without video input")
	}
}

func TestShouldUseResponsesAPI_Video(t *testing.T) {
	req := &llm.Request{
		Model:    "gpt-6.3-astra",
		Messages: []message.Message{videoUserMessage("file-abc123")},
	}
	if use, _ := (&Provider{}).shouldUseResponsesAPI(req); !use {
		t.Error("expected video input to route to the Responses API by default")
	}
	if use, _ := (&Provider{config: Config{APIMode: APIModeChatCompletions}}).shouldUseResponsesAPI(req); use {
		t.Error("expected explicit chat completions mode to be respected")
	}
	plain := &llm.Request{Model: "gpt-4o", Messages: []message.Message{message.NewUserText("hi")}}
	if use, _ := (&Provider{}).shouldUseResponsesAPI(plain); use {
		t.Error("did not expect plain text request to route to the Responses API")
	}
}

func TestGPT63AstraProfileSupportsVideo(t *testing.T) {
	p := &Provider{}
	prof, ok := p.GetProfile("gpt-6.3-astra")
	if !ok {
		t.Fatal("expected gpt-6.3-astra profile")
	}
	if !prof.SupportsInputModality(profile.ModalityVideo) {
		t.Errorf("expected gpt-6.3-astra to accept video input, got %v", prof.Modalities.Inputs)
	}

	count := 0
	for _, m := range prof.Modalities.Inputs {
		if m == profile.ModalityVideo {
			count++
		}
	}
	if count != 1 {
		t.Errorf("expected exactly one video input modality, got %d", count)
	}

	other, ok := p.GetProfile("gpt-5.5")
	if ok && other.SupportsInputModality(profile.ModalityVideo) {
		t.Error("did not expect other models to gain video input")
	}
}

func TestValidateChatRequestProfile_VideoOnAstra(t *testing.T) {
	p := &Provider{}
	err := p.validateChatRequestProfile(&llm.Request{
		Model:    "gpt-6.3-astra",
		Messages: []message.Message{videoUserMessage("file-abc123")},
	})
	if err != nil {
		t.Fatalf("expected video to pass profile validation on gpt-6.3-astra, got %v", err)
	}
	err = p.validateChatRequestProfile(&llm.Request{
		Model:    "gpt-6.3-astra-healthcare",
		Messages: []message.Message{videoUserMessage("file-abc123")},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for a model without video support, got %v", err)
	}
}

func TestEncodeResponsesRequest_FileIDs(t *testing.T) {
	t.Run("image and document in regular input list", func(t *testing.T) {
		params, err := EncodeResponsesRequest(&llm.Request{
			Model: "gpt-5.5",
			Messages: []message.Message{message.NewUser(
				&message.TextBlock{Text: "compare"},
				&message.ImageBlock{FileID: "file-img"},
				&message.DocumentBlock{FileID: "file-doc"},
			)},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if err != nil {
			t.Fatalf("EncodeResponsesRequest: %v", err)
		}
		if len(params.Input.OfMediaInputItemList) != 0 {
			t.Error("did not expect media input list for image and document file IDs")
		}
		raw, _ := json.Marshal(params)
		for _, want := range []string{`"file_id":"file-img"`, `"file_id":"file-doc"`} {
			if !strings.Contains(string(raw), want) {
				t.Errorf("expected %s in %s", want, raw)
			}
		}
		if strings.Contains(string(raw), "video_read") {
			t.Errorf("did not expect video_read tool: %s", raw)
		}
	})

	t.Run("audio file uses media list without video_read", func(t *testing.T) {
		params, err := EncodeResponsesRequest(&llm.Request{
			Model:    "gpt-5.5",
			Messages: []message.Message{message.NewUser(&message.AudioBlock{FileID: "file-aud"}, &message.TextBlock{Text: "transcribe"})},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if err != nil {
			t.Fatalf("EncodeResponsesRequest: %v", err)
		}
		if len(params.Input.OfMediaInputItemList) == 0 {
			t.Fatal("expected media input list for audio file ID")
		}
		raw, _ := json.Marshal(params)
		if !strings.Contains(string(raw), `"file_id":"file-aud"`) {
			t.Errorf("expected audio file id in %s", raw)
		}
		if strings.Contains(string(raw), "video_read") {
			t.Errorf("did not expect video_read tool for audio only: %s", raw)
		}
	})

	t.Run("images and documents inside a video request", func(t *testing.T) {
		params, err := EncodeResponsesRequest(&llm.Request{
			Model: "gpt-6.3-astra",
			Messages: []message.Message{message.NewUser(
				&message.VideoBlock{FileID: "file-vid"},
				&message.ImageBlock{FileID: "file-img"},
				&message.DocumentBlock{FileID: "file-doc"},
			)},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if err != nil {
			t.Fatalf("EncodeResponsesRequest: %v", err)
		}
		raw, _ := json.Marshal(params)
		for _, want := range []string{`"file-vid"`, `"file-img"`, `"file-doc"`, `"video_read"`} {
			if !strings.Contains(string(raw), want) {
				t.Errorf("expected %s in %s", want, raw)
			}
		}
	})
}

func TestShouldUseResponsesAPI_FileIDs(t *testing.T) {
	for name, block := range map[string]message.Block{
		"image":    &message.ImageBlock{FileID: "file-1"},
		"document": &message.DocumentBlock{FileID: "file-1"},
		"audio":    &message.AudioBlock{FileID: "file-1"},
	} {
		req := &llm.Request{Model: "gpt-4o", Messages: []message.Message{message.NewUser(block)}}
		if use, _ := (&Provider{}).shouldUseResponsesAPI(req); !use {
			t.Errorf("%s: expected file ID input to route to the Responses API", name)
		}
	}
	req := &llm.Request{Model: "gpt-4o", Messages: []message.Message{message.NewUser(&message.ImageBlock{URL: "https://example.com/a.png"})}}
	if use, _ := (&Provider{}).shouldUseResponsesAPI(req); use {
		t.Error("did not expect URL image to force the Responses API")
	}
}

func TestChatCompletionsFileIDs(t *testing.T) {
	for name, block := range map[string]message.Block{
		"image": &message.ImageBlock{FileID: "file-1"},
		"audio": &message.AudioBlock{FileID: "file-1"},
	} {
		_, err := toUserMessageParamWithModel("gpt-4o", message.NewUser(block))
		if !errors.Is(err, profile.ErrUnsupportedModality) || !strings.Contains(err.Error(), "Responses API") {
			t.Errorf("%s: expected unsupported modality pointing to Responses API, got %v", name, err)
		}
	}

	msg, err := toUserMessageParamWithModel("gpt-4o", message.NewUser(&message.DocumentBlock{FileID: "file-doc"}))
	if err != nil {
		t.Fatalf("document file id: %v", err)
	}
	raw, _ := json.Marshal(msg)
	if !strings.Contains(string(raw), `"file_id":"file-doc"`) {
		t.Errorf("expected document file id in %s", raw)
	}
}
