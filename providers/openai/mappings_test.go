package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
)

func TestToAssistantMessageParamToolCallsUseNullContent(t *testing.T) {
	msg := &message.Assistant{
		Content: message.Content{
			&message.ToolCall{
				ID:   "call_123",
				Name: "lookup",
				Args: map[string]any{"query": "loom"},
			},
		},
	}

	param, err := toAssistantMessageParam(msg)
	if err != nil {
		t.Fatalf("toAssistantMessageParam failed: %v", err)
	}
	data, err := json.Marshal(param)
	if err != nil {
		t.Fatalf("marshal assistant message: %v", err)
	}

	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal assistant message: %v", err)
	}

	if _, ok := got["content"]; !ok {
		t.Fatalf("expected explicit content field, got JSON %s", string(data))
	}
	if got["content"] != nil {
		t.Fatalf("expected content to be null, got %#v", got["content"])
	}

	toolCalls, ok := got["tool_calls"].([]any)
	if !ok || len(toolCalls) != 1 {
		t.Fatalf("expected one tool call, got %#v", got["tool_calls"])
	}
}

func TestToAssistantMessageParamPreservesTextWithToolCalls(t *testing.T) {
	msg := &message.Assistant{
		Content: message.Content{
			&message.TextBlock{Text: "I will call a tool."},
			&message.ToolCall{
				ID:   "call_123",
				Name: "lookup",
				Args: map[string]any{"query": "loom"},
			},
		},
	}

	param, err := toAssistantMessageParam(msg)
	if err != nil {
		t.Fatalf("toAssistantMessageParam failed: %v", err)
	}
	data, err := json.Marshal(param)
	if err != nil {
		t.Fatalf("marshal assistant message: %v", err)
	}

	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal assistant message: %v", err)
	}

	if got["content"] != "I will call a tool." {
		t.Fatalf("expected text content, got %#v", got["content"])
	}
}

func TestToUserMessageParamMultimodal(t *testing.T) {
	msg := &message.User{
		Content: message.Content{
			&message.TextBlock{Text: "Analyze this image."},
			&message.ImageBlock{
				Data:     []byte("fake-image-data"),
				MIMEType: "image/png",
			},
		},
	}

	param, err := toUserMessageParam(msg)
	if err != nil {
		t.Fatalf("toUserMessageParam failed: %v", err)
	}

	data, err := json.Marshal(param)
	if err != nil {
		t.Fatalf("marshal user message: %v", err)
	}

	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal user message: %v", err)
	}

	content, ok := got["content"].([]any)
	if !ok || len(content) != 2 {
		t.Fatalf("expected 2 content parts, got %#v", got["content"])
	}

	if content[0].(map[string]any)["type"] != "text" {
		t.Errorf("expected first part to be text, got %#v", content[0])
	}
	if content[1].(map[string]any)["type"] != "image_url" {
		t.Errorf("expected second part to be image_url, got %#v", content[1])
	}
}

func TestToUserMessageParamDocument(t *testing.T) {
	msg := &message.User{
		Content: message.Content{
			&message.DocumentBlock{
				URL: "file-123",
			},
		},
	}

	param, err := toUserMessageParam(msg)
	if err != nil {
		t.Fatalf("toUserMessageParam failed: %v", err)
	}

	data, err := json.Marshal(param)
	if err != nil {
		t.Fatalf("marshal user message: %v", err)
	}

	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal user message: %v", err)
	}

	content, ok := got["content"].([]any)
	if !ok || len(content) != 1 {
		t.Fatalf("expected 1 content part, got %#v", got["content"])
	}

	if content[0].(map[string]any)["type"] != "file" {
		t.Errorf("expected part to be file, got %#v", content[0])
	}
	file := content[0].(map[string]any)["file"].(map[string]any)
	if file["file_id"] != "file-123" {
		t.Errorf("expected file_id to be file-123, got %#v", file["file_id"])
	}
}

func TestToChatCompletionNewParamsStructuredOutput(t *testing.T) {
	schema, _ := jsonschema.For[map[string]string](nil)
	schema.Title = "TestSchema"
	schema.Description = "A test schema"

	req := &llm.Request{
		Model:          "gpt-4o",
		ResponseSchema: schema,
	}

	params, err := toChatCompletionNewParams(req)
	if err != nil {
		t.Fatalf("toChatCompletionNewParams failed: %v", err)
	}

	if params.ResponseFormat.OfJSONSchema == nil {
		t.Fatal("ResponseFormat.OfJSONSchema should be set")
	}

	jsonSchema := params.ResponseFormat.OfJSONSchema.JSONSchema
	if jsonSchema.Name != "TestSchema" {
		t.Errorf("expected Name to be TestSchema, got %q", jsonSchema.Name)
	}
	if !jsonSchema.Strict.Value {
		t.Error("expected Strict to be true")
	}
}

func TestStrictResponseSchemaClosesObjectsAndRequiresAllProperties(t *testing.T) {
	zero := 0.0
	one := 1.0
	schema := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"name":  {Type: "string"},
			"score": {Type: "number", Minimum: &zero, Maximum: &one},
			"nested": {
				Type:       "object",
				Properties: map[string]*jsonschema.Schema{"flag": {Type: "boolean"}},
			},
			"list": {
				Type: "array",
				Items: &jsonschema.Schema{
					Type:       "object",
					Properties: map[string]*jsonschema.Schema{"id": {Type: "integer"}},
				},
			},
			"either": {
				AnyOf: []*jsonschema.Schema{
					{Type: "object", Properties: map[string]*jsonschema.Schema{"a": {Type: "string"}}},
					{Type: "null"},
				},
			},
		},
		Required: []string{"name"},
		Defs: map[string]*jsonschema.Schema{
			"item": {Type: "object", Properties: map[string]*jsonschema.Schema{"x": {Type: "string"}}},
		},
	}

	got, err := strictResponseSchema(schema)
	if err != nil {
		t.Fatal(err)
	}

	closed := func(label string, node map[string]any, wantRequired ...string) {
		t.Helper()
		if node["additionalProperties"] != false {
			t.Errorf("%s: additionalProperties = %v, want false", label, node["additionalProperties"])
		}
		if len(wantRequired) > 0 && !slices.Equal(toStrings(node["required"]), wantRequired) {
			t.Errorf("%s: required = %v, want %v", label, node["required"], wantRequired)
		}
	}
	props := got["properties"].(map[string]any)
	closed("root", got, "either", "list", "name", "nested", "score")
	closed("nested", props["nested"].(map[string]any), "flag")
	closed("items", props["list"].(map[string]any)["items"].(map[string]any), "id")
	closed("anyOf", props["either"].(map[string]any)["anyOf"].([]any)[0].(map[string]any), "a")
	closed("$defs", got["$defs"].(map[string]any)["item"].(map[string]any), "x")

	if _, ok := props["name"].(map[string]any)["additionalProperties"]; ok {
		t.Error("non-object properties must not get additionalProperties")
	}
	if schema.AdditionalProperties != nil || len(schema.Required) != 1 {
		t.Error("the input schema must not be modified")
	}
}

func TestStrictResponseSchemaKeepsExplicitAdditionalProperties(t *testing.T) {
	schema := &jsonschema.Schema{
		Type:                 "object",
		Properties:           map[string]*jsonschema.Schema{"a": {Type: "string"}},
		AdditionalProperties: &jsonschema.Schema{Type: "string"},
	}
	got, err := strictResponseSchema(schema)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := got["additionalProperties"].(map[string]any); !ok {
		t.Errorf("additionalProperties = %v, want the original schema", got["additionalProperties"])
	}
	if _, ok := got["required"]; ok {
		t.Error("required must not be forced when the object stays open")
	}
}

func TestChatStructuredOutputSchemaIsStrict(t *testing.T) {
	schema := &jsonschema.Schema{
		Type:       "object",
		Properties: map[string]*jsonschema.Schema{"a": {Type: "string"}},
	}
	chat, err := toChatCompletionNewParams(&llm.Request{Model: "gpt-4o", ResponseSchema: schema})
	if err != nil {
		t.Fatal(err)
	}
	chatSchema, ok := chat.ResponseFormat.OfJSONSchema.JSONSchema.Schema.(map[string]any)
	if !ok || chatSchema["additionalProperties"] != false {
		t.Errorf("chat schema = %#v", chat.ResponseFormat.OfJSONSchema.JSONSchema.Schema)
	}
}

func toStrings(v any) []string {
	list, _ := v.([]string)
	if list != nil {
		return list
	}
	items, _ := v.([]any)
	out := make([]string, len(items))
	for i, item := range items {
		out[i], _ = item.(string)
	}
	return out
}

func TestToAssistantChunkPopulatesResponseID(t *testing.T) {
	chunk := &openai.ChatCompletionChunk{
		ID: "chatcmpl_abc123",
		Choices: []openai.ChatCompletionChunkChoice{
			{
				Delta: openai.ChatCompletionChunkChoiceDelta{
					Content: "Hello world",
				},
			},
		},
	}

	res, err := toAssistantChunk(chunk)
	if err != nil {
		t.Fatalf("toAssistantChunk failed: %v", err)
	}

	if res.ID != "chatcmpl_abc123" {
		t.Errorf("expected res.ID 'chatcmpl_abc123', got %q", res.ID)
	}
	if res.Metadata == nil || res.Metadata[ResponseIDKey] != "chatcmpl_abc123" {
		t.Errorf("expected res.Metadata[%q] == 'chatcmpl_abc123', got %v", ResponseIDKey, res.Metadata)
	}
}

func TestModalityValidation_ChatCompletionsWire(t *testing.T) {
	mediaBlocks := []struct {
		name  string
		block message.Block
	}{
		{"image", &message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"}},
		{"audio", &message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"}},
		{"video", &message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}},
		{"document", &message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"}},
	}

	for _, tc := range mediaBlocks {
		t.Run("system/"+tc.name, func(t *testing.T) {
			_, err := toChatCompletionNewParams(&llm.Request{
				Model: "custom-model",
				Messages: []message.Message{
					message.NewSystem(&message.TextBlock{Text: "sys"}, tc.block),
				},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})

		t.Run("assistant/"+tc.name, func(t *testing.T) {
			_, err := toChatCompletionNewParams(&llm.Request{
				Model: "custom-model",
				Messages: []message.Message{
					&message.Assistant{Content: message.Content{&message.TextBlock{Text: "hi"}, tc.block}},
				},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})

		t.Run("tool/"+tc.name, func(t *testing.T) {
			_, err := toChatCompletionNewParams(&llm.Request{
				Model: "custom-model",
				Messages: []message.Message{
					&message.Tool{
						ToolCallID: "call_1",
						Content:    message.Content{&message.TextBlock{Text: "ok"}, tc.block},
					},
				},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}

	t.Run("assistant_thinking_lenient", func(t *testing.T) {
		params, err := toChatCompletionNewParams(&llm.Request{
			Model: "custom-model",
			Messages: []message.Message{
				&message.Assistant{
					Content: message.Content{
						&message.ThinkingBlock{Thinking: "hmm"},
						&message.TextBlock{Text: "done"},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("expected ThinkingBlock in assistant to remain lenient, got %v", err)
		}
		if len(params.Messages) != 1 {
			t.Fatalf("expected 1 message, got %d", len(params.Messages))
		}
	})

	userRejections := []struct {
		name  string
		block message.Block
	}{
		{"video", &message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}},
		{"empty_image", &message.ImageBlock{}},
		{"empty_audio", &message.AudioBlock{}},
		{"audio_url_only", &message.AudioBlock{URL: "https://example.com/a.wav"}},
		{"empty_document", &message.DocumentBlock{}},
	}

	for _, tc := range userRejections {
		t.Run("user/"+tc.name, func(t *testing.T) {
			_, err := toUserMessageParam(&message.User{Content: message.Content{tc.block}})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}

	t.Run("user/audio_inline_supported", func(t *testing.T) {
		param, err := toUserMessageParam(&message.User{
			Content: message.Content{
				&message.AudioBlock{Data: []byte("pcm-wav"), MIMEType: "audio/wav"},
			},
		})
		if err != nil {
			t.Fatalf("expected inline audio to succeed, got %v", err)
		}
		if param.OfUser == nil {
			t.Fatalf("expected OfUser message param")
		}
	})
}

func TestValidateChatProfileAndCapabilities(t *testing.T) {
	p := &Provider{}
	ctx := context.Background()

	p.OverrideProfile("test-text-only", profile.Profile{
		ID: "test-text-only",
		Capabilities: profile.Capabilities{
			Completion: true,
			ToolCall:   true,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})
	p.OverrideProfile("test-vision-no-audio", profile.Profile{
		ID: "test-vision-no-audio",
		Capabilities: profile.Capabilities{
			Completion: true,
			ToolCall:   true,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText, profile.ModalityImage},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})
	p.OverrideProfile("test-no-toolcall", profile.Profile{
		ID: "test-no-toolcall",
		Capabilities: profile.Capabilities{
			Completion: true,
			ToolCall:   false,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})
	p.OverrideProfile("test-embedding-only", profile.Profile{
		ID: "test-embedding-only",
		Capabilities: profile.Capabilities{
			Completion: false,
			Embedding:  true,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityEmbedding},
		},
	})

	t.Run("known_text_only_rejects_image", func(t *testing.T) {
		_, err := p.Stream(ctx, &llm.Request{
			Model: "test-text-only",
			Messages: []message.Message{
				message.NewUser(&message.ImageBlock{URL: "https://example.com/a.png"}),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("known_vision_model_rejects_audio", func(t *testing.T) {
		_, err := p.Stream(ctx, &llm.Request{
			Model: "test-vision-no-audio",
			Messages: []message.Message{
				message.NewUser(&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"}),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	t.Run("known_no_toolcall_rejects_tools", func(t *testing.T) {
		_, err := p.Stream(ctx, &llm.Request{
			Model:    "test-no-toolcall",
			Messages: []message.Message{message.NewUserText("hi")},
			Tools:    []tool.Definition{{Name: "ping"}},
		})
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability, got %v", err)
		}
	})

	t.Run("known_embedding_only_rejects_completion", func(t *testing.T) {
		_, err := p.Stream(ctx, &llm.Request{
			Model:    "test-embedding-only",
			Messages: []message.Message{message.NewUserText("hi")},
		})
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability, got %v", err)
		}
	})

	t.Run("unknown_model_passthrough_supported_wire_modalities", func(t *testing.T) {
		streamResp, err := p.Stream(ctx, &llm.Request{
			Model: "custom-unlisted-model",
			Messages: []message.Message{
				message.NewUser(
					&message.TextBlock{Text: "describe"},
					&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
					&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/mp3"},
					&message.DocumentBlock{URL: "file-123"},
				),
			},
			Tools: []tool.Definition{{Name: "ping"}},
		})
		if err != nil {
			t.Fatalf("expected unknown model with valid wire modalities to pass validation, got %v", err)
		}
		if streamResp == nil {
			t.Fatal("expected non-nil stream response")
		}
	})

	t.Run("unknown_model_still_rejects_unsupported_wire_modality", func(t *testing.T) {
		_, err := p.Stream(ctx, &llm.Request{
			Model: "custom-unlisted-model",
			Messages: []message.Message{
				message.NewUser(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality from wire validation, got %v", err)
		}
	})
}

func TestToChatCompletionNewParamsAudioOutput(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		req := &llm.Request{
			Model: "gpt-audio",
			Messages: []message.Message{
				message.NewUserText("Say hello."),
			},
			Extensions: map[string]llm.Extension{
				AudioOutputExtensionID: AudioOutput{},
			},
		}

		params, err := toChatCompletionNewParams(req)
		if err != nil {
			t.Fatalf("toChatCompletionNewParams failed: %v", err)
		}
		if !reflect.DeepEqual(params.Modalities, []string{"text", "audio"}) {
			t.Fatalf("Modalities = %v, want [text audio]", params.Modalities)
		}

		data, err := json.Marshal(params)
		if err != nil {
			t.Fatalf("marshal params: %v", err)
		}
		var raw map[string]any
		if err := json.Unmarshal(data, &raw); err != nil {
			t.Fatalf("unmarshal params: %v", err)
		}
		audioCfg, ok := raw["audio"].(map[string]any)
		if !ok {
			t.Fatalf("expected audio object in JSON, got %#v", raw["audio"])
		}
		if audioCfg["voice"] != "alloy" {
			t.Errorf("voice = %#v, want alloy", audioCfg["voice"])
		}
		if audioCfg["format"] != "pcm16" {
			t.Errorf("format = %#v, want pcm16", audioCfg["format"])
		}
	})

	t.Run("explicit_value_and_pointer", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			ext  llm.Extension
		}{
			{"value", WithAudioOutput("marin", "wav")},
			{"pointer", &AudioOutput{Voice: "marin", Format: "wav"}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := &llm.Request{
					Model: "gpt-4o-audio-preview",
					Extensions: map[string]llm.Extension{
						AudioOutputExtensionID: tc.ext,
					},
				}
				params, err := toChatCompletionNewParams(req)
				if err != nil {
					t.Fatalf("toChatCompletionNewParams failed: %v", err)
				}
				data, err := json.Marshal(params)
				if err != nil {
					t.Fatalf("marshal params: %v", err)
				}
				var raw map[string]any
				if err := json.Unmarshal(data, &raw); err != nil {
					t.Fatalf("unmarshal params: %v", err)
				}
				audioCfg := raw["audio"].(map[string]any)
				if audioCfg["voice"] != "marin" {
					t.Errorf("voice = %#v, want marin", audioCfg["voice"])
				}
				if audioCfg["format"] != "wav" {
					t.Errorf("format = %#v, want wav", audioCfg["format"])
				}
			})
		}
	})
}

func TestChatCompletionsAudioStreamingRoundTrip(t *testing.T) {
	part1 := base64.StdEncoding.EncodeToString([]byte("PCM1-"))
	part2 := base64.StdEncoding.EncodeToString([]byte("PCM2"))

	var capturedBody map[string]any
	sse := fmt.Sprintf(
		"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"audio\":{\"id\":\"audio_resp_1\",\"transcript\":\"Hello \"}}}]}\n\n"+
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"data\":%q,\"transcript\":\"world\"}}}]}\n\n"+
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"data\":%q,\"transcript\":\"!\"}}}]}\n\n"+
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"expires_at\":1760000000}}}]}\n\n"+
			"data: [DONE]\n\n",
		part1, part2,
	)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read request body: %v", err)
		}
		if err := json.Unmarshal(body, &capturedBody); err != nil {
			t.Fatalf("unmarshal request body: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sse)
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test"),
	)
	prov := New(&client, WithAPIMode(APIModeResponses))

	streamResp, err := prov.Stream(t.Context(), &llm.Request{
		Model: "gpt-audio",
		Messages: []message.Message{
			message.NewUserText("Greet me aloud."),
		},
		Extensions: map[string]llm.Extension{
			AudioOutputExtensionID: WithAudioOutput("coral"),
		},
	})
	if err != nil {
		t.Fatalf("prov.Stream failed: %v", err)
	}

	agg := message.NewAssistantAggregator()
	for chunk, err := range streamResp {
		if err != nil {
			t.Fatalf("stream chunk error: %v", err)
		}
		agg.Add(&chunk)
	}

	resp, err := agg.Build()
	if err != nil {
		t.Fatalf("agg.Build failed: %v", err)
	}

	// Verify request payload sent modalities and audio config
	if mods, ok := capturedBody["modalities"].([]any); !ok || len(mods) != 2 || mods[0] != "text" || mods[1] != "audio" {
		t.Errorf("captured modalities = %#v, want [text audio]", capturedBody["modalities"])
	}
	if audioCfg, ok := capturedBody["audio"].(map[string]any); !ok || audioCfg["voice"] != "coral" || audioCfg["format"] != "pcm16" {
		t.Errorf("captured audio = %#v, want voice=coral format=pcm16", capturedBody["audio"])
	}

	audios := resp.Audio()
	if len(audios) != 1 {
		t.Fatalf("expected 1 coalesced AudioBlock, got %d", len(audios))
	}
	aud := audios[0]
	if aud.ID != "audio_resp_1" {
		t.Errorf("AudioBlock.ID = %q, want audio_resp_1", aud.ID)
	}
	if string(aud.Data) != "PCM1-PCM2" {
		t.Errorf("AudioBlock.Data = %q, want PCM1-PCM2", string(aud.Data))
	}
	if aud.Transcript != "Hello world!" {
		t.Errorf("AudioBlock.Transcript = %q, want %q", aud.Transcript, "Hello world!")
	}
	if aud.MIMEType != "audio/pcm;rate=24000" {
		t.Errorf("AudioBlock.MIMEType = %q, want %q", aud.MIMEType, "audio/pcm;rate=24000")
	}
	if aud.Extras == nil || aud.Extras[AudioExpiresAtKey] != int64(1760000000) {
		t.Errorf("AudioBlock.Extras[%q] = %#v, want int64(1760000000)", AudioExpiresAtKey, aud.Extras)
	}
}

func TestToAssistantMessageParamAudioReplay(t *testing.T) {
	t.Run("with_provider_audio_id", func(t *testing.T) {
		msg := &message.Assistant{
			Content: message.Content{
				&message.AudioBlock{
					ID:         "audio_123",
					Data:       []byte("pcm-bytes"),
					MIMEType:   "audio/pcm;rate=24000",
					Transcript: "Hello",
				},
			},
		}

		param, err := toAssistantMessageParam(msg)
		if err != nil {
			t.Fatalf("toAssistantMessageParam failed: %v", err)
		}

		data, err := json.Marshal(param)
		if err != nil {
			t.Fatalf("marshal assistant message: %v", err)
		}
		var raw map[string]any
		if err := json.Unmarshal(data, &raw); err != nil {
			t.Fatalf("unmarshal assistant message: %v", err)
		}

		audioObj, ok := raw["audio"].(map[string]any)
		if !ok {
			t.Fatalf("expected audio object in JSON %s", string(data))
		}
		if audioObj["id"] != "audio_123" {
			t.Errorf("audio.id = %#v, want audio_123", audioObj["id"])
		}
	})

	t.Run("without_provider_audio_id_rejected", func(t *testing.T) {
		msg := &message.Assistant{
			Content: message.Content{
				&message.AudioBlock{
					Data:     []byte("pcm-bytes"),
					MIMEType: "audio/pcm;rate=24000",
				},
			},
		}

		_, err := toAssistantMessageParam(msg)
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})
}
