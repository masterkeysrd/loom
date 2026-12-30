package loomopenai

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
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/responses"
)

type citationTestPart struct {
	itemID       string
	outputIndex  int
	contentIndex int
}

func (part citationTestPart) textDelta(text string) string {
	return fmt.Sprintf(`{
		"type": "response.output_text.delta",
		"item_id": %q,
		"output_index": %d,
		"content_index": %d,
		"delta": %q
	}`, part.itemID, part.outputIndex, part.contentIndex, text)
}

func (part citationTestPart) annotationAdded(index int, annotation string) string {
	return fmt.Sprintf(`{
		"type": "response.output_text.annotation.added",
		"item_id": %q,
		"output_index": %d,
		"content_index": %d,
		"annotation_index": %d,
		"annotation": %s
	}`, part.itemID, part.outputIndex, part.contentIndex, index, annotation)
}

func collectCitationEvents(t *testing.T, events ...string) (*message.Assistant, message.Content) {
	t.Helper()

	var body bytes.Buffer
	for i, event := range events {
		body.WriteString("data: ")
		if err := json.Compact(&body, []byte(event)); err != nil {
			t.Fatalf("encode stream event %d: %v", i, err)
		}
		body.WriteString("\n\n")
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, body.String())
	}))
	t.Cleanup(server.Close)

	client := openai.NewClient(option.WithBaseURL(server.URL), option.WithUnsafeAllowHTTP(), option.WithAPIKey("test"))
	stream := StreamResponsesRequest(
		t.Context(), &client.Responses, responses.ResponseNewParams{}, "openai", false,
	)
	aggregator := message.NewAssistantAggregator()
	var emitted message.Content
	for chunk, err := range stream {
		if err != nil {
			t.Fatalf("read response stream: %v", err)
		}
		emitted = append(emitted, chunk.Content...)
		aggregator.Add(&chunk)
	}

	reply, err := aggregator.Build()
	if err != nil {
		t.Fatalf("assemble response: %v", err)
	}
	return reply, emitted
}

func requireCitedText(t *testing.T, block message.Block, wantText string, wantCount int) message.Annotations {
	t.Helper()
	text, ok := block.(*message.TextBlock)
	if !ok || text == nil {
		t.Fatalf("expected a text block containing %q, got %T", wantText, block)
	}
	if text.Text != wantText {
		t.Fatalf("block text = %q, want %q", text.Text, wantText)
	}
	if got := len(text.Annotations); got != wantCount {
		t.Fatalf("%q has %d annotations, want %d", wantText, got, wantCount)
	}
	return text.Annotations
}

func checkURLCitation(t *testing.T, annotation message.Annotation, want message.Citation) {
	t.Helper()
	citation, ok := annotation.(*message.Citation)
	if !ok || citation == nil {
		t.Fatalf("expected a URL citation, got %T", annotation)
	}
	if citation.URL != want.URL {
		t.Errorf("citation URL = %q, want %q", citation.URL, want.URL)
	}
	if citation.Title != want.Title {
		t.Errorf("citation title = %q, want %q", citation.Title, want.Title)
	}
	if !reflect.DeepEqual(citation.Span, want.Span) {
		t.Errorf("%q span = %+v, want %+v", want.URL, citation.Span, want.Span)
	}
}

func TestResponsesInterleavedCitations(t *testing.T) {
	firstPart := citationTestPart{itemID: "a", contentIndex: 0}
	secondPart := citationTestPart{itemID: "a", contentIndex: 1}

	const emojiCitation = `{
		"type": "url_citation",
		"url": "https://source.test",
		"title": "Source",
		"start_index": 1,
		"end_index": 2
	}`
	const reasoningDelta = `{
		"type": "response.reasoning_text.delta",
		"item_id": "r",
		"output_index": 1,
		"delta": "thinking"
	}`
	const firstPartDone = `{
		"type": "response.content_part.done",
		"output_index": 0,
		"item_id": "a",
		"content_index": 0,
		"part": {
			"type": "output_text",
			"text": "é😀",
			"annotations": [
				` + emojiCitation + `,
				{
					"type": "url_citation",
					"url": "https://cross.test",
					"start_index": 0,
					"end_index": 2
				}
			]
		}
	}`
	const itemDone = `{
		"type": "response.output_item.done",
		"output_index": 0,
		"item": {
			"id": "a",
			"type": "message",
			"content": [
				{"type": "output_text", "text": "é😀"},
				{
					"type": "output_text",
					"text": "X",
					"annotations": [{
						"type": "url_citation",
						"url": "https://part.test",
						"start_index": 0,
						"end_index": 1
					}]
				}
			]
		}
	}`

	reply, emitted := collectCitationEvents(t,
		firstPart.annotationAdded(0, emojiCitation),
		firstPart.textDelta("é"),
		secondPart.textDelta("X"),
		reasoningDelta,
		firstPart.textDelta("😀"),
		firstPartDone,
		itemDone,
	)

	if got := len(reply.Content); got != 3 {
		t.Fatalf("expected two text blocks separated by reasoning, got %d blocks", got)
	}
	beforeReasoning := requireCitedText(t, reply.Content[0], "éX", 2)
	checkURLCitation(t, beforeReasoning[0], message.Citation{URL: "https://cross.test"})
	checkURLCitation(t, beforeReasoning[1], message.Citation{
		URL:  "https://part.test",
		Span: &message.CitationSpan{StartByte: len("é"), EndByte: len("éX")},
	})

	afterReasoning := requireCitedText(t, reply.Content[2], "😀", 1)
	checkURLCitation(t, afterReasoning[0], message.Citation{
		URL:   "https://source.test",
		Title: "Source",
		Span:  &message.CitationSpan{StartByte: 0, EndByte: len("😀")},
	})

	if len(emitted) == 0 {
		t.Fatal("expected a late annotation update, got no stream content")
	}
	last := emitted[len(emitted)-1]
	if _, ok := last.(*message.TextAnnotationChunk); !ok {
		t.Errorf("last emitted block = %T, want a late annotation update", last)
	}
}

func TestResponsesInterleavedFileCitations(t *testing.T) {
	part := citationTestPart{itemID: "m"}
	const boundaryCitation = `{
		"type": "file_citation",
		"file_id": "boundary",
		"index": 1
	}`
	const containerCitation = `{
		"type": "container_file_citation",
		"file_id": "range",
		"container_id": "c",
		"start_index": 1,
		"end_index": 2
	}`
	const endCitation = `{
		"type": "file_citation",
		"file_id": "end",
		"index": 2
	}`
	const filePath = `{
		"type": "file_path",
		"file_id": "list",
		"index": 1
	}`
	const reasoningDelta = `{
		"type": "response.reasoning_text.delta",
		"item_id": "r",
		"output_index": 1,
		"delta": "thinking"
	}`
	const textDone = `{
		"type": "response.output_text.done",
		"item_id": "m",
		"output_index": 0,
		"content_index": 0,
		"text": "é😀"
	}`

	reply, _ := collectCitationEvents(t,
		part.textDelta("é"),
		part.annotationAdded(0, boundaryCitation),
		part.annotationAdded(1, containerCitation),
		reasoningDelta,
		part.textDelta("😀"),
		part.annotationAdded(2, endCitation),
		part.annotationAdded(3, filePath),
		textDone,
	)

	if got := len(reply.Content); got != 3 {
		t.Fatalf("expected two text blocks separated by reasoning, got %d blocks", got)
	}
	beforeReasoning := requireCitedText(t, reply.Content[0], "é", 1)
	if got := beforeReasoning[0].Kind(); got != "file_path" {
		t.Errorf("annotation before reasoning = %q, want file_path", got)
	}

	wantFileIDs := []string{"boundary", "range", "end"}
	afterReasoning := requireCitedText(t, reply.Content[2], "😀", len(wantFileIDs))
	for i, wantID := range wantFileIDs {
		file, ok := afterReasoning[i].(*message.GenericAnnotation)
		if !ok || file == nil {
			t.Fatalf("annotation for file %q = %T, want a generic annotation", wantID, afterReasoning[i])
		}
		if id := file.Fields["file_id"]; id != wantID {
			t.Errorf("file at position %d = %v, want %q", i, id, wantID)
		}
	}
}

func TestResponsesFinalOnlyAnnotations(t *testing.T) {
	const providerAnnotations = `[
		{
			"type": "file_citation",
			"file_id": "f",
			"filename": "book",
			"index": 2
		},
		{
			"type": "container_file_citation",
			"container_id": "c",
			"file_id": "f",
			"start_index": 0,
			"end_index": 3
		},
		{"type": "file_path", "file_id": "f", "index": 3},
		{"type": "future_source", "extra": {"v": 9007199254740993}},
		{"type": "url_citation", "title": "No URL"}
	]`
	const completed = `{
		"type": "response.completed",
		"response": {
			"id": "resp",
			"output": [{
				"id": "m",
				"type": "message",
				"content": [{
					"type": "output_text",
					"text": "Sources",
					"annotations": ` + providerAnnotations + `
				}]
			}]
		}
	}`
	emptyPart := citationTestPart{itemID: "empty", outputIndex: 1}
	const unusedPath = `{"type": "file_path", "file_id": "unused"}`

	reply, emitted := collectCitationEvents(t, emptyPart.annotationAdded(0, unusedPath), completed)

	if !reply.Done {
		t.Error("final snapshot did not mark the response done")
	}
	if got := len(emitted); got != 1 {
		t.Fatalf("expected only the snapshot's text block, got %d emitted blocks", got)
	}
	annotations := requireCitedText(t, emitted[0], "Sources", 5)
	encoded, err := json.Marshal(annotations)
	if err != nil {
		t.Fatalf("encode annotations from final snapshot: %v", err)
	}
	for i, annotation := range annotations {
		if _, ok := annotation.(*message.GenericAnnotation); !ok {
			t.Errorf("annotation %d = %T, want a generic annotation", i, annotation)
		}
	}

	decodeFields := func(data []byte) []map[string]any {
		t.Helper()
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.UseNumber()
		var fields []map[string]any
		if err := decoder.Decode(&fields); err != nil {
			t.Fatalf("decode annotation fields: %v", err)
		}
		return fields
	}
	gotFields := decodeFields(encoded)
	wantFields := decodeFields([]byte(providerAnnotations))
	for i, want := range wantFields {
		if !reflect.DeepEqual(gotFields[i], want) {
			t.Errorf("%s fields = %#v, want %#v", want["type"], gotFields[i], want)
		}
	}
}

func TestResponsesSnapshotSuffixAndMergedCitation(t *testing.T) {
	part := citationTestPart{itemID: "m"}
	const textDone = `{
		"type": "response.output_text.done",
		"item_id": "m",
		"content_index": 0,
		"output_index": 0,
		"text": "AB"
	}`
	const messageSnapshot = `{
		"id": "m",
		"type": "message",
		"content": [
			{"type": "output_text", "text": "AB"},
			{
				"type": "output_text",
				"text": "é😀",
				"annotations": [{
					"type": "url_citation",
					"url": "https://source.test",
					"start_index": 1,
					"end_index": 2
				}]
			}
		]
	}`
	const itemDone = `{
		"type": "response.output_item.done",
		"output_index": 0,
		"item": ` + messageSnapshot + `
	}`
	const completed = `{
		"type": "response.completed",
		"response": {"output": [` + messageSnapshot + `]}
	}`

	reply, _ := collectCitationEvents(t, part.textDelta("A"), textDone, itemDone, completed)

	if got := len(reply.Content); got != 1 {
		t.Fatalf("expected snapshots to complete one text block, got %d blocks", got)
	}
	annotations := requireCitedText(t, reply.Content[0], "ABé😀", 1)
	checkURLCitation(t, annotations[0], message.Citation{
		URL: "https://source.test",
		Span: &message.CitationSpan{
			StartByte: len("ABé"),
			EndByte:   len("ABé😀"),
		},
	})
}

func TestResponsesMismatchedSnapshotAndBadRange(t *testing.T) {
	part := citationTestPart{}
	const conflictingSnapshot = `{
		"type": "response.content_part.done",
		"output_index": 0,
		"content_index": 0,
		"part": {
			"type": "output_text",
			"text": "wrong",
			"annotations": [{
				"type": "url_citation",
				"url": "https://wrong.test",
				"start_index": 0,
				"end_index": 2
			}]
		}
	}`
	const citationWithoutStart = `{
		"type": "url_citation",
		"url": "https://good.test",
		"end_index": 2
	}`
	const matchingSnapshot = `{
		"type": "response.completed",
		"response": {
			"output": [{
				"type": "message",
				"content": [{
					"type": "output_text",
					"text": "right",
					"annotations": [` + citationWithoutStart + `]
				}]
			}]
		}
	}`

	reply, _ := collectCitationEvents(t,
		part.textDelta("right"),
		conflictingSnapshot,
		part.annotationAdded(0, citationWithoutStart),
		matchingSnapshot,
	)

	if got := len(reply.Content); got != 1 {
		t.Fatalf("conflicting snapshot changed the block count: got %d, want 1", got)
	}
	annotations := requireCitedText(t, reply.Content[0], "right", 1)
	checkURLCitation(t, annotations[0], message.Citation{URL: "https://good.test"})
}

func TestShouldUseResponsesAPI(t *testing.T) {
	defaultProv := &Provider{}
	responsesProv := &Provider{config: Config{APIMode: APIModeResponses}}

	// 1. Default without extensions should be false
	req := &llm.Request{Model: "gpt-4o"}
	use, _ := defaultProv.shouldUseResponsesAPI(req)
	if use {
		t.Errorf("expected default provider to not use responses API")
	}

	// 2. Provider configured with APIModeResponses should be true
	use, _ = responsesProv.shouldUseResponsesAPI(req)
	if !use {
		t.Errorf("expected responses provider to use responses API")
	}

	// 3. Auto-routing: WebSearch: true
	reqWeb := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: ResponsesOptions{WebSearch: true},
		},
	}
	use, opts := defaultProv.shouldUseResponsesAPI(reqWeb)
	if !use || !opts.WebSearch {
		t.Errorf("expected auto-routing to responses API when WebSearch is true")
	}

	// 4. Auto-routing: FileSearch != nil
	reqFile := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: ResponsesOptions{
				FileSearch: &FileSearchConfig{VectorStoreIDs: []string{"vs_123"}},
			},
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqFile)
	if !use || opts.FileSearch == nil {
		t.Errorf("expected auto-routing to responses API when FileSearch is set")
	}

	// 5. Auto-routing: UsePreviousResponseID: true
	reqPrev := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: ResponsesOptions{UsePreviousResponseID: true},
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqPrev)
	if !use || !opts.UsePreviousResponseID {
		t.Errorf("expected auto-routing to responses API when UsePreviousResponseID is true")
	}

	// 6. Explicit enabled flag
	reqExplicit := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: ResponsesOptions{Enabled: true},
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqExplicit)
	if !use {
		t.Errorf("expected responses API when explicitly enabled")
	}

	// 7. Model-based auto-routing: gpt-5-pro, gpt-5.6-sol, codex, deep-research, computer-use, specialized domain models
	for _, m := range []string{
		"gpt-5-pro-preview",
		"gpt-5.4-pro",
		"gpt-5.6-sol",
		"codex-davinci",
		"o3-deep-research",
		"o4-mini-deep-research",
		"computer-use-preview",
		"gpt-5.6-cyber",
		"gpt-6.2-cyber",
		"gpt-rosalind-research",
		"gpt-6-astra-healthcare",
		"gpt-6-luna-healthcare",
		"gpt-6.1-sol-healthcare",
		"gpt-6.1-terra-healthcare",
		"gpt-6.2-astra-healthcare",
		"gpt-6.2-sol-healthcare",
		"gpt-6.3-astra-healthcare",
		"gpt-6.2-astra-law",
		"gpt-6.2-astra-law-2026-11-01",
	} {
		reqModel := &llm.Request{Model: m}
		use, _ := defaultProv.shouldUseResponsesAPI(reqModel)
		if !use {
			t.Errorf("expected model %q to auto-route to Responses API", m)
		}
	}

	// 7b. Non-law models with similar substrings must not falsely auto-route to Responses API
	for _, m := range []string{
		"gpt-4o-claw",
		"gpt-5-flaw",
		"gpt-6-outlaw",
	} {
		reqModel := &llm.Request{Model: m}
		use, _ := defaultProv.shouldUseResponsesAPI(reqModel)
		if use {
			t.Errorf("expected non-law model %q to not auto-route to Responses API", m)
		}
	}

	// 8. Model-based auto-routing: gpt-6 with tools
	reqGpt6NoTools := &llm.Request{Model: "gpt-6-astra"}
	use, _ = defaultProv.shouldUseResponsesAPI(reqGpt6NoTools)
	if use {
		t.Errorf("expected gpt-6 without tools to default to chat completions")
	}

	reqGpt6WithTools := &llm.Request{
		Model: "gpt-6-astra",
		Tools: []tool.Definition{{Name: "test_tool"}},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqGpt6WithTools)
	if !use {
		t.Errorf("expected gpt-6 with tools to auto-route to Responses API")
	}

	// 8b. Model-based auto-routing: gpt-6.2+ family (astra/sol) with tools
	for _, m := range []string{"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"} {
		reqNoTools := &llm.Request{Model: m}
		use, _ := defaultProv.shouldUseResponsesAPI(reqNoTools)
		if use {
			t.Errorf("expected %s without tools to default to chat completions", m)
		}

		reqWithTools := &llm.Request{
			Model: m,
			Tools: []tool.Definition{{Name: "test_tool"}},
		}
		use, _ = defaultProv.shouldUseResponsesAPI(reqWithTools)
		if !use {
			t.Errorf("expected %s with tools to auto-route to Responses API", m)
		}
	}

	// 8c. Audio-capable GPT-6 models with tools stay on the Responses API
	reqAudioWithTools := &llm.Request{
		Model: "gpt-6.3-astra",
		Messages: []message.Message{
			message.NewUser(&message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}),
		},
		Tools: []tool.Definition{{Name: "test_tool"}},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqAudioWithTools)
	if !use {
		t.Errorf("expected gpt-6.3-astra audio with tools to use Responses API")
	}
	if _, err := EncodeResponsesRequest(reqAudioWithTools, ResponsesOptions{}, responses.EasyInputMessageRoleSystem); err != nil {
		t.Fatalf("expected gpt-6.3-astra audio with tools to encode for Responses API: %v", err)
	}

	// 9. Explicit provider-level APIModeChatCompletions overrides model preference
	chatOnlyProv := &Provider{config: Config{APIMode: APIModeChatCompletions}}
	use, _ = chatOnlyProv.shouldUseResponsesAPI(&llm.Request{Model: "gpt-5.4-pro"})
	if use {
		t.Errorf("expected APIModeChatCompletions to override model preference")
	}

	// 10. Auto-routing: WithToolSearch()
	reqToolSearch := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: WithToolSearch(),
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqToolSearch)
	if !use || !opts.ToolSearch {
		t.Errorf("expected auto-routing to responses API when WithToolSearch() is used")
	}

	// 11. Feature-based trigger: DeferLoading: true
	reqDeferred := &llm.Request{
		Model: "gpt-4o",
		Tools: []tool.Definition{
			{Name: "search_docs", DeferLoading: true},
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqDeferred)
	if !use {
		t.Errorf("expected auto-routing to responses API when tool has DeferLoading: true")
	}
	// But if APIMode is APIModeChatCompletions, it should not route to responses
	use, _ = chatOnlyProv.shouldUseResponsesAPI(reqDeferred)
	if use {
		t.Errorf("expected APIModeChatCompletions to not route to responses even with DeferLoading: true")
	}

	// 12. Feature-based trigger: ToolReferenceBlock
	reqToolRef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolReferenceBlock{ToolName: "search_docs"}),
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqToolRef)
	if !use {
		t.Errorf("expected auto-routing to responses API when message has ToolReferenceBlock")
	}

	// 13. Feature-based trigger: ToolDefinitionBlock
	reqToolDef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolDefinitionBlock{Name: "search_docs"}),
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqToolDef)
	if !use {
		t.Errorf("expected auto-routing to responses API when message has ToolDefinitionBlock")
	}
	use, _ = chatOnlyProv.shouldUseResponsesAPI(reqToolDef)
	if use {
		t.Errorf("expected APIModeChatCompletions to not route to responses even with ToolDefinitionBlock")
	}
	use, _ = chatOnlyProv.shouldUseResponsesAPI(reqToolRef)
	if use {
		t.Errorf("expected APIModeChatCompletions to not route to responses even with ToolReferenceBlock")
	}

	// 14. Auto-routing: WithImageGeneration() and ImageGeneration config
	reqImageGen := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: WithImageGeneration(),
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqImageGen)
	if !use || opts.ImageGeneration == nil {
		t.Errorf("expected auto-routing to responses API when WithImageGeneration() is used")
	}

	reqImageGenCfg := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: ResponsesOptions{
				ImageGeneration: &ImageGenerationConfig{
					Model:        "gpt-image-1",
					OutputFormat: "webp",
				},
			},
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqImageGenCfg)
	if !use || opts.ImageGeneration == nil || opts.ImageGeneration.Model != "gpt-image-1" {
		t.Errorf("expected auto-routing to responses API when ImageGeneration config is set")
	}

	reqImageGenPtr := &llm.Request{
		Model: "gpt-4o",
		Extensions: map[string]llm.Extension{
			ResponsesExtensionID: &ResponsesOptions{
				ImageGeneration: &ImageGenerationConfig{Size: "1024x1024"},
			},
		},
	}
	use, opts = defaultProv.shouldUseResponsesAPI(reqImageGenPtr)
	if !use || opts.ImageGeneration == nil || opts.ImageGeneration.Size != "1024x1024" {
		t.Errorf("expected auto-routing to responses API when *ResponsesOptions has ImageGeneration set")
	}

	// 15. AudioOutput forces Chat Completions even when APIMode == APIModeResponses
	reqAudioOut := &llm.Request{
		Model: "gpt-audio",
		Extensions: map[string]llm.Extension{
			AudioOutputExtensionID: WithAudioOutput("alloy"),
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqAudioOut)
	if use {
		t.Errorf("expected AudioOutput to route to Chat Completions on default provider")
	}
	use, _ = responsesProv.shouldUseResponsesAPI(reqAudioOut)
	if use {
		t.Errorf("expected AudioOutput to route to Chat Completions even when APIMode is APIModeResponses")
	}

	reqAudioOutPtr := &llm.Request{
		Model: "gpt-4o-audio-preview",
		Extensions: map[string]llm.Extension{
			AudioOutputExtensionID: &AudioOutput{Voice: "marin", Format: "wav"},
		},
	}
	use, _ = responsesProv.shouldUseResponsesAPI(reqAudioOutPtr)
	if use {
		t.Errorf("expected *AudioOutput to route to Chat Completions even when APIMode is APIModeResponses")
	}

	// Explicit ResponsesOptions{Enabled: true} still overrides AudioOutput
	reqAudioWithResponsesEnabled := &llm.Request{
		Model: "gpt-audio",
		Extensions: map[string]llm.Extension{
			AudioOutputExtensionID: WithAudioOutput("alloy"),
			ResponsesExtensionID:   ResponsesOptions{Enabled: true},
		},
	}
	use, _ = defaultProv.shouldUseResponsesAPI(reqAudioWithResponsesEnabled)
	if !use {
		t.Errorf("expected ResponsesOptions{Enabled: true} to override AudioOutput")
	}
}

func TestToResponseNewParamsBasic(t *testing.T) {
	temp := float32(0.7)
	topP := float32(0.9)
	req := &llm.Request{
		Model:       "gpt-4o",
		MaxTokens:   500,
		Temperature: &temp,
		TopP:        &topP,
		Thinking: &llm.ThinkingConfig{
			Effort: "medium",
		},
		Messages: []message.Message{
			message.NewSystemText("You are an expert tutor."),
			message.NewUserText("Explain quantum computing."),
		},
		Tools: []tool.Definition{
			{
				Name:        "get_weather",
				Description: "Get the current weather",
			},
		},
	}

	opts := ResponsesOptions{
		WebSearch: true,
	}

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	// Verify model
	if params.Model != "gpt-4o" {
		t.Errorf("expected model 'gpt-4o', got %v", params.Model)
	}

	// Verify instructions
	if params.Instructions.Value != "You are an expert tutor." {
		t.Errorf("expected instructions 'You are an expert tutor.', got %v", params.Instructions.Value)
	}

	// Verify temperature, topP, maxTokens
	if params.MaxOutputTokens.Value != 500 {
		t.Errorf("expected max output tokens 500, got %d", params.MaxOutputTokens.Value)
	}
	if params.Temperature.Value != float64(temp) {
		t.Errorf("expected temperature %v, got %v", temp, params.Temperature.Value)
	}
	if params.TopP.Value != float64(topP) {
		t.Errorf("expected topP %v, got %v", topP, params.TopP.Value)
	}

	// Verify reasoning effort
	if params.Reasoning.Effort != "medium" {
		t.Errorf("expected reasoning effort 'medium', got %v", params.Reasoning.Effort)
	}

	// Verify tools: WebSearch + get_weather
	if len(params.Tools) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(params.Tools))
	}
	weatherTool := params.Tools[1].OfFunction
	if weatherTool == nil {
		t.Fatalf("expected function tool at index 1")
	}
	if weatherTool.Name != "get_weather" {
		t.Errorf("expected tool name 'get_weather', got %s", weatherTool.Name)
	}
	if weatherTool.Description.Value != "Get the current weather" {
		t.Errorf("expected tool description 'Get the current weather', got %s", weatherTool.Description.Value)
	}
	if weatherTool.Strict.Value != false {
		t.Errorf("expected tool strict to be false by default, got %v", weatherTool.Strict.Value)
	}

	// Verify input has only the User message (System message moved to Instructions)
	inputList := params.Input.OfInputItemList
	if len(inputList) != 1 {
		t.Fatalf("expected 1 input item, got %d", len(inputList))
	}
}

func TestToResponseNewParamsStatePruning(t *testing.T) {
	// Simulate multi-turn conversation:
	// Turn 1: User: "Hi, I'm Bob."
	// Turn 1 Assistant: "Hello Bob!" (with ResponseIDKey in metadata)
	// Turn 2: User: "What is my name?"
	msgUser1 := message.NewUserText("Hi, I'm Bob.")
	msgAsst1 := message.NewAssistantText("Hello Bob!")
	msgAsst1.SetMetadata(map[string]any{
		ResponseIDKey: "resp_abc123",
	})
	msgUser2 := message.NewUserText("What is my name?")

	req := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			msgUser1,
			msgAsst1,
			msgUser2,
		},
	}

	opts := ResponsesOptions{
		UsePreviousResponseID: true,
	}

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	// Verify previous_response_id was set
	if params.PreviousResponseID.Value != "resp_abc123" {
		t.Errorf("expected PreviousResponseID 'resp_abc123', got %v", params.PreviousResponseID.Value)
	}

	// Verify message history was pruned: only msgUser2 should remain in input!
	inputList := params.Input.OfInputItemList
	if len(inputList) != 1 {
		t.Fatalf("expected 1 input item after pruning, got %d", len(inputList))
	}
}

func TestToResponseNewParamsStatePruningFromExtras(t *testing.T) {
	// Verify response ID is also recognized from block Extras (parity with thought signatures)
	msgUser1 := message.NewUserText("Hi, I'm Bob.")
	msgAsst1 := &message.Assistant{
		Content: message.Content{
			&message.TextBlock{
				Text: "Hello Bob!",
				Extras: map[string]any{
					ResponseIDKey: "resp_from_extras_456",
				},
			},
		},
	}
	msgUser2 := message.NewUserText("What is my name?")

	req := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			msgUser1,
			msgAsst1,
			msgUser2,
		},
	}

	opts := ResponsesOptions{
		UsePreviousResponseID: true,
	}

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	if params.PreviousResponseID.Value != "resp_from_extras_456" {
		t.Errorf("expected PreviousResponseID 'resp_from_extras_456', got %v", params.PreviousResponseID.Value)
	}

	inputList := params.Input.OfInputItemList
	if len(inputList) != 1 {
		t.Fatalf("expected 1 input item after pruning, got %d", len(inputList))
	}
}

func TestToResponseNewParamsStoreFalseEncryptedContent(t *testing.T) {
	storeFalse := false

	// In Store: false mode (Zero Data Retention):
	// - Previous messages must NOT be pruned
	// - PreviousResponseID must NOT be set
	// - Encrypted reasoning content in ThinkingBlock.Extras MUST be passed in input as reasoning item!
	msgUser1 := message.NewUserText("Calculate 17 * 43")
	msgAsst1 := &message.Assistant{
		Content: message.Content{
			&message.ThinkingBlock{
				Thinking: "Calculating 17 * 43...",
				Extras: map[string]any{
					EncryptedContentKey: "enc_blob_crypto_789",
					ReasoningIDKey:      "rs_reasoning_1",
					ResponseIDKey:       "resp_zdr_001",
				},
			},
			&message.TextBlock{
				Text: "The result is 731.",
			},
		},
	}
	msgUser2 := message.NewUserText("Now double it.")

	req := &llm.Request{
		Model: "o3-mini",
		Messages: []message.Message{
			msgUser1,
			msgAsst1,
			msgUser2,
		},
	}

	opts := ResponsesOptions{
		Store:                 &storeFalse,
		UsePreviousResponseID: true, // Should be ignored when Store is false
	}

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	// Verify store is false
	if params.Store.Value != false {
		t.Errorf("expected Store false, got %v", params.Store.Value)
	}

	// Verify PreviousResponseID is NOT set
	if params.PreviousResponseID.Value != "" {
		t.Errorf("expected empty PreviousResponseID when Store is false, got %v", params.PreviousResponseID.Value)
	}

	// Verify input items:
	// 1. User1
	// 2. Reasoning item with encrypted_content
	// 3. Assistant text
	// 4. User2
	inputList := params.Input.OfInputItemList
	if len(inputList) != 4 {
		t.Fatalf("expected 4 input items, got %d", len(inputList))
	}

	// Item 1: User message
	// Item 2: Reasoning item
	reasoningItem := inputList[1].OfReasoning
	if reasoningItem == nil {
		t.Fatalf("expected item 1 to be OfReasoning, got nil")
	}
	if reasoningItem.EncryptedContent.Value != "enc_blob_crypto_789" {
		t.Errorf("expected encrypted content 'enc_blob_crypto_789', got %v", reasoningItem.EncryptedContent.Value)
	}
	if reasoningItem.ID != "rs_reasoning_1" {
		t.Errorf("expected reasoning ID 'rs_reasoning_1', got %v", reasoningItem.ID)
	}
}

func TestToResponseNewParamsStructuredOutput(t *testing.T) {
	schema := &jsonschema.Schema{
		Title:       "UserResponse",
		Description: "A structured user response",
		Type:        "object",
		Properties: map[string]*jsonschema.Schema{
			"name": {Type: "string"},
			"age":  {Type: "integer"},
		},
	}

	req := &llm.Request{
		Model:          "gpt-4o",
		ResponseSchema: schema,
		Messages: []message.Message{
			message.NewUserText("Provide profile for Alice, age 30"),
		},
	}

	params, err := EncodeResponsesRequest(req, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	jsonSchema := params.Text.Format.OfJSONSchema
	if jsonSchema == nil {
		t.Fatalf("expected OfJSONSchema to be set")
	}
	if jsonSchema.Name != "UserResponse" {
		t.Errorf("expected schema name 'UserResponse', got %v", jsonSchema.Name)
	}
	if jsonSchema.Strict.Value != true {
		t.Errorf("expected strict true, got %v", jsonSchema.Strict.Value)
	}
}

func TestToResponseNewParamsStrictTools(t *testing.T) {
	req := &llm.Request{
		Model: "gpt-4o",
		Tools: []tool.Definition{
			{
				Name:        "view",
				Description: "View a file with optional limit",
				InputSchema: &jsonschema.Schema{
					Type: "object",
					Properties: map[string]*jsonschema.Schema{
						"path":  {Type: "string"},
						"limit": {Type: "integer"},
					},
					Required: []string{"path"},
				},
			},
		},
		Messages: []message.Message{
			message.NewUserText("view file"),
		},
	}

	// Default: StrictTools = false (optional properties like 'limit' are allowed without being in Required)
	paramsDefault, err := EncodeResponsesRequest(req, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("failed default: %v", err)
	}
	if len(paramsDefault.Tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(paramsDefault.Tools))
	}
	funcTool := paramsDefault.Tools[0].OfFunction
	if funcTool.Strict.Value != false {
		t.Errorf("expected strict false by default, got %v", funcTool.Strict.Value)
	}
	if funcTool.Description.Value != "View a file with optional limit" {
		t.Errorf("expected description preserved, got %s", funcTool.Description.Value)
	}

	// Explicit: WithStrictTools(true)
	paramsStrict, err := EncodeResponsesRequest(req, WithStrictTools(true), responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("failed strict: %v", err)
	}
	if paramsStrict.Tools[0].OfFunction.Strict.Value != true {
		t.Errorf("expected strict true when enabled, got %v", paramsStrict.Tools[0].OfFunction.Strict.Value)
	}
}

func TestModelSupportsToolSearch(t *testing.T) {
	supported := []string{
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-5.4-pro",
		"gpt-5.5",
		"gpt-5.6-sol",
		"gpt-6-sol",
		"gpt-6.1-terra",
		"gpt-6.2-astra",
		"gpt-6.2-sol",
		"gpt-6-astra-healthcare",
		"gpt-6.1-sol-healthcare",
		"gpt-6.2-astra-healthcare",
		"gpt-6.2-sol-healthcare",
		"gpt-6.2-astra-law",
	}
	for _, m := range supported {
		if !modelSupportsToolSearch(m) {
			t.Errorf("expected modelSupportsToolSearch(%q) to be true, got false", m)
		}
	}

	unsupported := []string{
		"gpt-5",
		"gpt-5-pro",
		"gpt-5.1",
		"gpt-5.2-pro",
		"gpt-5.3-codex",
		"gpt-4o",
		"o3",
		"claude-opus-4-6",
	}
	for _, m := range unsupported {
		if modelSupportsToolSearch(m) {
			t.Errorf("expected modelSupportsToolSearch(%q) to be false, got true", m)
		}
	}
}

func TestToChatCompletionNewParams_FailFastValidation(t *testing.T) {
	// 1. DeferLoading: true
	reqDeferred := &llm.Request{
		Model: "gpt-4o",
		Tools: []tool.Definition{
			{Name: "fetch_data", DeferLoading: true},
		},
	}
	_, err := toChatCompletionNewParams(reqDeferred)
	if err == nil {
		t.Errorf("expected error in toChatCompletionNewParams with DeferLoading: true, got nil")
	}

	// 2. ToolReferenceBlock
	reqToolRef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolReferenceBlock{ToolName: "fetch_data"}),
		},
	}
	_, err = toChatCompletionNewParams(reqToolRef)
	if err == nil {
		t.Errorf("expected error in toChatCompletionNewParams with ToolReferenceBlock, got nil")
	}

	// 3. ToolDefinitionBlock
	reqToolDef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolDefinitionBlock{Name: "fetch_data"}),
		},
	}
	_, err = toChatCompletionNewParams(reqToolDef)
	if err == nil {
		t.Errorf("expected error in toChatCompletionNewParams with ToolDefinitionBlock, got nil")
	}
}

func TestToResponseNewParams_UnsupportedModelValidation(t *testing.T) {
	// 1. ToolSearch on unsupported model
	reqToolSearch := &llm.Request{
		Model: "gpt-4o",
	}
	_, err := EncodeResponsesRequest(reqToolSearch, WithToolSearch(), responses.EasyInputMessageRoleSystem)
	if err == nil {
		t.Errorf("expected error with WithToolSearch() on gpt-4o, got nil")
	}

	// 2. DeferLoading on unsupported model
	reqDeferred := &llm.Request{
		Model: "gpt-5.2-pro",
		Tools: []tool.Definition{
			{Name: "fetch_data", DeferLoading: true},
		},
	}
	_, err = EncodeResponsesRequest(reqDeferred, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err == nil {
		t.Errorf("expected error with DeferLoading on gpt-5.2-pro, got nil")
	}

	// 3. ToolReferenceBlock on unsupported model
	reqToolRef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolReferenceBlock{ToolName: "fetch_data"}),
		},
	}
	_, err = EncodeResponsesRequest(reqToolRef, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err == nil {
		t.Errorf("expected error with ToolReferenceBlock on gpt-4o, got nil")
	}

	// 4. ToolDefinitionBlock on unsupported model
	reqToolDef := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUser(&message.ToolDefinitionBlock{Name: "fetch_data"}),
		},
	}
	_, err = EncodeResponsesRequest(reqToolDef, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err == nil {
		t.Errorf("expected error with ToolDefinitionBlock on gpt-4o, got nil")
	}

	// 5. Developer role allows client-side additional_tools on non-5.4 slugs, while still rejecting server tool_search
	if _, err := EncodeResponsesRequest(reqToolSearch, WithToolSearch(), responses.EasyInputMessageRoleDeveloper); err == nil {
		t.Errorf("expected error with WithToolSearch() under developer role on gpt-4o, got nil")
	}
	if _, err := EncodeResponsesRequest(reqDeferred, ResponsesOptions{}, responses.EasyInputMessageRoleDeveloper); err != nil {
		t.Errorf("expected developer role to allow DeferLoading on gpt-5.2-pro, got %v", err)
	}
	if _, err := EncodeResponsesRequest(reqToolRef, ResponsesOptions{}, responses.EasyInputMessageRoleDeveloper); err != nil {
		t.Errorf("expected developer role to allow ToolReferenceBlock on gpt-4o, got %v", err)
	}
	if _, err := EncodeResponsesRequest(reqToolDef, ResponsesOptions{}, responses.EasyInputMessageRoleDeveloper); err != nil {
		t.Errorf("expected developer role to allow ToolDefinitionBlock on gpt-4o, got %v", err)
	}
}

func TestToResponseNewParams_ToolSearchAndDeferredTools(t *testing.T) {
	req := &llm.Request{
		Model: "gpt-5.4",
		Tools: []tool.Definition{
			{
				Name:         "query_db",
				Description:  "Execute database query",
				DeferLoading: true,
				InputSchema: &jsonschema.Schema{
					Type: "object",
					Properties: map[string]*jsonschema.Schema{
						"sql": {Type: "string"},
					},
					Required: []string{"sql"},
				},
			},
			{
				Name:        "another_tool",
				Description: "Another tool definition",
			},
		},
		Messages: []message.Message{
			message.NewSystemText("Initial instructions"),
			message.NewUser(
				&message.TextBlock{Text: "Find users"},
				&message.ToolReferenceBlock{ToolName: "query_db"},
			),
			&message.Assistant{
				Content: message.Content{
					&message.TextBlock{Text: "Searching..."},
					&message.ServerToolCall{
						ID:   "call_tsc_1",
						Name: "tool_search",
						Args: map[string]any{"query": "database"},
					},
					&message.ServerToolResult{
						ToolCallID: "call_tsc_1",
						Name:       "tool_search",
						Content: []message.Block{
							&message.ToolReferenceBlock{ToolName: "query_db"},
						},
					},
				},
			},
			&message.Tool{
				ToolCallID: "call_db_1",
				Content: []message.Block{
					&message.TextBlock{Text: "DB result"},
					&message.ToolReferenceBlock{ToolName: "another_tool"},
				},
			},
			message.NewSystem(
				&message.TextBlock{Text: "Mid conversation system update"},
				&message.ToolReferenceBlock{ToolName: "query_db"},
			),
		},
	}

	opts := WithToolSearch()

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	// 1. Verify instructions
	if params.Instructions.Value != "Initial instructions" {
		t.Errorf("expected instructions 'Initial instructions', got %v", params.Instructions.Value)
	}

	// 2. Verify tools: tool_search + query_db (deferred) + another_tool
	if len(params.Tools) != 3 {
		t.Fatalf("expected 3 tools, got %d", len(params.Tools))
	}
	if params.Tools[0].OfToolSearch == nil {
		t.Fatalf("expected tool[0] to be OfToolSearch")
	}
	if params.Tools[0].OfToolSearch.Execution != "server" {
		t.Errorf("expected tool_search execution 'server', got %v", params.Tools[0].OfToolSearch.Execution)
	}
	if params.Tools[1].OfFunction == nil {
		t.Fatalf("expected tool[1] to be OfFunction")
	}
	if params.Tools[1].OfFunction.Name != "query_db" {
		t.Errorf("expected tool[1] name 'query_db', got %s", params.Tools[1].OfFunction.Name)
	}
	if params.Tools[1].OfFunction.DeferLoading.Value != true {
		t.Errorf("expected tool[1] DeferLoading true, got %v", params.Tools[1].OfFunction.DeferLoading.Value)
	}
	if params.Tools[2].OfFunction == nil {
		t.Fatalf("expected tool[2] to be OfFunction")
	}
	if params.Tools[2].OfFunction.Name != "another_tool" {
		t.Errorf("expected tool[2] name 'another_tool', got %s", params.Tools[2].OfFunction.Name)
	}
	if params.Tools[2].OfFunction.DeferLoading.Value != false {
		t.Errorf("expected tool[2] DeferLoading false, got %v", params.Tools[2].OfFunction.DeferLoading.Value)
	}

	// 3. Verify input items:
	// Item 0: User message "Find users"
	// Item 1: additional_tools with query_db
	// Item 2: Assistant message "Searching..."
	// Item 3: tool_search_call (ServerToolCall)
	// Item 4: tool_search_output (ServerToolResult)
	// Item 5: function_call_output for call_db_1
	// Item 6: additional_tools with another_tool
	// Item 7: System message "Mid conversation system update"
	// Item 8: additional_tools with query_db
	inputList := params.Input.OfInputItemList
	if len(inputList) != 9 {
		t.Fatalf("expected 9 input items, got %d", len(inputList))
	}

	// Item 0: User message
	if inputList[0].OfMessage == nil {
		t.Fatalf("expected item 0 to be OfMessage, got %+v", inputList[0])
	}
	if inputList[0].OfMessage.Content.OfString.Value != "Find users" {
		t.Errorf("expected item 0 text 'Find users', got %v", inputList[0].OfMessage.Content.OfString.Value)
	}

	// Item 1: additional_tools (query_db)
	if inputList[1].OfAdditionalTools == nil {
		t.Fatalf("expected item 1 to be OfAdditionalTools, got %+v", inputList[1])
	}
	if len(inputList[1].OfAdditionalTools.Tools) != 1 {
		t.Fatalf("expected 1 tool in additional_tools, got %d", len(inputList[1].OfAdditionalTools.Tools))
	}
	if inputList[1].OfAdditionalTools.Tools[0].OfFunction == nil || inputList[1].OfAdditionalTools.Tools[0].OfFunction.Name != "query_db" {
		t.Errorf("expected additional_tools to contain query_db")
	}

	// Item 2: Assistant text
	if inputList[2].OfMessage == nil {
		t.Fatalf("expected item 2 to be OfMessage, got %+v", inputList[2])
	}
	if inputList[2].OfMessage.Content.OfString.Value != "Searching..." {
		t.Errorf("expected item 2 text 'Searching...', got %v", inputList[2].OfMessage.Content.OfString.Value)
	}

	// Item 3: tool_search_call
	if inputList[3].OfToolSearchCall == nil {
		t.Fatalf("expected item 3 to be OfToolSearchCall, got %+v", inputList[3])
	}
	if inputList[3].OfToolSearchCall.CallID.Value != "call_tsc_1" {
		t.Errorf("expected CallID 'call_tsc_1', got %v", inputList[3].OfToolSearchCall.CallID.Value)
	}
	if inputList[3].OfToolSearchCall.Execution != "server" {
		t.Errorf("expected Execution 'server', got %v", inputList[3].OfToolSearchCall.Execution)
	}

	// Item 4: tool_search_output
	if inputList[4].OfToolSearchOutput == nil {
		t.Fatalf("expected item 4 to be OfToolSearchOutput, got %+v", inputList[4])
	}
	if inputList[4].OfToolSearchOutput.CallID.Value != "call_tsc_1" {
		t.Errorf("expected CallID 'call_tsc_1', got %v", inputList[4].OfToolSearchOutput.CallID.Value)
	}
	if inputList[4].OfToolSearchOutput.Execution != "server" {
		t.Errorf("expected Execution 'server', got %v", inputList[4].OfToolSearchOutput.Execution)
	}
	if len(inputList[4].OfToolSearchOutput.Tools) != 1 {
		t.Fatalf("expected 1 tool in tool_search_output, got %d", len(inputList[4].OfToolSearchOutput.Tools))
	}
	if inputList[4].OfToolSearchOutput.Tools[0].OfFunction == nil || inputList[4].OfToolSearchOutput.Tools[0].OfFunction.Name != "query_db" {
		t.Errorf("expected tool_search_output to contain query_db")
	}

	// Item 5: function_call_output
	if inputList[5].OfFunctionCallOutput == nil {
		t.Fatalf("expected item 5 to be OfFunctionCallOutput, got %+v", inputList[5])
	}
	if inputList[5].OfFunctionCallOutput.CallID.Value != "call_db_1" {
		t.Errorf("expected CallID 'call_db_1', got %v", inputList[5].OfFunctionCallOutput.CallID.Value)
	}
	if inputList[5].OfFunctionCallOutput.Output.OfString.Value != "DB result" {
		t.Errorf("expected Output 'DB result', got %v", inputList[5].OfFunctionCallOutput.Output.OfString.Value)
	}

	// Item 6: additional_tools (another_tool)
	if inputList[6].OfAdditionalTools == nil {
		t.Fatalf("expected item 6 to be OfAdditionalTools, got %+v", inputList[6])
	}
	if len(inputList[6].OfAdditionalTools.Tools) != 1 {
		t.Fatalf("expected 1 tool in additional_tools, got %d", len(inputList[6].OfAdditionalTools.Tools))
	}
	if inputList[6].OfAdditionalTools.Tools[0].OfFunction == nil || inputList[6].OfAdditionalTools.Tools[0].OfFunction.Name != "another_tool" {
		t.Errorf("expected additional_tools to contain another_tool")
	}

	// Item 7: System message
	if inputList[7].OfMessage == nil {
		t.Fatalf("expected item 7 to be OfMessage, got %+v", inputList[7])
	}
	if inputList[7].OfMessage.Content.OfString.Value != "Mid conversation system update" {
		t.Errorf("expected item 7 text 'Mid conversation system update', got %v", inputList[7].OfMessage.Content.OfString.Value)
	}
	if inputList[7].OfMessage.Role != "system" {
		t.Errorf("expected item 7 role 'system', got %v", inputList[7].OfMessage.Role)
	}

	// Item 8: additional_tools (query_db)
	if inputList[8].OfAdditionalTools == nil {
		t.Fatalf("expected item 8 to be OfAdditionalTools, got %+v", inputList[8])
	}
	if len(inputList[8].OfAdditionalTools.Tools) != 1 {
		t.Fatalf("expected 1 tool in additional_tools, got %d", len(inputList[8].OfAdditionalTools.Tools))
	}
	if inputList[8].OfAdditionalTools.Tools[0].OfFunction == nil || inputList[8].OfAdditionalTools.Tools[0].OfFunction.Name != "query_db" {
		t.Errorf("expected additional_tools to contain query_db")
	}
}

func TestToResponseNewParams_ToolDefinitionBlock(t *testing.T) {
	req := &llm.Request{
		Model: "gpt-5.4",
		Tools: []tool.Definition{
			{Name: "static_tool", Description: "Static tool"},
			{Name: "inline_calc", Description: "Top-level version to be omitted"},
		},
		Messages: []message.Message{
			message.NewUser(
				&message.TextBlock{Text: "Run this:"},
				&message.ToolDefinitionBlock{
					Name:        "inline_calc",
					Description: "Injected inline",
					InputSchema: &jsonschema.Schema{
						Type: "object",
						Properties: map[string]*jsonschema.Schema{
							"x": {Type: "integer"},
						},
					},
				},
			),
		},
	}

	params, err := EncodeResponsesRequest(req, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("toResponseNewParams failed: %v", err)
	}

	// 1. Top-level tools should omit inline_calc
	if len(params.Tools) != 1 {
		t.Fatalf("expected 1 top-level tool, got %d", len(params.Tools))
	}
	if params.Tools[0].OfFunction == nil || params.Tools[0].OfFunction.Name != "static_tool" {
		t.Errorf("expected remaining tool to be 'static_tool', got %+v", params.Tools[0])
	}

	// 2. Input items should contain additional_tools with inline_calc
	inputList := params.Input.OfInputItemList
	if len(inputList) < 2 {
		t.Fatalf("expected at least 2 input items, got %d", len(inputList))
	}
	found := false
	for _, item := range inputList {
		if item.OfAdditionalTools != nil {
			for _, tParam := range item.OfAdditionalTools.Tools {
				if tParam.OfFunction != nil && tParam.OfFunction.Name == "inline_calc" {
					found = true
					if tParam.OfFunction.Description.Value != "Injected inline" {
						t.Errorf("expected description 'Injected inline', got %q", tParam.OfFunction.Description.Value)
					}
				}
			}
		}
	}
	if !found {
		t.Errorf("expected inline_calc in additional_tools input items")
	}
}

func TestModalityValidation_ResponsesAPIWire(t *testing.T) {
	mediaBlocks := []struct {
		name  string
		block message.Block
	}{
		{"image", &message.ImageBlock{URL: "https://example.com/a.png"}},
		{"audio", &message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"}},
		{"video", &message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}},
		{"document", &message.DocumentBlock{URL: "https://example.com/a.pdf"}},
	}

	for _, tc := range mediaBlocks {
		t.Run("system_initial/"+tc.name, func(t *testing.T) {
			_, err := EncodeResponsesRequest(&llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					message.NewSystem(&message.TextBlock{Text: "sys"}, tc.block),
				},
			}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})

		t.Run("system_mid_conversation/"+tc.name, func(t *testing.T) {
			_, err := EncodeResponsesRequest(&llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					message.NewUserText("hi"),
					message.NewSystem(&message.TextBlock{Text: "sys"}, tc.block),
				},
			}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})

		t.Run("assistant/"+tc.name, func(t *testing.T) {
			_, err := EncodeResponsesRequest(&llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					&message.Assistant{Content: message.Content{&message.TextBlock{Text: "hi"}, tc.block}},
				},
			}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})

		if tc.name == "image" || tc.name == "document" || tc.name == "audio" {
			continue
		}
		t.Run("tool/"+tc.name, func(t *testing.T) {
			_, err := EncodeResponsesRequest(&llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					&message.Tool{
						ToolCallID: "call_1",
						Content:    message.Content{&message.TextBlock{Text: "ok"}, tc.block},
					},
				},
			}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}

	userRejections := []struct {
		name  string
		block message.Block
	}{
		{"video", &message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}},
		{"empty_audio", &message.AudioBlock{}},
		{"audio_url_only", &message.AudioBlock{URL: "https://example.com/audio.wav"}},
		{"empty_image", &message.ImageBlock{}},
		{"empty_document", &message.DocumentBlock{}},
	}

	for _, tc := range userRejections {
		t.Run("user/"+tc.name, func(t *testing.T) {
			_, err := EncodeResponsesRequest(&llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					message.NewUser(&message.TextBlock{Text: "hi"}, tc.block),
				},
			}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}

	t.Run("user_audio_alongside_tool_reference", func(t *testing.T) {
		params, err := EncodeResponsesRequest(&llm.Request{
			Model: "gpt-5.4",
			Messages: []message.Message{
				message.NewUser(
					&message.ToolReferenceBlock{ToolName: "lookup"},
					&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"},
				),
			},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if err != nil {
			t.Fatalf("expected audio alongside ToolReferenceBlock to succeed, got %v", err)
		}
		raw, err := json.Marshal(params.Input.OfInputItemList[0])
		if err != nil {
			t.Fatalf("failed to marshal encoded audio input: %v", err)
		}
		if !bytes.Contains(raw, []byte(`"type":"input_audio"`)) ||
			!bytes.Contains(raw, []byte(`"data":"`+base64.StdEncoding.EncodeToString([]byte("aud"))+`"`)) {
			t.Fatalf("expected encoded Responses audio item, got %s", raw)
		}
	})

	t.Run("user_inline_document_data_mapped", func(t *testing.T) {
		rawPDF := []byte("%PDF-1.4")
		params, err := EncodeResponsesRequest(&llm.Request{
			Model: "gpt-4o",
			Messages: []message.Message{
				message.NewUser(&message.DocumentBlock{Data: rawPDF, MIMEType: "application/pdf"}),
			},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if err != nil {
			t.Fatalf("expected inline document data to succeed, got %v", err)
		}
		items := params.Input.OfInputItemList
		if len(items) != 1 || items[0].OfInputMessage == nil || len(items[0].OfInputMessage.Content) != 1 {
			t.Fatalf("expected 1 input message with 1 content part, got %+v", items)
		}
		filePart := items[0].OfInputMessage.Content[0].OfInputFile
		if filePart == nil || filePart.FileData.Value != base64.StdEncoding.EncodeToString(rawPDF) {
			t.Fatalf("expected FileData to carry base64 PDF, got %+v", filePart)
		}
	})

	t.Run("responses_provider_unknown_model_passthrough", func(t *testing.T) {
		p := &Provider{config: Config{APIMode: APIModeResponses}}
		resp, err := p.Stream(context.Background(), &llm.Request{
			Model: "custom-responses-model",
			Messages: []message.Message{
				message.NewUser(
					&message.ImageBlock{URL: "https://example.com/a.png"},
					&message.DocumentBlock{URL: "https://example.com/a.pdf"},
				),
			},
		})
		if err != nil {
			t.Fatalf("expected unknown model pass-through to succeed, got %v", err)
		}
		if resp == nil {
			t.Fatal("expected non-nil stream response")
		}
	})
}

func TestEncodeResponsesRequest_ImageGenerationTool(t *testing.T) {
	compression := 85
	partials := 2
	req := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUserText("Draw a sunset over the mountains."),
		},
	}

	opts := WithImageGeneration(ImageGenerationConfig{
		Model:                "gpt-image-2.6-sunburst",
		Action:               "edit",
		Background:           "transparent",
		InputFidelity:        "high",
		Moderation:           "low",
		OutputFormat:         "webp",
		OutputCompression:    &compression,
		PartialImages:        &partials,
		Quality:              "high",
		Size:                 "1536x1024",
		Complexity:           "medium",
		InputImageMaskURL:    "data:image/png;base64,maskdata",
		InputImageMaskFileID: "file_mask_123",
	})

	params, err := EncodeResponsesRequest(req, opts, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("EncodeResponsesRequest failed: %v", err)
	}

	if len(params.Tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(params.Tools))
	}
	ig := params.Tools[0].OfImageGeneration
	if ig == nil {
		t.Fatalf("expected OfImageGeneration tool, got %+v", params.Tools[0])
	}
	if ig.Model != "gpt-image-2.6-sunburst" {
		t.Errorf("Model = %q, want %q", ig.Model, "gpt-image-2.6-sunburst")
	}
	if ig.Action != "edit" {
		t.Errorf("Action = %q, want %q", ig.Action, "edit")
	}
	if ig.Background != "transparent" {
		t.Errorf("Background = %q, want %q", ig.Background, "transparent")
	}
	if ig.InputFidelity != "high" {
		t.Errorf("InputFidelity = %q, want %q", ig.InputFidelity, "high")
	}
	if ig.Moderation != "low" {
		t.Errorf("Moderation = %q, want %q", ig.Moderation, "low")
	}
	if ig.OutputFormat != "webp" {
		t.Errorf("OutputFormat = %q, want %q", ig.OutputFormat, "webp")
	}
	if !ig.OutputCompression.Valid() || ig.OutputCompression.Value != 85 {
		t.Errorf("OutputCompression = %+v, want 85", ig.OutputCompression)
	}
	if !ig.PartialImages.Valid() || ig.PartialImages.Value != 2 {
		t.Errorf("PartialImages = %+v, want 2", ig.PartialImages)
	}
	if ig.Quality != "high" {
		t.Errorf("Quality = %q, want %q", ig.Quality, "high")
	}
	if ig.Size != "1536x1024" {
		t.Errorf("Size = %q, want %q", ig.Size, "1536x1024")
	}
	if ig.Complexity != "medium" {
		t.Errorf("Complexity = %q, want %q", ig.Complexity, "medium")
	}
	if !ig.InputImageMask.ImageURL.Valid() || ig.InputImageMask.ImageURL.Value != "data:image/png;base64,maskdata" {
		t.Errorf("InputImageMask.ImageURL = %+v, want data URL", ig.InputImageMask.ImageURL)
	}
	if !ig.InputImageMask.FileID.Valid() || ig.InputImageMask.FileID.Value != "file_mask_123" {
		t.Errorf("InputImageMask.FileID = %+v, want file_mask_123", ig.InputImageMask.FileID)
	}

	raw, err := json.Marshal(params.Tools[0])
	if err != nil {
		t.Fatalf("marshal tool: %v", err)
	}
	if !bytes.Contains(raw, []byte(`"type":"image_generation"`)) {
		t.Errorf("expected type image_generation in JSON: %s", raw)
	}
}

func TestStreamResponses_ImageGenerationLifecycle(t *testing.T) {
	preview0 := []byte("preview-zero")
	preview1 := []byte("preview-one")
	finalPNG := []byte("\x89PNG\r\n\x1a\nfinal-image-bytes")

	events := []string{
		`{"type":"response.created","response":{"id":"resp_img_1"}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"id":"ig_1","type":"image_generation_call","status":"in_progress"}}`,
		fmt.Sprintf(`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","output_index":0,"partial_image_index":0,"partial_image_b64":%q,"output_format":"png","quality":"high","size":"1024x1024"}`, base64.StdEncoding.EncodeToString(preview0)),
		fmt.Sprintf(`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","output_index":0,"partial_image_index":1,"partial_image_b64":%q,"output_format":"png","quality":"high","size":"1024x1024"}`, base64.StdEncoding.EncodeToString(preview1)),
		fmt.Sprintf(`{"type":"response.output_item.done","output_index":0,"item":{"id":"ig_1","type":"image_generation_call","status":"completed","action":"generate","background":"opaque","output_format":"png","quality":"high","size":"1024x1024","revised_prompt":"A vibrant sunset over snowy mountains","result":%q}}`, base64.StdEncoding.EncodeToString(finalPNG)),
		`{"type":"response.completed","response":{"id":"resp_img_1","output":[{"id":"ig_1","type":"image_generation_call","status":"completed","result":""}]}}`,
	}

	reply, emitted := collectCitationEvents(t, events...)

	var calls int
	var partials []*message.ServerToolResult
	var finals []*message.ServerToolResult
	for _, blk := range emitted {
		switch b := blk.(type) {
		case *message.ServerToolCall:
			calls++
			if b.ID != "ig_1" || b.Name != "image_generation" {
				t.Errorf("unexpected ServerToolCall: %+v", b)
			}
		case *message.ServerToolResult:
			if b.Partial {
				partials = append(partials, b)
			} else {
				finals = append(finals, b)
			}
		}
	}

	if calls != 1 {
		t.Errorf("expected 1 ServerToolCall emitted, got %d", calls)
	}
	if len(partials) != 2 {
		t.Fatalf("expected 2 partial ServerToolResult chunks, got %d", len(partials))
	}
	for i, p := range partials {
		if len(p.Content) != 1 {
			t.Fatalf("partial %d content len = %d, want 1", i, len(p.Content))
		}
		img, ok := p.Content[0].(*message.ImageBlock)
		if !ok {
			t.Fatalf("partial %d block type = %T, want *message.ImageBlock", i, p.Content[0])
		}
		if gotIdx, ok := img.Extras[PartialImageIndexKey].(int); !ok || gotIdx != i {
			t.Errorf("partial %d PartialImageIndexKey = %v, want %d", i, img.Extras[PartialImageIndexKey], i)
		}
		if img.MIMEType != "image/png" {
			t.Errorf("partial %d MIMEType = %q, want image/png", i, img.MIMEType)
		}
	}
	if len(finals) != 1 {
		t.Fatalf("expected 1 final ServerToolResult, got %d", len(finals))
	}

	// Verify AssistantAggregator coalesces previews into one final ServerToolResult and Images() returns 1 final image
	if got := len(reply.ServerToolCalls()); got != 1 {
		t.Errorf("aggregated ServerToolCalls = %d, want 1", got)
	}
	results := reply.ServerToolResults()
	if len(results) != 1 {
		t.Fatalf("aggregated ServerToolResults = %d, want 1", len(results))
	}
	if results[0].Partial {
		t.Errorf("expected aggregated ServerToolResult.Partial = false")
	}
	outMap, ok := results[0].Output.(map[string]any)
	if !ok {
		t.Fatalf("expected Output map, got %T", results[0].Output)
	}
	if outMap["revised_prompt"] != "A vibrant sunset over snowy mountains" {
		t.Errorf("revised_prompt = %v", outMap["revised_prompt"])
	}
	if outMap["status"] != "completed" {
		t.Errorf("status = %v", outMap["status"])
	}

	imgs := reply.Images()
	if len(imgs) != 1 {
		t.Fatalf("expected reply.Images() len = 1, got %d", len(imgs))
	}
	if !bytes.Equal(imgs[0].Data, finalPNG) {
		t.Errorf("final image data = %q, want %q", imgs[0].Data, finalPNG)
	}
	if imgs[0].MIMEType != "image/png" {
		t.Errorf("final image MIMEType = %q, want image/png", imgs[0].MIMEType)
	}
}

func TestStreamResponses_ImageGenerationFailed(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_img_fail"}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"id":"ig_fail","type":"image_generation_call","status":"in_progress"}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"id":"ig_fail","type":"image_generation_call","status":"failed","result":"","error":{"code":"moderation_blocked","message":"Safety policy violation","param":"prompt","type":"invalid_request_error"}}}`,
		`{"type":"response.completed","response":{"id":"resp_img_fail","output":[]}}`,
	}

	reply, _ := collectCitationEvents(t, events...)

	results := reply.ServerToolResults()
	if len(results) != 1 {
		t.Fatalf("expected 1 ServerToolResult, got %d", len(results))
	}
	if !results[0].IsError {
		t.Errorf("expected IsError = true for failed image generation call")
	}
	if len(reply.Images()) != 0 {
		t.Errorf("expected 0 images on failed call, got %d", len(reply.Images()))
	}
	outMap, ok := results[0].Output.(map[string]any)
	if !ok {
		t.Fatalf("expected Output map, got %T", results[0].Output)
	}
	if outMap["status"] != "failed" {
		t.Errorf("status = %v, want failed", outMap["status"])
	}
	errMap, ok := outMap["error"].(map[string]any)
	if !ok || errMap["code"] != "moderation_blocked" {
		t.Errorf("expected moderation_blocked error details, got %+v", outMap["error"])
	}
}

func TestStreamResponses_ImageGenerationCitationAlignment(t *testing.T) {
	preview := base64.StdEncoding.EncodeToString([]byte("partial"))
	finalImg := base64.StdEncoding.EncodeToString([]byte("final-webp"))
	textPart := citationTestPart{itemID: "msg_1", outputIndex: 1, contentIndex: 0}

	const urlCitation = `{
		"type": "url_citation",
		"url": "https://example.org/art",
		"title": "Art Reference",
		"start_index": 4,
		"end_index": 9
	}`

	events := []string{
		`{"type":"response.created","response":{"id":"resp_cite_img"}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"id":"ig_1","type":"image_generation_call","status":"in_progress"}}`,
		fmt.Sprintf(`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","output_index":0,"partial_image_index":0,"partial_image_b64":%q,"output_format":"webp"}`, preview),
		fmt.Sprintf(`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","output_index":0,"partial_image_index":1,"partial_image_b64":%q,"output_format":"webp"}`, preview),
		fmt.Sprintf(`{"type":"response.output_item.done","output_index":0,"item":{"id":"ig_1","type":"image_generation_call","status":"completed","output_format":"webp","result":%q}}`, finalImg),
		textPart.textDelta("See "),
		textPart.textDelta("image here."),
		textPart.annotationAdded(0, urlCitation),
		`{"type":"response.output_item.done","output_index":1,"item":{"id":"msg_1","type":"message","content":[{"type":"output_text","text":"See image here."}]}}`,
		`{"type":"response.completed","response":{"id":"resp_cite_img","output":[]}}`,
	}

	reply, _ := collectCitationEvents(t, events...)

	if got := len(reply.Content); got != 3 {
		t.Fatalf("expected 3 blocks (ServerToolCall, ServerToolResult, TextBlock), got %d", got)
	}
	annotations := requireCitedText(t, reply.Content[2], "See image here.", 1)
	checkURLCitation(t, annotations[0], message.Citation{
		URL:   "https://example.org/art",
		Title: "Art Reference",
		Span:  &message.CitationSpan{StartByte: 4, EndByte: 9},
	})
}

func TestEncodeResponsesRequest_ImageGenerationReplayZDR(t *testing.T) {
	storeFalse := false
	imgData := []byte("generated-png-bytes")
	encodedB64 := base64.StdEncoding.EncodeToString(imgData)

	req := &llm.Request{
		Model: "gpt-4o",
		Messages: []message.Message{
			message.NewUserText("Draw a red circle."),
			&message.Assistant{
				Content: message.Content{
					&message.ServerToolCall{
						ID:   "ig_call_1",
						Name: "image_generation",
					},
					&message.ServerToolResult{
						ToolCallID: "ig_call_1",
						Name:       "image_generation",
						Content: message.Content{
							&message.ImageBlock{
								Data:     imgData,
								MIMEType: "image/png",
							},
						},
						Output: map[string]any{
							"status":         "completed",
							"revised_prompt": "A bright red circle on white",
							"action":         "generate",
							"background":     "opaque",
							"output_format":  "png",
							"quality":        "high",
							"size":           "1024x1024",
						},
					},
					&message.TextBlock{Text: "Here is your red circle."},
				},
			},
			message.NewUserText("Make it blue instead."),
		},
	}

	params, err := EncodeResponsesRequest(req, ResponsesOptions{
		Store:           &storeFalse,
		ImageGeneration: &ImageGenerationConfig{},
	}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatalf("EncodeResponsesRequest failed: %v", err)
	}

	inputList := params.Input.OfInputItemList
	// Expected: User1, Assistant text, image_generation_call, User2
	if len(inputList) != 4 {
		t.Fatalf("expected 4 input items, got %d", len(inputList))
	}

	for i, item := range inputList {
		if item.OfToolSearchCall != nil || item.OfToolSearchOutput != nil {
			t.Fatalf("input item %d unexpectedly emitted tool_search item: %+v", i, item)
		}
	}

	igItem := inputList[2].OfImageGenerationCall
	if igItem == nil {
		t.Fatalf("expected input item 2 to be OfImageGenerationCall, got %+v", inputList[2])
	}
	if igItem.ID != "ig_call_1" {
		t.Errorf("ID = %q, want ig_call_1", igItem.ID)
	}
	if igItem.Status != "completed" {
		t.Errorf("Status = %q, want completed", igItem.Status)
	}
	if !igItem.Result.Valid() || igItem.Result.Value != encodedB64 {
		t.Errorf("Result = %+v, want %q", igItem.Result, encodedB64)
	}
	if !igItem.RevisedPrompt.Valid() || igItem.RevisedPrompt.Value != "A bright red circle on white" {
		t.Errorf("RevisedPrompt = %+v", igItem.RevisedPrompt)
	}
	if !igItem.Action.Valid() || igItem.Action.Value != "generate" {
		t.Errorf("Action = %+v", igItem.Action)
	}
	if !igItem.Background.Valid() || igItem.Background.Value != "opaque" {
		t.Errorf("Background = %+v", igItem.Background)
	}
	if !igItem.OutputFormat.Valid() || igItem.OutputFormat.Value != "png" {
		t.Errorf("OutputFormat = %+v", igItem.OutputFormat)
	}
	if igItem.Quality != "high" {
		t.Errorf("Quality = %q, want high", igItem.Quality)
	}
	if !igItem.Size.Valid() || igItem.Size.Value != "1024x1024" {
		t.Errorf("Size = %+v", igItem.Size)
	}
}

func TestEncodeResponsesRequest_PreviousResponseIDFromImageOnlyTurn(t *testing.T) {
	turns := []struct {
		name      string
		assistant *message.Assistant
		wantID    string
	}{
		{
			name: "server_tool_result_extras",
			assistant: &message.Assistant{
				Content: message.Content{
					&message.ServerToolCall{ID: "ig_1", Name: "image_generation"},
					&message.ServerToolResult{
						ToolCallID: "ig_1",
						Name:       "image_generation",
						Content:    message.Content{&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"}},
						Extras:     map[string]any{ResponseIDKey: "resp_from_str"},
					},
				},
			},
			wantID: "resp_from_str",
		},
		{
			name: "nested_image_block_extras",
			assistant: &message.Assistant{
				Content: message.Content{
					&message.ServerToolResult{
						ToolCallID: "ig_2",
						Name:       "image_generation",
						Content: message.Content{
							&message.ImageBlock{
								Data:     []byte("png"),
								MIMEType: "image/png",
								Extras:   map[string]any{ResponseIDKey: "resp_from_nested_img"},
							},
						},
					},
				},
			},
			wantID: "resp_from_nested_img",
		},
		{
			name: "top_level_image_block_extras",
			assistant: &message.Assistant{
				Content: message.Content{
					&message.ImageBlock{
						Data:     []byte("png"),
						MIMEType: "image/png",
						Extras:   map[string]any{ResponseIDKey: "resp_from_img"},
					},
				},
			},
			wantID: "resp_from_img",
		},
	}

	for _, tc := range turns {
		t.Run(tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gpt-4o",
				Messages: []message.Message{
					message.NewUserText("Generate an icon."),
					tc.assistant,
					message.NewUserText("Add a drop shadow."),
				},
			}
			params, err := EncodeResponsesRequest(req, ResponsesOptions{
				UsePreviousResponseID: true,
				ImageGeneration:       &ImageGenerationConfig{},
			}, responses.EasyInputMessageRoleSystem)
			if err != nil {
				t.Fatalf("EncodeResponsesRequest failed: %v", err)
			}
			if params.PreviousResponseID.Value != tc.wantID {
				t.Errorf("PreviousResponseID = %q, want %q", params.PreviousResponseID.Value, tc.wantID)
			}
			if len(params.Input.OfInputItemList) != 1 {
				t.Errorf("expected 1 input item after pruning, got %d", len(params.Input.OfInputItemList))
			}
		})
	}
}

func TestEncodeResponsesRequestStructuredOutputSchemaIsStrict(t *testing.T) {
	schema := &jsonschema.Schema{
		Type:       "object",
		Properties: map[string]*jsonschema.Schema{"a": {Type: "string"}},
	}
	params, err := EncodeResponsesRequest(&llm.Request{
		Model:          "gpt-5",
		ResponseSchema: schema,
		Messages:       []message.Message{message.NewUserText("hi")},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatal(err)
	}
	got := params.Text.Format.OfJSONSchema.Schema
	if got["additionalProperties"] != false {
		t.Errorf("schema = %#v", got)
	}
	if schema.AdditionalProperties != nil {
		t.Error("the request schema must not be modified")
	}
}

func TestEncodeResponsesRequestToolResultKeepsImagesAndDocuments(t *testing.T) {
	params, err := EncodeResponsesRequest(&llm.Request{
		Model: "gpt-5",
		Messages: []message.Message{
			message.NewUserText("look"),
			&message.Tool{
				ToolCallID: "call_1",
				IsError:    true,
				Content: message.Content{
					&message.TextBlock{Text: "screenshot"},
					&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"},
					&message.ImageBlock{URL: "https://example.com/a.png"},
					&message.ImageBlock{FileID: "file_img"},
					&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
					&message.DocumentBlock{URL: "https://example.com/a.pdf"},
					&message.DocumentBlock{FileID: "file_doc"},
				},
			},
		},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatal(err)
	}

	var out *responses.ResponseInputItemFunctionCallOutputParam
	for _, item := range params.Input.OfInputItemList {
		if item.OfFunctionCallOutput != nil {
			out = item.OfFunctionCallOutput
		}
	}
	if out == nil {
		t.Fatal("no function_call_output item")
	}
	items := out.Output.OfResponseFunctionCallOutputItemArray
	if len(items) != 7 {
		t.Fatalf("expected 7 output parts, got %d", len(items))
	}
	if items[0].OfInputText == nil || items[0].OfInputText.Text != "Error: screenshot" {
		t.Errorf("text part = %+v", items[0])
	}
	if got := items[1].OfInputImage.ImageURL.Value; got != "data:image/png;base64,"+base64.StdEncoding.EncodeToString([]byte("png")) {
		t.Errorf("inline image = %q", got)
	}
	if items[2].OfInputImage.ImageURL.Value != "https://example.com/a.png" || items[3].OfInputImage.FileID.Value != "file_img" {
		t.Errorf("image url/file parts = %+v %+v", items[2], items[3])
	}
	if items[4].OfInputFile.FileData.Value != base64.StdEncoding.EncodeToString([]byte("pdf")) ||
		items[5].OfInputFile.FileURL.Value != "https://example.com/a.pdf" || items[6].OfInputFile.FileID.Value != "file_doc" {
		t.Errorf("file parts = %+v %+v %+v", items[4], items[5], items[6])
	}
}

func TestEncodeResponsesRequestToolResultTextStaysString(t *testing.T) {
	params, err := EncodeResponsesRequest(&llm.Request{
		Model:    "gpt-5",
		Messages: []message.Message{&message.Tool{ToolCallID: "call_1", Content: message.Content{&message.TextBlock{Text: "done"}}}},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatal(err)
	}
	out := params.Input.OfInputItemList[0].OfFunctionCallOutput
	if out == nil || out.Output.OfString.Value != "done" || len(out.Output.OfResponseFunctionCallOutputItemArray) != 0 {
		t.Fatalf("output = %+v", out)
	}
}

func TestEncodeResponsesRequestToolResultAudio(t *testing.T) {
	dataURL := "data:audio/mpeg;base64," + base64.StdEncoding.EncodeToString([]byte("mp3"))
	params, err := EncodeResponsesRequest(&llm.Request{
		Model: "gpt-5",
		Messages: []message.Message{
			message.NewUserText("listen"),
			&message.Tool{
				ToolCallID: "call_audio",
				Content: message.Content{
					&message.TextBlock{Text: "clip"},
					&message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"},
					&message.AudioBlock{Data: []byte("raw")},
					&message.AudioBlock{FileID: "file_aud"},
					&message.AudioBlock{URL: dataURL},
				},
			},
		},
	}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
	if err != nil {
		t.Fatal(err)
	}

	var out *responses.ResponseInputItemFunctionCallOutputParam
	for _, item := range params.Input.OfInputItemList {
		if item.OfFunctionCallOutput != nil {
			out = item.OfFunctionCallOutput
		}
	}
	if out == nil {
		t.Fatal("no function_call_output item")
	}
	items := out.Output.OfResponseFunctionCallOutputItemArray
	if len(items) != 5 {
		t.Fatalf("expected 5 output parts, got %d", len(items))
	}
	if items[0].OfInputText == nil || items[0].OfInputText.Text != "clip" {
		t.Errorf("text part = %+v", items[0])
	}
	if items[1].OfInputAudio == nil || items[1].OfInputAudio.AudioURL.Value != "data:audio/wav;base64,"+base64.StdEncoding.EncodeToString([]byte("wav")) || items[1].OfInputAudio.FileID.Valid() {
		t.Errorf("inline wav part = %+v", items[1].OfInputAudio)
	}
	if items[2].OfInputAudio == nil || items[2].OfInputAudio.AudioURL.Value != "data:audio/wav;base64,"+base64.StdEncoding.EncodeToString([]byte("raw")) {
		t.Errorf("default mime audio part = %+v", items[2].OfInputAudio)
	}
	if items[3].OfInputAudio == nil || items[3].OfInputAudio.FileID.Value != "file_aud" || items[3].OfInputAudio.AudioURL.Valid() {
		t.Errorf("file audio part = %+v", items[3].OfInputAudio)
	}
	if items[4].OfInputAudio == nil || items[4].OfInputAudio.AudioURL.Value != dataURL || items[4].OfInputAudio.FileID.Valid() {
		t.Errorf("data URL audio part = %+v", items[4].OfInputAudio)
	}
}

func TestEncodeResponsesRequestToolResultRejectsUnsupportedMedia(t *testing.T) {
	for name, block := range map[string]message.Block{
		"empty image":      &message.ImageBlock{},
		"empty document":   &message.DocumentBlock{},
		"empty audio":      &message.AudioBlock{},
		"remote audio url": &message.AudioBlock{URL: "https://example.com/a.wav"},
		"video":            &message.VideoBlock{FileID: "file_vid"},
	} {
		_, err := EncodeResponsesRequest(&llm.Request{
			Model: "gpt-5",
			Messages: []message.Message{&message.Tool{ToolCallID: "c", Content: message.Content{
				&message.ImageBlock{URL: "u"}, block,
			}}},
		}, ResponsesOptions{}, responses.EasyInputMessageRoleSystem)
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}
