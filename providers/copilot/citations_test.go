package loomcopilot

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
)

func emitCitationScenario(emit func(string, any)) {
	refs := &rpc.Citations{
		Sources: []rpc.CitationSource{
			{ID: "web", URL: new("https://example.org/"), Title: new("Example")},
			{ID: "file", Path: new("guide.md"), Provider: "anthropic"},
		},
		Spans: []rpc.CitationSpan{{
			StartIndex: 1,
			EndIndex:   3,
			References: []rpc.CitationReference{
				{SourceID: "web"},
				{SourceID: "web"},
				{SourceID: "unknown"},
				{
					SourceID: "file",
					Location: &rpc.CitationLocationPage{StartPage: 1, EndPage: 2},
				},
			},
		}},
	}
	final := func(id, content string) {
		emit("assistant.message", &rpc.AssistantMessageData{
			MessageID: id,
			Content:   content,
			Citations: refs,
		})
	}
	delta := func(id, content string) {
		emit("assistant.message_delta", &rpc.AssistantMessageDeltaData{
			MessageID:    id,
			DeltaContent: content,
		})
	}

	delta("streamed", "é")
	delta("streamed", "😀")
	final("final-only", "b😀")
	final("streamed", "é😀")
	final("streamed", "é😀")
	final("empty", "")
	delta("mismatched-final", "c😀")
	final("mismatched-final", "x😀")
	final("out-of-range", "d")
	emit("session.idle", map[string]any{})
}

func TestCopilotCitationSessionReuse(t *testing.T) {
	p, logPath := newTestProvider(t, "basic", WithEnableCitations(true))
	model, err := llm.NewModel(p, "gpt-5", nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	var history []message.Message
	nextSessionID := func(setting *bool) string {
		t.Helper()
		history = append(history, message.NewUser(&message.TextBlock{Text: "Continue"}))
		option := llm.WithExtensionOption(Session{EnableCitations: setting})
		resp, err := model.Invoke(ctx, history, option)
		if err != nil {
			t.Fatal(err)
		}
		history = append(history, resp)
		id, ok := resp.Metadata[SessionIDKey].(string)
		if !ok || id == "" {
			t.Fatalf("missing session ID in response metadata: %v", resp.Metadata)
		}
		return id
	}

	inherited := nextSessionID(nil)
	if enabled := nextSessionID(new(true)); enabled != inherited {
		t.Fatalf("explicit true created session %q instead of reusing %q", enabled, inherited)
	}
	if disabled := nextSessionID(new(false)); disabled == inherited {
		t.Fatalf("explicit false reused citation-enabled session %q", disabled)
	}
	if !strings.Contains(readMockLog(t, logPath), `"enableCitations":false`) {
		t.Fatal("missing explicit false on replacement session")
	}
}

func TestCopilotFinalCitations(t *testing.T) {
	p, logPath := newTestProvider(t, "citations", WithEnableCitations(true))
	model, err := llm.NewModel(p, "gpt-5", nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	prompt := message.NewUser(&message.TextBlock{Text: "Sources?"})
	resp, err := model.Invoke(ctx, []message.Message{prompt})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(readMockLog(t, logPath), `"enableCitations":true`) {
		t.Fatal("missing citation opt-in on create")
	}
	if got := len(resp.Content); got != 1 {
		t.Fatalf("got %d content blocks, want one text block", got)
	}
	text, ok := resp.Content[0].(*message.TextBlock)
	if !ok {
		t.Fatalf("got %T, want *message.TextBlock", resp.Content[0])
	}
	if want := "é😀b😀c😀d"; text.Text != want {
		t.Fatalf("got text %q, want %q", text.Text, want)
	}

	remaining := text.Annotations
	for _, tc := range []struct {
		name string
		span *message.CitationSpan
	}{
		{"final-only", &message.CitationSpan{StartByte: 7, EndByte: 11}},
		{"streamed", &message.CitationSpan{StartByte: 2, EndByte: 6}},
		{"mismatched-final", nil},
		{"out-of-range", nil},
	} {
		if len(remaining) < 2 {
			t.Fatalf("%s: expected a web and a file reference, got %v", tc.name, remaining)
		}
		web, file := remaining[0], remaining[1]
		remaining = remaining[2:]
		t.Run(tc.name, func(t *testing.T) {
			checkWebCitation(t, web, tc.span)
			checkFileCitation(t, file)
		})
	}
	if len(remaining) != 0 {
		t.Fatalf("unexpected extra annotations: %v", remaining)
	}
}

func checkWebCitation(t *testing.T, annotation message.Annotation, wantSpan *message.CitationSpan) {
	t.Helper()
	web, ok := annotation.(*message.Citation)
	if !ok {
		t.Fatalf("web reference is %T, want *message.Citation", annotation)
	}
	if web.URL != "https://example.org/" {
		t.Errorf("unexpected web URL %q", web.URL)
	}
	if web.Title != "Example" {
		t.Errorf("unexpected web title %q", web.Title)
	}
	if !reflect.DeepEqual(web.Span, wantSpan) {
		t.Errorf("got web span %v, want %v", web.Span, wantSpan)
	}
}

func checkFileCitation(t *testing.T, annotation message.Annotation) {
	t.Helper()
	file, ok := annotation.(*message.GenericAnnotation)
	if !ok {
		t.Fatalf("file reference is %T, want *message.GenericAnnotation", annotation)
	}
	if file.Type != "copilot.citation" {
		t.Errorf("unexpected file annotation type %q", file.Type)
	}
	if path := file.Fields["path"]; path != "guide.md" {
		t.Errorf("unexpected file path %v", path)
	}
	if provider := file.Fields["provider"]; provider != "anthropic" {
		t.Errorf("unexpected file provider %v", provider)
	}
	if url, present := file.Fields["url"]; present {
		t.Errorf("unexpected URL for file source: %v", url)
	}
	checkClonedPageLocation(t, file)
}

func checkClonedPageLocation(t *testing.T, file *message.GenericAnnotation) {
	t.Helper()
	pageLocation := func(ref *message.GenericAnnotation) map[string]any {
		t.Helper()
		location, ok := ref.Fields["location"].(map[string]any)
		if !ok {
			t.Fatalf("location is %T, want a JSON object", ref.Fields["location"])
		}
		return location
	}
	original := pageLocation(file)
	if got := original["startPage"]; got != json.Number("1") {
		t.Errorf("got startPage %v, want 1", got)
	}
	if got := original["endPage"]; got != json.Number("2") {
		t.Errorf("got endPage %v, want 2", got)
	}
	clones := message.Annotations{file}.Clone()
	if len(clones) != 1 {
		t.Fatalf("got %d cloned annotations, want 1", len(clones))
	}
	clone, ok := clones[0].(*message.GenericAnnotation)
	if !ok {
		t.Fatalf("cloned file reference is %T, want *message.GenericAnnotation", clones[0])
	}
	delete(pageLocation(clone), "startPage")
	if _, present := original["startPage"]; !present {
		t.Error("mutating the cloned page location changed the original")
	}
}
