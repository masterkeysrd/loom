package loomantigravity

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"testing"

	"github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
)

func TestStreamGrounding(t *testing.T) {
	const metadata = `{
		"groundingChunks": [
			{"web": {"uri": "source", "title": "Source"}},
			{"web": {"uri": "other"}}
		],
		"groundingSupports": [{
			"segment": {"partIndex": 4, "startIndex": 1, "endIndex": 6, "text": "é猫"},
			"groundingChunkIndices": [0, 0, 99, -1]
		}]
	}`
	candidates := []json.RawMessage{
		json.RawMessage(`{"content": {"parts": [
			{"thought": true, "text": "plan"},
			{"thought": true, "text": "more"},
			{"functionCall": {"name": "f"}},
			{"text": "prefix:"},
			{"text": "aé"}
		]}}`),
		json.RawMessage(`{"content": {"parts": [{"text": "猫!"}]}}`),
		json.RawMessage(`{"groundingMetadata": ` + metadata + `}`),
		json.RawMessage(`{"finishReason": "STOP", "groundingMetadata": ` + metadata + `}`),
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1internal:streamGenerateContent" {
			http.NotFound(w, r)
			return
		}
		var req sdk.RequestEnvelope
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode stream request: %v", err)
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		if len(req.Request.Tools) != 0 {
			t.Errorf("request tools = %v, want none", req.Request.Tools)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, candidate := range candidates {
			data, err := json.Marshal(candidate)
			if err != nil {
				t.Errorf("encode candidate: %v", err)
				return
			}
			_, _ = fmt.Fprintf(w, "data: {\"candidates\":[%s]}\n\n", data)
		}
	}))
	defer srv.Close()

	provider, err := NewProvider(&Config{
		BaseURL:          srv.URL,
		TokenSource:      auth.StaticTokenSource("test"),
		CompanionProject: "test",
	})
	if err != nil {
		t.Fatal(err)
	}
	stream, err := provider.Stream(t.Context(), &llm.Request{
		Model:    "gemini-2.5-pro",
		Messages: []message.Message{message.NewUserText("Hi")},
	})
	if err != nil {
		t.Fatal(err)
	}
	agg := message.NewAssistantAggregator()
	var counts []int
	for chunk, err := range stream {
		if err != nil {
			t.Fatal(err)
		}
		counts = append(counts, len(groundingAnnotations(t, chunk, 2)))
		agg.Add(&chunk)
	}
	if want := []int{0, 0, 1, 0}; !slices.Equal(counts, want) {
		t.Fatalf("annotations per event = %v, want %v", counts, want)
	}
	assistant, err := agg.Build()
	if err != nil {
		t.Fatal(err)
	}
	block := assistant.Content[2].(*message.TextBlock)
	if got := len(block.Annotations); got != 1 {
		t.Fatalf("annotation count = %d, want 1", got)
	}
	citation := block.Annotations[0].(*message.Citation)
	if citation.URL != "source" || citation.Title != "Source" {
		t.Errorf("citation URL/title = %q/%q, want source/Source", citation.URL, citation.Title)
	}
	wantSpan := message.CitationSpan{StartByte: 8, EndByte: 13}
	if citation.Span == nil || *citation.Span != wantSpan {
		t.Fatalf("citation span = %+v, want %+v", citation.Span, wantSpan)
	}
	text := block.Text
	if len(text) < wantSpan.EndByte {
		t.Fatalf("block text %q ends before byte %d", text, wantSpan.EndByte)
	}
	if quote := text[wantSpan.StartByte:wantSpan.EndByte]; quote != "é猫" {
		t.Errorf("cited text = %q, want é猫", quote)
	}
}

func groundingAnnotations(t *testing.T, chunk message.AssistantChunk, block int) message.Annotations {
	t.Helper()
	var annotations message.Annotations
	for _, b := range chunk.Content {
		if update, ok := b.(*message.TextAnnotationChunk); ok {
			if update.BlockIndex != block {
				t.Fatalf("annotation target = %d, want %d", update.BlockIndex, block)
			}
			annotations = append(annotations, update.Annotations...)
		}
	}
	return annotations
}

func TestGroundingMetadataWithoutCitations(t *testing.T) {
	const sources = `"groundingChunks":[{"web":{"uri":"src","unknown":9007199254740993}}],"extra":[null,false]`
	const support = `,"groundingSupports":[{"groundingChunkIndices":[0]}]`
	for _, tc := range []struct {
		name, parts, support string
		want                 []message.BlockKind
	}{
		{"no text", `[]`, support, nil},
		{"tools only", `[{"functionCall":{"name":"f"}}]`, support, []message.BlockKind{message.BlockKindToolCall}},
		{"sources only", `[{"text":"answer"}]`, "", []message.BlockKind{message.BlockKindText}},
		{"invalid references", `[{"text":"answer"}]`, `,"groundingSupports":[{"groundingChunkIndices":[null,-1,99]}]`, []message.BlockKind{message.BlockKindText}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metadata := "{" + sources + tc.support + "}"
			wire := fmt.Sprintf(`{"index":7,"content":{"parts":%s},"groundingMetadata":%s}`, tc.parts, metadata)
			var candidate sdk.Candidate
			if err := json.Unmarshal([]byte(wire), &candidate); err != nil {
				t.Fatal(err)
			}
			chunk := groundingChunk(t, new(groundingState), &candidate)
			var kinds []message.BlockKind
			for _, b := range chunk.Content {
				kinds = append(kinds, b.Kind())
				if text, ok := b.(*message.TextBlock); ok && len(text.Annotations) != 0 {
					t.Fatalf("unexpected text annotations: %v", text.Annotations)
				}
			}
			if !slices.Equal(kinds, tc.want) {
				t.Fatalf("content kinds = %v, want %v", kinds, tc.want)
			}
			raw, ok := chunk.Metadata["grounding_metadata"].(map[int][]json.RawMessage)
			if !ok || len(raw[7]) != 1 || string(raw[7][0]) != metadata {
				t.Errorf("grounding metadata = %s, want original candidate metadata %s", raw[7], metadata)
			}
		})
	}
}

func groundingChunk(t *testing.T, state *groundingState, candidate *sdk.Candidate) message.AssistantChunk {
	t.Helper()
	response := &sdk.GenerateContentResponse{Candidates: []*sdk.Candidate{candidate}}
	chunk, err := state.toAssistantChunk(response, "m")
	if err != nil {
		t.Fatal(err)
	}
	return chunk
}

func TestGroundingMetadataSnapshots(t *testing.T) {
	const first = `{"groundingChunks":[{"web":{"uri":"first"}}]}`
	const second = `{"groundingChunks":[{"web":{"uri":"second"}}],"unknown":9007199254740993}`
	var state groundingState
	agg := message.NewAssistantAggregator()
	var snapshots []map[int][]json.RawMessage
	for _, frame := range []struct {
		index   int
		payload string
	}{{7, first}, {2, first}, {7, second}, {7, first}} {
		var metadata sdk.GroundingMetadata
		if err := json.Unmarshal([]byte(frame.payload), &metadata); err != nil {
			t.Fatal(err)
		}
		chunk := groundingChunk(t, &state, &sdk.Candidate{Index: &frame.index, GroundingMetadata: &metadata})
		snapshot, _ := chunk.Metadata["grounding_metadata"].(map[int][]json.RawMessage)
		snapshots = append(snapshots, snapshot)
		agg.Add(&chunk)
	}
	wantFirst := map[int][]json.RawMessage{7: {json.RawMessage(first)}}
	if !reflect.DeepEqual(snapshots[0], wantFirst) {
		t.Fatalf("first snapshot changed: %v", snapshots[0])
	}
	if snapshots[3] != nil {
		t.Fatalf("duplicate frame published new metadata: %v", snapshots[3])
	}
	snapshots[0][7][0][0] = '!'
	assistant, err := agg.Build()
	if err != nil {
		t.Fatal(err)
	}
	want := map[int][]json.RawMessage{
		2: {json.RawMessage(first)},
		7: {json.RawMessage(first), json.RawMessage(second)},
	}
	if got := assistant.Metadata["grounding_metadata"]; !reflect.DeepEqual(got, want) {
		t.Fatalf("final grounding metadata = %v, want %v", got, want)
	}
}

func TestSpanlessGroundingTarget(t *testing.T) {
	for _, tc := range []struct{ part, block int }{{2, 2}, {5, 0}} {
		var state groundingState
		groundingChunk(t, &state, &sdk.Candidate{Content: &sdk.Content{Parts: []sdk.Part{
			{Text: "first"}, {Thought: true, Text: "plan"}, {Text: "last"},
		}}})
		wire := fmt.Sprintf(`{"groundingMetadata":{"groundingChunks":[{"web":{"uri":"src"}}],"groundingSupports":[{"segment":{"partIndex":%d},"groundingChunkIndices":[0]}]}}`, tc.part)
		var candidate sdk.Candidate
		if err := json.Unmarshal([]byte(wire), &candidate); err != nil {
			t.Fatal(err)
		}
		annotations := groundingAnnotations(t, groundingChunk(t, &state, &candidate), tc.block)
		if len(annotations) != 1 || annotations[0].(*message.Citation).Span != nil {
			t.Fatalf("part %d: want one spanless citation, got %v", tc.part, annotations)
		}
	}
}

func TestGroundingOmittedStart(t *testing.T) {
	const wireMetadata = `{
		"groundingChunks": [{"web": {"uri": "src"}}],
		"groundingSupports": [{
			"segment": {"partIndex": 0, "endIndex": 3, "text": "猫"},
			"groundingChunkIndices": [0]
		}]
	}`
	var metadata sdk.GroundingMetadata
	if err := json.Unmarshal([]byte(wireMetadata), &metadata); err != nil {
		t.Fatal(err)
	}
	scenarios := []struct {
		name, prior, current string
		want                 *message.CitationSpan
	}{
		{
			name: "unique match in current chunk", prior: "abc", current: "猫",
			want: &message.CitationSpan{StartByte: 3, EndByte: 6},
		},
		{name: "both chunks match", prior: "猫", current: "猫"},
		{name: "quote differs", prior: "abc", current: "犬"},
		{name: "end exceeds current text", prior: "abc", current: "é"},
	}
	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			var state groundingState
			groundingChunk(t, &state, &sdk.Candidate{
				Content: &sdk.Content{Parts: []sdk.Part{{Text: tc.prior}}},
			})
			chunk := groundingChunk(t, &state, &sdk.Candidate{
				Content:           &sdk.Content{Parts: []sdk.Part{{Text: tc.current}}},
				GroundingMetadata: &metadata,
			})
			annotations := groundingAnnotations(t, chunk, 0)
			if got := len(annotations); got != 1 {
				t.Fatalf("annotation count = %d, want 1", got)
			}
			citation := annotations[0].(*message.Citation)
			if !reflect.DeepEqual(citation.Span, tc.want) {
				t.Errorf("citation span = %+v, want %+v", citation.Span, tc.want)
			}
			repeated := groundingChunk(t, &state, &sdk.Candidate{GroundingMetadata: &metadata})
			if got := len(groundingAnnotations(t, repeated, 0)); got != 0 {
				t.Errorf("repeated metadata emitted %d annotations, want 0", got)
			}
		})
	}
}

func TestGroundingUnlocatable(t *testing.T) {
	const wireResponse = `{
		"candidates": [{
			"content": {"parts": [
				{"text": "é", "thought": true},
				{"text": "é"},
				{"text": "é"}
			]},
			"groundingMetadata": {
				"groundingChunks": [{"web": {"uri": "src"}}, {"web": {}}, {}],
				"groundingSupports": [{"segment": %s, "groundingChunkIndices": [0]}]
			}
		}]
	}`
	scenarios := []struct{ name, segment string }{
		{"quote without offsets", `{"text":"é"}`},
		{"end without start or quote", `{"endIndex":2}`},
		{"start without end", `{"startIndex":0}`},
		{"start splits UTF-8 character", `{"startIndex":1,"endIndex":2}`},
		{"end splits UTF-8 character", `{"startIndex":0,"endIndex":1}`},
		{"negative start", `{"startIndex":-1,"endIndex":2}`},
		{"end past part", `{"startIndex":0,"endIndex":3}`},
		{"empty range", `{"startIndex":0,"endIndex":0}`},
		{"thought part", `{"partIndex":0,"startIndex":0,"endIndex":2}`},
		{"unknown part", `{"partIndex":9,"startIndex":0,"endIndex":2}`},
		{"quote matches two parts", `{"startIndex":0,"endIndex":2,"text":"é"}`},
		{"quote differs from selected part", `{"partIndex":1,"startIndex":0,"endIndex":2,"text":"no"}`},
	}
	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			var response sdk.GenerateContentResponse
			data := fmt.Sprintf(wireResponse, tc.segment)
			if err := json.Unmarshal([]byte(data), &response); err != nil {
				t.Fatal(err)
			}
			chunk, err := toAssistantChunk(&response, "m")
			if err != nil {
				t.Fatal(err)
			}
			annotations := groundingAnnotations(t, chunk, 1)
			if got := len(annotations); got != 1 {
				t.Fatalf("annotation count = %d, want 1", got)
			}
			citation := annotations[0].(*message.Citation)
			if citation.URL != "src" || citation.Span != nil {
				t.Errorf("citation = %+v, want URL src without a span", citation)
			}
		})
	}
}
