package loomgenai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	"google.golang.org/genai"
)

func TestToModelParts(t *testing.T) {
	signature := []byte("test-signature")
	encodedSignature := encodeThoughtSignature(signature)

	content := message.Content{
		&message.ThinkingBlock{
			Thinking: "thinking content",
			Extras: map[string]any{
				ThoughtSignatureKey: encodedSignature,
			},
		},
		&message.TextBlock{
			Text: "final answer",
			Extras: map[string]any{
				ThoughtSignatureKey: encodedSignature,
			},
		},
		&message.ToolCall{
			ID:   "call_123",
			Name: "test_tool",
			Args: map[string]any{"arg1": "val1"},
			Extras: map[string]any{
				ThoughtSignatureKey: encodedSignature,
			},
		},
	}

	parts, err := toModelParts(content)
	if err != nil {
		t.Fatalf("toModelParts failed: %v", err)
	}

	if len(parts) != 3 {
		t.Fatalf("expected 3 parts, got %d", len(parts))
	}

	// Check ThinkingBlock part
	if parts[0].Text != "thinking content" || !parts[0].Thought {
		t.Errorf("parts[0] mismatch: Text=%q, Thought=%v", parts[0].Text, parts[0].Thought)
	}
	if !reflect.DeepEqual(parts[0].ThoughtSignature, signature) {
		t.Errorf("parts[0] ThoughtSignature mismatch: expected %v, got %v", signature, parts[0].ThoughtSignature)
	}

	// Check TextBlock part
	if parts[1].Text != "final answer" || parts[1].Thought {
		t.Errorf("parts[1] mismatch: Text=%q, Thought=%v", parts[1].Text, parts[1].Thought)
	}
	if !reflect.DeepEqual(parts[1].ThoughtSignature, signature) {
		t.Errorf("parts[1] ThoughtSignature mismatch: expected %v, got %v", signature, parts[1].ThoughtSignature)
	}

	// Check ToolCall part
	if parts[2].FunctionCall == nil || parts[2].FunctionCall.ID != "call_123" {
		t.Errorf("parts[2] FunctionCall mismatch")
	}
	if !reflect.DeepEqual(parts[2].ThoughtSignature, signature) {
		t.Errorf("parts[2] ThoughtSignature mismatch: expected %v, got %v", signature, parts[2].ThoughtSignature)
	}
}

func TestToModelParts_DummySignature(t *testing.T) {
	content := message.Content{
		&message.ToolCall{
			ID:   "call_1",
			Name: "tool1",
		},
		&message.ToolCall{
			ID:   "call_2",
			Name: "tool2",
		},
	}

	parts, err := toModelParts(content)
	if err != nil {
		t.Fatalf("toModelParts failed: %v", err)
	}

	if len(parts) != 2 {
		t.Fatalf("expected 2 parts, got %d", len(parts))
	}

	// First ToolCall should have dummy signature
	decodedDummy, _ := decodeThoughtSignature(DummyThoughtSignature)
	if !reflect.DeepEqual(parts[0].ThoughtSignature, decodedDummy) {
		t.Errorf("parts[0] expected dummy signature, got %v", parts[0].ThoughtSignature)
	}

	// Second ToolCall should NOT have a signature (only first one needs it if missing)
	if len(parts[1].ThoughtSignature) > 0 {
		t.Errorf("parts[1] should not have a signature, got %q", string(parts[1].ThoughtSignature))
	}
}

func TestToModelParts_EmptyThinkingBlock(t *testing.T) {
	sig := encodeThoughtSignature([]byte("sig"))
	content := message.Content{
		&message.ThinkingBlock{Thinking: "", Extras: map[string]any{ThoughtSignatureKey: sig}},
		&message.TextBlock{Text: "answer"},
	}

	parts, err := toModelParts(content)
	if err != nil {
		t.Fatalf("toModelParts failed: %v", err)
	}
	if len(parts) != 1 {
		t.Fatalf("expected 1 part (empty thought dropped), got %d", len(parts))
	}
	if parts[0].Thought || parts[0].Text != "answer" || string(parts[0].ThoughtSignature) != "sig" {
		t.Errorf("unexpected part: %+v", parts[0])
	}
}

func mapCitationFrame(
	t *testing.T,
	state *citationState,
	candidates ...*genai.Candidate,
) message.AssistantChunk {
	t.Helper()

	chunk, err := state.chunk(&genai.GenerateContentResponse{Candidates: candidates})
	if err != nil {
		t.Fatal(err)
	}
	return chunk
}

func requireCitationPatch(
	t *testing.T,
	block message.Block,
	index int,
	want message.Citation,
) {
	t.Helper()

	patch, ok := block.(*message.TextAnnotationChunk)
	if !ok {
		t.Fatalf("expected annotation patch, got %T", block)
	}
	if patch == nil {
		t.Fatal("annotation patch is nil")
	}
	if patch.BlockIndex != index {
		t.Fatalf("patch targets block %d, want %d", patch.BlockIndex, index)
	}
	if len(patch.Annotations) != 1 {
		t.Fatalf("expected one annotation, got %d", len(patch.Annotations))
	}

	citation, ok := patch.Annotations[0].(*message.Citation)
	if !ok {
		t.Fatalf("expected citation, got %T", patch.Annotations[0])
	}
	if !reflect.DeepEqual(citation, &want) {
		t.Fatalf("got citation %+v, want %+v", citation, want)
	}
}

func citationText(text string) *genai.Content {
	return &genai.Content{
		Parts: []*genai.Part{
			{Text: text},
		},
	}
}

func lateCitationCandidate() *genai.Candidate {
	direct := &genai.CitationMetadata{
		Citations: []*genai.Citation{
			{
				URI:        "https://direct.test",
				Title:      "Direct",
				StartIndex: int32(len("prefix ")),
				EndIndex:   int32(len("prefix 猫🐾")),
				License:    "MIT",
			},
			{
				URI:        "https://split.test",
				StartIndex: int32(len("prefix ") + 1),
				EndIndex:   int32(len("prefix 猫🐾")),
			},
		},
	}
	grounding := &genai.GroundingMetadata{
		GroundingChunks: []*genai.GroundingChunk{
			{Web: &genai.GroundingChunkWeb{URI: "https://web.test"}},
			{
				Maps: &genai.GroundingChunkMaps{
					URI:     "https://maps.test",
					PlaceID: "places/abc",
				},
			},
			{RetrievedContext: &genai.GroundingChunkRetrievedContext{URI: "gs://docs/file"}},
			{Web: &genai.GroundingChunkWeb{URI: "https://uncited.test"}},
		},
		GroundingSupports: []*genai.GroundingSupport{
			{
				Segment: &genai.Segment{
					PartIndex: 2,
					EndIndex:  int32(len("猫🐾")),
					Text:      "猫🐾",
				},
				GroundingChunkIndices: []int32{0, 1, 2, 2, -1, 99},
			},
		},
	}

	return &genai.Candidate{
		Index:             1,
		CitationMetadata:  direct,
		GroundingMetadata: grounding,
	}
}

func TestLateCitationMetadata(t *testing.T) {
	var state citationState
	agg := message.NewAssistantAggregator()

	other := &genai.Candidate{
		Index:   0,
		Content: citationText("other"),
	}
	answer := &genai.Candidate{
		Index: 1,
		Content: &genai.Content{
			Parts: []*genai.Part{
				{
					Text:    "thinking",
					Thought: true,
				},
				{Text: "prefix "},
				{Text: "猫"},
			},
		},
	}

	first := mapCitationFrame(t, &state, other, answer)
	agg.Add(&first)

	second := mapCitationFrame(t, &state, &genai.Candidate{
		Index:   1,
		Content: citationText("🐾"),
	})

	wantToken := message.Content{&message.TextBlock{Text: "🐾"}}
	if !reflect.DeepEqual(second.Content, wantToken) {
		t.Fatalf("text not streamed immediately: %#v", second.Content)
	}
	agg.Add(&second)

	late := lateCitationCandidate()
	patch := mapCitationFrame(t, &state, late)
	agg.Add(&patch)

	repeat := mapCitationFrame(t, &state, late)
	if len(repeat.Content) != 0 {
		t.Fatalf("repeated frame emitted content: %+v", repeat.Content)
	}
	if len(repeat.Metadata) != 0 {
		t.Fatalf("repeated frame emitted metadata: %+v", repeat.Metadata)
	}

	msg, err := agg.Build()
	if err != nil {
		t.Fatal(err)
	}
	if len(msg.Content) != 3 {
		t.Fatalf("unexpected blocks: %+v", msg.Content)
	}
	text, ok := msg.Content[2].(*message.TextBlock)
	if !ok {
		t.Fatalf("expected an answer text block, got %T", msg.Content[2])
	}
	if text.Text != "prefix 猫🐾" {
		t.Fatalf("unexpected answer text: %q", text.Text)
	}
	if len(text.Annotations) != 5 {
		t.Fatalf("expected five answer annotations, got %d", len(text.Annotations))
	}

	span := &message.CitationSpan{
		StartByte: len("prefix "),
		EndByte:   len("prefix 猫🐾"),
	}

	t.Run("direct citations omit a span that splits a UTF-8 character", func(t *testing.T) {
		direct := &message.Citation{
			URL:   "https://direct.test",
			Title: "Direct",
			Span:  span,
		}
		splitUTF8 := &message.Citation{URL: "https://split.test"}
		want := message.Annotations{direct, splitUTF8}

		if !reflect.DeepEqual(text.Annotations[:2], want) {
			t.Errorf("direct citations: got %+v, want %+v", text.Annotations[:2], want)
		}
	})

	t.Run("linked grounding sources retain their order without duplicates", func(t *testing.T) {
		web := &message.Citation{
			URL:  "https://web.test",
			Span: span,
		}
		maps := &message.Citation{
			URL:  "https://maps.test",
			Span: span,
		}
		retrieved := &message.Citation{
			URL:  "gs://docs/file",
			Span: span,
		}
		want := message.Annotations{web, maps, retrieved}

		if !reflect.DeepEqual(text.Annotations[2:], want) {
			t.Errorf("grounded citations: got %+v, want %+v", text.Annotations[2:], want)
		}
	})

	t.Run("candidate 1 retains both original provider payloads", func(t *testing.T) {
		payloads := map[string]any{
			"citation_metadata":  late.CitationMetadata,
			"grounding_metadata": late.GroundingMetadata,
		}
		for key, want := range payloads {
			snapshot, ok := msg.Metadata[key].(map[int32][]json.RawMessage)
			if !ok {
				t.Fatalf("missing %s snapshot", key)
			}
			encoded, err := json.Marshal(want)
			if err != nil {
				t.Fatal(err)
			}
			candidatePayloads := snapshot[1]
			if len(candidatePayloads) != 1 {
				t.Fatalf("%s: expected one payload for candidate 1, got %d", key, len(candidatePayloads))
			}
			if string(candidatePayloads[0]) != string(encoded) {
				t.Errorf("%s: got %s, want %s", key, candidatePayloads[0], encoded)
			}
		}
	})
}

func TestGroundingRequiresLinkedSourceAndMatchingText(t *testing.T) {
	meta := &genai.GroundingMetadata{
		GroundingChunks: []*genai.GroundingChunk{
			{Web: &genai.GroundingChunkWeb{URI: "https://linked.test"}},
			{Web: &genai.GroundingChunkWeb{URI: "https://uncited.test"}},
			{RetrievedContext: &genai.GroundingChunkRetrievedContext{DocumentName: "internal-document"}},
		},
		GroundingSupports: []*genai.GroundingSupport{
			{
				Segment: &genai.Segment{
					EndIndex: 3,
					Text:     "bad",
				},
				GroundingChunkIndices: []int32{0, 2},
			},
		},
	}
	var state citationState
	chunk := mapCitationFrame(t, &state, &genai.Candidate{
		Content:           citationText("cat"),
		FinishReason:      genai.FinishReasonStop,
		GroundingMetadata: meta,
	})

	if len(chunk.Content) != 2 {
		t.Fatalf("unexpected blocks: %+v", chunk.Content)
	}
	requireCitationPatch(t, chunk.Content[1], 0, message.Citation{URL: "https://linked.test"})
}

func TestCitationMetadataBeforeText(t *testing.T) {
	image := &genai.GroundingChunkImage{
		SourceURI: "https://source.test/page",
		ImageURI:  "https://source.test/pixels",
		Title:     "Image source",
	}
	early := &genai.Candidate{
		CitationMetadata: &genai.CitationMetadata{
			Citations: []*genai.Citation{
				{
					URI:        "https://direct.test",
					StartIndex: int32(len("A")),
					EndIndex:   int32(len("A🐾")),
				},
			},
		},
		GroundingMetadata: &genai.GroundingMetadata{
			GroundingChunks: []*genai.GroundingChunk{
				{Image: image},
			},
			GroundingSupports: []*genai.GroundingSupport{
				{
					Segment: &genai.Segment{
						StartIndex: int32(len("A")),
						EndIndex:   int32(len("A🐾")),
						Text:       "🐾",
					},
					GroundingChunkIndices: []int32{0},
				},
			},
		},
	}
	var state citationState
	first := mapCitationFrame(t, &state, early)
	if len(first.Content) != 0 {
		t.Fatalf("metadata created content: %+v", first.Content)
	}

	for _, key := range []string{"citation_metadata", "grounding_metadata"} {
		snapshot, ok := first.Metadata[key].(map[int32][]json.RawMessage)
		if !ok {
			t.Fatalf("missing %s snapshot", key)
		}
		candidatePayloads := snapshot[0]
		if len(candidatePayloads) != 1 {
			t.Fatalf("%s: expected one payload for candidate 0, got %d", key, len(candidatePayloads))
		}
		rawPayload := candidatePayloads[0]
		if len(rawPayload) == 0 {
			t.Fatalf("%s: empty payload for candidate 0", key)
		}

		rawPayload[0] = '!'
		candidatePayloads[0] = nil
		delete(snapshot, 0)
	}

	partial := mapCitationFrame(t, &state, &genai.Candidate{
		Content:           citationText("A"),
		CitationMetadata:  early.CitationMetadata,
		GroundingMetadata: early.GroundingMetadata,
	})

	if len(partial.Content) != 1 {
		t.Fatalf("expected only the first token: %+v", partial.Content)
	}
	if len(partial.Metadata) != 0 {
		t.Fatalf("repeated metadata after snapshot mutation: %+v", partial.Metadata)
	}

	complete := mapCitationFrame(t, &state, &genai.Candidate{
		Content: citationText("🐾"),
	})

	if len(complete.Content) != 3 {
		t.Fatalf("wanted token and two resolved citations: %+v", complete.Content)
	}

	span := &message.CitationSpan{
		StartByte: len("A"),
		EndByte:   len("A🐾"),
	}
	direct := message.Citation{
		URL:  "https://direct.test",
		Span: span,
	}
	imagePage := message.Citation{
		URL:   image.SourceURI,
		Title: image.Title,
		Span:  span,
	}
	requireCitationPatch(t, complete.Content[1], 0, direct)
	requireCitationPatch(t, complete.Content[2], 0, imagePage)

	repeat := mapCitationFrame(t, &state, early)
	if len(repeat.Content) != 0 {
		t.Fatalf("repeated frame emitted content: %+v", repeat.Content)
	}
	if len(repeat.Metadata) != 0 {
		t.Fatalf("repeated frame emitted metadata: %+v", repeat.Metadata)
	}
}

func TestDirectCitationRangePastStreamEnd(t *testing.T) {
	var state citationState
	chunk := mapCitationFrame(t, &state, &genai.Candidate{
		Content: citationText("short"),
		CitationMetadata: &genai.CitationMetadata{
			Citations: []*genai.Citation{
				{
					URI:      "https://source.test",
					EndIndex: 100,
				},
			},
		},
	})

	if len(chunk.Content) != 1 {
		t.Fatalf("expected just text before stream end: %+v", chunk.Content)
	}

	var tail message.AssistantChunk
	state.finish(&tail)
	if len(tail.Content) != 1 {
		t.Fatalf("expected one source-only update: %+v", tail.Content)
	}
	requireCitationPatch(t, tail.Content[0], 0, message.Citation{URL: "https://source.test"})
}

func TestGroundingSupportsUseCandidateSourceSnapshot(t *testing.T) {
	var state citationState
	candidate := func(index int32, uri string) *genai.Candidate {
		return &genai.Candidate{
			Index:   index,
			Content: citationText("cat"),
			GroundingMetadata: &genai.GroundingMetadata{
				GroundingChunks: []*genai.GroundingChunk{
					{Web: &genai.GroundingChunkWeb{URI: uri}},
				},
			},
		}
	}
	first := candidate(0, "https://first.test")
	other := candidate(1, "https://other.test")
	mapCitationFrame(t, &state, first, other)

	supports := &genai.GroundingMetadata{
		GroundingSupports: []*genai.GroundingSupport{
			{
				Segment: &genai.Segment{
					EndIndex: 3,
					Text:     "cat",
				},
				GroundingChunkIndices: []int32{0},
			},
		},
	}
	chunk := mapCitationFrame(t, &state, &genai.Candidate{
		Index:             0,
		GroundingMetadata: supports,
	})
	if len(chunk.Content) != 1 {
		t.Fatalf("wanted one citation: %+v", chunk.Content)
	}
	requireCitationPatch(t, chunk.Content[0], 0, message.Citation{
		URL:  "https://first.test",
		Span: &message.CitationSpan{EndByte: 3},
	})

	history, ok := chunk.Metadata["grounding_metadata"].(map[int32][]json.RawMessage)
	if !ok {
		t.Fatal("missing grounding history")
	}
	firstHistory := history[0]
	if len(firstHistory) != 2 {
		t.Fatalf("expected two snapshots for candidate 0, got %d", len(firstHistory))
	}
	if len(history[1]) != 1 {
		t.Fatalf("expected one snapshot for candidate 1, got %d", len(history[1]))
	}

	for i, meta := range []*genai.GroundingMetadata{first.GroundingMetadata, supports} {
		want, err := json.Marshal(meta)
		if err != nil {
			t.Fatal(err)
		}
		if string(firstHistory[i]) != string(want) {
			t.Errorf("snapshot %d: got %s, want %s", i, firstHistory[i], want)
		}
	}
}

func TestGroundingWithoutCandidateText(t *testing.T) {
	var state citationState
	chunk := mapCitationFrame(t, &state,
		&genai.Candidate{Content: citationText("another candidate")},
		&genai.Candidate{
			Index: 1,
			GroundingMetadata: &genai.GroundingMetadata{
				GroundingChunks: []*genai.GroundingChunk{
					{Web: &genai.GroundingChunkWeb{URI: "https://source.test"}},
				},
				GroundingSupports: []*genai.GroundingSupport{
					{GroundingChunkIndices: []int32{0}},
				},
			},
		},
	)

	var tail message.AssistantChunk
	state.finish(&tail)
	if len(tail.Content) != 0 {
		t.Fatalf("metadata created blocks at end of stream: %+v", tail.Content)
	}
	if len(chunk.Content) != 1 {
		t.Fatalf("expected only the other candidate's text: %+v", chunk.Content)
	}
	if chunk.Metadata["grounding_metadata"] == nil {
		t.Fatal("missing grounding metadata for candidate 1")
	}
}

func TestToAssistantChunk(t *testing.T) {
	signature := []byte("test-signature")
	encodedSignature := encodeThoughtSignature(signature)

	resp := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							Text:             "thinking content",
							Thought:          true,
							ThoughtSignature: signature,
						},
						{
							Text:             "final answer",
							ThoughtSignature: signature,
						},
						{
							FunctionCall: &genai.FunctionCall{
								ID:   "call_123",
								Name: "test_tool",
								Args: map[string]any{"arg1": "val1"},
							},
							ThoughtSignature: signature,
						},
					},
				},
			},
		},
	}

	chunk, err := toAssistantChunk(resp)
	if err != nil {
		t.Fatalf("toAssistantChunk failed: %v", err)
	}

	if len(chunk.Content) != 3 {
		t.Fatalf("expected 3 content blocks, got %d", len(chunk.Content))
	}

	// Check ThinkingBlock
	tb, ok := chunk.Content[0].(*message.ThinkingBlock)
	if !ok {
		t.Fatalf("expected ThinkingBlock, got %T", chunk.Content[0])
	}
	if tb.Thinking != "thinking content" {
		t.Errorf("ThinkingBlock mismatch: expected %q, got %q", "thinking content", tb.Thinking)
	}
	if tb.Extras[ThoughtSignatureKey] != encodedSignature {
		t.Errorf("ThinkingBlock signature mismatch: expected %q, got %q", encodedSignature, tb.Extras[ThoughtSignatureKey])
	}

	// Check TextBlock
	txt, ok := chunk.Content[1].(*message.TextBlock)
	if !ok {
		t.Fatalf("expected TextBlock, got %T", chunk.Content[1])
	}
	if txt.Text != "final answer" {
		t.Errorf("TextBlock mismatch: expected %q, got %q", "final answer", txt.Text)
	}
	if txt.Extras[ThoughtSignatureKey] != encodedSignature {
		t.Errorf("TextBlock signature mismatch: expected %q, got %q", encodedSignature, txt.Extras[ThoughtSignatureKey])
	}

	// Check ToolCall
	tc, ok := chunk.Content[2].(*message.ToolCall)
	if !ok {
		t.Fatalf("expected ToolCall, got %T", chunk.Content[2])
	}
	if tc.ID != "call_123" {
		t.Errorf("ToolCall ID mismatch: expected %q, got %q", "call_123", tc.ID)
	}
	if tc.Extras[ThoughtSignatureKey] != encodedSignature {
		t.Errorf("ToolCall signature mismatch: expected %q, got %q", encodedSignature, tc.Extras[ThoughtSignatureKey])
	}
}

func TestToUserPartsMultimodal(t *testing.T) {
	content := message.Content{
		&message.TextBlock{Text: "Look at this image"},
		&message.ImageBlock{
			Data:     []byte("data"),
			MIMEType: "image/png",
		},
	}

	parts, err := toUserParts(content)
	if err != nil {
		t.Fatalf("toUserParts failed: %v", err)
	}

	if len(parts) != 2 {
		t.Fatalf("expected 2 parts, got %d", len(parts))
	}

	if parts[0].Text != "Look at this image" {
		t.Errorf("expected parts[0] to be text, got %q", parts[0].Text)
	}
	if parts[1].InlineData == nil || parts[1].InlineData.MIMEType != "image/png" {
		t.Errorf("expected parts[1] to be inline data image/png, got %#v", parts[1].InlineData)
	}
}

func TestToGenerateContentArgsStructuredOutput(t *testing.T) {
	schema, _ := jsonschema.For[map[string]string](nil)

	req := &llm.Request{
		Model:          "gemini-1.5-flash",
		ResponseSchema: schema,
	}

	_, config, err := toGenerateContentArgs(req)
	if err != nil {
		t.Fatalf("toGenerateContentArgs failed: %v", err)
	}

	if config.ResponseMIMEType != "application/json" {
		t.Errorf("expected ResponseMIMEType to be application/json, got %q", config.ResponseMIMEType)
	}
	if config.ResponseJsonSchema != schema {
		t.Error("ResponseJsonSchema not set correctly in config")
	}
}

func TestToGenerateContentArgsThinkingLevelCasing(t *testing.T) {
	cases := []struct {
		effort string
		want   genai.ThinkingLevel
	}{
		{"low", genai.ThinkingLevelLow},
		{"MEDIUM", genai.ThinkingLevelMedium},
		{" high ", genai.ThinkingLevelHigh},
		{"minimal", genai.ThinkingLevelMinimal},
		{"xhigh", genai.ThinkingLevel("XHIGH")},
	}
	for _, tc := range cases {
		req := &llm.Request{
			Model:    "gemini-4-neon",
			Thinking: &llm.ThinkingConfig{Enabled: true, Effort: tc.effort},
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
		}
		_, config, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs: %v", err)
		}
		if config.ThinkingConfig == nil {
			t.Fatalf("expected ThinkingConfig for effort %q", tc.effort)
		}
		if config.ThinkingConfig.ThinkingLevel != tc.want {
			t.Errorf("effort %q: expected ThinkingLevel %q, got %q", tc.effort, tc.want, config.ThinkingConfig.ThinkingLevel)
		}
		if !config.ThinkingConfig.IncludeThoughts {
			t.Errorf("effort %q: expected IncludeThoughts true", tc.effort)
		}
	}
}

func TestToGenerateContentArgs_GroupsConsecutiveToolResults(t *testing.T) {
	req := &llm.Request{
		Model: "gemini-2.5-flash",
		Messages: message.MessageList{
			&message.User{
				Content: message.Content{&message.TextBlock{Text: "Fetch info"}},
			},
			&message.Assistant{
				Content: message.Content{
					&message.ToolCall{ID: "call_1", Name: "tool_1"},
					&message.ToolCall{ID: "call_2", Name: "tool_2"},
				},
			},
			&message.Tool{
				ToolCallID: "call_1",
				Name:       "tool_1",
				Content:    message.Content{&message.TextBlock{Text: "result 1"}},
			},
			&message.Tool{
				ToolCallID: "call_2",
				Name:       "tool_2",
				Content:    message.Content{&message.TextBlock{Text: "result 2"}},
			},
			&message.User{
				Content: message.Content{&message.TextBlock{Text: "Thank you"}},
			},
		},
	}

	contents, _, err := toGenerateContentArgs(req)
	if err != nil {
		t.Fatalf("toGenerateContentArgs failed: %v", err)
	}

	// Should produce 4 Content turns:
	// 0: user (Text)
	// 1: model (2 FunctionCalls)
	// 2: user (2 FunctionResponses grouped into single turn)
	// 3: user (Text)
	if len(contents) != 4 {
		t.Fatalf("expected 4 contents, got %d", len(contents))
	}

	toolTurn := contents[2]
	if toolTurn.Role != "user" {
		t.Errorf("expected role user, got %q", toolTurn.Role)
	}
	if len(toolTurn.Parts) != 2 {
		t.Fatalf("expected 2 parts in tool turn, got %d", len(toolTurn.Parts))
	}
	if toolTurn.Parts[0].FunctionResponse == nil || toolTurn.Parts[0].FunctionResponse.ID != "call_1" {
		t.Errorf("expected first part to be FunctionResponse for call_1, got %#v", toolTurn.Parts[0])
	}
	if toolTurn.Parts[1].FunctionResponse == nil || toolTurn.Parts[1].FunctionResponse.ID != "call_2" {
		t.Errorf("expected second part to be FunctionResponse for call_2, got %#v", toolTurn.Parts[1])
	}
}

func TestToGenerateContentArgs_DeferredToolsFailFast(t *testing.T) {
	// 1. Tool with DeferLoading: true
	reqDeferred := &llm.Request{
		Tools: []tool.Definition{
			{Name: "search_tool", DeferLoading: true},
		},
	}
	_, _, err := toGenerateContentArgs(reqDeferred)
	if err == nil {
		t.Errorf("expected error for deferred tool, got nil")
	}

	// 2. Message with ToolReferenceBlock
	reqRef := &llm.Request{
		Messages: []message.Message{
			message.NewUser(&message.ToolReferenceBlock{ToolName: "search_tool"}),
		},
	}
	_, _, err = toGenerateContentArgs(reqRef)
	if err == nil {
		t.Errorf("expected error for ToolReferenceBlock, got nil")
	}

	// 3. Message with nested ToolReferenceBlock in ServerToolResult
	reqNested := &llm.Request{
		Messages: []message.Message{
			&message.Assistant{
				Content: message.Content{
					&message.ServerToolResult{
						ToolCallID: "srv-1",
						Content: message.Content{
							&message.ToolReferenceBlock{ToolName: "search_tool"},
						},
					},
				},
			},
		},
	}
	_, _, err = toGenerateContentArgs(reqNested)
	if err == nil {
		t.Errorf("expected error for nested ToolReferenceBlock, got nil")
	}

	// 4. Message with ToolDefinitionBlock
	reqDef := &llm.Request{
		Messages: []message.Message{
			message.NewUser(&message.ToolDefinitionBlock{Name: "custom_tool"}),
		},
	}
	_, _, err = toGenerateContentArgs(reqDef)
	if err == nil {
		t.Errorf("expected error for ToolDefinitionBlock, got nil")
	}
}

func TestToGenaiTools_DeferredToolFailFast(t *testing.T) {
	_, err := toGenaiTools([]tool.Definition{{Name: "deferred_tool", DeferLoading: true}})
	if err == nil {
		t.Errorf("expected error for deferred tool in toGenaiTools, got nil")
	}
}

func TestToAssistantChunk_TrailingSignatureOnlyPartRoundTrip(t *testing.T) {
	sigBytes := []byte("sig-abc")

	c1, err := toAssistantChunk(&genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{
				Parts: []*genai.Part{{Text: "Hello"}},
			},
		}},
	})
	if err != nil {
		t.Fatalf("chunk 1 failed: %v", err)
	}

	c2, err := toAssistantChunk(&genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{
				Parts: []*genai.Part{{Text: "", ThoughtSignature: sigBytes}},
			},
			FinishReason: genai.FinishReasonStop,
		}},
	})
	if err != nil {
		t.Fatalf("chunk 2 failed: %v", err)
	}

	agg := message.NewAssistantAggregator()
	agg.Add(&c1)
	agg.Add(&c2)
	asst, err := agg.Build()
	if err != nil {
		t.Fatalf("Aggregator.Build failed: %v", err)
	}

	parts, err := toModelParts(asst.GetContent())
	if err != nil {
		t.Fatalf("toModelParts failed: %v", err)
	}
	if len(parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(parts))
	}
	if parts[0].Text != "Hello" || parts[0].Thought || !reflect.DeepEqual(parts[0].ThoughtSignature, sigBytes) {
		t.Errorf("expected Part{Text: \"Hello\", ThoughtSignature: %q}, got %+v", sigBytes, parts[0])
	}
}

func TestToGenerateContentArgs_WireModalityValidation(t *testing.T) {
	mediaBlocks := []struct {
		name     string
		block    message.Block
		empty    message.Block
		modality profile.Modality
	}{
		{
			name:     "image",
			block:    &message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
			empty:    &message.ImageBlock{MIMEType: "image/png"},
			modality: profile.ModalityImage,
		},
		{
			name:     "audio",
			block:    &message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/mp3"},
			empty:    &message.AudioBlock{MIMEType: "audio/mp3"},
			modality: profile.ModalityAudio,
		},
		{
			name:     "video",
			block:    &message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"},
			empty:    &message.VideoBlock{MIMEType: "video/mp4"},
			modality: profile.ModalityVideo,
		},
		{
			name:     "document",
			block:    &message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
			empty:    &message.DocumentBlock{MIMEType: "application/pdf"},
			modality: profile.ModalityPDF,
		},
	}

	for _, tc := range mediaBlocks {
		t.Run("system_rejects_"+tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-flash",
				Messages: message.MessageList{
					&message.System{Content: message.Content{
						&message.TextBlock{Text: "system prompt"},
						tc.block,
					}},
				},
			}
			_, _, err := toGenerateContentArgs(req)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for %s in system message, got %v", tc.name, err)
			}
		})

		if tc.modality == profile.ModalityImage || tc.modality == profile.ModalityAudio {
			t.Run("assistant_rejects_empty_"+tc.name, func(t *testing.T) {
				req := &llm.Request{
					Model: "gemini-2.5-flash",
					Messages: message.MessageList{
						&message.Assistant{Content: message.Content{
							&message.TextBlock{Text: "reply"},
							tc.empty,
						}},
					},
				}
				_, _, err := toGenerateContentArgs(req)
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality for empty %s in assistant message, got %v", tc.name, err)
				}
			})
		} else {
			t.Run("assistant_rejects_"+tc.name, func(t *testing.T) {
				req := &llm.Request{
					Model: "gemini-2.5-flash",
					Messages: message.MessageList{
						&message.Assistant{Content: message.Content{
							&message.TextBlock{Text: "reply"},
							tc.block,
						}},
					},
				}
				_, _, err := toGenerateContentArgs(req)
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality for %s in assistant message, got %v", tc.name, err)
				}
			})
		}

		t.Run("user_rejects_empty_"+tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-flash",
				Messages: message.MessageList{
					&message.User{Content: message.Content{
						&message.TextBlock{Text: "hello"},
						tc.empty,
					}},
				},
			}
			_, _, err := toGenerateContentArgs(req)
			if err == nil {
				t.Fatalf("expected error for empty %s block in user message, got nil", tc.name)
			}
		})

		t.Run("tool_rejects_empty_"+tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model: "gemini-2.5-flash",
				Messages: message.MessageList{
					&message.Tool{
						ToolCallID: "call_1",
						Name:       "my_tool",
						Content: message.Content{
							&message.TextBlock{Text: "ok"},
							tc.empty,
						},
					},
				},
			}
			_, _, err := toGenerateContentArgs(req)
			if err == nil {
				t.Fatalf("expected error for empty %s block in tool message, got nil", tc.name)
			}
		})
	}

	t.Run("system_rejects_unknown_block", func(t *testing.T) {
		req := &llm.Request{
			Messages: message.MessageList{
				&message.System{Content: message.Content{&message.ToolCall{ID: "c1", Name: "t1"}}},
			},
		}
		if _, _, err := toGenerateContentArgs(req); err == nil {
			t.Fatal("expected error for ToolCall block in system message")
		}
	})

	t.Run("tool_rejects_unknown_block", func(t *testing.T) {
		req := &llm.Request{
			Messages: message.MessageList{
				&message.Tool{
					ToolCallID: "call_1",
					Name:       "my_tool",
					Content:    message.Content{&message.ToolCall{ID: "c1", Name: "t1"}},
				},
			},
		}
		if _, _, err := toGenerateContentArgs(req); err == nil {
			t.Fatal("expected error for ToolCall block in tool message")
		}
	})

	t.Run("tool_supports_all_valid_modalities", func(t *testing.T) {
		req := &llm.Request{
			Model: "gemini-2.5-flash",
			Messages: message.MessageList{
				&message.Tool{
					ToolCallID: "call_1",
					Name:       "multi_tool",
					Content: message.Content{
						&message.TextBlock{Text: "done"},
						&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
						&message.AudioBlock{URL: "gs://bucket/a.mp3", MIMEType: "audio/mp3"},
						&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"},
						&message.DocumentBlock{URL: "gs://bucket/d.pdf", MIMEType: "application/pdf"},
					},
				},
			},
		}
		contents, _, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("unexpected error for multimodal tool message: %v", err)
		}
		if len(contents) != 1 || len(contents[0].Parts) != 1 || contents[0].Parts[0].FunctionResponse == nil {
			t.Fatalf("unexpected contents: %+v", contents)
		}
		if got := len(contents[0].Parts[0].FunctionResponse.Parts); got != 4 {
			t.Fatalf("expected 4 multimodal FunctionResponse parts, got %d", got)
		}
	})
}

func TestProfileValidation_StreamAndCreateCache(t *testing.T) {
	newOKProvider := func(t *testing.T, called *bool) *Provider {
		t.Helper()
		return newTestGenAIProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if called != nil {
				*called = true
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"name":"cachedContents/test-cache","candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`))
		})
	}

	t.Run("text_only_model_rejects_image_and_audio", func(t *testing.T) {
		var called bool
		p := newOKProvider(t, &called)

		for _, blk := range []message.Block{
			&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
			&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/mp3"},
		} {
			req := &llm.Request{
				Model:    "gemini-2.5-flash-preview-tts",
				Messages: message.MessageList{message.NewUser(blk)},
			}
			if _, err := p.Stream(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("Stream(%T): expected ErrUnsupportedModality, got %v", blk, err)
			}
			if _, err := p.CreateCache(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("CreateCache(%T): expected ErrUnsupportedModality, got %v", blk, err)
			}
		}
		if called {
			t.Fatal("expected HTTP transport not to be called on validation failure")
		}
	})

	t.Run("non_tool_model_rejects_tools", func(t *testing.T) {
		var called bool
		p := newOKProvider(t, &called)

		req := &llm.Request{
			Model:    "gemini-2.5-flash-preview-tts",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hello"})},
			Tools:    []tool.Definition{{Name: "weather", Description: "get weather"}},
		}
		if _, err := p.Stream(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("Stream: expected ErrUnsupportedCapability, got %v", err)
		}
		if _, err := p.CreateCache(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("CreateCache: expected ErrUnsupportedCapability, got %v", err)
		}
		if called {
			t.Fatal("expected HTTP transport not to be called on capability failure")
		}
	})

	t.Run("embedding_model_rejected_by_stream_and_cache", func(t *testing.T) {
		p := newOKProvider(t, nil)
		req := &llm.Request{
			Model:    "gemini-embedding-001",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hello"})},
		}
		if _, err := p.Stream(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("Stream: expected ErrUnsupportedCapability, got %v", err)
		}
		if _, err := p.CreateCache(context.Background(), req); !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("CreateCache: expected ErrUnsupportedCapability, got %v", err)
		}
	})

	t.Run("vision_only_gemma_allows_image_and_tools_but_rejects_audio_and_pdf", func(t *testing.T) {
		var called bool
		p := newOKProvider(t, &called)

		okReq := &llm.Request{
			Model: "gemma-4-26b-a4b-it",
			Messages: message.MessageList{
				message.NewUser(
					&message.TextBlock{Text: "describe"},
					&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
				),
			},
			Tools: []tool.Definition{{Name: "tag"}},
		}
		if _, err := p.Stream(context.Background(), okReq); err != nil {
			t.Fatalf("Stream with supported image+tools failed: %v", err)
		}

		for _, blk := range []message.Block{
			&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/mp3"},
			&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
		} {
			badReq := &llm.Request{
				Model:    "gemma-4-26b-a4b-it",
				Messages: message.MessageList{message.NewUser(blk)},
			}
			if _, err := p.Stream(context.Background(), badReq); !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("Stream(%T): expected ErrUnsupportedModality, got %v", blk, err)
			}
		}
	})

	t.Run("unknown_model_passes_through_wire_supported_modalities", func(t *testing.T) {
		var called bool
		p := newOKProvider(t, &called)

		req := &llm.Request{
			Model: "gemini-99-experimental",
			Messages: message.MessageList{
				message.NewUser(
					&message.TextBlock{Text: "analyze"},
					&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"},
					&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/mp3"},
					&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"},
					&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
				),
			},
			Tools: []tool.Definition{{Name: "lookup"}},
		}
		if _, err := p.Stream(context.Background(), req); err != nil {
			t.Fatalf("expected unknown model to pass through, got %v", err)
		}

		// Wire-level checks still apply for unknown models.
		badSystem := &llm.Request{
			Model: "gemini-99-experimental",
			Messages: message.MessageList{
				&message.System{Content: message.Content{&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"}}},
			},
		}
		if _, err := p.Stream(context.Background(), badSystem); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected wire ErrUnsupportedModality for unknown model system image, got %v", err)
		}
	})
}

func TestToGenerateContentArgs_CacheControlAndServiceTier(t *testing.T) {
	t.Run("value extensions", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-2.5-flash",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
			Extensions: map[string]llm.Extension{
				ContextCache{}.ExtensionID(): ContextCache{ID: "cachedContents/abc"},
				CacheControl{}.ExtensionID(): CacheControl{Mode: genai.RequestCacheControlModeOff},
				ServiceTier{}.ExtensionID():  ServiceTier{Tier: genai.ServiceTierFlex},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		if cfg.CachedContent != "cachedContents/abc" {
			t.Errorf("CachedContent = %q, want %q", cfg.CachedContent, "cachedContents/abc")
		}
		if cfg.CacheControl == nil || cfg.CacheControl.Mode != genai.RequestCacheControlModeOff {
			t.Errorf("CacheControl = %+v, want Mode=%q", cfg.CacheControl, genai.RequestCacheControlModeOff)
		}
		if cfg.ServiceTier != genai.ServiceTierFlex {
			t.Errorf("ServiceTier = %q, want %q", cfg.ServiceTier, genai.ServiceTierFlex)
		}
	})

	t.Run("pointer extensions", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-2.5-flash",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
			Extensions: map[string]llm.Extension{
				ContextCache{}.ExtensionID(): &ContextCache{ID: "cachedContents/ptr"},
				CacheControl{}.ExtensionID(): &CacheControl{Mode: genai.RequestCacheControlModeOff},
				ServiceTier{}.ExtensionID():  &ServiceTier{Tier: genai.ServiceTierPriority},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		if cfg.CachedContent != "cachedContents/ptr" {
			t.Errorf("CachedContent = %q, want %q", cfg.CachedContent, "cachedContents/ptr")
		}
		if cfg.CacheControl == nil || cfg.CacheControl.Mode != genai.RequestCacheControlModeOff {
			t.Errorf("CacheControl = %+v, want Mode=%q", cfg.CacheControl, genai.RequestCacheControlModeOff)
		}
		if cfg.ServiceTier != genai.ServiceTierPriority {
			t.Errorf("ServiceTier = %q, want %q", cfg.ServiceTier, genai.ServiceTierPriority)
		}
	})
}

func TestToAssistantChunk_FinishMessageAndServiceTier(t *testing.T) {
	resp := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content:       &genai.Content{Parts: []*genai.Part{{Text: "done"}}},
			FinishReason:  genai.FinishReasonStop,
			FinishMessage: "completed within policy",
		}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     10,
			CandidatesTokenCount: 5,
			TotalTokenCount:      15,
			ServiceTier:          genai.ServiceTierFlex,
		},
	}

	chunk, err := toAssistantChunk(resp)
	if err != nil {
		t.Fatalf("toAssistantChunk failed: %v", err)
	}
	if chunk.Metadata["finish_message"] != "completed within policy" {
		t.Errorf("finish_message = %v, want %q", chunk.Metadata["finish_message"], "completed within policy")
	}
	if chunk.Metadata["service_tier"] != string(genai.ServiceTierFlex) {
		t.Errorf("service_tier = %v, want %q", chunk.Metadata["service_tier"], genai.ServiceTierFlex)
	}
}

func TestToModelParts_StandaloneThoughtSignaturePreserved(t *testing.T) {
	sigBytes := []byte("standalone-sig")
	sig := encodeThoughtSignature(sigBytes)
	content := message.Content{
		&message.ThinkingBlock{Thinking: "", Extras: map[string]any{ThoughtSignatureKey: sig}},
	}

	parts, err := toModelParts(content)
	if err != nil {
		t.Fatalf("toModelParts failed: %v", err)
	}
	if len(parts) != 1 {
		t.Fatalf("expected 1 part preserving standalone thought signature, got %d", len(parts))
	}
	if !reflect.DeepEqual(parts[0].ThoughtSignature, sigBytes) {
		t.Errorf("ThoughtSignature = %q, want %q", parts[0].ThoughtSignature, sigBytes)
	}
}

func TestToGenerateContentArgs_ImageGeneration(t *testing.T) {
	t.Run("empty extension defaults to TEXT and IMAGE with nil ImageConfig", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-2.5-flash-image",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Draw a cat"})},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: ImageGeneration{},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		wantModalities := []string{"TEXT", "IMAGE"}
		if !reflect.DeepEqual(cfg.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, wantModalities)
		}
		if cfg.ImageConfig != nil {
			t.Errorf("ImageConfig = %+v, want nil", cfg.ImageConfig)
		}
	})

	t.Run("pointer extension with explicit IMAGE modality and ImageConfig", func(t *testing.T) {
		quality := int32(85)
		req := &llm.Request{
			Model:    "gemini-3.1-flash-image",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Draw a cat"})},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: &ImageGeneration{
					Modalities:               []profile.Modality{profile.ModalityImage},
					AspectRatio:              "16:9",
					ImageSize:                "2K",
					PersonGeneration:         "ALLOW_ADULT",
					OutputMIMEType:           "image/jpeg",
					OutputCompressionQuality: &quality,
				},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		wantModalities := []string{"IMAGE"}
		if !reflect.DeepEqual(cfg.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, wantModalities)
		}
		if cfg.ImageConfig == nil {
			t.Fatal("expected non-nil ImageConfig")
		}
		if cfg.ImageConfig.AspectRatio != "16:9" ||
			cfg.ImageConfig.ImageSize != "2K" ||
			cfg.ImageConfig.PersonGeneration != "ALLOW_ADULT" ||
			cfg.ImageConfig.OutputMIMEType != "image/jpeg" {
			t.Errorf("unexpected ImageConfig: %+v", cfg.ImageConfig)
		}
		if cfg.ImageConfig.OutputCompressionQuality == nil || *cfg.ImageConfig.OutputCompressionQuality != 85 {
			t.Errorf("OutputCompressionQuality = %v, want 85", cfg.ImageConfig.OutputCompressionQuality)
		}
		if cfg.ImageConfig.OutputCompressionQuality == &quality {
			t.Error("expected OutputCompressionQuality pointer to be copied, not aliased")
		}
	})

	t.Run("nil pointer extension is ignored", func(t *testing.T) {
		var nilExt *ImageGeneration
		req := &llm.Request{
			Model:    "gemini-2.5-flash-image",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: nilExt,
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		if len(cfg.ResponseModalities) != 0 || cfg.ImageConfig != nil {
			t.Errorf("expected nil pointer extension to be ignored, got modalities=%v imageConfig=%+v", cfg.ResponseModalities, cfg.ImageConfig)
		}
	})

	t.Run("text audio and custom modality uppercase fallback", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-2.5-flash",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: ImageGeneration{
					Modalities: []profile.Modality{
						profile.ModalityText,
						profile.ModalityAudio,
						profile.Modality(" video "),
					},
				},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		want := []string{"TEXT", "AUDIO", "VIDEO"}
		if !reflect.DeepEqual(cfg.ResponseModalities, want) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, want)
		}
	})
}

func TestResponseBlock_InlineDataAndFileData(t *testing.T) {
	sig := []byte("img-sig")
	encodedSig := encodeThoughtSignature(sig)
	pngBytes := []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

	t.Run("inline image clones data and preserves thought signature", func(t *testing.T) {
		src := []byte{1, 2, 3, 4}
		blk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{
				Data:     src,
				MIMEType: "image/jpeg",
			},
			ThoughtSignature: sig,
		})
		src[0] = 99

		img, ok := blk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", blk)
		}
		if img.MIMEType != "image/jpeg" {
			t.Errorf("MIMEType = %q, want %q", img.MIMEType, "image/jpeg")
		}
		if !reflect.DeepEqual(img.Data, []byte{1, 2, 3, 4}) {
			t.Errorf("Data = %v, want cloned [1 2 3 4]", img.Data)
		}
		if img.Extras[ThoughtSignatureKey] != encodedSig {
			t.Errorf("ThoughtSignature = %v, want %q", img.Extras[ThoughtSignatureKey], encodedSig)
		}
		if _, hasThought := img.Extras[ThoughtKey]; hasThought {
			t.Errorf("unexpected %q extra on non-thought image", ThoughtKey)
		}
	})

	t.Run("inline image detects missing MIME type", func(t *testing.T) {
		blk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{
				Data: pngBytes,
			},
		})
		img, ok := blk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", blk)
		}
		if img.MIMEType != "image/png" {
			t.Errorf("detected MIMEType = %q, want %q", img.MIMEType, "image/png")
		}
	})

	t.Run("inline interim thought image preserves ThoughtKey", func(t *testing.T) {
		blk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{
				Data:     pngBytes,
				MIMEType: "image/png",
			},
			Thought: true,
		})
		img, ok := blk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", blk)
		}
		if got, _ := img.Extras[ThoughtKey].(bool); !got {
			t.Errorf("expected Extras[%q] == true, got %#v", ThoughtKey, img.Extras)
		}
	})

	t.Run("inline audio video and document fallback", func(t *testing.T) {
		audioBlk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{Data: []byte("aud"), MIMEType: "audio/mpeg"},
		})
		if a, ok := audioBlk.(*message.AudioBlock); !ok || a.MIMEType != "audio/mpeg" {
			t.Fatalf("expected *message.AudioBlock, got %#v", audioBlk)
		}

		videoBlk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{Data: []byte("vid"), MIMEType: "video/mp4"},
		})
		if v, ok := videoBlk.(*message.VideoBlock); !ok || v.MIMEType != "video/mp4" {
			t.Fatalf("expected *message.VideoBlock, got %#v", videoBlk)
		}

		docBlk := responseBlock(&genai.Part{
			InlineData: &genai.Blob{Data: []byte("%PDF-1.4"), MIMEType: "application/pdf"},
		})
		if d, ok := docBlk.(*message.DocumentBlock); !ok || d.MIMEType != "application/pdf" {
			t.Fatalf("expected *message.DocumentBlock, got %#v", docBlk)
		}
	})

	t.Run("file data maps by MIME and preserves thought metadata", func(t *testing.T) {
		imgBlk := responseBlock(&genai.Part{
			FileData: &genai.FileData{
				FileURI:  "https://example.com/gen.webp",
				MIMEType: "image/webp",
			},
			Thought:          true,
			ThoughtSignature: sig,
		})
		img, ok := imgBlk.(*message.ImageBlock)
		if !ok {
			t.Fatalf("expected *message.ImageBlock, got %T", imgBlk)
		}
		if img.URL != "https://example.com/gen.webp" || img.MIMEType != "image/webp" {
			t.Errorf("unexpected FileData ImageBlock: %+v", img)
		}
		if img.Extras[ThoughtKey] != true || img.Extras[ThoughtSignatureKey] != encodedSig {
			t.Errorf("unexpected Extras: %#v", img.Extras)
		}

		audioBlk := responseBlock(&genai.Part{
			FileData: &genai.FileData{FileURI: "gs://b/a.ogg", MIMEType: "audio/ogg"},
		})
		if _, ok := audioBlk.(*message.AudioBlock); !ok {
			t.Fatalf("expected *message.AudioBlock, got %T", audioBlk)
		}

		videoBlk := responseBlock(&genai.Part{
			FileData: &genai.FileData{FileURI: "gs://b/v.webm", MIMEType: "video/webm"},
		})
		if _, ok := videoBlk.(*message.VideoBlock); !ok {
			t.Fatalf("expected *message.VideoBlock, got %T", videoBlk)
		}

		docBlk := responseBlock(&genai.Part{
			FileData: &genai.FileData{FileURI: "gs://b/doc", MIMEType: ""},
		})
		if _, ok := docBlk.(*message.DocumentBlock); !ok {
			t.Fatalf("expected *message.DocumentBlock, got %T", docBlk)
		}
	})

	t.Run("toAssistantChunk streams text and image blocks into Assistant.Images", func(t *testing.T) {
		resp := &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{Text: "Here is your image:"},
						{
							InlineData:       &genai.Blob{Data: pngBytes, MIMEType: "image/png"},
							ThoughtSignature: sig,
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			}},
		}

		chunk, err := toAssistantChunk(resp)
		if err != nil {
			t.Fatalf("toAssistantChunk failed: %v", err)
		}
		agg := message.NewAssistantAggregator()
		agg.Add(&chunk)
		asst, err := agg.Build()
		if err != nil {
			t.Fatalf("Build failed: %v", err)
		}
		imgs := asst.Images()
		if len(imgs) != 1 {
			t.Fatalf("expected 1 image from Assistant.Images(), got %d", len(imgs))
		}
		if !reflect.DeepEqual(imgs[0].Data, pngBytes) || imgs[0].MIMEType != "image/png" {
			t.Errorf("unexpected image block: %+v", imgs[0])
		}
		if imgs[0].Extras[ThoughtSignatureKey] != encodedSig {
			t.Errorf("expected ThoughtSignature preserved, got %#v", imgs[0].Extras)
		}
	})
}

func TestToModelParts_ImageReplay(t *testing.T) {
	sigBytes := []byte("replay-sig")
	encodedSig := encodeThoughtSignature(sigBytes)

	t.Run("replays inline, url, and thought images", func(t *testing.T) {
		content := message.Content{
			&message.ImageBlock{
				Data:     []byte("interim-img"),
				MIMEType: "image/png",
				Extras: map[string]any{
					ThoughtKey:          true,
					ThoughtSignatureKey: encodedSig,
				},
			},
			&message.ImageBlock{
				Data:     []byte("final-img"),
				MIMEType: "image/png",
				Extras: map[string]any{
					ThoughtSignatureKey: encodedSig,
				},
			},
			&message.ImageBlock{
				URL:      "gs://bucket/edited.png",
				MIMEType: "image/png",
			},
		}

		parts, err := toModelPartsForModel("gemini-3.1-flash-image", content)
		if err != nil {
			t.Fatalf("toModelPartsForModel failed: %v", err)
		}
		if len(parts) != 3 {
			t.Fatalf("expected 3 parts, got %d", len(parts))
		}

		if !parts[0].Thought || parts[0].InlineData == nil || string(parts[0].InlineData.Data) != "interim-img" {
			t.Errorf("parts[0] mismatch: %+v", parts[0])
		}
		if !reflect.DeepEqual(parts[0].ThoughtSignature, sigBytes) {
			t.Errorf("parts[0] ThoughtSignature = %v, want %v", parts[0].ThoughtSignature, sigBytes)
		}

		if parts[1].Thought || parts[1].InlineData == nil || string(parts[1].InlineData.Data) != "final-img" {
			t.Errorf("parts[1] mismatch: %+v", parts[1])
		}
		if !reflect.DeepEqual(parts[1].ThoughtSignature, sigBytes) {
			t.Errorf("parts[1] ThoughtSignature = %v, want %v", parts[1].ThoughtSignature, sigBytes)
		}

		if parts[2].Thought || parts[2].FileData == nil || parts[2].FileData.FileURI != "gs://bucket/edited.png" {
			t.Errorf("parts[2] mismatch: %+v", parts[2])
		}
	})

	t.Run("attaches pendingSig to non-thought image without signature", func(t *testing.T) {
		content := message.Content{
			&message.ThinkingBlock{
				Thinking: "",
				Extras:   map[string]any{ThoughtSignatureKey: encodedSig},
			},
			&message.ImageBlock{
				Data:     []byte("interim"),
				MIMEType: "image/png",
				Extras:   map[string]any{ThoughtKey: true},
			},
			&message.ImageBlock{
				Data:     []byte("final"),
				MIMEType: "image/png",
			},
		}

		parts, err := toModelPartsForModel("gemini-3.1-flash-image", content)
		if err != nil {
			t.Fatalf("toModelPartsForModel failed: %v", err)
		}
		if len(parts) != 2 {
			t.Fatalf("expected 2 parts, got %d", len(parts))
		}
		if len(parts[0].ThoughtSignature) != 0 {
			t.Errorf("thought image should not consume pendingSig, got %v", parts[0].ThoughtSignature)
		}
		if !reflect.DeepEqual(parts[1].ThoughtSignature, sigBytes) {
			t.Errorf("non-thought image should receive pendingSig %v, got %v", sigBytes, parts[1].ThoughtSignature)
		}
	})

	t.Run("rejects nil and empty assistant image blocks with ErrUnsupportedModality", func(t *testing.T) {
		var nilImg *message.ImageBlock
		if _, err := toModelPartsForModel("gemini-2.5-flash-image", message.Content{nilImg}); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for nil ImageBlock, got %v", err)
		}
		if _, err := toModelPartsForModel("gemini-2.5-flash-image", message.Content{&message.ImageBlock{MIMEType: "image/png"}}); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for empty ImageBlock, got %v", err)
		}
	})

	t.Run("rejects invalid thought signature on image block", func(t *testing.T) {
		_, err := toModelPartsForModel("gemini-3.1-flash-image", message.Content{
			&message.ImageBlock{
				Data:     []byte("img"),
				MIMEType: "image/png",
				Extras:   map[string]any{ThoughtSignatureKey: "!!!not-base64!!!"},
			},
		})
		if err == nil {
			t.Fatal("expected error for invalid base64 thought signature")
		}
	})
}

func TestToGenerateContentArgs_AudioGeneration(t *testing.T) {
	t.Run("empty value extension defaults to AUDIO with nil SpeechConfig", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-3.1-flash-tts-preview",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Hello world"})},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		wantModalities := []string{"AUDIO"}
		if !reflect.DeepEqual(cfg.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, wantModalities)
		}
		if cfg.SpeechConfig != nil {
			t.Errorf("SpeechConfig = %+v, want nil", cfg.SpeechConfig)
		}
	})

	t.Run("pointer extension with explicit TEXT and AUDIO for Lyria and single Voice", func(t *testing.T) {
		req := &llm.Request{
			Model:    "lyria-3-clip-preview",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Upbeat synthwave track"})},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: &AudioGeneration{
					Modalities:        []profile.Modality{profile.ModalityText, profile.ModalityAudio},
					Voice:             "Kore",
					LanguageCode:      "en-US",
					TextNormalization: genai.TextNormalizationEnabled,
				},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		wantModalities := []string{"TEXT", "AUDIO"}
		if !reflect.DeepEqual(cfg.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, wantModalities)
		}
		if cfg.SpeechConfig == nil {
			t.Fatal("expected non-nil SpeechConfig")
		}
		if cfg.SpeechConfig.LanguageCode != "en-US" {
			t.Errorf("LanguageCode = %q, want %q", cfg.SpeechConfig.LanguageCode, "en-US")
		}
		if cfg.SpeechConfig.TextNormalization != genai.TextNormalizationEnabled {
			t.Errorf("TextNormalization = %q, want %q", cfg.SpeechConfig.TextNormalization, genai.TextNormalizationEnabled)
		}
		if cfg.SpeechConfig.VoiceConfig == nil || cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig == nil {
			t.Fatalf("expected VoiceConfig.PrebuiltVoiceConfig, got %+v", cfg.SpeechConfig.VoiceConfig)
		}
		if cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Kore" {
			t.Errorf("VoiceName = %q, want %q", cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName, "Kore")
		}
		if cfg.SpeechConfig.MultiSpeakerVoiceConfig != nil {
			t.Errorf("expected nil MultiSpeakerVoiceConfig, got %+v", cfg.SpeechConfig.MultiSpeakerVoiceConfig)
		}
	})

	t.Run("MultiSpeaker configures SpeakerVoiceConfigs and takes precedence over Voice", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-3.1-flash-tts-preview",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Joe: Hi!\nJane: Hello!"})},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: AudioGeneration{
					Voice: "Ignored",
					MultiSpeaker: []SpeakerVoice{
						{Speaker: "Joe", Voice: "Puck"},
						{Speaker: "Jane", Voice: "Zephyr"},
					},
					LanguageCode:      "en-GB",
					TextNormalization: genai.TextNormalizationDisabled,
				},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		if cfg.SpeechConfig == nil || cfg.SpeechConfig.MultiSpeakerVoiceConfig == nil {
			t.Fatalf("expected MultiSpeakerVoiceConfig, got %+v", cfg.SpeechConfig)
		}
		if cfg.SpeechConfig.VoiceConfig != nil {
			t.Errorf("expected VoiceConfig to be nil when MultiSpeaker is set, got %+v", cfg.SpeechConfig.VoiceConfig)
		}
		gotSpeakers := cfg.SpeechConfig.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs
		if len(gotSpeakers) != 2 {
			t.Fatalf("expected 2 SpeakerVoiceConfigs, got %d", len(gotSpeakers))
		}
		if gotSpeakers[0].Speaker != "Joe" || gotSpeakers[0].VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Puck" {
			t.Errorf("speaker[0] = %+v, want Joe/Puck", gotSpeakers[0])
		}
		if gotSpeakers[1].Speaker != "Jane" || gotSpeakers[1].VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Zephyr" {
			t.Errorf("speaker[1] = %+v, want Jane/Zephyr", gotSpeakers[1])
		}
		if cfg.SpeechConfig.LanguageCode != "en-GB" || cfg.SpeechConfig.TextNormalization != genai.TextNormalizationDisabled {
			t.Errorf("unexpected SpeechConfig metadata: %+v", cfg.SpeechConfig)
		}
	})

	t.Run("nil pointer extension is ignored", func(t *testing.T) {
		var nilExt *AudioGeneration
		req := &llm.Request{
			Model:    "gemini-3.1-flash-tts-preview",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "hi"})},
			Extensions: map[string]llm.Extension{
				AudioGenerationExtensionID: nilExt,
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		if len(cfg.ResponseModalities) != 0 || cfg.SpeechConfig != nil {
			t.Errorf("expected nil pointer extension to be ignored, got modalities=%v speechConfig=%+v", cfg.ResponseModalities, cfg.SpeechConfig)
		}
	})

	t.Run("combines ImageGeneration and AudioGeneration without clobbering or duplicating modalities", func(t *testing.T) {
		req := &llm.Request{
			Model:    "gemini-2.5-flash",
			Messages: message.MessageList{message.NewUser(&message.TextBlock{Text: "Draw and narrate"})},
			Extensions: map[string]llm.Extension{
				ImageGenerationExtensionID: ImageGeneration{
					Modalities: []profile.Modality{profile.ModalityText, profile.ModalityImage},
				},
				AudioGenerationExtensionID: AudioGeneration{
					Modalities: []profile.Modality{profile.ModalityText, profile.ModalityAudio},
					Voice:      "Kore",
				},
			},
		}

		_, cfg, err := toGenerateContentArgs(req)
		if err != nil {
			t.Fatalf("toGenerateContentArgs failed: %v", err)
		}
		wantModalities := []string{"TEXT", "IMAGE", "AUDIO"}
		if !reflect.DeepEqual(cfg.ResponseModalities, wantModalities) {
			t.Errorf("ResponseModalities = %v, want %v", cfg.ResponseModalities, wantModalities)
		}
		if cfg.SpeechConfig == nil || cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Kore" {
			t.Errorf("expected SpeechConfig with Voice Kore, got %+v", cfg.SpeechConfig)
		}
	})
}

func TestToModelParts_AudioReplay(t *testing.T) {
	sigBytes := []byte("audio-replay-sig")
	encodedSig := encodeThoughtSignature(sigBytes)

	t.Run("replays inline, url, and thought audio", func(t *testing.T) {
		content := message.Content{
			&message.AudioBlock{
				Data:     []byte("interim-audio"),
				MIMEType: "audio/mpeg",
				Extras: map[string]any{
					ThoughtKey:          true,
					ThoughtSignatureKey: encodedSig,
				},
			},
			&message.AudioBlock{
				Data:     []byte("final-audio"),
				MIMEType: "audio/mpeg",
				Extras: map[string]any{
					ThoughtSignatureKey: encodedSig,
				},
			},
			&message.AudioBlock{
				URL:      "gs://bucket/song.mp3",
				MIMEType: "audio/mpeg",
			},
		}

		parts, err := toModelPartsForModel("lyria-3-clip-preview", content)
		if err != nil {
			t.Fatalf("toModelPartsForModel failed: %v", err)
		}
		if len(parts) != 3 {
			t.Fatalf("expected 3 parts, got %d", len(parts))
		}

		if !parts[0].Thought || parts[0].InlineData == nil || string(parts[0].InlineData.Data) != "interim-audio" || parts[0].InlineData.MIMEType != "audio/mpeg" {
			t.Errorf("parts[0] mismatch: %+v", parts[0])
		}
		if !reflect.DeepEqual(parts[0].ThoughtSignature, sigBytes) {
			t.Errorf("parts[0] ThoughtSignature = %v, want %v", parts[0].ThoughtSignature, sigBytes)
		}

		if parts[1].Thought || parts[1].InlineData == nil || string(parts[1].InlineData.Data) != "final-audio" {
			t.Errorf("parts[1] mismatch: %+v", parts[1])
		}
		if !reflect.DeepEqual(parts[1].ThoughtSignature, sigBytes) {
			t.Errorf("parts[1] ThoughtSignature = %v, want %v", parts[1].ThoughtSignature, sigBytes)
		}

		if parts[2].Thought || parts[2].FileData == nil || parts[2].FileData.FileURI != "gs://bucket/song.mp3" || parts[2].FileData.MIMEType != "audio/mpeg" {
			t.Errorf("parts[2] mismatch: %+v", parts[2])
		}
	})

	t.Run("attaches pendingSig to non-thought audio without signature", func(t *testing.T) {
		content := message.Content{
			&message.ThinkingBlock{
				Thinking: "",
				Extras:   map[string]any{ThoughtSignatureKey: encodedSig},
			},
			&message.AudioBlock{
				Data:     []byte("interim"),
				MIMEType: "audio/pcm",
				Extras:   map[string]any{ThoughtKey: true},
			},
			&message.AudioBlock{
				Data:     []byte("final"),
				MIMEType: "audio/pcm",
			},
		}

		parts, err := toModelPartsForModel("gemini-3.1-flash-tts-preview", content)
		if err != nil {
			t.Fatalf("toModelPartsForModel failed: %v", err)
		}
		if len(parts) != 2 {
			t.Fatalf("expected 2 parts, got %d", len(parts))
		}
		if len(parts[0].ThoughtSignature) != 0 {
			t.Errorf("thought audio should not consume pendingSig, got %v", parts[0].ThoughtSignature)
		}
		if !reflect.DeepEqual(parts[1].ThoughtSignature, sigBytes) {
			t.Errorf("non-thought audio should receive pendingSig %v, got %v", sigBytes, parts[1].ThoughtSignature)
		}
	})

	t.Run("rejects nil and empty assistant audio blocks with ErrUnsupportedModality", func(t *testing.T) {
		var nilAud *message.AudioBlock
		if _, err := toModelPartsForModel("lyria-3-clip-preview", message.Content{nilAud}); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for nil AudioBlock, got %v", err)
		}
		if _, err := toModelPartsForModel("lyria-3-clip-preview", message.Content{&message.AudioBlock{MIMEType: "audio/mpeg"}}); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for empty AudioBlock, got %v", err)
		}
	})

	t.Run("rejects invalid thought signature on audio block", func(t *testing.T) {
		_, err := toModelPartsForModel("lyria-3-clip-preview", message.Content{
			&message.AudioBlock{
				Data:     []byte("aud"),
				MIMEType: "audio/mpeg",
				Extras:   map[string]any{ThoughtSignatureKey: "!!!not-base64!!!"},
			},
		})
		if err == nil {
			t.Fatal("expected error for invalid base64 thought signature")
		}
	})
}

func TestToGenerateContentArgsOmitsMaxOutputTokensForImageModels(t *testing.T) {
	tests := []struct {
		model string
		want  int32
	}{
		{model: "gemini-2.5-flash", want: 256},
		{model: "lyria-3-clip-preview", want: 256},
		{model: "gemini-2.5-flash-image"},
		{model: "gemini-3-pro-image"},
		{model: "gemini-3.1-flash-lite-image"},
		{model: "gemini-nano-banana-3"},
		{model: "gemini-nano-banana-2.1"},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			_, config, err := toGenerateContentArgs(&llm.Request{
				Model:     tt.model,
				MaxTokens: 256,
				Messages:  []message.Message{message.NewUserText("hi")},
			})
			if err != nil {
				t.Fatal(err)
			}
			if config.MaxOutputTokens != tt.want {
				t.Errorf("MaxOutputTokens = %d, want %d", config.MaxOutputTokens, tt.want)
			}
		})
	}
}
