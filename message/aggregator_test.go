package message

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestAggregatorMergesTextAndShiftsCitationByPrefixBytes(t *testing.T) {
	prefix := &TextBlock{
		Text:        "café",
		Annotations: Annotations{&Citation{URL: "first"}},
	}
	coffeeCitation := &Citation{
		URL: "coffee",
		Span: &CitationSpan{
			StartByte: len(" "),
			EndByte:   len(" ☕"),
		},
	}
	suffix := &TextBlock{
		Text:        " ☕",
		Annotations: Annotations{coffeeCitation},
	}

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: Content{prefix}})
	agg.Add(&AssistantChunk{Content: Content{suffix}})
	answer := builtAssistant(t, agg)

	if got := len(answer.Content); got != 1 {
		t.Fatalf("merged block count = %d, want 1", got)
	}
	merged := textBlockAt(t, answer.Content, 0)
	if merged.Text != "café ☕" {
		t.Errorf("merged text = %q, want %q", merged.Text, "café ☕")
	}
	if got := len(merged.Annotations); got != 2 {
		t.Fatalf("merged annotation count = %d, want 2", got)
	}

	first := citationAt(t, merged.Annotations, 0)
	if first.URL != "first" {
		t.Errorf("first citation URL = %q, want first", first.URL)
	}
	if first.Span != nil {
		t.Errorf("first citation acquired a span: %+v", first.Span)
	}

	coffee := citationAt(t, merged.Annotations, 1)
	if coffee.URL != "coffee" {
		t.Errorf("second citation URL = %q, want coffee", coffee.URL)
	}
	checkCitationSpan(t, coffee.Span, CitationSpan{
		StartByte: len("café "),
		EndByte:   len("café ☕"),
	})
}

func TestAggregatorMergeDoesNotModifyOrRetainIncomingCitation(t *testing.T) {
	originalSpan := CitationSpan{StartByte: 0, EndByte: len("second")}
	citation := &Citation{URL: "source", Span: &originalSpan}
	fragment := &TextBlock{Text: "second", Annotations: Annotations{citation}}

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: Content{&TextBlock{Text: "first "}}})
	agg.Add(&AssistantChunk{Content: Content{fragment}})

	checkCitationSpan(t, citation.Span, CitationSpan{StartByte: 0, EndByte: len("second")})
	citation.URL = "changed after Add"

	answer := builtAssistant(t, agg)
	merged := textBlockAt(t, answer.Content, 0)
	stored := citationAt(t, merged.Annotations, 0)
	if stored.URL != "source" {
		t.Errorf("mutating the input changed the stored citation URL to %q", stored.URL)
	}
}

func TestAggregatorBuildReturnsIndependentCitationSpans(t *testing.T) {
	citation := &Citation{
		URL:  "source",
		Span: &CitationSpan{StartByte: 0, EndByte: len("answer")},
	}
	text := &TextBlock{Text: "answer", Annotations: Annotations{citation}}
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: Content{text}})

	firstAnswer := builtAssistant(t, agg)
	firstText := textBlockAt(t, firstAnswer.Content, 0)
	firstCitation := citationAt(t, firstText.Annotations, 0)
	if firstCitation.Span == nil {
		t.Fatal("the first build lost the citation span")
	}
	firstCitation.Span.EndByte = 0

	secondAnswer := builtAssistant(t, agg)
	secondText := textBlockAt(t, secondAnswer.Content, 0)
	secondCitation := citationAt(t, secondText.Annotations, 0)
	checkCitationSpan(t, secondCitation.Span, CitationSpan{StartByte: 0, EndByte: len("answer")})
}

func TestAggregatorAppliesLateAnnotationToEarlierText(t *testing.T) {
	const answerBlock = 1
	const laterBlock = 3
	content := Content{
		&ThinkingBlock{Thinking: "first"},
		&TextBlock{Text: "an"},
		&TextBlock{Text: "swer"},
		&ThinkingBlock{Thinking: "second"},
		&TextBlock{Text: "later"},
	}
	citation := &Citation{
		URL: "source",
		Span: &CitationSpan{
			StartByte: len("an"),
			EndByte:   len("answer"),
		},
	}
	update := &TextAnnotationChunk{
		BlockIndex:  answerBlock,
		Annotations: Annotations{citation},
	}

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: content})
	agg.Add(&AssistantChunk{Content: Content{update}, Done: true})
	answer := builtAssistant(t, agg)

	if !answer.Done {
		t.Error("the terminal annotation update did not mark the answer done")
	}
	if got := len(answer.Content); got != 4 {
		t.Fatalf("expected four assembled blocks and no update block, got %d", got)
	}

	earlier := textBlockAt(t, answer.Content, answerBlock)
	if earlier.Text != "answer" {
		t.Errorf("earlier block text = %q, want answer", earlier.Text)
	}
	if got := len(earlier.Annotations); got != 1 {
		t.Fatalf("earlier block has %d annotations, want 1", got)
	}
	attached := citationAt(t, earlier.Annotations, 0)
	if attached.URL != "source" {
		t.Errorf("late citation URL = %q, want source", attached.URL)
	}
	checkCitationSpan(t, attached.Span, CitationSpan{
		StartByte: len("an"),
		EndByte:   len("answer"),
	})

	later := textBlockAt(t, answer.Content, laterBlock)
	if later.Text != "later" {
		t.Errorf("later block text = %q, want later", later.Text)
	}
	if got := len(later.Annotations); got != 0 {
		t.Errorf("late update also annotated the later block: %v", later.Annotations)
	}
}

func TestAggregatorCopiesLateCitationOnAdd(t *testing.T) {
	citation := &Citation{URL: "original"}
	update := &TextAnnotationChunk{
		BlockIndex:  0,
		Annotations: Annotations{citation},
	}

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: Content{&TextBlock{Text: "answer"}}})
	agg.Add(&AssistantChunk{Content: Content{update}})
	citation.URL = "changed after Add"

	answer := builtAssistant(t, agg)
	text := textBlockAt(t, answer.Content, 0)
	stored := citationAt(t, text.Annotations, 0)
	if stored.URL != "original" {
		t.Errorf("mutating the late update changed the stored citation URL to %q", stored.URL)
	}
}

func TestAggregatorRejectsInvalidAnnotationTarget(t *testing.T) {
	cases := []struct {
		name  string
		index int
	}{
		{name: "negative index", index: -1},
		{name: "thinking block", index: 1},
		{name: "past the end", index: 2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			update := &TextAnnotationChunk{
				BlockIndex:  tc.index,
				Annotations: Annotations{&Citation{URL: "source"}},
			}
			blocks := Content{
				&TextBlock{Text: "answer"},
				&ThinkingBlock{Thinking: "thought"},
				update,
			}

			agg := NewAssistantAggregator()
			agg.Add(&AssistantChunk{Content: blocks})
			_, err := agg.Build()

			if err == nil {
				t.Errorf("Build accepted invalid annotation target %d", tc.index)
			}
		})
	}
}

func builtAssistant(t *testing.T, agg *AssistantAggregator) *Assistant {
	t.Helper()
	answer, err := agg.Build()
	if err != nil {
		t.Fatalf("build assistant: %v", err)
	}
	return answer
}

func textBlockAt(t *testing.T, content Content, index int) *TextBlock {
	t.Helper()
	if index < 0 || index >= len(content) {
		t.Fatalf("no block at index %d in content of length %d", index, len(content))
	}
	text, ok := content[index].(*TextBlock)
	if !ok || text == nil {
		t.Fatalf("block %d = %#v, want a text block", index, content[index])
	}
	return text
}

func citationAt(t *testing.T, annotations Annotations, index int) *Citation {
	t.Helper()
	if index < 0 || index >= len(annotations) {
		t.Fatalf("no citation at index %d in %d annotations", index, len(annotations))
	}
	citation, ok := annotations[index].(*Citation)
	if !ok || citation == nil {
		t.Fatalf("annotation %d = %#v, want a citation", index, annotations[index])
	}
	return citation
}

func checkCitationSpan(t *testing.T, got *CitationSpan, want CitationSpan) {
	t.Helper()
	if got == nil {
		t.Fatalf("missing citation span, want %+v", want)
	}
	if *got != want {
		t.Errorf("citation span = %+v, want %+v", *got, want)
	}
}

// TestAggregatorSharedPointerIsolation verifies that two independent
// AssistantAggregators accumulating the same stream of chunks do NOT
// corrupt each other's state via shared *TextBlock / *ThinkingBlock
// pointers.
//
// Before the fix, both aggregators appended the *incoming* pointer
// directly into a.blocks.  The second aggregator's upsert would then
// call `last.(*TextBlock).Text += incoming.Text` where `last` was the
// SAME pointer that the first aggregator had already mutated, producing
// doubled text in the final built message (e.g. "Hello! How How can
// can I I help help...").
func TestAggregatorSharedPointerIsolation(t *testing.T) {
	// Simulate three streaming text chunks (as a provider would emit).
	chunks := []AssistantChunk{
		{Content: []Block{&TextBlock{Text: "Hello!"}}},
		{Content: []Block{&TextBlock{Text: " How"}}},
		{Content: []Block{&TextBlock{Text: " are you?"}}},
	}

	// Two separate aggregators that both process the same chunk stream,
	// mimicking the telemetry middleware aggregator and the Invoke aggregator.
	agg1 := NewAssistantAggregator()
	agg2 := NewAssistantAggregator()

	for i := range chunks {
		agg1.Add(&chunks[i])
		agg2.Add(&chunks[i])
	}

	msg1, err := agg1.Build()
	if err != nil {
		t.Fatalf("agg1.Build: %v", err)
	}
	msg2, err := agg2.Build()
	if err != nil {
		t.Fatalf("agg2.Build: %v", err)
	}

	want := "Hello! How are you?"

	got1 := extractText(msg1.Content)
	got2 := extractText(msg2.Content)

	if got1 != want {
		t.Errorf("agg1: got %q, want %q", got1, want)
	}
	if got2 != want {
		t.Errorf("agg2: got %q, want %q", got2, want)
	}
}

// TestAggregatorTextAccumulation verifies that a single aggregator
// correctly concatenates text chunks into one TextBlock.
func TestAggregatorTextAccumulation(t *testing.T) {
	chunks := []AssistantChunk{
		{Content: []Block{&TextBlock{Text: "foo"}}},
		{Content: []Block{&TextBlock{Text: "bar"}}},
		{Content: []Block{&TextBlock{Text: "baz"}}},
	}
	agg := NewAssistantAggregator()
	for i := range chunks {
		agg.Add(&chunks[i])
	}
	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	got := extractText(msg.Content)
	if want := "foobarbaz"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	// Should be collapsed into a single TextBlock.
	if len(msg.Content) != 1 {
		t.Errorf("expected 1 content block, got %d", len(msg.Content))
	}
}

// TestAggregatorThinkingSharedPointerIsolation is the thinking-block
// equivalent of TestAggregatorSharedPointerIsolation.
func TestAggregatorThinkingSharedPointerIsolation(t *testing.T) {
	chunks := []AssistantChunk{
		{Content: []Block{&ThinkingBlock{Thinking: "think1"}}},
		{Content: []Block{&ThinkingBlock{Thinking: "think2"}}},
	}

	agg1 := NewAssistantAggregator()
	agg2 := NewAssistantAggregator()
	for i := range chunks {
		agg1.Add(&chunks[i])
		agg2.Add(&chunks[i])
	}

	msg1, _ := agg1.Build()
	msg2, _ := agg2.Build()

	want := "think1think2"
	got1 := extractThinking(msg1.Content)
	got2 := extractThinking(msg2.Content)

	if got1 != want {
		t.Errorf("agg1: got %q, want %q", got1, want)
	}
	if got2 != want {
		t.Errorf("agg2: got %q, want %q", got2, want)
	}
}

func extractText(blocks []Block) string {
	var s string
	for _, b := range blocks {
		if tb, ok := b.(*TextBlock); ok {
			s += tb.Text
		}
	}
	return s
}

func extractThinking(blocks []Block) string {
	var s string
	for _, b := range blocks {
		if tb, ok := b.(*ThinkingBlock); ok {
			s += tb.Thinking
		}
	}
	return s
}

func TestAggregatorCumulativeMetrics(t *testing.T) {
	chunks := []AssistantChunk{
		{
			Content: []Block{&TextBlock{Text: "foo"}},
			Metrics: &TokenMetrics{
				TotalTokens: 10,
				Tokens: TokenDetails{
					Input:  8,
					Output: 2,
				},
			},
		},
		{
			Content: []Block{&TextBlock{Text: "bar"}},
			Metrics: &TokenMetrics{
				TotalTokens: 11,
				Tokens: TokenDetails{
					Input:  8,
					Output: 3,
				},
			},
		},
	}

	agg := NewAssistantAggregator()
	for i := range chunks {
		agg.Add(&chunks[i])
	}

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	if msg.Metrics == nil {
		t.Fatal("expected metrics to be set")
	}

	if msg.Metrics.TotalTokens != 11 {
		t.Errorf("expected TotalTokens 11 (latest cumulative value), got %d (likely summed incorrectly)", msg.Metrics.TotalTokens)
	}
	if msg.Metrics.Tokens.Input != 8 {
		t.Errorf("expected Input tokens 8, got %d", msg.Metrics.Tokens.Input)
	}
	if msg.Metrics.Tokens.Output != 3 {
		t.Errorf("expected Output tokens 3, got %d", msg.Metrics.Tokens.Output)
	}
}

func TestAggregatorMetadata(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Metadata: map[string]any{
			"openai.response_id": "resp_123",
		},
	})
	agg.Add(&AssistantChunk{
		Content: []Block{&TextBlock{Text: "Hello"}},
		Metadata: map[string]any{
			"custom_key": "custom_val",
		},
	})

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	meta := msg.GetMetadata()
	if meta == nil {
		t.Fatal("expected metadata to be populated")
	}
	if meta["openai.response_id"] != "resp_123" {
		t.Errorf("expected openai.response_id 'resp_123', got %v", meta["openai.response_id"])
	}
	if meta["custom_key"] != "custom_val" {
		t.Errorf("expected custom_key 'custom_val', got %v", meta["custom_key"])
	}
}

func TestAggregatorExtrasPreservation(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: []Block{
			&ThinkingBlock{
				Thinking: "Step 1: thinking...",
				Extras: map[string]any{
					"openai.reasoning_id": "rs_1",
				},
			},
		},
	})
	agg.Add(&AssistantChunk{
		Content: []Block{
			&ThinkingBlock{
				Thinking: " Step 2: conclusion.",
				Extras: map[string]any{
					"openai.encrypted_content": "enc_blob_123",
				},
			},
		},
	})

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	if len(msg.Content) != 1 {
		t.Fatalf("expected 1 merged thinking block, got %d", len(msg.Content))
	}
	tb, ok := msg.Content[0].(*ThinkingBlock)
	if !ok {
		t.Fatalf("expected *ThinkingBlock, got %T", msg.Content[0])
	}
	if tb.Thinking != "Step 1: thinking... Step 2: conclusion." {
		t.Errorf("unexpected thinking text: %q", tb.Thinking)
	}
	if tb.Extras["openai.reasoning_id"] != "rs_1" {
		t.Errorf("expected reasoning_id 'rs_1', got %v", tb.Extras["openai.reasoning_id"])
	}
	if tb.Extras["openai.encrypted_content"] != "enc_blob_123" {
		t.Errorf("expected encrypted_content 'enc_blob_123', got %v", tb.Extras["openai.encrypted_content"])
	}
}

func TestAggregatorServerToolInPlaceOrdering(t *testing.T) {
	chunks := []AssistantChunk{
		{
			Content: []Block{
				&ThinkingBlock{Thinking: "Thinking about the problem..."},
			},
		},
		{
			Content: []Block{
				&ServerToolCallChunk{
					Index:     1,
					ID:        "call_search",
					Name:      "web_search",
					ArgsChunk: `{"query":`,
					Extras:    map[string]any{"source": "provider"},
				},
			},
		},
		{
			Content: []Block{
				&ServerToolCallChunk{
					Index:     1,
					ArgsChunk: `"golang"}`,
				},
			},
		},
		{
			Content: []Block{
				&ServerToolResult{
					ToolCallID: "call_search",
					Name:       "web_search",
					Content: Content{
						&ToolReferenceBlock{
							ToolName: "fetch_webpage",
							Extras:   map[string]any{"auto_loaded": true},
						},
					},
					Output: map[string]any{"result": "found"},
				},
			},
		},
		{
			Content: []Block{
				&TextBlock{Text: "Here are the search results:"},
			},
		},
		{
			Content: []Block{
				&ToolCallChunk{
					Index:     4,
					ID:        "call_client",
					Name:      "fetch_webpage",
					ArgsChunk: `{"url":`,
					Extras:    map[string]any{"client": true},
				},
			},
		},
		{
			Content: []Block{
				&ToolCallChunk{
					Index:     4,
					ArgsChunk: `"https://golang.org"}`,
				},
			},
		},
	}

	agg := NewAssistantAggregator()
	for i := range chunks {
		agg.Add(&chunks[i])
	}

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build failed: %v", err)
	}

	if len(msg.Content) != 5 {
		t.Fatalf("expected 5 content blocks, got %d", len(msg.Content))
	}

	// 1. ThinkingBlock
	tb, ok := msg.Content[0].(*ThinkingBlock)
	if !ok || tb.Thinking != "Thinking about the problem..." {
		t.Errorf("block 0: expected ThinkingBlock with 'Thinking about the problem...', got %#v", msg.Content[0])
	}

	// 2. ServerToolCall
	stc, ok := msg.Content[1].(*ServerToolCall)
	if !ok {
		t.Fatalf("block 1: expected *ServerToolCall, got %T", msg.Content[1])
	}
	if stc.ID != "call_search" || stc.Name != "web_search" || stc.Index != 1 {
		t.Errorf("block 1: unexpected ServerToolCall fields: %#v", stc)
	}
	if stc.Args["query"] != "golang" {
		t.Errorf("block 1: expected query 'golang', got %v", stc.Args["query"])
	}
	if stc.Extras["source"] != "provider" {
		t.Errorf("block 1: expected source 'provider', got %v", stc.Extras["source"])
	}

	// 3. ServerToolResult
	str, ok := msg.Content[2].(*ServerToolResult)
	if !ok {
		t.Fatalf("block 2: expected *ServerToolResult, got %T", msg.Content[2])
	}
	if str.ToolCallID != "call_search" || str.Name != "web_search" {
		t.Errorf("block 2: unexpected ServerToolResult fields: %#v", str)
	}
	if len(str.Content) != 1 {
		t.Fatalf("block 2: expected 1 nested content block, got %d", len(str.Content))
	}
	trb, ok := str.Content[0].(*ToolReferenceBlock)
	if !ok || trb.ToolName != "fetch_webpage" || trb.Extras["auto_loaded"] != true {
		t.Errorf("block 2: unexpected ToolReferenceBlock: %#v", str.Content[0])
	}

	// 4. TextBlock
	txt, ok := msg.Content[3].(*TextBlock)
	if !ok || txt.Text != "Here are the search results:" {
		t.Errorf("block 3: expected TextBlock, got %#v", msg.Content[3])
	}

	// 5. ToolCall
	tc, ok := msg.Content[4].(*ToolCall)
	if !ok {
		t.Fatalf("block 4: expected *ToolCall, got %T", msg.Content[4])
	}
	if tc.ID != "call_client" || tc.Name != "fetch_webpage" || tc.Index != 4 {
		t.Errorf("block 4: unexpected ToolCall fields: %#v", tc)
	}
	if tc.Args["url"] != "https://golang.org" {
		t.Errorf("block 4: expected url 'https://golang.org', got %v", tc.Args["url"])
	}
	if tc.Extras["client"] != true {
		t.Errorf("block 4: expected client true, got %v", tc.Extras["client"])
	}

	// Verify Assistant helper methods
	clientCalls := msg.ToolCalls()
	if len(clientCalls) != 1 || clientCalls[0].ID != "call_client" {
		t.Errorf("msg.ToolCalls() should only return client tool calls, got %#v", clientCalls)
	}

	serverCalls := msg.ServerToolCalls()
	if len(serverCalls) != 1 || serverCalls[0].ID != "call_search" {
		t.Errorf("msg.ServerToolCalls() should only return server tool calls, got %#v", serverCalls)
	}

	serverResults := msg.ServerToolResults()
	if len(serverResults) != 1 || serverResults[0].ToolCallID != "call_search" {
		t.Errorf("msg.ServerToolResults() should only return server tool results, got %#v", serverResults)
	}
}

func TestAggregatorServerToolSharedPointerIsolation(t *testing.T) {
	chunks := []AssistantChunk{
		{
			Content: []Block{
				&ServerToolCallChunk{
					Index:     1,
					ID:        "call_1",
					Name:      "web_search",
					ArgsChunk: `{"query": "foo"`,
					Extras:    map[string]any{"k": "v1"},
				},
				&ServerToolResult{
					ToolCallID: "call_1",
					Name:       "web_search",
					Content: Content{
						&ToolReferenceBlock{
							ToolName: "deferred_tool",
							Extras:   map[string]any{"ref": "val"},
						},
					},
					Output: map[string]any{"data": "original"},
					Extras: map[string]any{"extra_key": "orig"},
				},
			},
		},
		{
			Content: []Block{
				&ServerToolCallChunk{
					Index:     1,
					ArgsChunk: `}`,
					Extras:    map[string]any{"k2": "v2"},
				},
			},
		},
	}

	agg1 := NewAssistantAggregator()
	agg2 := NewAssistantAggregator()

	for i := range chunks {
		agg1.Add(&chunks[i])
		agg2.Add(&chunks[i])
	}

	msg1, err := agg1.Build()
	if err != nil {
		t.Fatalf("agg1.Build failed: %v", err)
	}
	msg2, err := agg2.Build()
	if err != nil {
		t.Fatalf("agg2.Build failed: %v", err)
	}

	// Mutate msg1's server tool call extras and args
	stc1 := msg1.ServerToolCalls()[0]
	stc2 := msg2.ServerToolCalls()[0]
	if stc1 == stc2 {
		t.Error("expected different ServerToolCall pointers between aggregators")
	}
	stc1.Extras["k"] = "mutated"
	if stc2.Extras["k"] != "v1" {
		t.Errorf("ServerToolCall.Extras mutated in sibling aggregator: got %v", stc2.Extras["k"])
	}

	// Mutate msg1's server tool result extras and output
	str1 := msg1.ServerToolResults()[0]
	str2 := msg2.ServerToolResults()[0]
	if str1 == str2 {
		t.Error("expected different ServerToolResult pointers between aggregators")
	}
	str1.Extras["extra_key"] = "mutated"
	if str2.Extras["extra_key"] != "orig" {
		t.Errorf("ServerToolResult.Extras mutated in sibling aggregator: got %v", str2.Extras["extra_key"])
	}

	// Mutate msg1's nested ToolReferenceBlock extras
	trb1 := str1.Content[0].(*ToolReferenceBlock)
	trb2 := str2.Content[0].(*ToolReferenceBlock)
	if trb1 == trb2 {
		t.Error("expected different ToolReferenceBlock pointers between aggregators")
	}
	trb1.Extras["ref"] = "mutated"
	if trb2.Extras["ref"] != "val" {
		t.Errorf("ToolReferenceBlock.Extras mutated in sibling aggregator: got %v", trb2.Extras["ref"])
	}
}

func TestContentServerToolJSONRoundTrip(t *testing.T) {
	origContent := Content{
		&ThinkingBlock{Thinking: "reasoning..."},
		&ServerToolCall{
			ID:     "call_srv_1",
			Name:   "code_execution",
			Index:  1,
			Args:   map[string]any{"cmd": "echo hi"},
			Extras: map[string]any{"env": "sandbox"},
		},
		&ServerToolResult{
			ToolCallID: "call_srv_1",
			Name:       "code_execution",
			Content: Content{
				&TextBlock{Text: "Execution completed."},
				&ToolReferenceBlock{
					ToolName: "custom_chart",
					Extras:   map[string]any{"version": "1.0"},
				},
			},
			Output:  map[string]any{"stdout": "hi\n"},
			IsError: false,
			Extras:  map[string]any{"duration_ms": float64(42)},
		},
		&ToolReferenceBlock{
			ToolName: "top_level_ref",
			Extras:   map[string]any{"scope": "turn"},
		},
		&ToolCall{
			ID:     "call_cl_1",
			Name:   "display_chart",
			Index:  2,
			Args:   map[string]any{"data": "sample"},
			Extras: map[string]any{"theme": "dark"},
		},
	}

	data, err := json.Marshal(origContent)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}

	var decoded Content
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}

	if len(decoded) != len(origContent) {
		t.Fatalf("length mismatch: got %d, want %d", len(decoded), len(origContent))
	}

	// Block 0: ThinkingBlock
	if tb, ok := decoded[0].(*ThinkingBlock); !ok || tb.Thinking != "reasoning..." {
		t.Errorf("decoded block 0: got %#v", decoded[0])
	}

	// Block 1: ServerToolCall
	stc, ok := decoded[1].(*ServerToolCall)
	if !ok || stc.ID != "call_srv_1" || stc.Name != "code_execution" || stc.Index != 1 {
		t.Errorf("decoded block 1: got %#v", decoded[1])
	}
	if stc.Args["cmd"] != "echo hi" || stc.Extras["env"] != "sandbox" {
		t.Errorf("decoded block 1 args/extras: got %#v", stc)
	}

	// Block 2: ServerToolResult
	str, ok := decoded[2].(*ServerToolResult)
	if !ok || str.ToolCallID != "call_srv_1" || str.Name != "code_execution" || str.IsError != false {
		t.Errorf("decoded block 2: got %#v", decoded[2])
	}
	if len(str.Content) != 2 {
		t.Fatalf("decoded block 2 content length: got %d, want 2", len(str.Content))
	}
	if txt, ok := str.Content[0].(*TextBlock); !ok || txt.Text != "Execution completed." {
		t.Errorf("decoded block 2 content[0]: got %#v", str.Content[0])
	}
	if trb, ok := str.Content[1].(*ToolReferenceBlock); !ok || trb.ToolName != "custom_chart" || trb.Extras["version"] != "1.0" {
		t.Errorf("decoded block 2 content[1]: got %#v", str.Content[1])
	}
	if str.Extras["duration_ms"] != float64(42) {
		t.Errorf("decoded block 2 extras: got %v", str.Extras["duration_ms"])
	}

	// Block 3: ToolReferenceBlock
	trb, ok := decoded[3].(*ToolReferenceBlock)
	if !ok || trb.ToolName != "top_level_ref" || trb.Extras["scope"] != "turn" {
		t.Errorf("decoded block 3: got %#v", decoded[3])
	}

	// Block 4: ToolCall
	tc, ok := decoded[4].(*ToolCall)
	if !ok || tc.ID != "call_cl_1" || tc.Name != "display_chart" || tc.Index != 2 {
		t.Errorf("decoded block 4: got %#v", decoded[4])
	}
	if tc.Args["data"] != "sample" || tc.Extras["theme"] != "dark" {
		t.Errorf("decoded block 4 args/extras: got %#v", tc)
	}
}

func TestAggregatorReplacesToolCallRestartedAtSameIndex(t *testing.T) {
	chunks := []*AssistantChunk{
		{Content: []Block{&ToolCallChunk{Index: 1, ID: "first", Name: "bash"}}},
		{Content: []Block{&ToolCallChunk{Index: 1, ArgsChunk: `{"command": "cd /x && grep -n `}}},
		{Content: []Block{&ToolCallChunk{Index: 1, ID: "second", Name: "bash"}}},
		{Content: []Block{&ToolCallChunk{Index: 1, ArgsChunk: `{"command": "ls"}`}}},
	}

	agg := NewAssistantAggregator()
	for _, chunk := range chunks {
		agg.Add(chunk)
	}

	blocks, err := agg.GetBlocks()
	if err != nil {
		t.Fatalf("GetBlocks failed: %v", err)
	}

	if len(blocks) != 1 {
		t.Fatalf("expected 1 block, got %d", len(blocks))
	}

	call, ok := blocks[0].(*ToolCall)
	if !ok || call.ID != "second" || call.Args["command"] != "ls" {
		t.Fatalf("unexpected block: %#v", blocks[0])
	}
}

func TestAggregatorReplacesServerToolCallRestartedAtSameIndex(t *testing.T) {
	chunks := []*AssistantChunk{
		{Content: []Block{&ServerToolCallChunk{Index: 0, ID: "first", Name: "web_search", ArgsChunk: `{"q": "ab`}}},
		{Content: []Block{&ServerToolCallChunk{Index: 0, ID: "second", Name: "web_search", ArgsChunk: `{"q": "x"}`}}},
	}

	agg := NewAssistantAggregator()
	for _, chunk := range chunks {
		agg.Add(chunk)
	}

	blocks, err := agg.GetBlocks()
	if err != nil {
		t.Fatalf("GetBlocks failed: %v", err)
	}

	call, ok := blocks[0].(*ServerToolCall)
	if len(blocks) != 1 || !ok || call.ID != "second" || call.Args["q"] != "x" {
		t.Fatalf("unexpected blocks: %#v", blocks)
	}
}

func TestAggregatorReturnsToolCallArgsErrorWithRawArguments(t *testing.T) {
	raw := `{"command": "ls"} n trailing`

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: []Block{&ToolCallChunk{Index: 2, ID: "call_1", Name: "bash"}}})
	agg.Add(&AssistantChunk{Content: []Block{&ToolCallChunk{Index: 2, ArgsChunk: raw}}})

	_, err := agg.Build()

	var argsErr *ToolCallArgsError
	if !errors.As(err, &argsErr) {
		t.Fatalf("expected *ToolCallArgsError, got %v", err)
	}

	if argsErr.RawArgs != raw || argsErr.Name != "bash" || argsErr.ID != "call_1" || argsErr.Index != 2 {
		t.Fatalf("unexpected error fields: %+v", argsErr)
	}

	if argsErr.Server {
		t.Fatalf("expected a client tool call error")
	}

	if got := argsErr.Offset(); got <= 0 || got > len(raw) {
		t.Fatalf("expected a parse offset within the arguments, got %d", got)
	}
}

func TestAggregatorReturnsToolCallArgsErrorForTruncatedArguments(t *testing.T) {
	raw := `{"q": "ab`

	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{Content: []Block{
		&ServerToolCallChunk{Index: 0, ID: "srv_1", Name: "web_search", ArgsChunk: raw},
	}})

	_, err := agg.Build()

	var argsErr *ToolCallArgsError
	if !errors.As(err, &argsErr) || !argsErr.Server {
		t.Fatalf("expected a server *ToolCallArgsError, got %v", err)
	}

	if argsErr.Offset() != len(raw) {
		t.Fatalf("expected offset %d for truncated input, got %d", len(raw), argsErr.Offset())
	}
}

func TestAggregatorResetDiscardsPriorBlocksAndMetadata(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		BaseChunk: BaseChunk{ID: "msg_aborted"},
		Metadata:  map[string]any{"attempt": 1},
		Metrics:   &TokenMetrics{TotalTokens: 99},
		Content: []Block{
			&ThinkingBlock{Thinking: "stale thought"},
			&TextBlock{Text: "stale text"},
			&ToolCallChunk{Index: 6, ID: "tool_old", Name: "edit", ArgsChunk: `{"path": "/trunc`},
		},
	})

	resetChunk := CloneAssistantChunk(AssistantChunk{
		BaseChunk: BaseChunk{ID: "msg_retried"},
		Reset:     true,
	})
	if !resetChunk.Reset {
		t.Fatalf("expected CloneAssistantChunk to preserve Reset=true")
	}
	agg.Add(&resetChunk)
	agg.Add(&AssistantChunk{
		BaseChunk: BaseChunk{ID: "msg_retried"},
		Metadata:  map[string]any{"attempt": 2},
		Content: []Block{
			&TextBlock{Text: "clean retry"},
			&ToolCallChunk{Index: 1, ID: "tool_new", Name: "edit", ArgsChunk: `{"path": "/ok"}`},
		},
		Done:       true,
		DoneReason: "tool_calls",
	})

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build failed after Reset: %v", err)
	}
	if msg.ID != "msg_retried" {
		t.Fatalf("msg.ID = %q, want msg_retried", msg.ID)
	}
	if msg.Metadata["attempt"] != 2 {
		t.Fatalf("msg.Metadata = %#v, want attempt=2", msg.Metadata)
	}
	if msg.Metrics != nil {
		t.Fatalf("expected stale Metrics to be cleared on Reset, got %+v", msg.Metrics)
	}
	if got := msg.GetContent().Text(); got != "clean retry" {
		t.Fatalf("text = %q, want %q", got, "clean retry")
	}
	calls := msg.ToolCalls()
	if len(calls) != 1 || calls[0].ID != "tool_new" || calls[0].Index != 1 || calls[0].Args["path"] != "/ok" {
		t.Fatalf("unexpected tool calls after Reset: %#v", calls)
	}
}

func TestAggregatorResetClearsAnnotationError(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: []Block{&TextAnnotationChunk{BlockIndex: 99}},
	})
	agg.Add(&AssistantChunk{
		Reset:   true,
		Content: []Block{&TextBlock{Text: "recovered"}},
	})

	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("Build failed after Reset: %v", err)
	}
	if got := msg.GetContent().Text(); got != "recovered" {
		t.Fatalf("text = %q, want %q", got, "recovered")
	}
}

func TestAggregatorCoalescesPartialServerToolResults(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: Content{
			&TextBlock{Text: "Generating image..."},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&ServerToolResult{
				ToolCallID: "img_1",
				Name:       "image_generation",
				Partial:    true,
				Content: Content{
					&ImageBlock{Data: []byte("preview-1"), MIMEType: "image/png"},
				},
			},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&ServerToolResult{
				ToolCallID: "img_1",
				Name:       "image_generation",
				Partial:    true,
				Content: Content{
					&ImageBlock{Data: []byte("preview-2"), MIMEType: "image/png"},
				},
			},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&ServerToolResult{
				ToolCallID: "img_1",
				Name:       "image_generation",
				Partial:    false,
				Content: Content{
					&ImageBlock{Data: []byte("final-image"), MIMEType: "image/png"},
				},
			},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&TextBlock{Text: "Done."},
		},
	})

	msg := builtAssistant(t, agg)
	if len(msg.Content) != 3 {
		t.Fatalf("expected 3 content blocks, got %d", len(msg.Content))
	}
	if txt := textBlockAt(t, msg.Content, 0); txt.Text != "Generating image..." {
		t.Errorf("block 0 text = %q, want %q", txt.Text, "Generating image...")
	}
	str, ok := msg.Content[1].(*ServerToolResult)
	if !ok {
		t.Fatalf("block 1 = %T, want *ServerToolResult", msg.Content[1])
	}
	if str.ToolCallID != "img_1" || str.Partial {
		t.Errorf("block 1 = %+v, want ToolCallID=img_1 and Partial=false", str)
	}
	if len(str.Content) != 1 {
		t.Fatalf("expected 1 image in finalized ServerToolResult, got %d", len(str.Content))
	}
	img, ok := str.Content[0].(*ImageBlock)
	if !ok || string(img.Data) != "final-image" {
		t.Errorf("final image = %#v, want final-image", str.Content[0])
	}
	if txt := textBlockAt(t, msg.Content, 2); txt.Text != "Done." {
		t.Errorf("block 2 text = %q, want %q", txt.Text, "Done.")
	}
	if imgs := msg.Images(); len(imgs) != 1 || string(imgs[0].Data) != "final-image" {
		t.Errorf("msg.Images() = %#v, want single final-image", imgs)
	}
}

func TestAggregatorServerToolResultDistinctAndEmptyToolCallIDs(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: Content{
			&ServerToolResult{ToolCallID: "img_1", Name: "image_generation", Partial: true, Content: Content{&ImageBlock{Data: []byte("p1")}}},
			&ServerToolResult{ToolCallID: "img_2", Name: "image_generation", Partial: false, Content: Content{&ImageBlock{Data: []byte("f2")}}},
			&ServerToolResult{ToolCallID: "", Name: "image_generation", Partial: true, Content: Content{&ImageBlock{Data: []byte("anon-1")}}},
			&ServerToolResult{ToolCallID: "", Name: "image_generation", Partial: false, Content: Content{&ImageBlock{Data: []byte("anon-2")}}},
			&ServerToolResult{ToolCallID: "img_1", Name: "image_generation", Partial: false, Content: Content{&ImageBlock{Data: []byte("f1")}}},
		},
	})

	msg := builtAssistant(t, agg)
	if len(msg.Content) != 4 {
		t.Fatalf("expected 4 content blocks, got %d", len(msg.Content))
	}

	r0 := msg.Content[0].(*ServerToolResult)
	r1 := msg.Content[1].(*ServerToolResult)
	r2 := msg.Content[2].(*ServerToolResult)
	r3 := msg.Content[3].(*ServerToolResult)

	if r0.ToolCallID != "img_1" || r0.Partial || string(r0.Content[0].(*ImageBlock).Data) != "f1" {
		t.Errorf("block 0 unexpected: %#v", r0)
	}
	if r1.ToolCallID != "img_2" || r1.Partial || string(r1.Content[0].(*ImageBlock).Data) != "f2" {
		t.Errorf("block 1 unexpected: %#v", r1)
	}
	if r2.ToolCallID != "" || !r2.Partial || string(r2.Content[0].(*ImageBlock).Data) != "anon-1" {
		t.Errorf("block 2 unexpected: %#v", r2)
	}
	if r3.ToolCallID != "" || r3.Partial || string(r3.Content[0].(*ImageBlock).Data) != "anon-2" {
		t.Errorf("block 3 unexpected: %#v", r3)
	}
}

func TestServerToolResultPartialJSONRoundTrip(t *testing.T) {
	orig := Content{
		&ServerToolResult{
			ToolCallID: "img_partial",
			Name:       "image_generation",
			Partial:    true,
			Content: Content{
				&ImageBlock{Data: []byte("preview"), MIMEType: "image/png"},
			},
		},
		&ServerToolResult{
			ToolCallID: "img_final",
			Name:       "image_generation",
			Partial:    false,
			Content: Content{
				&ImageBlock{Data: []byte("final"), MIMEType: "image/png"},
			},
		},
	}

	data, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}

	var decoded Content
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}
	if len(decoded) != 2 {
		t.Fatalf("decoded length = %d, want 2", len(decoded))
	}

	first, ok := decoded[0].(*ServerToolResult)
	if !ok || !first.Partial || first.ToolCallID != "img_partial" {
		t.Fatalf("decoded[0] = %#v, want Partial=true for img_partial", decoded[0])
	}
	second, ok := decoded[1].(*ServerToolResult)
	if !ok || second.Partial || second.ToolCallID != "img_final" {
		t.Fatalf("decoded[1] = %#v, want Partial=false for img_final", decoded[1])
	}
}

func TestIsStreamableAudioMIME(t *testing.T) {
	streamable := []string{
		"audio/l16",
		"audio/L16;codec=pcm;rate=24000",
		"  audio/PCM ; rate=16000 ",
		"audio/mpeg",
		"audio/mp3",
		"audio/aac",
		"audio/ogg",
		"audio/opus",
	}
	for _, mime := range streamable {
		if !IsStreamableAudioMIME(mime) {
			t.Errorf("IsStreamableAudioMIME(%q) = false, want true", mime)
		}
	}

	nonStreamable := []string{
		"",
		"audio/wav",
		"audio/x-wav",
		"audio/flac",
		"audio/mp4",
		"audio/webm",
		"image/png",
	}
	for _, mime := range nonStreamable {
		if IsStreamableAudioMIME(mime) {
			t.Errorf("IsStreamableAudioMIME(%q) = true, want false", mime)
		}
	}
}

func TestAggregatorAudioByID(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: Content{
			&AudioBlock{ID: "audio_1", MIMEType: "audio/pcm"},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&AudioBlock{ID: "audio_1", Data: []byte("chunk1-"), Transcript: "Hello "},
		},
	})

	midBlocks, err := agg.GetBlocks()
	if err != nil {
		t.Fatalf("GetBlocks mid-stream: %v", err)
	}
	midAudio := midBlocks[0].(*AudioBlock)
	if string(midAudio.Data) != "chunk1-" || midAudio.Transcript != "Hello " {
		t.Fatalf("mid-stream audio = %+v", midAudio)
	}

	agg.Add(&AssistantChunk{
		Content: Content{
			&AudioBlock{ID: "audio_1", Data: []byte("chunk2"), Transcript: "world."},
		},
	})
	agg.Add(&AssistantChunk{
		Content: Content{
			&AudioBlock{
				ID:     "audio_1",
				URL:    "https://example.com/audio_1.pcm",
				Extras: map[string]any{"expires_at": int64(1700000100)},
			},
		},
	})

	if string(midAudio.Data) != "chunk1-" || midAudio.Transcript != "Hello " {
		t.Fatalf("GetBlocks mid-stream pointer was mutated by subsequent chunks: %+v", midAudio)
	}

	msg := builtAssistant(t, agg)
	if len(msg.Content) != 1 {
		t.Fatalf("expected 1 coalesced audio block, got %d", len(msg.Content))
	}
	aud := msg.Content[0].(*AudioBlock)
	if aud.ID != "audio_1" {
		t.Errorf("ID = %q, want audio_1", aud.ID)
	}
	if string(aud.Data) != "chunk1-chunk2" {
		t.Errorf("Data = %q, want chunk1-chunk2", aud.Data)
	}
	if aud.MIMEType != "audio/pcm" {
		t.Errorf("MIMEType = %q, want audio/pcm", aud.MIMEType)
	}
	if aud.URL != "https://example.com/audio_1.pcm" {
		t.Errorf("URL = %q, want https://example.com/audio_1.pcm", aud.URL)
	}
	if aud.Transcript != "Hello world." {
		t.Errorf("Transcript = %q, want %q", aud.Transcript, "Hello world.")
	}
	if aud.Extras["expires_at"] != int64(1700000100) {
		t.Errorf("Extras[expires_at] = %v, want 1700000100", aud.Extras["expires_at"])
	}
}

func TestAggregatorAudioDistinctIDsRemainSeparate(t *testing.T) {
	agg := NewAssistantAggregator()
	agg.Add(&AssistantChunk{
		Content: Content{
			&AudioBlock{ID: "audio_1", Data: []byte("a"), MIMEType: "audio/pcm", Transcript: "first"},
			&AudioBlock{ID: "audio_2", Data: []byte("b"), MIMEType: "audio/pcm", Transcript: "second"},
			&AudioBlock{ID: "audio_1", Data: []byte("c"), Transcript: " continued"},
		},
	})

	msg := builtAssistant(t, agg)
	if len(msg.Content) != 2 {
		t.Fatalf("expected 2 audio blocks, got %d", len(msg.Content))
	}
	a0 := msg.Content[0].(*AudioBlock)
	a1 := msg.Content[1].(*AudioBlock)
	if a0.ID != "audio_1" || string(a0.Data) != "ac" || a0.Transcript != "first continued" {
		t.Errorf("block 0 unexpected: %+v", a0)
	}
	if a1.ID != "audio_2" || string(a1.Data) != "b" || a1.Transcript != "second" {
		t.Errorf("block 1 unexpected: %+v", a1)
	}
}

func TestAggregatorAudioIDLessStreamableCoalescesAndContainerDoesNot(t *testing.T) {
	t.Run("raw PCM and MP3 coalesce", func(t *testing.T) {
		agg := NewAssistantAggregator()
		agg.Add(&AssistantChunk{
			Content: Content{
				&AudioBlock{Data: []byte{1, 2}, MIMEType: "audio/L16;codec=pcm;rate=24000", Transcript: "hi "},
			},
		})
		agg.Add(&AssistantChunk{
			Content: Content{
				&AudioBlock{Data: []byte{3, 4}, MIMEType: "audio/l16;codec=pcm;rate=24000", Transcript: "there"},
			},
		})
		agg.Add(&AssistantChunk{
			Content: Content{
				&AudioBlock{Data: []byte("mp3-1"), MIMEType: "audio/mpeg"},
			},
		})
		agg.Add(&AssistantChunk{
			Content: Content{
				&AudioBlock{Data: []byte("mp3-2"), MIMEType: "audio/mpeg"},
			},
		})

		msg := builtAssistant(t, agg)
		if len(msg.Content) != 2 {
			t.Fatalf("expected 2 coalesced audio blocks, got %d", len(msg.Content))
		}
		pcm := msg.Content[0].(*AudioBlock)
		if string(pcm.Data) != string([]byte{1, 2, 3, 4}) || pcm.Transcript != "hi there" {
			t.Errorf("PCM block = %+v", pcm)
		}
		mp3 := msg.Content[1].(*AudioBlock)
		if string(mp3.Data) != "mp3-1mp3-2" || mp3.MIMEType != "audio/mpeg" {
			t.Errorf("MP3 block = %+v", mp3)
		}
	})

	t.Run("WAV container blocks stay separate", func(t *testing.T) {
		agg := NewAssistantAggregator()
		agg.Add(&AssistantChunk{
			Content: Content{
				&AudioBlock{Data: []byte("RIFF-1"), MIMEType: "audio/wav", Transcript: "one"},
				&AudioBlock{Data: []byte("RIFF-2"), MIMEType: "audio/wav", Transcript: "two"},
			},
		})

		msg := builtAssistant(t, agg)
		if len(msg.Content) != 2 {
			t.Fatalf("expected 2 separate WAV blocks, got %d", len(msg.Content))
		}
		if string(msg.Content[0].(*AudioBlock).Data) != "RIFF-1" || string(msg.Content[1].(*AudioBlock).Data) != "RIFF-2" {
			t.Errorf("WAV blocks corrupted: %+v", msg.Content)
		}
	})
}

func TestAudioBlockJSONRoundTripWithIDAndTranscript(t *testing.T) {
	orig := Content{
		&AudioBlock{
			ID:         "aud_123",
			Data:       []byte("audio-bytes"),
			MIMEType:   "audio/wav",
			URL:        "https://example.com/clip.wav",
			Transcript: "spoken text",
			Extras:     map[string]any{"voice": "alloy"},
		},
	}

	raw, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}

	var decoded Content
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}
	if len(decoded) != 1 {
		t.Fatalf("decoded length = %d, want 1", len(decoded))
	}
	aud, ok := decoded[0].(*AudioBlock)
	if !ok {
		t.Fatalf("decoded[0] = %T, want *AudioBlock", decoded[0])
	}
	if aud.ID != "aud_123" || aud.Transcript != "spoken text" || aud.MIMEType != "audio/wav" || aud.URL != "https://example.com/clip.wav" {
		t.Errorf("decoded AudioBlock mismatch: %+v", aud)
	}
	if string(aud.Data) != "audio-bytes" {
		t.Errorf("decoded Data = %q, want audio-bytes", aud.Data)
	}
	if aud.Extras["voice"] != "alloy" {
		t.Errorf("decoded Extras[voice] = %v, want alloy", aud.Extras["voice"])
	}
}
