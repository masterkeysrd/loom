package citations_test

import (
	"testing"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/internal/citations"
)

func TestLocateUsesBlockLocalUTF8Bytes(t *testing.T) {
	const prefix = "intro: "
	var text citations.Text
	text.Append("é", 3, len(prefix))
	text.Append("🌎X", 3, len(prefix+"é"))

	cases := []struct {
		name       string
		unit       citations.Unit
		start, end int64
	}{
		{"byte offsets", citations.Bytes, 2, 6},
		{"character offsets", citations.Runes, 1, 2},
		{"UTF-16 offsets", citations.UTF16, 1, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			block, span := text.Locate(tc.start, tc.end, tc.unit)
			if block != 3 {
				t.Fatalf("target block = %d, want 3", block)
			}
			want := message.CitationSpan{
				StartByte: len(prefix + "é"),
				EndByte:   len(prefix + "é🌎"),
			}
			if span == nil || *span != want {
				t.Fatalf("span = %+v, want %+v", span, want)
			}
		})
	}
}

func TestLocateDoesNotSplitCharactersOrExtendPastText(t *testing.T) {
	var text citations.Text
	text.Append("🌎", 2, 0)

	cases := []struct {
		name       string
		unit       citations.Unit
		start, end int64
	}{
		{"start inside a rune", citations.Bytes, 1, 4},
		{"end inside a rune", citations.Bytes, 0, 2},
		{"start inside a surrogate pair", citations.UTF16, 1, 2},
		{"end inside a surrogate pair", citations.UTF16, 0, 1},
		{"negative start", citations.Runes, -1, 1},
		{"empty range", citations.Bytes, 0, 0},
		{"end past content", citations.Runes, 0, 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			block, span := text.Locate(tc.start, tc.end, tc.unit)
			if block != 2 || span != nil {
				t.Errorf("got block %d, span %+v; want block 2 without a span", block, span)
			}
		})
	}
}

func TestLocateRequiresContiguousTextInOneBlock(t *testing.T) {
	var text citations.Text
	if block := text.FirstBlock(); block != -1 {
		t.Fatalf("empty text has target block %d", block)
	}
	text.Append("one ", 0, 0)
	text.Append("two ", 0, len("one OTHER "))
	text.Append("three", 2, 0)

	if got := text.String(); got != "one two three" {
		t.Fatalf("native text = %q", got)
	}
	if _, span := text.Locate(0, 7, citations.Bytes); span != nil {
		t.Errorf("span includes unrelated text in the same block: %+v", span)
	}
	if _, span := text.Locate(4, 13, citations.Bytes); span != nil {
		t.Errorf("span crosses from block 0 to block 2: %+v", span)
	}
	block, span := text.Locate(8, 13, citations.Bytes)
	want := message.CitationSpan{StartByte: 0, EndByte: len("three")}
	if block != 2 || span == nil || *span != want {
		t.Errorf("last word: got block %d, span %+v; want block 2, span %+v", block, span, want)
	}
}

func TestLayoutTracksAssembledTextPositions(t *testing.T) {
	blocks := message.Content{
		&message.TextBlock{Text: "first"},
		&message.ThinkingBlock{ID: "reasoning"},
		&message.ToolCallChunk{Index: 1, Name: "local"},
		&message.ServerToolCallChunk{Index: 1, Name: "hosted"},
		&message.TextBlock{Text: "café"},
		&message.ThinkingBlock{ID: "reasoning", Thinking: "continued"},
		&message.ToolCallChunk{Index: 1},
		&message.ServerToolCallChunk{Index: 1},
		&message.TextAnnotationChunk{BlockIndex: 0},
		&message.TextBlock{Text: " ☕"},
		&message.ThinkingBlock{Thinking: "anonymous"},
		&message.ThinkingBlock{Thinking: " continued"},
		&message.TextBlock{Text: "last"},
	}

	var layout citations.Layout
	aggregator := message.NewAssistantAggregator()
	for _, block := range blocks {
		index, start := layout.Observe(block)
		aggregator.Add(&message.AssistantChunk{Content: message.Content{block}})

		fragment, ok := block.(*message.TextBlock)
		if !ok {
			continue
		}
		answer, err := aggregator.Build()
		if err != nil {
			t.Fatal(err)
		}
		last := len(answer.Content) - 1
		if index != last {
			t.Fatalf("fragment %q: target = %d, want %d", fragment.Text, index, last)
		}
		assembled, ok := answer.Content[index].(*message.TextBlock)
		if !ok {
			t.Fatalf("fragment %q: target is %T", fragment.Text, answer.Content[index])
		}
		wantStart := len(assembled.Text) - len(fragment.Text)
		if start != wantStart {
			t.Errorf("fragment %q: starts at byte %d, want %d", fragment.Text, start, wantStart)
		}
	}
}

func TestLayoutCoalescesServerToolResultsByToolCallID(t *testing.T) {
	blocks := message.Content{
		&message.TextBlock{Text: "intro"},
		&message.ServerToolResult{ToolCallID: "img_1", Name: "image_generation", Partial: true},
		&message.ServerToolResult{ToolCallID: "img_1", Name: "image_generation", Partial: true},
		&message.ServerToolResult{ToolCallID: "img_1", Name: "image_generation", Partial: false},
		&message.ServerToolResult{ToolCallID: "img_2", Name: "image_generation", Partial: false},
		&message.ServerToolResult{ToolCallID: "", Name: "image_generation", Partial: true},
		&message.ServerToolResult{ToolCallID: "", Name: "image_generation", Partial: false},
		&message.TextBlock{Text: "outro"},
	}

	var layout citations.Layout
	aggregator := message.NewAssistantAggregator()
	var indices []int
	for _, block := range blocks {
		index, start := layout.Observe(block)
		indices = append(indices, index)
		aggregator.Add(&message.AssistantChunk{Content: message.Content{block}})

		if fragment, ok := block.(*message.TextBlock); ok {
			answer, err := aggregator.Build()
			if err != nil {
				t.Fatal(err)
			}
			last := len(answer.Content) - 1
			if index != last {
				t.Fatalf("fragment %q: target = %d, want %d", fragment.Text, index, last)
			}
			if start != 0 {
				t.Errorf("fragment %q: starts at byte %d, want 0", fragment.Text, start)
			}
		}
	}

	wantIndices := []int{0, 1, 1, 1, 2, 3, 4, 5}
	for i, want := range wantIndices {
		if indices[i] != want {
			t.Errorf("block %d: Observe index = %d, want %d", i, indices[i], want)
		}
	}
}

func TestLayoutTracksAudioCoalescing(t *testing.T) {
	blocks := message.Content{
		&message.TextBlock{Text: "intro"},
		&message.AudioBlock{ID: "aud_1", MIMEType: "audio/pcm"},
		&message.AudioBlock{ID: "aud_1", Data: []byte("part1"), Transcript: "hello"},
		&message.AudioBlock{ID: "aud_2", Data: []byte("other"), MIMEType: "audio/pcm"},
		&message.AudioBlock{ID: "aud_1", Data: []byte("part2"), Transcript: " world"},
		&message.AudioBlock{Data: []byte{1, 2}, MIMEType: "audio/L16;codec=pcm;rate=24000"},
		&message.AudioBlock{Data: []byte{3, 4}, MIMEType: "audio/l16;codec=pcm;rate=24000"},
		&message.AudioBlock{Data: []byte("wav-1"), MIMEType: "audio/wav"},
		&message.AudioBlock{Data: []byte("wav-2"), MIMEType: "audio/wav"},
		&message.TextBlock{Text: "outro"},
	}

	var layout citations.Layout
	aggregator := message.NewAssistantAggregator()
	var indices []int
	for _, block := range blocks {
		index, start := layout.Observe(block)
		indices = append(indices, index)
		aggregator.Add(&message.AssistantChunk{Content: message.Content{block}})

		if fragment, ok := block.(*message.TextBlock); ok {
			answer, err := aggregator.Build()
			if err != nil {
				t.Fatal(err)
			}
			last := len(answer.Content) - 1
			if index != last {
				t.Fatalf("fragment %q: target = %d, want %d", fragment.Text, index, last)
			}
			if start != 0 {
				t.Errorf("fragment %q: starts at byte %d, want 0", fragment.Text, start)
			}
		}
	}

	wantIndices := []int{0, 1, 1, 2, 1, 3, 3, 4, 5, 6}
	for i, want := range wantIndices {
		if indices[i] != want {
			t.Errorf("block %d: Observe index = %d, want %d", i, indices[i], want)
		}
	}
}
