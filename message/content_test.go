package message_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/message"
)

func TestContent_ToolDefinitionBlock_JSONRoundTrip(t *testing.T) {
	origContent := message.Content{
		&message.TextBlock{Text: "Please use this tool:"},
		&message.ToolDefinitionBlock{
			Name:        "calculator",
			Description: "Calculates expressions",
			InputSchema: &jsonschema.Schema{
				Type: "object",
				Properties: map[string]*jsonschema.Schema{
					"expr": {Type: "string"},
				},
			},
			Extras: map[string]any{"version": "1.0"},
		},
	}

	data, err := json.Marshal(origContent)
	if err != nil {
		t.Fatalf("Marshal failed: %v", err)
	}

	var decoded message.Content
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("Unmarshal failed: %v", err)
	}

	if len(decoded) != 2 {
		t.Fatalf("expected 2 blocks, got %d", len(decoded))
	}

	tdb, ok := decoded[1].(*message.ToolDefinitionBlock)
	if !ok {
		t.Fatalf("expected *message.ToolDefinitionBlock, got %T", decoded[1])
	}
	if tdb.Kind() != message.BlockKindToolDefinition {
		t.Errorf("expected Kind %q, got %q", message.BlockKindToolDefinition, tdb.Kind())
	}
	if tdb.Name != "calculator" || tdb.Description != "Calculates expressions" {
		t.Errorf("unexpected name/desc: %s, %s", tdb.Name, tdb.Description)
	}
	if tdb.InputSchema == nil || tdb.InputSchema.Type != "object" {
		t.Errorf("unexpected input schema: %#v", tdb.InputSchema)
	}
	if tdb.Extras["version"] != "1.0" {
		t.Errorf("unexpected extras: %#v", tdb.Extras)
	}
}

func TestStructuredBlock(t *testing.T) {
	b, err := message.NewStructured(map[string]any{"customer": "Ana", "total": 120})
	if err != nil {
		t.Fatal(err)
	}
	if b.Kind() != message.BlockKindStructured {
		t.Fatalf("Kind = %q", b.Kind())
	}

	var got struct {
		Customer string `json:"customer"`
		Total    int    `json:"total"`
	}
	if err := b.Decode(&got); err != nil || got.Customer != "Ana" || got.Total != 120 {
		t.Fatalf("typed decode = %+v, %v", got, err)
	}
	var m map[string]any
	if err := b.Decode(&m); err != nil || m["customer"] != "Ana" {
		t.Fatalf("Decode = %v, %v", m, err)
	}

	if s := b.String(); !strings.Contains(s, "\n  \"customer\": \"Ana\"") {
		t.Errorf("String must be indented JSON, got %q", s)
	}
	if s := (&message.StructuredBlock{}).String(); s != "null" {
		t.Errorf("empty String = %q", s)
	}
	if s := (&message.StructuredBlock{Value: json.RawMessage("{bad")}).String(); s != "{bad" {
		t.Errorf("invalid JSON must be returned as is, got %q", s)
	}
}

func TestNewStructuredRejectsUnencodableValues(t *testing.T) {
	if _, err := message.NewStructured(make(chan int)); err == nil {
		t.Fatal("expected an error for a value that cannot be encoded")
	}
}

func TestStructuredBlockContentRoundTrip(t *testing.T) {
	b, err := message.NewStructured([]int{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	b.Extras = map[string]any{message.ExtraNameKey: "numbers"}

	out, err := json.Marshal(message.Content{&message.TextBlock{Text: "hi"}, b})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"kind":"structured"`) {
		t.Fatalf("json = %s", out)
	}

	var back message.Content
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	sb, ok := back[1].(*message.StructuredBlock)
	if !ok || string(sb.Value) != "[1,2,3]" || sb.Extras[message.ExtraNameKey] != "numbers" {
		t.Fatalf("round trip = %#v", back[1])
	}
}

func TestStructuredBlockClone(t *testing.T) {
	orig, _ := message.NewStructured(map[string]int{"a": 1})
	orig.Extras = map[string]any{"k": "v"}

	cp, ok := message.CloneBlock(orig).(*message.StructuredBlock)
	if !ok || cp == orig {
		t.Fatalf("clone = %#v", cp)
	}
	cp.Value[0] = 'X'
	cp.Extras["k"] = "changed"
	if string(orig.Value) != `{"a":1}` || orig.Extras["k"] != "v" {
		t.Fatalf("clone shares state with the original: %s %v", orig.Value, orig.Extras)
	}
}

func TestStructuredBlockIsFormatted(t *testing.T) {
	b, _ := message.NewStructured(map[string]string{"k": "<v>"})
	msgs := message.MessageList{message.NewUser(b)}

	plain, err := message.FormatMessages(msgs, nil)
	if err != nil || !strings.Contains(plain, `"k": "<v>"`) {
		t.Fatalf("plain = %q, %v", plain, err)
	}
	xml, err := message.FormatMessages(msgs, &message.FormatOptions{FormatType: message.FormatTypeXML})
	if err != nil || !strings.Contains(xml, "&lt;v&gt;") {
		t.Fatalf("xml = %q, %v", xml, err)
	}
}

func TestInputBlockMembership(t *testing.T) {
	structured, _ := message.NewStructured(1)

	inputs := []message.Block{
		&message.TextBlock{},
		structured,
		&message.ImageBlock{},
		&message.AudioBlock{},
		&message.VideoBlock{},
		&message.DocumentBlock{},
	}
	for _, b := range inputs {
		if _, ok := b.(message.InputBlock); !ok {
			t.Errorf("%T must be an InputBlock", b)
		}
	}

	notInputs := []message.Block{
		&message.ThinkingBlock{},
		&message.ToolCall{},
		&message.ToolCallChunk{},
		&message.ServerToolCall{},
		&message.ServerToolResult{},
		&message.ToolReferenceBlock{},
		&message.ToolDefinitionBlock{},
	}
	for _, b := range notInputs {
		if _, ok := b.(message.InputBlock); ok {
			t.Errorf("%T must not be an InputBlock", b)
		}
	}
}

func TestMediaContentMembership(t *testing.T) {
	structured, _ := message.NewStructured(1)

	for _, b := range []message.Block{&message.ImageBlock{}, &message.AudioBlock{}, &message.VideoBlock{}} {
		if _, ok := b.(message.MediaContent); !ok {
			t.Errorf("%T must be MediaContent", b)
		}
	}
	for _, b := range []message.Block{&message.TextBlock{}, structured, &message.DocumentBlock{}} {
		if _, ok := b.(message.MediaContent); ok {
			t.Errorf("%T must not be MediaContent", b)
		}
	}
}
