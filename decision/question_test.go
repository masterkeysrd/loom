package decision_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
)

func TestBoxQuestion(t *testing.T) {
	q := decision.Box("mug", "the coffee mug in `images[0]`")
	if q.Kind() != decision.QuestionBox || q.Name != "mug" || q.Instructions.Text() == "" {
		t.Fatalf("Box() = %+v", q)
	}
}

func TestState(t *testing.T) {
	if got := decision.State(nil); len(got.Content()) != 0 || got.Err() != nil {
		t.Errorf("nil state = %+v", got)
	}
	if got := decision.State([]byte("raw")).Text(); got != "raw" {
		t.Errorf("bytes = %q", got)
	}

	in := decision.Text("keep")
	if got := decision.State(in); got.Text() != "keep" {
		t.Errorf("Input passthrough = %q", got.Text())
	}

	img := &message.ImageBlock{URL: "u"}
	if got := decision.State(img); len(got.Images()) != 1 {
		t.Errorf("single block images = %d", len(got.Images()))
	}

	content := message.Content{&message.TextBlock{Text: "a"}, img}
	got := decision.State(content)
	if got.Err() != nil || len(got.Content()) != 2 {
		t.Fatalf("content state = %+v", got)
	}
	content[0] = &message.TextBlock{Text: "changed"}
	if got.Text() != "a" {
		t.Error("State must copy the content slice")
	}

	bad := decision.State(message.Content{&message.ToolCall{Name: "x"}})
	if bad.Err() == nil || !strings.Contains(bad.Err().Error(), "not a valid input block") {
		t.Errorf("tool call content error = %v", bad.Err())
	}

	unencodable := decision.State(make(chan int))
	if unencodable.Err() == nil {
		t.Error("expected an error for an unencodable value")
	}
}

func TestInputBuilders(t *testing.T) {
	base := decision.Text("base")
	extended := base.With(&message.ImageBlock{URL: "u"}).WithImages(message.ImageBlock{URL: "v"})
	if len(base.Content()) != 1 {
		t.Error("builders must not mutate the receiver")
	}
	if imgs := extended.Images(); len(imgs) != 2 || imgs[1].URL != "v" {
		t.Errorf("images = %+v", imgs)
	}

	of := decision.Of(&message.TextBlock{Text: "x"}, &message.ImageBlock{URL: "u"})
	if len(of.Content()) != 2 {
		t.Errorf("Of = %d blocks", len(of.Content()))
	}
}

func TestRenderTextAndHasMedia(t *testing.T) {
	structured, _ := message.NewStructured(map[string]int{"a": 1})
	content := message.Content{&message.TextBlock{Text: "intro"}, structured, &message.ImageBlock{URL: "u"}}

	got := decision.RenderText(content)
	if !strings.HasPrefix(got, "intro\n{") || !strings.Contains(got, `"a": 1`) || strings.Contains(got, "\"url\"") {
		t.Errorf("RenderText = %q", got)
	}
	if !decision.HasMedia(content) || decision.HasMedia(content[:2]) {
		t.Error("HasMedia misreports")
	}
	if decision.State(map[string]int{"a": 1}).Text() != structured.String() {
		t.Error("structured state must render as indented JSON")
	}
}

func TestQuestionWithInstructions(t *testing.T) {
	q := decision.Predicate("p", "plain").WithInstructions(
		&message.TextBlock{Text: "Is this the same as"},
		&message.ImageBlock{URL: "u"},
	)
	if len(q.Instructions) != 2 || !decision.HasMedia(q.Instructions) {
		t.Errorf("instructions = %+v", q.Instructions)
	}
	if decision.Predicate("p", "").Instructions != nil {
		t.Error("empty instructions must be nil")
	}
}

func TestStateMessagesAndBareBlocks(t *testing.T) {
	assistant := &message.Assistant{Content: message.Content{
		&message.ThinkingBlock{Thinking: "internal"},
		&message.TextBlock{Text: "reply"},
	}}
	msgs := message.MessageList{message.NewUserText("question"), assistant}

	for name, state := range map[string]any{
		"list":  msgs,
		"slice": []message.Message(msgs),
	} {
		got := decision.State(state)
		if got.Err() != nil || got.Text() != "question\nreply" {
			t.Errorf("%s: text = %q, err = %v", name, got.Text(), got.Err())
		}
	}
	if got := decision.State(assistant); got.Err() != nil || got.Text() != "reply" {
		t.Errorf("single message: text = %q, err = %v", got.Text(), got.Err())
	}

	for name, state := range map[string]any{
		"value image":    message.ImageBlock{URL: "u"},
		"value text":     message.TextBlock{Text: "t"},
		"document":       &message.DocumentBlock{Data: []byte("pdf")},
		"value document": message.DocumentBlock{Data: []byte("pdf")},
	} {
		if got := decision.State(state); got.Err() != nil || len(got.Content()) != 1 {
			t.Errorf("%s: %+v", name, got)
		}
	}

	for name, state := range map[string]any{
		"message tool": &message.Assistant{Content: message.Content{&message.ToolCall{Name: "x"}}},
	} {
		if got := decision.State(state); got.Err() == nil || !strings.Contains(got.Err().Error(), "not a valid input block") {
			t.Errorf("%s: expected a not-a-valid-input-block error, got %v", name, got.Err())
		}
	}
}

func TestInputJSON(t *testing.T) {
	structured, _ := message.NewStructured(map[string]int{"a": 1})
	in := decision.Of(&message.TextBlock{Text: "x"}, structured, &message.ImageBlock{URL: "u"})

	out, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"kind":"structured"`) || !strings.HasPrefix(string(out), "[") {
		t.Fatalf("json = %s", out)
	}

	var back decision.Input
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	if len(back.Content()) != 3 || len(back.Images()) != 1 || back.Text() != in.Text() {
		t.Errorf("round trip = %+v", back.Content())
	}

	empty, err := json.Marshal(decision.Input{})
	if err != nil || string(empty) != "[]" {
		t.Errorf("empty input = %s, %v", empty, err)
	}
	if _, err := json.Marshal(decision.State(make(chan int))); err == nil {
		t.Error("an input with an encoding error must not marshal")
	}
	if err := json.Unmarshal([]byte(`[{"kind":"tool_call","name":"x"}]`), &back); err == nil {
		t.Error("expected a non-input block to be rejected")
	}
}

func TestQuestionTaggedJSONRoundTrip(t *testing.T) {
	questions := []decision.Question{
		decision.Predicate("p", "ok?").WithCriteria("yes", "no"),
		decision.Choice("c", "pick", decision.Opt("a", "A"), decision.Opt("b", "B")),
		decision.Score("s", "rate", decision.Lvl("low", "l"), decision.Lvl("high", "h")),
		decision.Box("b", "the mug"),
	}
	for _, q := range questions {
		data, err := json.Marshal(q)
		if err != nil {
			t.Fatalf("marshal %s: %v", q.Kind(), err)
		}
		if !strings.Contains(string(data), `"type":"`+string(q.Kind())+`"`) {
			t.Fatalf("missing type tag: %s", data)
		}
		got, err := decision.UnmarshalQuestion(data)
		if err != nil {
			t.Fatalf("unmarshal %s: %v", data, err)
		}
		if got.Kind() != q.Kind() || got.Meta().Name != q.Meta().Name {
			t.Fatalf("round trip = %#v, want %#v", got, q)
		}
	}
	if _, err := decision.UnmarshalQuestion([]byte(`{"type":"nope"}`)); err == nil {
		t.Fatal("expected error for unknown type")
	}
	if _, err := decision.UnmarshalQuestion([]byte(`{`)); err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestQuestionsMarshalAsSlice(t *testing.T) {
	data, err := json.Marshal([]decision.Question{decision.Predicate("p", "x"), decision.Box("b", "y")})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"type":"predicate"`) || !strings.Contains(string(data), `"type":"box"`) {
		t.Fatalf("json = %s", data)
	}
}

func TestInputDocuments(t *testing.T) {
	in := decision.Of(
		&message.TextBlock{Text: "contract"},
		&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
		&message.ImageBlock{URL: "u"},
		&message.DocumentBlock{URL: "https://example.com/a.pdf"},
	)
	docs := in.Documents()
	if len(docs) != 2 || docs[0].MIMEType != "application/pdf" || docs[1].URL != "https://example.com/a.pdf" {
		t.Fatalf("Documents() = %+v", docs)
	}
	if !decision.HasMedia(in.Content()) || !decision.HasMedia(message.Content{&message.DocumentBlock{}}) {
		t.Error("HasMedia must report documents")
	}
	if len(decision.Text("x").Documents()) != 0 {
		t.Error("text input has no documents")
	}
}
