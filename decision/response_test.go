package decision_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/decision"
)

func TestBoundingBoxRectAndJSON(t *testing.T) {
	b := decision.BoundingBox{Top: 0.25, Bottom: 0.82, Left: 0.44, Right: 0.84}
	left, top, right, bottom := b.Rect(1000, 500)
	if left != 440 || top != 125 || right != 840 || bottom != 410 {
		t.Fatalf("Rect = %d %d %d %d", left, top, right, bottom)
	}

	out, err := json.Marshal(decision.BoxAnswer{AnswerMeta: decision.AnswerMeta{Name: "mug"}, Box: &b})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"box":{"top":0.25,"bottom":0.82,"left":0.44,"right":0.84}`) {
		t.Fatalf("json = %s", out)
	}
	out, _ = json.Marshal(decision.PredicateAnswer{AnswerMeta: decision.AnswerMeta{Name: "p"}})
	if strings.Contains(string(out), `"box"`) {
		t.Fatalf("box must be omitted for other answers: %s", out)
	}
}

func TestAnswerTaggedJSONRoundTrip(t *testing.T) {
	b := decision.BoundingBox{Top: 0.1, Bottom: 0.9, Left: 0.2, Right: 0.8}
	answers := []decision.Answer{
		decision.PredicateAnswer{AnswerMeta: decision.AnswerMeta{Name: "p", Confidence: 0.5}, Probability: 0.7},
		decision.ChoiceAnswer{AnswerMeta: decision.AnswerMeta{Name: "c"}, Choice: "a", ChoiceProbabilities: []decision.OptionProbability{{Value: "a", Probability: 1}}},
		decision.ScoreAnswer{AnswerMeta: decision.AnswerMeta{Name: "s"}, Score: 1, ScoreProbabilities: []decision.LevelProbability{{Index: 0, Label: "l", Probability: 1}}},
		decision.BoxAnswer{AnswerMeta: decision.AnswerMeta{Name: "b"}, Box: &b},
	}
	for _, a := range answers {
		data, err := json.Marshal(a)
		if err != nil {
			t.Fatal(err)
		}
		got, err := decision.UnmarshalAnswer(data)
		if err != nil {
			t.Fatalf("unmarshal %s: %v", data, err)
		}
		if got.Kind() != a.Kind() || got.Meta() != a.Meta() {
			t.Fatalf("round trip = %#v, want %#v", got, a)
		}
	}
	if _, err := decision.UnmarshalAnswer([]byte(`{"type":"x"}`)); err == nil {
		t.Fatal("expected error for unknown type")
	}
}

func TestResponseTypedHelpers(t *testing.T) {
	resp := &decision.Response{Answers: map[string]decision.Answer{
		"p": decision.PredicateAnswer{Probability: 0.9},
		"c": decision.ChoiceAnswer{Choice: "a"},
		"s": decision.ScoreAnswer{Score: 2},
		"b": decision.BoxAnswer{},
	}}
	if a, ok := resp.Predicate("p"); !ok || a.Probability != 0.9 {
		t.Errorf("Predicate = %+v, %v", a, ok)
	}
	if a, ok := resp.Choice("c"); !ok || a.Choice != "a" {
		t.Errorf("Choice = %+v, %v", a, ok)
	}
	if a, ok := resp.Score("s"); !ok || a.Score != 2 {
		t.Errorf("Score = %+v, %v", a, ok)
	}
	if _, ok := resp.Box("b"); !ok {
		t.Error("Box not found")
	}
	if _, ok := resp.Choice("p"); ok {
		t.Error("wrong kind must not match")
	}
	if _, ok := resp.Predicate("missing"); ok {
		t.Error("missing must not match")
	}
	var nilResp *decision.Response
	if _, ok := nilResp.Box("b"); ok {
		t.Error("nil response must not match")
	}
}

func TestRefusedAnswer(t *testing.T) {
	for _, q := range []decision.Question{decision.Predicate("p", ""), decision.Choice("c", ""), decision.Score("s", ""), decision.Box("b", "")} {
		a := decision.RefusedAnswer(q)
		if a.Kind() != q.Kind() || !a.Meta().Refused || a.Meta().Name != q.Meta().Name {
			t.Errorf("RefusedAnswer(%s) = %#v", q.Kind(), a)
		}
	}
}
