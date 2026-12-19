package loomtypesafe

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/masterkeysrd/loom/decision"
)

func wireOf(q decision.Question) (question, error) {
	return toWireQuestion(q, newAssetSet())
}

func TestToWireQuestionPreservesChoiceAndLevelOrder(t *testing.T) {
	wire, err := wireOf(decision.Choice("q", "pick",
		decision.Opt("zebra", "striped"),
		decision.Opt("apple", ""),
		decision.Opt("mango", "tropical"),
	))
	if err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(wire)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"criteria":{"zebra":"striped","apple":null,"mango":"tropical"},"instructions":"pick","type":"choice"}`
	if string(out) != want {
		t.Fatalf("choice = %s\nwant    %s", out, want)
	}

	score, err := wireOf(decision.Score("s", "rate", decision.Lvl("low", "bad"), decision.Lvl("high", "")))
	if err != nil {
		t.Fatal(err)
	}
	out, err = json.Marshal(score)
	if err != nil {
		t.Fatal(err)
	}
	want = `{"criteria":["low: bad","high"],"instructions":"rate","type":"score"}`
	if string(out) != want {
		t.Fatalf("score = %s\nwant    %s", out, want)
	}

	noul, err := wireOf(decision.Predicate("n", "yes?").WithCriteria("t", ""))
	if err != nil {
		t.Fatal(err)
	}
	out, err = json.Marshal(noul)
	if err != nil {
		t.Fatal(err)
	}
	want = `{"criteria":{"true":"t"},"instructions":"yes?","type":"noul"}`
	if string(out) != want {
		t.Fatalf("noul = %s\nwant    %s", out, want)
	}

	if _, err := wireOf(nil); err == nil {
		t.Fatal("expected an error for a missing question")
	}
}

func TestToDecisionResponseHandlesProbabilitiesAndUnsupportedAnswers(t *testing.T) {
	var resp systemOneResponse
	body := `{"model":"jev-1.16.0","answers":{
		"c":{"type":"choice","choice":"a","confidence":0.8,"probabilities":{"zz":0.05,"a":0.9,"b":0.05}},
		"s":{"type":"score","score":0.4,"confidence":0.6,"legend":{"0":"low","1":"high"},"probabilities":{"0":0.7,"1":0.3}}
	},"usage":{"input_tokens":4,"output_tokens":1}}`
	if err := json.Unmarshal([]byte(body), &resp); err != nil {
		t.Fatal(err)
	}

	req := &decision.Request{
		Model: "jev-latest",
		Questions: []decision.Question{
			decision.Choice("c", "", decision.Opt("b", ""), decision.Opt("a", "")),
			decision.Score("s", ""),
		},
	}
	out, err := toDecisionResponse(&resp, req)
	if err != nil {
		t.Fatal(err)
	}
	if out.Model != "jev-1.16.0" || out.Metrics.TotalTokens != 5 {
		t.Fatalf("response = %+v", out)
	}

	c, _ := out.Choice("c")
	var values []string
	for _, p := range c.ChoiceProbabilities {
		values = append(values, p.Value)
	}
	if want := []string{"b", "a", "zz"}; !reflect.DeepEqual(values, want) {
		t.Fatalf("choice option order = %v, want %v (declared options first, extras sorted)", values, want)
	}
	if c.Prob(c.Choice) != 0.9 || c.Confidence != 0.8 {
		t.Fatalf("choice = %+v", c)
	}

	s, _ := out.Score("s")
	if len(s.ScoreProbabilities) != 2 || s.ScoreProbabilities[0].Label != "low" || s.ScoreProbabilities[1].Probability != 0.3 {
		t.Fatalf("score probabilities = %+v", s.ScoreProbabilities)
	}

	var withBox systemOneResponse
	boxBody := `{"model":"m","answers":{"b":{"type":"box","box":{"top":0.1,"bottom":0.5,"left":0.2,"right":0.6},"confidence":0.5},"n":{"type":"box","box":{"top":0,"bottom":1,"left":0,"right":1},"confidence":null}},"usage":{"input_tokens":1,"output_tokens":1}}`
	if err := json.Unmarshal([]byte(boxBody), &withBox); err != nil {
		t.Fatal(err)
	}
	boxOut, err := toDecisionResponse(&withBox, &decision.Request{Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := boxOut.Box("b")
	if b.Box == nil || *b.Box != (decision.BoundingBox{Top: 0.1, Bottom: 0.5, Left: 0.2, Right: 0.6}) || b.Confidence != 0.5 {
		t.Fatalf("box answer = %+v", b)
	}
	if n, _ := boxOut.Box("n"); n.Box == nil || n.Confidence != 0 {
		t.Fatalf("null confidence must decode to zero, got %+v", n)
	}
}

func TestAPIErrorMessage(t *testing.T) {
	cases := map[string]string{
		`{"error":"legacy message"}`: "legacy message",
		`{"detail":"plain detail"}`:  "plain detail",
		`{"detail":{"error_type":"authentication_error","message":"Must supply an API key! Check your request and try again."}}`:                             "Must supply an API key! Check your request and try again.",
		`{"detail":[{"loc":["body","questions","a","type"],"msg":"Field required","type":"missing"},{"loc":["body","model"],"msg":"Too short","type":"x"}]}`: "body.questions.a.type: Field required; body.model: Too short",
		`not json`:      "not json",
		`{"detail":{}}`: `{"detail":{}}`,
	}
	for body, want := range cases {
		if got := apiErrorMessage([]byte(body)); got != want {
			t.Errorf("apiErrorMessage(%s) = %q, want %q", body, got, want)
		}
	}
}
