package loomtypesafe

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestQuestionUnion(t *testing.T) {
	out, err := json.Marshal(question{Noul: &noulQuestion{Instructions: jsonString("Is it?")}})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := string(out), `{"instructions":"Is it?","type":"noul"}`; got != want {
		t.Fatalf("marshal = %s, want %s", got, want)
	}

	if _, err := json.Marshal(question{}); err == nil {
		t.Fatal("expected an error when no variant is set")
	}
	both := question{Noul: &noulQuestion{}, Box: &boxQuestion{}}
	if _, err := json.Marshal(both); err == nil {
		t.Fatal("expected an error when two variants are set")
	}

	var q question
	if err := json.Unmarshal([]byte(`{"type":"box","instructions":"where"}`), &q); err != nil {
		t.Fatal(err)
	}
	if q.Box == nil || q.Noul != nil {
		t.Fatalf("decoded variant = %+v", q)
	}
	if err := json.Unmarshal([]byte(`{"type":"mystery"}`), &q); err == nil {
		t.Fatal("expected an error for an unknown type")
	}
}

func TestAnswerUnionDecodesEveryVariant(t *testing.T) {
	body := `{"model":"jev-1.16.0","answers":{
		"n":{"type":"noul","noul":0.9},
		"c":{"type":"choice","choice":"a","confidence":0.8,"probabilities":{"b":0.1,"a":0.9}},
		"s":{"type":"score","score":1.5,"confidence":0.7,"legend":{"0":"low","1":"high"},"probabilities":{"0":0.2,"1":0.8}},
		"b":{"type":"box","box":{"top":0.1,"bottom":0.5,"left":0.2,"right":0.6},"confidence":null}
	},"usage":{"input_tokens":10,"output_tokens":2}}`

	var resp systemOneResponse
	if err := json.Unmarshal([]byte(body), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Usage.InputTokens != 10 || resp.Usage.OutputTokens != 2 {
		t.Fatalf("usage = %+v", resp.Usage)
	}
	if got, want := resp.Answers.Keys(), []string{"n", "c", "s", "b"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("answer order = %v, want %v", got, want)
	}

	n, _ := resp.Answers.Get("n")
	c, _ := resp.Answers.Get("c")
	s, _ := resp.Answers.Get("s")
	b, _ := resp.Answers.Get("b")
	if n.Noul == nil || c.Choice == nil || s.Score == nil || b.Box == nil {
		t.Fatalf("variants not decoded: %+v %+v %+v %+v", n, c, s, b)
	}
	if b.Box.Confidence != nil || b.Box.Box.Bottom != 0.5 {
		t.Fatalf("box = %+v", b.Box)
	}
	if got, want := c.Choice.Probabilities.Keys(), []string{"b", "a"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("choice probability order = %v, want %v", got, want)
	}
}
