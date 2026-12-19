package collection

import (
	"encoding/json"
	"reflect"
	"testing"
)

type name string

func TestOrderedMapZeroValueSet(t *testing.T) {
	var m OrderedMap[string, int]
	m.Set("b", 1)
	m.Set("a", 2)
	m.Set("b", 3)
	if got, want := m.Keys(), []string{"b", "a"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("keys = %v, want %v", got, want)
	}
	if v, _ := m.Get("b"); v != 3 {
		t.Fatalf("Get(b) = %d", v)
	}
	var empty OrderedMap[string, int]
	if _, ok := empty.Get("x"); ok || empty.Len() != 0 {
		t.Fatal("zero value must be empty")
	}
	empty.Delete("x")
}

func TestOrderedMapJSON(t *testing.T) {
	var m OrderedMap[string, float64]
	m.Set("z", 1)
	m.Set("a", 2)
	out, err := json.Marshal(m)
	if err != nil || string(out) != `{"z":1,"a":2}` {
		t.Fatalf("marshal = %s, %v", out, err)
	}

	var back OrderedMap[name, int]
	if err := json.Unmarshal([]byte(`{"q":1,"b":2}`), &back); err != nil {
		t.Fatal(err)
	}
	if got, want := back.Keys(), []name{"q", "b"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("keys = %v, want %v", got, want)
	}

	var empty OrderedMap[string, int]
	if out, err := json.Marshal(empty); err != nil || string(out) != "{}" {
		t.Fatalf("empty = %s, %v", out, err)
	}

	back.Set("stale", 9)
	if err := json.Unmarshal([]byte("null"), &back); err != nil || back.Len() != 0 {
		t.Fatalf("null must reset: len=%d err=%v", back.Len(), err)
	}
	if err := json.Unmarshal([]byte(`["a"]`), &back); err == nil {
		t.Fatal("expected an error for a non-object")
	}

	var ints OrderedMap[int, int]
	ints.Set(1, 1)
	if _, err := json.Marshal(ints); err == nil {
		t.Fatal("expected an error for non-string keys")
	}
	if err := json.Unmarshal([]byte(`{"1":1}`), &ints); err == nil {
		t.Fatal("expected an error decoding into non-string keys")
	}
}
