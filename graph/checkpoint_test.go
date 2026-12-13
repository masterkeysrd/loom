package graph_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/graph"
)

func TestDiffState_EmptyBefore(t *testing.T) {
	after := graph.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`["hello"]`),
	}
	diff := graph.DiffState(nil, after)
	if len(diff) != 2 {
		t.Fatalf("expected 2 writes, got %d", len(diff))
	}
	if diff["count"].Op != graph.WriteOpSet || string(diff["count"].Value) != "1" {
		t.Errorf("unexpected count write: %+v", diff["count"])
	}
	if diff["messages"].Op != graph.WriteOpSet || string(diff["messages"].Value) != `["hello"]` {
		t.Errorf("unexpected messages write: %+v", diff["messages"])
	}
}

func TestDiffState_ArrayAppend(t *testing.T) {
	before := graph.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`[{"role":"user","content":"hi"}]`),
	}
	after := graph.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]`),
	}

	diff := graph.DiffState(before, after)
	if len(diff) != 1 {
		t.Fatalf("expected 1 write (messages only), got %d", len(diff))
	}
	w, ok := diff["messages"]
	if !ok {
		t.Fatalf("expected messages in diff")
	}
	if w.Op != graph.WriteOpAppend {
		t.Fatalf("expected op append, got %s", w.Op)
	}
	expectedDelta := `[{"role":"assistant","content":"hello"}]`
	if string(w.Value) != expectedDelta {
		t.Fatalf("expected delta %s, got %s", expectedDelta, string(w.Value))
	}

	// ApplyChannelWrite verification
	stitched, err := graph.ApplyChannelWrite(before["messages"], w)
	if err != nil {
		t.Fatalf("failed to apply channel write: %v", err)
	}
	if !bytes.Equal(stitched, after["messages"]) {
		t.Fatalf("stitched mismatch:\nGot:  %s\nWant: %s", string(stitched), string(after["messages"]))
	}
}

func TestDiffState_ArrayCompactedOrReset(t *testing.T) {
	before := graph.StateMap{
		"messages": []byte(`[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]`),
	}
	after := graph.StateMap{
		"messages": []byte(`[{"role":"system","content":"summary"}]`),
	}

	diff := graph.DiffState(before, after)
	if len(diff) != 1 {
		t.Fatalf("expected 1 write, got %d", len(diff))
	}
	w := diff["messages"]
	if w.Op != graph.WriteOpSet {
		t.Fatalf("expected op set for compacted array, got %s", w.Op)
	}
	if !bytes.Equal(w.Value, after["messages"]) {
		t.Fatalf("expected value to be full after array")
	}

	stitched, err := graph.ApplyChannelWrite(before["messages"], w)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(stitched, after["messages"]) {
		t.Fatalf("stitched mismatch")
	}
}

func TestApplyChannelWrite_ChainedAppends(t *testing.T) {
	step0 := []byte(`["msg0"]`)

	delta1 := graph.ChannelWrite{
		Op:    graph.WriteOpAppend,
		Value: []byte(`["msg1"]`),
	}
	step1, err := graph.ApplyChannelWrite(step0, delta1)
	if err != nil {
		t.Fatal(err)
	}
	if string(step1) != `["msg0","msg1"]` {
		t.Fatalf("unexpected step1: %s", string(step1))
	}

	delta2 := graph.ChannelWrite{
		Op:    graph.WriteOpAppend,
		Value: []byte(`["msg2","msg3"]`),
	}
	step2, err := graph.ApplyChannelWrite(step1, delta2)
	if err != nil {
		t.Fatal(err)
	}
	if string(step2) != `["msg0","msg1","msg2","msg3"]` {
		t.Fatalf("unexpected step2: %s", string(step2))
	}
}

func TestChannelWrite_JSONRoundTrip(t *testing.T) {
	cw := graph.ChannelWrite{
		Op:    graph.WriteOpAppend,
		Value: []byte(`[{"id":1}]`),
	}
	data, err := json.Marshal(cw)
	if err != nil {
		t.Fatal(err)
	}
	expectedJSON := `{"op":"append","value":[{"id":1}]}`
	if string(data) != expectedJSON {
		t.Fatalf("expected %s, got %s", expectedJSON, string(data))
	}

	var restored graph.ChannelWrite
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	if restored.Op != cw.Op || !bytes.Equal(restored.Value, cw.Value) {
		t.Fatalf("mismatch after unmarshal: %+v", restored)
	}
}

func TestApplyChannelWrites_ParityAndEdgeCases(t *testing.T) {
	cases := []struct {
		name    string
		writes  []graph.ChannelWrite
		wantErr bool
	}{
		{
			name:   "empty",
			writes: nil,
		},
		{
			name: "single set",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`["a"]`)},
			},
		},
		{
			name: "chained appends",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`["msg0"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["msg1"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["msg2","msg3"]`)},
			},
		},
		{
			name: "empty array seed followed by appends",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`[]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`[]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["first"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["second"]`)},
			},
		},
		{
			name: "empty append no-op preserves seed",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`{"k":1}`)},
				{Op: graph.WriteOpAppend, Value: []byte(`[]`)},
			},
		},
		{
			name: "empty byte seed replaced by next append",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: nil},
				{Op: graph.WriteOpAppend, Value: []byte(`["a"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["b"]`)},
			},
		},
		{
			name: "mid-stream reset drops prior writes",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`["old1"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["old2"]`)},
				{Op: graph.WriteOpSet, Value: []byte(`["summary"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["new1"]`)},
			},
		},
		{
			name: "invalid append delta",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`["a"]`)},
				{Op: graph.WriteOpAppend, Value: []byte(`{"not":"array"}`)},
			},
			wantErr: true,
		},
		{
			name: "append to non-array base",
			writes: []graph.ChannelWrite{
				{Op: graph.WriteOpSet, Value: []byte(`{"not":"array"}`)},
				{Op: graph.WriteOpAppend, Value: []byte(`["a"]`)},
			},
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var seq []byte
			var seqErr error
			for _, w := range tc.writes {
				seq, seqErr = graph.ApplyChannelWrite(seq, w)
				if seqErr != nil {
					break
				}
			}

			got, err := graph.ApplyChannelWrites(tc.writes)
			if tc.wantErr {
				if err == nil || seqErr == nil {
					t.Fatalf("wantErr=true, got batchErr=%v seqErr=%v", err, seqErr)
				}
				return
			}
			if err != nil || seqErr != nil {
				t.Fatalf("unexpected error: batchErr=%v seqErr=%v", err, seqErr)
			}
			if !bytes.Equal(got, seq) {
				t.Fatalf("ApplyChannelWrites = %q, want %q", string(got), string(seq))
			}
		})
	}
}

func makeBenchChannelWrites(steps, payloadSize int) []graph.ChannelWrite {
	pad := strings.Repeat("x", payloadSize)
	writes := make([]graph.ChannelWrite, steps)
	writes[0] = graph.ChannelWrite{
		Op:    graph.WriteOpSet,
		Value: []byte(fmt.Sprintf(`[{"i":0,"body":%q}]`, pad)),
	}
	for i := 1; i < steps; i++ {
		writes[i] = graph.ChannelWrite{
			Op:    graph.WriteOpAppend,
			Value: []byte(fmt.Sprintf(`[{"i":%d,"body":%q}]`, i, pad)),
		}
	}
	return writes
}

func BenchmarkApplyChannelWrite_Sequential(b *testing.B) {
	writes := makeBenchChannelWrites(200, 4096)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var cur []byte
		var err error
		for _, w := range writes {
			cur, err = graph.ApplyChannelWrite(cur, w)
			if err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkApplyChannelWrites_Batch(b *testing.B) {
	writes := makeBenchChannelWrites(200, 4096)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := graph.ApplyChannelWrites(writes); err != nil {
			b.Fatal(err)
		}
	}
}

type customUnmarshalState struct {
	Value string
}

func (c *customUnmarshalState) UnmarshalJSON(data []byte) error {
	var raw struct {
		Value string `json:"value"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	c.Value = "custom:" + raw.Value
	return nil
}

func TestRecomposeState(t *testing.T) {
	t.Run("struct with tags and ignored field", func(t *testing.T) {
		type sample struct {
			Step     int      `json:"step"`
			Messages []string `json:"messages,omitempty"`
			Ignored  int      `json:"-"`
			unexp    string
		}

		orig := sample{
			Step:     7,
			Messages: []string{"a", "b"},
			Ignored:  99,
			unexp:    "secret",
		}
		channels, err := graph.DecomposeState(orig)
		if err != nil {
			t.Fatal(err)
		}

		var got sample
		if err := graph.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		want := sample{Step: 7, Messages: []string{"a", "b"}}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	})

	t.Run("pointer to struct", func(t *testing.T) {
		type ptrState struct {
			Name string `json:"name"`
		}
		channels := graph.StateMap{"name": []byte(`"alice"`)}

		var got *ptrState
		if err := graph.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if got == nil || got.Name != "alice" {
			t.Fatalf("got %+v, want &{Name:alice}", got)
		}
	})

	t.Run("non-struct root channel", func(t *testing.T) {
		orig := map[string]int{"x": 42}
		channels, err := graph.DecomposeState(orig)
		if err != nil {
			t.Fatal(err)
		}
		var got map[string]int
		if err := graph.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, orig) {
			t.Fatalf("got %v, want %v", got, orig)
		}
	})

	t.Run("custom json.Unmarshaler fallback", func(t *testing.T) {
		channels := graph.StateMap{"value": []byte(`"ok"`)}
		var got customUnmarshalState
		if err := graph.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if got.Value != "custom:ok" {
			t.Fatalf("got %q, want custom:ok", got.Value)
		}
	})

	t.Run("empty state map", func(t *testing.T) {
		type s struct{ N int }
		var got s
		if err := graph.RecomposeState(nil, &got); err != nil {
			t.Fatal(err)
		}
		if got.N != 0 {
			t.Fatalf("got %+v, want zero value", got)
		}
	})
}
