package checkpoint_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/checkpoint"
)

func TestDiffState_EmptyBefore(t *testing.T) {
	after := checkpoint.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`["hello"]`),
	}
	diff := checkpoint.DiffState(nil, after)
	if len(diff) != 2 {
		t.Fatalf("expected 2 writes, got %d", len(diff))
	}
	if diff["count"].Op != checkpoint.WriteOpSet || string(diff["count"].Value) != "1" {
		t.Errorf("unexpected count write: %+v", diff["count"])
	}
	if diff["messages"].Op != checkpoint.WriteOpSet || string(diff["messages"].Value) != `["hello"]` {
		t.Errorf("unexpected messages write: %+v", diff["messages"])
	}
}

func TestDiffState_ArrayAppend(t *testing.T) {
	before := checkpoint.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`[{"role":"user","content":"hi"}]`),
	}
	after := checkpoint.StateMap{
		"count":    []byte("1"),
		"messages": []byte(`[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]`),
	}

	diff := checkpoint.DiffState(before, after)
	if len(diff) != 1 {
		t.Fatalf("expected 1 write (messages only), got %d", len(diff))
	}
	w, ok := diff["messages"]
	if !ok {
		t.Fatalf("expected messages in diff")
	}
	if w.Op != checkpoint.WriteOpAppend {
		t.Fatalf("expected op append, got %s", w.Op)
	}
	expectedDelta := `[{"role":"assistant","content":"hello"}]`
	if string(w.Value) != expectedDelta {
		t.Fatalf("expected delta %s, got %s", expectedDelta, string(w.Value))
	}

	// ApplyChannelWrite verification
	stitched, err := checkpoint.ApplyChannelWrite(before["messages"], w)
	if err != nil {
		t.Fatalf("failed to apply channel write: %v", err)
	}
	if !bytes.Equal(stitched, after["messages"]) {
		t.Fatalf("stitched mismatch:\nGot:  %s\nWant: %s", string(stitched), string(after["messages"]))
	}
}

func TestDiffState_ArrayCompactedOrReset(t *testing.T) {
	before := checkpoint.StateMap{
		"messages": []byte(`[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]`),
	}
	after := checkpoint.StateMap{
		"messages": []byte(`[{"role":"system","content":"summary"}]`),
	}

	diff := checkpoint.DiffState(before, after)
	if len(diff) != 1 {
		t.Fatalf("expected 1 write, got %d", len(diff))
	}
	w := diff["messages"]
	if w.Op != checkpoint.WriteOpSet {
		t.Fatalf("expected op set for compacted array, got %s", w.Op)
	}
	if !bytes.Equal(w.Value, after["messages"]) {
		t.Fatalf("expected value to be full after array")
	}

	stitched, err := checkpoint.ApplyChannelWrite(before["messages"], w)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(stitched, after["messages"]) {
		t.Fatalf("stitched mismatch")
	}
}

func TestApplyChannelWrite_ChainedAppends(t *testing.T) {
	step0 := []byte(`["msg0"]`)

	delta1 := checkpoint.ChannelWrite{
		Op:    checkpoint.WriteOpAppend,
		Value: []byte(`["msg1"]`),
	}
	step1, err := checkpoint.ApplyChannelWrite(step0, delta1)
	if err != nil {
		t.Fatal(err)
	}
	if string(step1) != `["msg0","msg1"]` {
		t.Fatalf("unexpected step1: %s", string(step1))
	}

	delta2 := checkpoint.ChannelWrite{
		Op:    checkpoint.WriteOpAppend,
		Value: []byte(`["msg2","msg3"]`),
	}
	step2, err := checkpoint.ApplyChannelWrite(step1, delta2)
	if err != nil {
		t.Fatal(err)
	}
	if string(step2) != `["msg0","msg1","msg2","msg3"]` {
		t.Fatalf("unexpected step2: %s", string(step2))
	}
}

func TestChannelWrite_JSONRoundTrip(t *testing.T) {
	cw := checkpoint.ChannelWrite{
		Op:    checkpoint.WriteOpAppend,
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

	var restored checkpoint.ChannelWrite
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
		writes  []checkpoint.ChannelWrite
		wantErr bool
	}{
		{
			name:   "empty",
			writes: nil,
		},
		{
			name: "single set",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`["a"]`)},
			},
		},
		{
			name: "chained appends",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`["msg0"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["msg1"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["msg2","msg3"]`)},
			},
		},
		{
			name: "empty array seed followed by appends",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`[]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`[]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["first"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["second"]`)},
			},
		},
		{
			name: "empty append no-op preserves seed",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`{"k":1}`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`[]`)},
			},
		},
		{
			name: "empty byte seed replaced by next append",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: nil},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["a"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["b"]`)},
			},
		},
		{
			name: "mid-stream reset drops prior writes",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`["old1"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["old2"]`)},
				{Op: checkpoint.WriteOpSet, Value: []byte(`["summary"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["new1"]`)},
			},
		},
		{
			name: "invalid append delta",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`["a"]`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`{"not":"array"}`)},
			},
			wantErr: true,
		},
		{
			name: "append to non-array base",
			writes: []checkpoint.ChannelWrite{
				{Op: checkpoint.WriteOpSet, Value: []byte(`{"not":"array"}`)},
				{Op: checkpoint.WriteOpAppend, Value: []byte(`["a"]`)},
			},
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var seq []byte
			var seqErr error
			for _, w := range tc.writes {
				seq, seqErr = checkpoint.ApplyChannelWrite(seq, w)
				if seqErr != nil {
					break
				}
			}

			got, err := checkpoint.ApplyChannelWrites(tc.writes)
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

func makeBenchChannelWrites(steps, payloadSize int) []checkpoint.ChannelWrite {
	pad := strings.Repeat("x", payloadSize)
	writes := make([]checkpoint.ChannelWrite, steps)
	writes[0] = checkpoint.ChannelWrite{
		Op:    checkpoint.WriteOpSet,
		Value: []byte(fmt.Sprintf(`[{"i":0,"body":%q}]`, pad)),
	}
	for i := 1; i < steps; i++ {
		writes[i] = checkpoint.ChannelWrite{
			Op:    checkpoint.WriteOpAppend,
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
			cur, err = checkpoint.ApplyChannelWrite(cur, w)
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
		if _, err := checkpoint.ApplyChannelWrites(writes); err != nil {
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
		channels, err := checkpoint.DecomposeState(orig)
		if err != nil {
			t.Fatal(err)
		}

		var got sample
		if err := checkpoint.RecomposeState(channels, &got); err != nil {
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
		channels := checkpoint.StateMap{"name": []byte(`"alice"`)}

		var got *ptrState
		if err := checkpoint.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if got == nil || got.Name != "alice" {
			t.Fatalf("got %+v, want &{Name:alice}", got)
		}
	})

	t.Run("non-struct root channel", func(t *testing.T) {
		orig := map[string]int{"x": 42}
		channels, err := checkpoint.DecomposeState(orig)
		if err != nil {
			t.Fatal(err)
		}
		var got map[string]int
		if err := checkpoint.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, orig) {
			t.Fatalf("got %v, want %v", got, orig)
		}
	})

	t.Run("custom json.Unmarshaler fallback", func(t *testing.T) {
		channels := checkpoint.StateMap{"value": []byte(`"ok"`)}
		var got customUnmarshalState
		if err := checkpoint.RecomposeState(channels, &got); err != nil {
			t.Fatal(err)
		}
		if got.Value != "custom:ok" {
			t.Fatalf("got %q, want custom:ok", got.Value)
		}
	})

	t.Run("empty state map", func(t *testing.T) {
		type s struct{ N int }
		var got s
		if err := checkpoint.RecomposeState(nil, &got); err != nil {
			t.Fatal(err)
		}
		if got.N != 0 {
			t.Fatalf("got %+v, want zero value", got)
		}
	})
}
