package loomantigravity

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
	"sync"
	"testing"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
)

type signatureTraceRow struct {
	Request                             int
	Model, Direction, Kind, Origin      string
	Turn, Part, Block, Candidate, Frame int
	Text, Signature                     traceDigest
	IDPresent                           *bool `json:"id_present"`
	NamePresent                         *bool `json:"name_present"`
	ArgsWouldSerialize                  *bool `json:"args_would_serialize"`
	CallIDMatch                         *bool `json:"call_id_match"`
	CallNameMatch                       *bool `json:"call_name_match"`
	ResponseIsObject                    *bool `json:"response_is_object"`
}

func decodeTrace(t *testing.T, log *bytes.Buffer) []signatureTraceRow {
	t.Helper()
	if strings.Contains(log.String(), "PRIVATE-") {
		t.Fatal("private fixture value in trace")
	}
	var rows []signatureTraceRow
	for dec := json.NewDecoder(log); ; {
		var row signatureTraceRow
		err := dec.Decode(&row)
		if err == io.EOF {
			return rows
		}
		if err != nil {
			t.Fatal(err)
		}
		rows = append(rows, row)
	}
}

func requireTraceField[T comparable](t *testing.T, field string, got, want T) {
	t.Helper()
	if got != want {
		t.Fatalf("unexpected %s", field)
	}
}

func TestSignatureTraceRoundTrip(t *testing.T) {
	mock := newReplayTransport(t)
	if mock.provider.signatures != nil {
		t.Fatal("tracing enabled by default")
	}
	var log bytes.Buffer
	mock.provider.signatures = newSignatureTracer(&log)
	const first = "PRIVATE-first"
	const second = "PRIVATE-second"
	const sig = "PRIVATE-signature"
	user := message.NewUserText("PRIVATE-prompt")
	call := &sdk.FunctionCall{
		ID:   "PRIVATE-id",
		Name: "PRIVATE-tool",
		Args: map[string]any{"PRIVATE-arg": "PRIVATE-value"},
	}
	assistant := mock.turn(t, "reviewer", message.MessageList{user},
		replayFrame{part: sdk.Part{Thought: true, Text: first}},
		replayFrame{part: sdk.Part{Thought: true, Text: second}},
		replayFrame{part: sdk.Part{ThoughtSignature: sig}},
		replayFrame{part: sdk.Part{FunctionCall: call}},
	)
	result := &message.Tool{
		ToolCallID: call.ID,
		Name:       call.Name,
		Content:    message.Content{&message.TextBlock{Text: "PRIVATE-result"}},
	}
	mock.turn(t, "reviewer", message.MessageList{user, assistant, result})
	var incoming, assembled, outgoing []signatureTraceRow
	for _, row := range decodeTrace(t, &log) {
		if row.Model != replayClaudeModel {
			t.Fatal("missing resolved trace model")
		}
		switch row.Direction {
		case "incoming":
			incoming = append(incoming, row)
		case "assembled":
			assembled = append(assembled, row)
		case "outgoing":
			outgoing = append(outgoing, row)
		default:
			t.Fatal("unexpected direction")
		}
	}
	requireTraceField(t, "incoming count", len(incoming), 4)
	requireTraceField(t, "assembled count", len(assembled), 1)
	requireTraceField(t, "outgoing count", len(outgoing), 3)

	raw := incoming[2]
	requireTraceField(t, "incoming kind", raw.Kind, "signature_only")
	requireTraceField(t, "incoming frame", raw.Frame, 2)
	requireTraceField(t, "incoming request", raw.Request, 1)
	requireTraceField(t, "signature byte count", raw.Signature.Bytes, len(sig))
	requireTraceField(t, "signature fingerprint length", len(raw.Signature.HMAC), 24)

	pair := assembled[0]
	requireTraceField(t, "assembled request", pair.Request, 1)
	requireTraceField(t, "assembled block", pair.Block, 0)
	requireTraceField(t, "assembled origin", pair.Origin, "same_model")
	requireTraceField(t, "thought byte count", pair.Text.Bytes, len(first+second))
	requireTraceField(t, "thought fingerprint length", len(pair.Text.HMAC), 24)
	requireTraceField(t, "assembled signature", pair.Signature, raw.Signature)

	replay := outgoing[0]
	requireTraceField(t, "replay request", replay.Request, 2)
	requireTraceField(t, "replay turn", replay.Turn, 1)
	requireTraceField(t, "replay part", replay.Part, 0)
	requireTraceField(t, "replay kind", replay.Kind, "thinking")
	requireTraceField(t, "replay thought", replay.Text, pair.Text)
	requireTraceField(t, "replay signature", replay.Signature, pair.Signature)
	for _, row := range []signatureTraceRow{incoming[3], outgoing[1]} {
		requireTraceField(t, "tool kind", row.Kind, "function_call")
		requireTraceBool(t, "id_present", row.IDPresent, true)
		requireTraceBool(t, "name_present", row.NamePresent, true)
		requireTraceBool(t, "args_would_serialize", row.ArgsWouldSerialize, true)
	}
	response := outgoing[2]
	requireTraceField(t, "response turn", response.Turn, 2)
	requireTraceField(t, "response part", response.Part, 0)
	requireTraceField(t, "response kind", response.Kind, "function_response")
	requireTraceBool(t, "call_id_match", response.CallIDMatch, true)
	requireTraceBool(t, "call_name_match", response.CallNameMatch, true)
	requireTraceBool(t, "response_is_object", response.ResponseIsObject, true)
}

func requireTraceBool(t *testing.T, field string, got *bool, want bool) {
	t.Helper()
	if got == nil || *got != want {
		t.Fatalf("expected %s=%t", field, want)
	}
}

func TestSignatureTraceToolCorrelation(t *testing.T) {
	const id, other = "PRIVATE-id", "PRIVATE-other"
	const name = "PRIVATE-name"
	call := func(id, name string) sdk.Part {
		return sdk.Part{FunctionCall: &sdk.FunctionCall{ID: id, Name: name, Args: map[string]any{}}}
	}
	result := func(id, name string) sdk.Part {
		return sdk.Part{FunctionResponse: &sdk.FunctionResponse{ID: id, Name: name}}
	}
	var log bytes.Buffer
	newSignatureTracer(&log).start("model", &sdk.GenerateContentRequest{
		SystemInstruction: &sdk.Content{Parts: []sdk.Part{{Text: "PRIVATE-system"}}},
		Contents: []sdk.Content{
			{Role: "model", Parts: []sdk.Part{call(id, name), call(other, ""), call("", name)}},
			{Role: "user", Parts: []sdk.Part{{Text: "PRIVATE-user"}, result(other, ""), result(id, name), result("", name), result(id, "PRIVATE-wrong")}},
			{Role: "model", Parts: []sdk.Part{call(other, name)}},
			{Role: "user", Parts: []sdk.Part{result(id, name)}},
		},
	})
	rows := decodeTrace(t, &log)
	requireTraceField(t, "tool row count", len(rows), 9)
	requireTraceBool(t, "args_would_serialize", rows[0].ArgsWouldSerialize, false)
	requireTraceBool(t, "name_present", rows[1].NamePresent, false)
	requireTraceBool(t, "id_present", rows[2].IDPresent, false)
	for _, tc := range []struct {
		row                                        int
		idPresent, namePresent, idMatch, nameMatch bool
	}{
		{3, true, false, true, false},
		{4, true, true, true, true},
		{5, false, true, false, false},
		{6, true, true, true, false},
		{8, true, true, false, false},
	} {
		row := rows[tc.row]
		requireTraceField(t, "response kind", row.Kind, "function_response")
		requireTraceBool(t, "id_present", row.IDPresent, tc.idPresent)
		requireTraceBool(t, "name_present", row.NamePresent, tc.namePresent)
		requireTraceBool(t, "call_id_match", row.CallIDMatch, tc.idMatch)
		requireTraceBool(t, "call_name_match", row.CallNameMatch, tc.nameMatch)
		requireTraceBool(t, "response_is_object", row.ResponseIsObject, false)
	}
}

func TestSignatureTraceInterleavedThinking(t *testing.T) {
	var log bytes.Buffer
	tracer := newSignatureTracer(&log)
	r := tracer.start("model", &sdk.GenerateContentRequest{})
	agg := message.NewAssistantAggregator()
	for _, block := range []message.Block{
		&message.ThinkingBlock{ID: "PRIVATE-id-a", Thinking: "PRIVATE-first"},
		&message.ThinkingBlock{ID: "PRIVATE-id-b", Thinking: "PRIVATE-second"},
		&message.TextBlock{Text: "PRIVATE-visible"},
		&message.ThinkingBlock{ID: "PRIVATE-id-a", Thinking: "PRIVATE-tail", Extras: map[string]any{ThoughtSignatureKey: "PRIVATE-sig-a"}},
		&message.TextBlock{Text: "PRIVATE-visible-tail"},
		&message.ThinkingBlock{ID: "PRIVATE-id-b", Extras: map[string]any{ThoughtSignatureKey: "PRIVATE-sig-b"}},
		&message.ThinkingBlock{Thinking: "PRIVATE-last"},
	} {
		chunk := message.AssistantChunk{Content: message.Content{block}}
		agg.Add(&chunk)
		r.mapped(chunk)
	}
	requireTraceField(t, "assembled output before finish", log.Len(), 0)
	r.finish()
	blocks, err := agg.GetBlocks()
	if err != nil {
		t.Fatal(err)
	}
	rows := decodeTrace(t, &log)
	if len(rows) != 3 {
		t.Fatal("expected three assembled thoughts")
	}
	for i, wantIndex := range []int{0, 1, 3} {
		row := rows[i]
		requireTraceField(t, "assembled block order", row.Block, wantIndex)
		b, ok := blocks[row.Block].(*message.ThinkingBlock)
		if !ok {
			t.Fatal("incorrect assembled block position")
		}
		sig, _ := b.Extras[ThoughtSignatureKey].(string)
		requireTraceField(t, "aggregated thought", row.Text, tracer.digest(b.Thinking))
		requireTraceField(t, "aggregated signature", row.Signature, tracer.digest(sig))
	}
}

func TestSignatureTraceProviderIsolationAndConcurrency(t *testing.T) {
	var log bytes.Buffer
	tracer := newSignatureTracer(&log)
	const text = "PRIVATE-fragment"
	if tracer.digest(text) == newSignatureTracer(io.Discard).digest(text) {
		t.Fatal("distinct providers share a fingerprint")
	}
	req := sdk.GenerateContentRequest{Contents: []sdk.Content{{Role: "model", Parts: []sdk.Part{{Text: text}}}}}
	const count = 32
	var wg sync.WaitGroup
	for range count {
		wg.Go(func() { tracer.start("model", &req) })
	}
	wg.Wait()
	rows := decodeTrace(t, &log)
	if len(rows) != count {
		t.Fatal("concurrent trace lost records")
	}
	seen := make(map[int]bool)
	for _, row := range rows {
		requireTraceField(t, "concurrent text fingerprint", row.Text, tracer.digest(text))
		if row.Request < 1 || row.Request > count {
			t.Fatal("request counter out of range")
		}
		if seen[row.Request] {
			t.Fatal("duplicate request counter")
		}
		seen[row.Request] = true
	}
}
