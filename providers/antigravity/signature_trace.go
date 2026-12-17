package loomantigravity

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"hash"
	"io"
	"maps"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
	"github.com/masterkeysrd/loom/providers/internal/citations"
)

type signatureTracer struct {
	writer   io.Writer
	mu       sync.Mutex
	key      [32]byte
	requests atomic.Uint64
}

func newSignatureTracer(w io.Writer) *signatureTracer {
	if w == nil {
		return nil
	}
	t := &signatureTracer{writer: w}
	rand.Read(t.key[:])
	return t
}

type signatureRequest struct {
	*signatureTracer
	id       uint64
	model    string
	frame    int
	layout   citations.Layout
	thoughts map[int]*tracedThought
}

type tracedThought struct {
	text      hash.Hash
	size      int
	signature traceDigest
	origin    string
}

type traceDigest struct {
	Bytes int    `json:"bytes"`
	HMAC  string `json:"hmac,omitempty"`
}

func shortDigest(h hash.Hash, size int) traceDigest {
	if size == 0 {
		return traceDigest{}
	}
	return traceDigest{Bytes: size, HMAC: hex.EncodeToString(h.Sum(nil)[:12])}
}

func (t *signatureTracer) digest(s string) traceDigest {
	if s == "" {
		return traceDigest{}
	}
	h := hmac.New(sha256.New, t.key[:])
	_, _ = io.WriteString(h, s)
	return shortDigest(h, len(s))
}

func (t *signatureTracer) start(model string, req *sdk.GenerateContentRequest) *signatureRequest {
	r := &signatureRequest{signatureTracer: t, id: t.requests.Add(1), model: model}
	var modelParts []sdk.Part
	for turn, content := range req.Contents {
		if content.Role == "model" {
			modelParts = content.Parts
		}
		for i, part := range content.Parts {
			var record map[string]any
			switch {
			case content.Role == "model":
				record = r.part(part)
			case content.Role == "user" && part.FunctionResponse != nil:
				record = traceFunctionResponse(part.FunctionResponse, modelParts)
			default:
				continue
			}
			record["turn"], record["part"] = turn, i
			r.emit("outgoing", record)
		}
	}
	return r
}

func (r *signatureRequest) emit(direction string, record map[string]any) {
	record["direction"], record["request"], record["model"] = direction, r.id, r.model
	r.mu.Lock()
	defer r.mu.Unlock()
	_ = json.NewEncoder(r.writer).Encode(record)
}

func (r *signatureRequest) part(p sdk.Part) map[string]any {
	kind := "empty"
	switch {
	case p.FunctionCall != nil:
		kind = "function_call"
	case p.FunctionResponse != nil:
		kind = "function_response"
	case p.InlineData != nil:
		kind = "inline_data"
	case p.FileData != nil:
		kind = "file_data"
	case p.Thought:
		kind = "thinking"
	case p.Text != "":
		kind = "text"
	case p.ThoughtSignature != "":
		kind = "signature_only"
	}
	record := map[string]any{"kind": kind, "thought": p.Thought, "text": r.digest(p.Text), "signature": r.digest(p.ThoughtSignature)}
	if call := p.FunctionCall; call != nil {
		record["id_present"] = call.ID != ""
		record["name_present"] = call.Name != ""
		record["args_would_serialize"] = len(call.Args) > 0
	}
	return record
}

func traceFunctionResponse(resp *sdk.FunctionResponse, modelParts []sdk.Part) map[string]any {
	var idMatch, nameMatch bool
	for _, part := range modelParts {
		call := part.FunctionCall
		if call == nil || resp.ID == "" || call.ID != resp.ID {
			continue
		}
		idMatch = true
		if resp.Name != "" && call.Name == resp.Name {
			nameMatch = true
			break
		}
	}
	return map[string]any{
		"kind": "function_response", "id_present": resp.ID != "", "name_present": resp.Name != "",
		"call_id_match": idMatch, "call_name_match": nameMatch, "response_is_object": resp.Response != nil,
	}
}

func (r *signatureRequest) incoming(resp *sdk.GenerateContentResponse) {
	for index, candidate := range resp.Candidates {
		if candidate == nil || candidate.Content == nil {
			continue
		}
		if candidate.Index != nil {
			index = *candidate.Index
		}
		for i, part := range candidate.Content.Parts {
			record := r.part(part)
			record["frame"], record["candidate"], record["part"] = r.frame, index, i
			r.emit("incoming", record)
		}
	}
	r.frame++
}

func (r *signatureRequest) mapped(chunk message.AssistantChunk) {
	for _, block := range chunk.Content {
		index, _ := r.layout.Observe(block)
		b, ok := block.(*message.ThinkingBlock)
		if !ok {
			continue
		}
		if r.thoughts == nil {
			r.thoughts = make(map[int]*tracedThought)
		}
		t := r.thoughts[index]
		if t == nil {
			t = &tracedThought{text: hmac.New(sha256.New, r.key[:])}
			r.thoughts[index] = t
		}
		_, _ = io.WriteString(t.text, b.Thinking)
		t.size += len(b.Thinking)
		if sig, ok := b.Extras[ThoughtSignatureKey].(string); ok {
			t.signature = r.digest(sig)
		}
		if origin, ok := b.Extras[claudeSignatureModelKey].(string); ok {
			t.origin = "different_model"
			if origin == r.model {
				t.origin = "same_model"
			}
		}
	}
}

func (r *signatureRequest) finish() {
	for _, index := range slices.Sorted(maps.Keys(r.thoughts)) {
		t := r.thoughts[index]
		r.emit("assembled", map[string]any{
			"block": index, "kind": "thinking", "thought": true,
			"text": shortDigest(t.text, t.size), "signature": t.signature, "origin": t.origin,
		})
	}
	r.thoughts = nil
	r.layout = citations.Layout{}
}
