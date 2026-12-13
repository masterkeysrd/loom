package checkpoint

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"time"
)

// ErrNotFound is returned when no checkpoint exists for the requested [Location].
var ErrNotFound = errors.New("checkpoint not found")

// Location is a composite key that uniquely identifies a single checkpoint
// within a thread. When CheckpointID is empty, the most recent checkpoint in
// the thread and namespace is targeted.
type Location struct {
	// ThreadID is the ID of the thread that this checkpoint belongs to.
	ThreadID string `json:"thread_id"`

	// CheckpointNS is the namespace of the checkpoint (empty for the root graph).
	CheckpointNS string `json:"checkpoint_ns"`

	// CheckpointID is the unique identifier (UUIDv7) of the checkpoint.
	CheckpointID string `json:"checkpoint_id"`
}

// Info holds the lightweight metadata envelope of a checkpoint without
// reconstructing its channel State blobs.
type Info struct {
	Location  Location        `json:"location"`
	Parent    *Location       `json:"parent,omitempty"`
	Next      []string        `json:"next"`
	Timestamp time.Time       `json:"timestamp"`
	Metadata  json.RawMessage `json:"metadata,omitempty"`
}

// ListOptions configures [Checkpointer.List] queries.
type ListOptions struct {
	ThreadID     string
	CheckpointNS string
	// Before restricts results to checkpoints strictly older than this
	// checkpoint ID (exclusive cursor for pagination).
	Before string
	// Limit caps the number of returned headers. Non-positive returns all
	// matching checkpoints.
	Limit int
}

// Checkpointer is the persistence interface for graph execution state.
// Implementations are responsible for durable storage of each checkpoint so
// that a graph can be resumed after a process restart or an interrupt.
type Checkpointer interface {
	// Load retrieves the full checkpoint (including reconstructed channel
	// state) identified by loc. Returns nil, nil when no matching checkpoint
	// is found.
	Load(ctx context.Context, loc Location) (*Checkpoint, error)

	// LoadMetadata retrieves the lightweight checkpoint header identified by
	// loc without reading or stitching channel state blobs. Returns nil, nil
	// when no matching checkpoint is found.
	LoadMetadata(ctx context.Context, loc Location) (*Info, error)

	// List returns checkpoint headers matching opts ordered newest-first
	// (checkpoint_id DESC) without reading channel state blobs.
	List(ctx context.Context, opts ListOptions) ([]Info, error)

	// Record persists a checkpoint created during graph execution.
	Record(ctx context.Context, cp Checkpoint) error

	// DeleteThread removes all checkpoints, writes, and blobs belonging to
	// threadID across all namespaces.
	DeleteThread(ctx context.Context, threadID string) error
}

// Noop is the default [Checkpointer] used when no persistent checkpointer is
// configured. Reads report no checkpoints and writes/deletes are no-ops.
type Noop struct{}

var _ Checkpointer = Noop{}

// Load implements [Checkpointer] and always returns nil, nil.
func (Noop) Load(context.Context, Location) (*Checkpoint, error) {
	return nil, nil
}

// LoadMetadata implements [Checkpointer] and always returns nil, nil.
func (Noop) LoadMetadata(context.Context, Location) (*Info, error) {
	return nil, nil
}

// List implements [Checkpointer] and always returns nil, nil.
func (Noop) List(context.Context, ListOptions) ([]Info, error) {
	return nil, nil
}

// Record implements [Checkpointer] and is a no-op.
func (Noop) Record(context.Context, Checkpoint) error {
	return nil
}

// DeleteThread implements [Checkpointer] and is a no-op.
func (Noop) DeleteThread(context.Context, string) error {
	return nil
}

// WriteOp describes how a channel write is applied during checkpoint state reconstruction.
type WriteOp string

const (
	// WriteOpSet replaces the channel's value with a new full seed value.
	WriteOpSet WriteOp = "set"
	// WriteOpAppend appends a JSON array delta to the channel's prior JSON array value.
	WriteOpAppend WriteOp = "append"
)

// ChannelWrite represents a single channel mutation recorded in a checkpoint step.
type ChannelWrite struct {
	Op    WriteOp `json:"op"`
	Value []byte  `json:"value"`
}

// MarshalJSON marshals ChannelWrite ensuring Value is emitted as raw JSON.
func (cw ChannelWrite) MarshalJSON() ([]byte, error) {
	type rawCW struct {
		Op    WriteOp         `json:"op"`
		Value json.RawMessage `json:"value"`
	}
	val := json.RawMessage("null")
	if len(cw.Value) > 0 {
		val = json.RawMessage(cw.Value)
	}
	return json.Marshal(rawCW{
		Op:    cw.Op,
		Value: val,
	})
}

// UnmarshalJSON unmarshals ChannelWrite preserving raw JSON in Value.
func (cw *ChannelWrite) UnmarshalJSON(data []byte) error {
	type rawCW struct {
		Op    WriteOp         `json:"op"`
		Value json.RawMessage `json:"value"`
	}
	var r rawCW
	if err := json.Unmarshal(data, &r); err != nil {
		return err
	}
	cw.Op = r.Op
	cw.Value = []byte(r.Value)
	return nil
}

// StateMap is a map of channel names to JSON bytes.
type StateMap map[string][]byte

// MarshalJSON marshals StateMap into a JSON object of raw JSON fields rather than base64 strings.
func (sm StateMap) MarshalJSON() ([]byte, error) {
	if sm == nil {
		return []byte("null"), nil
	}
	raw := make(map[string]json.RawMessage, len(sm))
	for k, v := range sm {
		raw[k] = json.RawMessage(v)
	}
	return json.Marshal(raw)
}

// UnmarshalJSON unmarshals a JSON object of raw JSON fields into StateMap.
func (sm *StateMap) UnmarshalJSON(data []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*sm = make(StateMap, len(raw))
	for k, v := range raw {
		(*sm)[k] = []byte(v)
	}
	return nil
}

// Checkpoint is the serializable form of a graph snapshot, written to and read
// from a [Checkpointer]. State is stored as raw JSON so checkpointer backends
// remain decoupled from the concrete graph State type.
type Checkpoint struct {
	Location      Location                `json:"location"`
	Parent        *Location               `json:"parent,omitempty"`
	State         StateMap                `json:"state"`
	ChannelWrites map[string]ChannelWrite `json:"channel_writes,omitempty"`
	Next          []string                `json:"next"`
	Timestamp     time.Time               `json:"timestamp"`
	Metadata      json.RawMessage         `json:"metadata,omitempty"`
}

// Metadata holds execution metadata for a checkpoint.
type Metadata struct {
	Node   string         `json:"node,omitempty"`
	Source string         `json:"source"`
	Writes map[string]any `json:"writes"`
	Step   int            `json:"step"`
}

// DiffState computes the channel-level difference between before and after states.
// When before is empty, all channels in after are recorded as WriteOpSet seeds.
// For array channels where after is an append to before, WriteOpAppend is used with
// only the new delta elements.
func DiffState(before, after StateMap) map[string]ChannelWrite {
	writes := make(map[string]ChannelWrite)
	if len(after) == 0 {
		return writes
	}
	if len(before) == 0 {
		for k, v := range after {
			writes[k] = ChannelWrite{
				Op:    WriteOpSet,
				Value: v,
			}
		}
		return writes
	}

	for k, afterData := range after {
		beforeData, exists := before[k]
		if exists && bytes.Equal(beforeData, afterData) {
			continue
		}

		if exists {
			if delta, ok := extractJSONArrayAppend(beforeData, afterData); ok {
				writes[k] = ChannelWrite{
					Op:    WriteOpAppend,
					Value: delta,
				}
				continue
			}
		}

		writes[k] = ChannelWrite{
			Op:    WriteOpSet,
			Value: afterData,
		}
	}
	return writes
}

func extractJSONArrayAppend(beforeData, afterData []byte) ([]byte, bool) {
	b := bytes.TrimSpace(beforeData)
	a := bytes.TrimSpace(afterData)

	if len(b) <= 2 || b[0] != '[' || b[len(b)-1] != ']' {
		return nil, false
	}
	if len(a) <= len(b)+1 || a[0] != '[' || a[len(a)-1] != ']' {
		return nil, false
	}
	if !bytes.HasPrefix(a, b[:len(b)-1]) || a[len(b)-1] != ',' {
		return nil, false
	}
	appended := a[len(b) : len(a)-1]
	if len(bytes.TrimSpace(appended)) == 0 {
		return nil, false
	}

	delta := make([]byte, 0, len(a)-len(b)+1)
	delta = append(delta, '[')
	delta = append(delta, a[len(b):]...)
	return delta, true
}

// ApplyChannelWrite applies a single channel mutation to the current channel data.
// If w.Op is WriteOpAppend, the JSON array delta is stitched onto current.
// Otherwise, a copy of w.Value replaces current.
func ApplyChannelWrite(current []byte, w ChannelWrite) ([]byte, error) {
	if w.Op != WriteOpAppend || len(current) == 0 {
		valCopy := make([]byte, len(w.Value))
		copy(valCopy, w.Value)
		return valCopy, nil
	}

	curr := bytes.TrimSpace(current)
	val := bytes.TrimSpace(w.Value)

	if bytes.Equal(val, []byte("[]")) {
		valCopy := make([]byte, len(current))
		copy(valCopy, current)
		return valCopy, nil
	}
	if len(val) <= 2 || val[0] != '[' || val[len(val)-1] != ']' {
		return nil, fmt.Errorf("invalid append delta JSON array: %s", string(w.Value))
	}
	if bytes.Equal(curr, []byte("[]")) {
		valCopy := make([]byte, len(val))
		copy(valCopy, val)
		return valCopy, nil
	}
	if len(curr) < 2 || curr[0] != '[' || curr[len(curr)-1] != ']' {
		return nil, fmt.Errorf("cannot append delta to non-array JSON: %s", string(current))
	}

	out := make([]byte, 0, len(curr)+len(val)-1)
	out = append(out, curr[:len(curr)-1]...)
	out = append(out, ',')
	out = append(out, val[1:]...)
	return out, nil
}

// ApplyChannelWrites applies a chronological sequence of writes for a single
// channel in one O(n) pass. It produces the same result as invoking
// [ApplyChannelWrite] for each write in order, while allocating a single
// pre-sized output buffer for consecutive [WriteOpAppend] deltas instead of
// copying the accumulated JSON array on every step.
func ApplyChannelWrites(writes []ChannelWrite) ([]byte, error) {
	if len(writes) == 0 {
		return nil, nil
	}

	// Any non-append write resets the channel state, so only writes from the
	// last reset onward contribute to the final value.
	seedIdx := 0
	for i, write := range slices.Backward(writes) {
		if write.Op != WriteOpAppend {
			seedIdx = i
			break
		}
	}

	// An empty seed is replaced by the next write (matching ApplyChannelWrite's
	// len(current) == 0 branch).
	for seedIdx < len(writes)-1 && len(writes[seedIdx].Value) == 0 {
		seedIdx++
	}

	seed := writes[seedIdx].Value
	if seedIdx == len(writes)-1 {
		out := make([]byte, len(seed))
		copy(out, seed)
		return out, nil
	}

	trimmedSeed := bytes.TrimSpace(seed)
	base := trimmedSeed
	hasBase := !bytes.Equal(trimmedSeed, []byte("[]"))
	replacedEmptySeed := false
	validatedBase := false

	appends := writes[seedIdx+1:]
	deltas := make([][]byte, 0, len(appends))
	extraLen := 0

	for _, w := range appends {
		val := bytes.TrimSpace(w.Value)
		if bytes.Equal(val, []byte("[]")) {
			continue
		}
		if len(val) <= 2 || val[0] != '[' || val[len(val)-1] != ']' {
			return nil, fmt.Errorf("invalid append delta JSON array: %s", string(w.Value))
		}
		if !hasBase {
			base = val
			hasBase = true
			replacedEmptySeed = true
			validatedBase = true
			continue
		}
		if !validatedBase {
			if len(base) < 2 || base[0] != '[' || base[len(base)-1] != ']' {
				return nil, fmt.Errorf("cannot append delta to non-array JSON: %s", string(seed))
			}
			validatedBase = true
		}
		deltas = append(deltas, val)
		extraLen += len(val) - 1
	}

	if len(deltas) == 0 {
		src := seed
		if replacedEmptySeed {
			src = base
		}
		out := make([]byte, len(src))
		copy(out, src)
		return out, nil
	}

	out := make([]byte, 0, len(base)+extraLen)
	out = append(out, base[:len(base)-1]...)
	for _, d := range deltas {
		out = append(out, ',')
		out = append(out, d[1:len(d)-1]...)
	}
	out = append(out, ']')
	return out, nil
}

// DecomposeState decomposes the state into a map of channel names to JSON bytes.
// Each exported field in the state struct represents a channel. If the state is not a struct,
// it falls back to a single "__root__" channel.
func DecomposeState(state any) (StateMap, error) {
	if state == nil {
		return nil, nil
	}

	// Try to resolve pointers/interfaces to the underlying concrete value.
	v := reflect.ValueOf(state)
	for v.Kind() == reflect.Pointer || v.Kind() == reflect.Interface {
		if v.IsNil() {
			return nil, nil
		}
		v = v.Elem()
	}

	if v.Kind() != reflect.Struct {
		// Fallback to single "__root__" channel if not a struct
		data, err := json.Marshal(state)
		if err != nil {
			return nil, err
		}
		return StateMap{"__root__": data}, nil
	}

	channels := make(StateMap)
	t := v.Type()
	for i := 0; i < v.NumField(); i++ {
		field := t.Field(i)
		if field.PkgPath != "" {
			continue // skip unexported fields
		}

		name := field.Name
		if tag := field.Tag.Get("json"); tag != "" && tag != "-" {
			parts := strings.Split(tag, ",")
			if parts[0] != "" {
				name = parts[0]
			}
		}

		val := v.Field(i).Interface()
		data, err := json.Marshal(val)
		if err != nil {
			return nil, fmt.Errorf("marshal field %q: %w", field.Name, err)
		}
		channels[name] = data
	}

	return channels, nil
}

var jsonUnmarshalerType = reflect.TypeFor[json.Unmarshaler]()

// RecomposeState populates dst (a non-nil pointer to the target state value)
// directly from channels without marshaling channels back into a combined JSON
// object. It is the inverse of [DecomposeState].
func RecomposeState(channels StateMap, dst any) error {
	if len(channels) == 0 {
		return nil
	}

	rv := reflect.ValueOf(dst)
	if rv.Kind() != reflect.Pointer || rv.IsNil() {
		return fmt.Errorf("recompose state: dst must be a non-nil pointer")
	}

	// Custom UnmarshalJSON on the target type expects the combined JSON object.
	if rv.Type().Implements(jsonUnmarshalerType) {
		return recomposeFallback(channels, dst)
	}

	v := rv.Elem()
	if v.Kind() == reflect.Pointer {
		if v.IsNil() {
			v.Set(reflect.New(v.Type().Elem()))
		}
		if v.Type().Implements(jsonUnmarshalerType) {
			return recomposeFallback(channels, dst)
		}
		v = v.Elem()
	}

	if v.Kind() != reflect.Struct {
		if root, ok := channels["__root__"]; ok {
			return json.Unmarshal(root, dst)
		}
		return recomposeFallback(channels, dst)
	}

	t := v.Type()
	for i := range v.NumField() {
		field := t.Field(i)
		if field.PkgPath != "" {
			continue
		}

		tag := field.Tag.Get("json")
		if tag == "-" {
			continue
		}

		name := field.Name
		if tag != "" {
			parts := strings.Split(tag, ",")
			if parts[0] != "" {
				name = parts[0]
			}
		}

		raw, ok := channels[name]
		if !ok || len(raw) == 0 {
			continue
		}

		if err := json.Unmarshal(raw, v.Field(i).Addr().Interface()); err != nil {
			return fmt.Errorf("unmarshal field %q: %w", field.Name, err)
		}
	}

	return nil
}

func recomposeFallback(channels StateMap, dst any) error {
	data, err := json.Marshal(channels)
	if err != nil {
		return fmt.Errorf("marshal checkpoint state map: %w", err)
	}
	return json.Unmarshal(data, dst)
}
