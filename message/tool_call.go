package message

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"

	"github.com/masterkeysrd/loom/internal/collection"
)

// ToolCallArgsError reports that the arguments streamed for a tool call do not
// parse as a JSON object. It carries the complete raw arguments so callers can
// persist them for diagnosis; the error text itself stays short.
type ToolCallArgsError struct {
	// Server is true when the call is a server-side tool call.
	Server bool

	// Index is the position of the call within the message.
	Index int

	// ID and Name identify the tool call.
	ID   string
	Name string

	// RawArgs is the complete, unmodified argument string that failed to parse.
	RawArgs string

	// Err is the underlying JSON error.
	Err error
}

func (e *ToolCallArgsError) Error() string {
	kind := "tool call"
	if e.Server {
		kind = "server tool call"
	}

	return fmt.Sprintf("%s %q (index %d) has invalid arguments (%d bytes): %v",
		kind, e.Name, e.Index, len(e.RawArgs), e.Err)
}

func (e *ToolCallArgsError) Unwrap() error { return e.Err }

// Offset returns the byte offset in RawArgs at which parsing failed, or -1 when
// the underlying error carries no position. For truncated input the offset is
// the length of RawArgs.
func (e *ToolCallArgsError) Offset() int {
	if syntax, ok := errors.AsType[*json.SyntaxError](e.Err); ok {
		return int(syntax.Offset)
	}

	return -1
}

// ToolCall represents a request from the model to invoke a tool.
// It is produced by the LLM and consumed by the tool executor.
// ToolCall implements [Block] so it can be embedded directly in [Content].
type ToolCall struct {
	// ID uniquely identifies this invocation so the result can be
	// correlated back to the call in the conversation history.
	ID string `json:"id"`

	// Name is the name of the tool to invoke.
	Name string `json:"name"`

	// Index is the position of this call within a multi-tool response.
	Index int `json:"index,omitempty"`

	// Args holds the raw arguments decoded from the model's JSON output.
	Args map[string]any `json:"args,omitempty"`

	// Extras captures any additional fields returned by the
	// model that are not explicitly defined above. This allows for forward compatibility with new features in the model's tool call output.
	Extras map[string]any `json:"extras,omitempty"`
}

func (t *ToolCall) Kind() BlockKind { return BlockKindToolCall }
func (t *ToolCall) isBlock()        {}

// ToolCallChunk is a streaming fragment of a tool call produced during an LLM stream.
// Multiple ToolCallChunks sharing the same Index are merged by [AssistantAggregator]
// into a single [ToolCall] once the stream is complete.
type ToolCallChunk struct {
	// Index identifies which tool call this fragment belongs to.
	// Matches the block index in the Anthropic streaming protocol.
	Index int `json:"index"`

	// ID is only non-empty on the first chunk (content_block_start).
	ID string `json:"id,omitempty"`

	// Name is only non-empty on the first chunk (content_block_start).
	Name string `json:"name,omitempty"`

	// ArgsChunk is a raw JSON fragment of the tool arguments (input_json_delta).
	ArgsChunk string `json:"args_chunk,omitempty"`

	// Extras captures any additional fields returned by the
	// model that are not explicitly defined above.
	Extras map[string]any `json:"extras,omitempty"`
}

func (t *ToolCallChunk) Kind() BlockKind { return BlockKindToolCallChunk }
func (t *ToolCallChunk) isBlock()        {}

// Aggregate merges another chunk into this one. Non-empty ID and Name fields
// on the incoming chunk overwrite the existing values; ArgsChunk fragments are
// concatenated in order.
func (t *ToolCallChunk) Aggregate(other *ToolCallChunk) {
	if other.ID != "" {
		t.ID = other.ID
	}
	if other.Name != "" {
		t.Name = other.Name
	}
	t.ArgsChunk += other.ArgsChunk
	t.Extras = collection.MergeMap(t.Extras, other.Extras)
}

// ToToolCall builds a complete [ToolCall] from the accumulated chunk, parsing
// the concatenated ArgsChunk as JSON into the Args map.
func (t *ToolCallChunk) ToToolCall() (*ToolCall, error) {
	args := map[string]any{}
	if t.ArgsChunk != "" {
		if err := json.Unmarshal([]byte(t.ArgsChunk), &args); err != nil {
			return nil, &ToolCallArgsError{
				Index:   t.Index,
				ID:      t.ID,
				Name:    t.Name,
				RawArgs: t.ArgsChunk,
				Err:     err,
			}
		}
	}
	return &ToolCall{
		Index:  t.Index,
		ID:     t.ID,
		Name:   t.Name,
		Args:   args,
		Extras: maps.Clone(t.Extras),
	}, nil
}

// ServerToolCall represents a request from the model to invoke a server-side tool
// (e.g. web_search, code_execution, tool_search) executed directly by the provider.
type ServerToolCall struct {
	ID     string         `json:"id"`
	Name   string         `json:"name"`
	Index  int            `json:"index,omitempty"`
	Args   map[string]any `json:"args,omitempty"`
	Extras map[string]any `json:"extras,omitempty"`
}

func (t *ServerToolCall) Kind() BlockKind { return BlockKindServerToolCall }
func (t *ServerToolCall) isBlock()        {}

// ServerToolCallChunk is a streaming fragment of a server-side tool call.
// Multiple ServerToolCallChunks sharing the same Index are merged by [AssistantAggregator]
// into a single [ServerToolCall] once the stream is complete.
type ServerToolCallChunk struct {
	Index     int            `json:"index"`
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name,omitempty"`
	ArgsChunk string         `json:"args_chunk,omitempty"`
	Extras    map[string]any `json:"extras,omitempty"`
}

func (t *ServerToolCallChunk) Kind() BlockKind { return BlockKindServerToolCallChunk }
func (t *ServerToolCallChunk) isBlock()        {}

func (t *ServerToolCallChunk) Aggregate(other *ServerToolCallChunk) {
	if other.ID != "" {
		t.ID = other.ID
	}
	if other.Name != "" {
		t.Name = other.Name
	}
	t.ArgsChunk += other.ArgsChunk
	t.Extras = collection.MergeMap(t.Extras, other.Extras)
}

func (t *ServerToolCallChunk) ToServerToolCall() (*ServerToolCall, error) {
	args := map[string]any{}
	if t.ArgsChunk != "" {
		if err := json.Unmarshal([]byte(t.ArgsChunk), &args); err != nil {
			return nil, &ToolCallArgsError{
				Server:  true,
				Index:   t.Index,
				ID:      t.ID,
				Name:    t.Name,
				RawArgs: t.ArgsChunk,
				Err:     err,
			}
		}
	}
	return &ServerToolCall{
		Index:  t.Index,
		ID:     t.ID,
		Name:   t.Name,
		Args:   args,
		Extras: maps.Clone(t.Extras),
	}, nil
}

// ServerToolResult represents the outcome of a server-side tool execution
// embedded directly within an [Assistant] message.
type ServerToolResult struct {
	ToolCallID string         `json:"tool_call_id"`
	Name       string         `json:"name,omitempty"`
	Content    Content        `json:"content,omitempty"`
	Output     any            `json:"output,omitempty"`
	IsError    bool           `json:"is_error,omitempty"`
	Partial    bool           `json:"partial,omitempty"`
	Extras     map[string]any `json:"extras,omitempty"`
}

func (t *ServerToolResult) Kind() BlockKind { return BlockKindServerToolResult }
func (t *ServerToolResult) isBlock()        {}
