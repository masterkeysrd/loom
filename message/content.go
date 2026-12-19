package message

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
)

// Content is an ordered sequence of [Block] values that makes up the body of a message.
// Most messages contain a single [TextBlock], but assistant responses may also
// include [ToolCall] blocks when the model requests tool invocations.
type Content []Block

func (c Content) Text() string {
	var sb strings.Builder
	first := true
	for _, block := range c {
		if textBlock, ok := block.(*TextBlock); ok {
			if !first {
				sb.WriteString("\n")
			}
			sb.WriteString(textBlock.Text)
			first = false
		}
	}
	return sb.String()
}

func (c Content) Thought() string {
	var sb strings.Builder
	first := true
	for _, block := range c {
		if thinkingBlock, ok := block.(*ThinkingBlock); ok {
			if !first {
				sb.WriteString("\n")
			}
			sb.WriteString(thinkingBlock.Thinking)
			first = false
		}
	}
	return sb.String()
}

// MarshalJSON customizes the JSON encoding of Content to include the block kind.
//
// The output will have the following structure:
// [
//
//	{
//	  "kind": "text",
//	  "field1": "value1",
//	  "field2": "value2"
//	},
//	...
//
// ]
func (c Content) MarshalJSON() ([]byte, error) {
	blocks := make([]json.RawMessage, len(c))
	for i, block := range c {
		data, err := json.Marshal(block)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal block: %w", err)
		}

		buf := make([]byte, 0, len(data)+len(block.Kind())+20) // extra space for kind and JSON overhead
		buf = append(buf, '{')
		buf = append(buf, fmt.Sprintf(`"kind":"%s"`, block.Kind())...)
		if len(data) > 2 {
			buf = append(buf, ',')
			buf = append(buf, data[1:len(data)-1]...)
		}
		buf = append(buf, '}')

		blocks[i] = buf
	}

	return json.Marshal(blocks)
}

// UnmarshalJSON decodes a JSON array of typed block objects back into a [Content]
// slice. Each element must carry a "kind" discriminator field that selects the
// concrete [Block] implementation used for decoding.
func (c *Content) UnmarshalJSON(data []byte) error {
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(data, &rawBlocks); err != nil {
		return fmt.Errorf("failed to unmarshal content: %w", err)
	}

	var blocks []Block
	for _, raw := range rawBlocks {
		var header struct {
			Kind BlockKind `json:"kind"`
		}
		if err := json.Unmarshal(raw, &header); err != nil {
			return fmt.Errorf("failed to unmarshal block header: %w", err)
		}

		var block Block
		switch header.Kind {
		case BlockKindText:
			block = &TextBlock{}
		case BlockKindTextAnnotationChunk:
			block = &TextAnnotationChunk{}
		case BlockKindToolCall:
			block = &ToolCall{}
		case BlockKindToolCallChunk:
			block = &ToolCallChunk{}
		case BlockKindThinking:
			block = &ThinkingBlock{}
		case BlockKindImage:
			block = &ImageBlock{}
		case BlockKindAudio:
			block = &AudioBlock{}
		case BlockKindVideo:
			block = &VideoBlock{}
		case BlockKindDocument:
			block = &DocumentBlock{}
		case BlockKindStructured:
			block = &StructuredBlock{}
		case BlockKindServerToolCall:
			block = &ServerToolCall{}
		case BlockKindServerToolCallChunk:
			block = &ServerToolCallChunk{}
		case BlockKindServerToolResult:
			block = &ServerToolResult{}
		case BlockKindToolReference:
			block = &ToolReferenceBlock{}
		case BlockKindToolDefinition:
			block = &ToolDefinitionBlock{}
		default:
			return fmt.Errorf("unknown block kind: %s", header.Kind)
		}

		if err := json.Unmarshal(raw, block); err != nil {
			return fmt.Errorf("failed to unmarshal block: %w", err)
		}

		blocks = append(blocks, block)
	}

	*c = blocks
	return nil
}

// Block is the sealed content unit that can appear inside a [Content] slice.
// Concrete implementations are [TextBlock], [ToolCall], and [ThinkingBlock].
type Block interface {
	Kind() BlockKind
	isBlock()
}

// BlockKind is the discriminator value embedded in serialised blocks so that
// [Content.UnmarshalJSON] can reconstruct the correct concrete type.
type BlockKind string

const (
	BlockKindText                BlockKind = "text"
	BlockKindTextAnnotationChunk BlockKind = "text_annotation_chunk"
	BlockKindToolCall            BlockKind = "tool_call"
	BlockKindToolCallChunk       BlockKind = "tool_call_chunk"
	BlockKindThinking            BlockKind = "thinking"
	BlockKindImage               BlockKind = "image"
	BlockKindAudio               BlockKind = "audio"
	BlockKindVideo               BlockKind = "video"
	BlockKindDocument            BlockKind = "document"
	BlockKindStructured          BlockKind = "structured"
	BlockKindServerToolCall      BlockKind = "server_tool_call"
	BlockKindServerToolCallChunk BlockKind = "server_tool_call_chunk"
	BlockKindServerToolResult    BlockKind = "server_tool_result"
	BlockKindToolReference       BlockKind = "tool_reference"
	BlockKindToolDefinition      BlockKind = "tool_definition"
)

// TextBlock is a plain-text content block. It is the most common block type,
// used for human messages, system prompts, and LLM text responses.
type TextBlock struct {
	Text        string         `json:"text"`
	Annotations Annotations    `json:"annotations,omitempty"`
	Extras      map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindText], identifying this block in serialised content.
func (b *TextBlock) Kind() BlockKind {
	return BlockKindText
}

func (b *TextBlock) isBlock() {}

// ImageBlock carries image data or a URL to an image.
type ImageBlock struct {
	Data     []byte `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URL      string `json:"url,omitempty"`
	// FileID references an image already uploaded to the provider (for example
	// an OpenAI Files API ID). IDs are issued by one provider and are only
	// valid for that provider.
	FileID string         `json:"file_id,omitempty"`
	Extras map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindImage], identifying this block in serialised content.
func (b *ImageBlock) Kind() BlockKind {
	return BlockKindImage
}

func (b *ImageBlock) isBlock() {}

// AudioBlock carries audio data or a URL to an audio file.
type AudioBlock struct {
	ID       string `json:"id,omitempty"`
	Data     []byte `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URL      string `json:"url,omitempty"`
	// FileID references audio already uploaded to the provider (for example an
	// OpenAI Files API ID). IDs are issued by one provider and are only valid
	// for that provider.
	FileID     string         `json:"file_id,omitempty"`
	Transcript string         `json:"transcript,omitempty"`
	Extras     map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindAudio], identifying this block in serialised content.
func (b *AudioBlock) Kind() BlockKind {
	return BlockKindAudio
}

func (b *AudioBlock) isBlock() {}

// VideoBlock carries video data or a URL to a video file.
type VideoBlock struct {
	Data     []byte `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URL      string `json:"url,omitempty"`
	// FileID references a video already uploaded to the provider (for example
	// an OpenAI Files API ID). IDs are issued by one provider and are only
	// valid for that provider.
	FileID string         `json:"file_id,omitempty"`
	Extras map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindVideo], identifying this block in serialised content.
func (b *VideoBlock) Kind() BlockKind {
	return BlockKindVideo
}

func (b *VideoBlock) isBlock() {}

// DocumentBlock carries document data (like PDF) or a URL to a document.
type DocumentBlock struct {
	Data     []byte `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URL      string `json:"url,omitempty"`
	// FileID references a document already uploaded to the provider (for
	// example an OpenAI Files API ID). IDs are issued by one provider and are
	// only valid for that provider.
	FileID string         `json:"file_id,omitempty"`
	Extras map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindDocument], identifying this block in serialised content.
func (b *DocumentBlock) Kind() BlockKind {
	return BlockKindDocument
}

func (b *DocumentBlock) isBlock() {}

// ExtraNameKey is the [Block] Extras key used to label a block, so that
// instructions can refer to it by name.
const ExtraNameKey = "name"

// StructuredBlock carries structured data as a JSON value. Unlike a
// [TextBlock] holding serialized JSON, providers with native structured input
// can send it as an object or array, and the value stays inspectable.
type StructuredBlock struct {
	// Value is the JSON encoding of the data.
	Value  json.RawMessage `json:"value"`
	Extras map[string]any  `json:"extras,omitempty"`
}

// NewStructured marshals v and returns a block holding it. It fails if v cannot
// be encoded as JSON, so invalid data is reported where it is built.
func NewStructured(v any) (*StructuredBlock, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, fmt.Errorf("message: failed to marshal structured value: %w", err)
	}
	return &StructuredBlock{Value: bytes.TrimSpace(buf.Bytes())}, nil
}

// Kind returns [BlockKindStructured], identifying this block in serialised content.
func (b *StructuredBlock) Kind() BlockKind {
	return BlockKindStructured
}

func (b *StructuredBlock) isBlock() {}

// Decode unmarshals the value into v.
func (b *StructuredBlock) Decode(v any) error {
	return json.Unmarshal(b.Value, v)
}

// String renders the value as indented JSON, for providers and prompts that
// only accept text.
func (b *StructuredBlock) String() string {
	if len(b.Value) == 0 {
		return "null"
	}
	var buf bytes.Buffer
	if err := json.Indent(&buf, b.Value, "", "  "); err != nil {
		return string(b.Value)
	}
	return buf.String()
}

// InputBlock is a [Block] that can be given to a model as evaluation input:
// text, structured data, media or a document. Tool calls, thinking and other
// output-only blocks do not implement it, so APIs that take an InputBlock reject them at
// compile time.
//
// It is sealed: only this package implements it.
type InputBlock interface {
	Block
	isInput()
}

// MediaContent is an [InputBlock] holding media: an [ImageBlock], [AudioBlock]
// or [VideoBlock]. Documents are not media.
//
// It is sealed: only this package implements it.
type MediaContent interface {
	InputBlock
	isMedia()
}

func (*TextBlock) isInput()       {}
func (*StructuredBlock) isInput() {}

func (*ImageBlock) isInput()    {}
func (*AudioBlock) isInput()    {}
func (*VideoBlock) isInput()    {}
func (*DocumentBlock) isInput() {}

func (*ImageBlock) isMedia() {}
func (*AudioBlock) isMedia() {}
func (*VideoBlock) isMedia() {}

var (
	_ InputBlock   = (*TextBlock)(nil)
	_ InputBlock   = (*StructuredBlock)(nil)
	_ InputBlock   = (*DocumentBlock)(nil)
	_ MediaContent = (*ImageBlock)(nil)
	_ MediaContent = (*AudioBlock)(nil)
	_ MediaContent = (*VideoBlock)(nil)
)

// ThinkingBlock carries the model's internal chain-of-thought reasoning.
// It is produced by models that support extended thinking and is surfaced as a
// first-class block so callers can inspect or display the reasoning separately
// from the final answer.
type ThinkingBlock struct {
	// ID identifies a reasoning item when the provider streams multiple items.
	ID       string         `json:"id,omitempty"`
	Thinking string         `json:"thinking"`
	Extras   map[string]any `json:"extras,omitempty"`
}

// Kind returns [BlockKindThinking], identifying this block in serialised content.
func (b *ThinkingBlock) Kind() BlockKind {
	return BlockKindThinking
}

func (b *ThinkingBlock) isBlock() {}

// ToolReferenceBlock references a deferred tool by name so that it is
// loaded into the model's active toolset on subsequent turns.
type ToolReferenceBlock struct {
	ToolName string         `json:"tool_name"`
	Extras   map[string]any `json:"extras,omitempty"`
}

func (b *ToolReferenceBlock) Kind() BlockKind {
	return BlockKindToolReference
}

func (b *ToolReferenceBlock) isBlock() {}

// ToolDefinitionBlock injects a tool definition inline mid-conversation by value
// (for tools that were not pre-registered in the initial request.Tools catalog).
type ToolDefinitionBlock struct {
	Name        string             `json:"name"`
	Description string             `json:"description,omitempty"`
	InputSchema *jsonschema.Schema `json:"input_schema,omitempty"`
	Extras      map[string]any     `json:"extras,omitempty"`
}

func (b *ToolDefinitionBlock) Kind() BlockKind {
	return BlockKindToolDefinition
}

func (b *ToolDefinitionBlock) isBlock() {}
