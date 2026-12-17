package message

import (
	"fmt"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/internal/collection"
)

// IsStreamableAudioMIME reports whether mimeType identifies a raw or
// frame-streamable audio format whose consecutive chunks can be concatenated
// directly by appending raw bytes. Container formats with file headers (such as
// WAV, FLAC, or MP4) return false.
func IsStreamableAudioMIME(mimeType string) bool {
	lower := strings.ToLower(strings.TrimSpace(mimeType))
	base, _, _ := strings.Cut(lower, ";")
	base = strings.TrimSpace(base)
	switch base {
	case "audio/l16", "audio/pcm", "audio/mpeg", "audio/mp3", "audio/aac", "audio/ogg", "audio/opus":
		return true
	default:
		return false
	}
}

// AssistantAggregator accumulates a stream of [AssistantChunk] values into
// coherent content blocks. Consecutive text chunks are merged into a single
// [TextBlock], and consecutive thinking chunks are merged into a single
// [ThinkingBlock], to avoid excessive fragmentation when the full response is
// assembled after streaming. ToolCallChunk and ServerToolCallChunk fragments
// are merged by index into complete [ToolCall] and [ServerToolCall] blocks in place.
type AssistantAggregator struct {
	id            string
	metadata      map[string]any
	blocks        []Block
	annotationErr error
	metrics       *TokenMetrics
	done          bool
	doneReason    string
}

// NewAssistantAggregator returns an empty [AssistantAggregator] ready to accept chunks.
func NewAssistantAggregator() *AssistantAggregator {
	return &AssistantAggregator{
		blocks: make([]Block, 0),
	}
}

// Reset clears all accumulated blocks, metadata, metrics, and completion state
// so the aggregator can accumulate a fresh message from scratch.
func (a *AssistantAggregator) Reset() {
	a.id = ""
	a.metadata = nil
	a.blocks = a.blocks[:0]
	a.annotationErr = nil
	a.metrics = nil
	a.done = false
	a.doneReason = ""
}

// Add incorporates all blocks from chunk into the aggregator.
// If chunk.Reset is set, any previously accumulated message state is discarded first.
// If the chunk carries non-nil Metrics they are accumulated into the running totals.
func (a *AssistantAggregator) Add(chunk *AssistantChunk) {
	if chunk.Reset {
		a.Reset()
	}

	if a.id == "" {
		a.id = chunk.ID
	}

	if chunk.Done {
		a.done = true
		a.doneReason = chunk.DoneReason
	}

	for _, block := range chunk.Content {
		a.upsert(block)
	}
	a.metadata = collection.MergeMap(a.metadata, chunk.Metadata)
	if chunk.Metrics != nil {
		if a.metrics == nil {
			a.metrics = &TokenMetrics{}
		}
		// Streaming chunks report cumulative token metrics. We overwrite the running total
		// with the latest non-nil metrics instead of adding them, which avoids double-counting
		// on providers that emit usage metadata on every chunk (e.g., Gemini).
		*a.metrics = *chunk.Metrics
	}
}

func (a *AssistantAggregator) Build() (*Assistant, error) {
	blocks, err := a.GetBlocks()
	if err != nil {
		return nil, fmt.Errorf("failed to build assistant message: %w", err)
	}

	return &Assistant{
		Base: Base{
			ID:       a.id,
			Metadata: a.metadata,
		},
		Content:    blocks,
		Metrics:    a.metrics,
		Done:       a.done,
		DoneReason: a.doneReason,
	}, nil
}

func (a *AssistantAggregator) ID() string {
	return a.id
}

// GetBlocks flushes any pending tool call chunks and server tool call chunks into
// complete blocks in place, and returns the fully merged slice of content blocks.
func (a *AssistantAggregator) GetBlocks() ([]Block, error) {
	if a.annotationErr != nil {
		return nil, a.annotationErr
	}
	blocks := make([]Block, len(a.blocks))
	for i, b := range a.blocks {
		switch block := b.(type) {
		case *TextBlock, *ThinkingBlock, *AudioBlock:
			blocks[i] = CloneBlock(block)
		case *ToolCallChunk:
			tc, err := block.ToToolCall()
			if err != nil {
				return nil, fmt.Errorf("failed to convert tool call chunk to tool call: %w", err)
			}
			blocks[i] = tc
		case *ServerToolCallChunk:
			stc, err := block.ToServerToolCall()
			if err != nil {
				return nil, fmt.Errorf("failed to convert server tool call chunk to server tool call: %w", err)
			}
			blocks[i] = stc
		default:
			blocks[i] = block
		}
	}
	return blocks, nil
}

// GetMetrics returns the token metrics collected from the stream, or nil if
// no metrics were reported.
func (a *AssistantAggregator) GetMetrics() *TokenMetrics {
	return a.metrics
}

func (a *AssistantAggregator) addText(fragment *TextBlock) {
	if n := len(a.blocks); n > 0 {
		if text, ok := a.blocks[n-1].(*TextBlock); ok {
			annotations := fragment.Annotations.cloneAt(len(text.Text))
			text.Annotations = append(text.Annotations, annotations...)
			text.Text += fragment.Text
			text.Extras = collection.MergeMap(text.Extras, fragment.Extras)
			return
		}
	}
	a.blocks = append(a.blocks, CloneBlock(fragment))
}

func (a *AssistantAggregator) annotateText(update *TextAnnotationChunk) error {
	index := update.BlockIndex
	if index < 0 || index >= len(a.blocks) {
		return fmt.Errorf("text annotation targets missing block %d", index)
	}
	text, ok := a.blocks[index].(*TextBlock)
	if !ok {
		return fmt.Errorf("text annotation targets %s block %d", a.blocks[index].Kind(), index)
	}
	text.Annotations = append(text.Annotations, update.Annotations.Clone()...)
	return nil
}

// restartsToolCall reports whether an incoming chunk starts a different tool
// call than the one already accumulated at the same index. This happens when a
// provider re-streams a message after an aborted attempt: the stale partial
// arguments must be discarded rather than concatenated with the new ones.
func restartsToolCall(currentID, incomingID string) bool {
	return currentID != "" && incomingID != "" && currentID != incomingID
}

func (a *AssistantAggregator) upsert(incoming Block) {
	switch incoming := incoming.(type) {
	case *TextBlock:
		a.addText(incoming)
	case *TextAnnotationChunk:
		if a.annotationErr == nil {
			a.annotationErr = a.annotateText(incoming)
		}
	case *ThinkingBlock:
		for _, existing := range slices.Backward(a.blocks) {
			thinking, ok := existing.(*ThinkingBlock)
			if ok && thinking.ID == incoming.ID {
				thinking.Thinking += incoming.Thinking
				thinking.Extras = collection.MergeMap(thinking.Extras, incoming.Extras)
				return
			}
			if incoming.ID == "" {
				break
			}
		}
		a.blocks = append(a.blocks, CloneBlock(incoming))
	case *ToolCallChunk:
		for i, v := range slices.Backward(a.blocks) {
			pt, ok := v.(*ToolCallChunk)
			if !ok || pt.Index != incoming.Index {
				continue
			}

			if restartsToolCall(pt.ID, incoming.ID) {
				fresh := &ToolCallChunk{Index: incoming.Index}
				fresh.Aggregate(incoming)
				a.blocks[i] = fresh

				return
			}

			pt.Aggregate(incoming)

			return
		}
		pt := &ToolCallChunk{Index: incoming.Index}
		pt.Aggregate(incoming)
		a.blocks = append(a.blocks, pt)
	case *ServerToolCallChunk:
		for i, v := range slices.Backward(a.blocks) {
			pt, ok := v.(*ServerToolCallChunk)
			if !ok || pt.Index != incoming.Index {
				continue
			}

			if restartsToolCall(pt.ID, incoming.ID) {
				fresh := &ServerToolCallChunk{Index: incoming.Index}
				fresh.Aggregate(incoming)
				a.blocks[i] = fresh

				return
			}

			pt.Aggregate(incoming)

			return
		}
		pt := &ServerToolCallChunk{Index: incoming.Index}
		pt.Aggregate(incoming)
		a.blocks = append(a.blocks, pt)
	case *ServerToolResult:
		if incoming.ToolCallID != "" {
			for i, v := range slices.Backward(a.blocks) {
				existing, ok := v.(*ServerToolResult)
				if ok && existing.ToolCallID == incoming.ToolCallID {
					a.blocks[i] = CloneBlock(incoming)
					return
				}
			}
		}
		a.blocks = append(a.blocks, CloneBlock(incoming))
	case *AudioBlock:
		if incoming == nil {
			return
		}
		if incoming.ID != "" {
			for _, existing := range slices.Backward(a.blocks) {
				audio, ok := existing.(*AudioBlock)
				if ok && audio.ID == incoming.ID {
					if len(incoming.Data) > 0 {
						audio.Data = append(audio.Data, incoming.Data...)
					}
					if audio.MIMEType == "" && incoming.MIMEType != "" {
						audio.MIMEType = incoming.MIMEType
					}
					if audio.URL == "" && incoming.URL != "" {
						audio.URL = incoming.URL
					}
					if incoming.Transcript != "" {
						audio.Transcript += incoming.Transcript
					}
					audio.Extras = collection.MergeMap(audio.Extras, incoming.Extras)
					return
				}
			}
		} else if n := len(a.blocks); n > 0 {
			if prev, ok := a.blocks[n-1].(*AudioBlock); ok &&
				prev.ID == "" &&
				prev.URL == "" &&
				incoming.URL == "" &&
				IsStreamableAudioMIME(prev.MIMEType) &&
				strings.EqualFold(prev.MIMEType, incoming.MIMEType) {
				prev.Data = append(prev.Data, incoming.Data...)
				prev.Transcript += incoming.Transcript
				prev.Extras = collection.MergeMap(prev.Extras, incoming.Extras)
				return
			}
		}
		a.blocks = append(a.blocks, CloneBlock(incoming))
	default:
		// Make a defensive copy of incoming block so two aggregators
		// sharing a chunk stream do not mutate shared pointers.
		a.blocks = append(a.blocks, CloneBlock(incoming))
	}
}
