package message

var _ Message = (*Assistant)(nil)

// Assistant is the message type that represents a response from the AI model.
type Assistant struct {
	Base `json:",inline"`

	Content    Content       `json:"content"`
	Metrics    *TokenMetrics `json:"metrics,omitempty"`
	Done       bool          `json:"done"`
	DoneReason string        `json:"done_reason,omitempty"`
}

func NewAssistantText(text string) *Assistant {
	return &Assistant{
		Content: Content{
			&TextBlock{Text: text},
		},
	}
}

// Role returns [RoleAssistant].
func (a *Assistant) Role() Role {
	return RoleAssistant
}

// GetContent returns the content blocks of the assistant message.
func (a *Assistant) GetContent() Content {
	return a.Content
}

// WithExtension returns the message with the given provider-specific extension set.
func (a *Assistant) WithExtension(ext Extension) *Assistant {
	a.AddExtension(ext)
	return a
}

func (a *Assistant) isMessage() {}

// ToolCalls returns all [ToolCall] blocks present in the assistant's content.
func (a *Assistant) ToolCalls() []*ToolCall {
	var calls []*ToolCall
	for _, b := range a.Content {
		if tc, ok := b.(*ToolCall); ok {
			calls = append(calls, tc)
		}
	}
	return calls
}

// ServerToolCalls returns all [ServerToolCall] blocks present in the assistant's content.
func (a *Assistant) ServerToolCalls() []*ServerToolCall {
	var calls []*ServerToolCall
	for _, b := range a.Content {
		if tc, ok := b.(*ServerToolCall); ok {
			calls = append(calls, tc)
		}
	}
	return calls
}

// ServerToolResults returns all [ServerToolResult] blocks present in the assistant's content.
func (a *Assistant) ServerToolResults() []*ServerToolResult {
	var results []*ServerToolResult
	for _, b := range a.Content {
		if tr, ok := b.(*ServerToolResult); ok {
			results = append(results, tr)
		}
	}
	return results
}

// Images returns all [ImageBlock] values present in the assistant's content,
// including images nested inside [ServerToolResult] content blocks, in order.
func (a *Assistant) Images() []*ImageBlock {
	var images []*ImageBlock
	for _, b := range a.Content {
		switch blk := b.(type) {
		case *ImageBlock:
			if blk != nil {
				images = append(images, blk)
			}
		case *ServerToolResult:
			if blk == nil {
				continue
			}
			for _, nested := range blk.Content {
				if img, ok := nested.(*ImageBlock); ok && img != nil {
					images = append(images, img)
				}
			}
		}
	}
	return images
}

// Audio returns all [AudioBlock] values present in the assistant's content,
// including audio blocks nested inside [ServerToolResult] content blocks, in order.
func (a *Assistant) Audio() []*AudioBlock {
	if a == nil {
		return nil
	}
	var audio []*AudioBlock
	for _, b := range a.Content {
		switch blk := b.(type) {
		case *AudioBlock:
			if blk != nil {
				audio = append(audio, blk)
			}
		case *ServerToolResult:
			if blk == nil {
				continue
			}
			for _, nested := range blk.Content {
				if aud, ok := nested.(*AudioBlock); ok && aud != nil {
					audio = append(audio, aud)
				}
			}
		}
	}
	return audio
}
