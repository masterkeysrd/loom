package loomantigravity

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
)

const (
	claudeSignatureModelKey = "antigravity.signature_model"
	claudeSignedPartKey     = "antigravity.signed_part_sha256"
)

func isClaudeModel(model string) bool {
	return strings.HasPrefix(strings.ToLower(model), "claude-")
}

type claudeThoughtStream struct {
	sequence int
	openID   string
	text     strings.Builder
}

func (s *claudeThoughtStream) close() {
	s.openID = ""
	s.text.Reset()
}

func (s *claudeThoughtStream) block(model string, candidate, position int, part sdk.Part) message.Block {
	onlyTextFields := part.FunctionCall == nil && part.FunctionResponse == nil &&
		part.InlineData == nil && part.FileData == nil
	bareSignature := onlyTextFields && !part.Thought && part.Text == "" && part.ThoughtSignature != ""
	if onlyTextFields && (part.Thought || (bareSignature && s.openID != "")) {
		if s.openID == "" || (position > 0 && part.Text != "") {
			s.sequence++
			s.openID = fmt.Sprintf("antigravity:%d:%d", candidate, s.sequence)
			s.text.Reset()
		}
		s.text.WriteString(part.Text)
		block := &message.ThinkingBlock{ID: s.openID, Thinking: part.Text}
		if part.ThoughtSignature != "" {
			whole := sdk.Part{Thought: true, Text: s.text.String(), ThoughtSignature: part.ThoughtSignature}
			block.Extras = claudeSignatureExtras(model, whole)
			s.close()
		}
		return block
	}

	s.close()
	if bareSignature {
		return nil
	}
	return responseBlock(part, claudeSignatureExtras(model, part))
}

func signedPartDigest(p sdk.Part) string {
	data, err := json.Marshal(p)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func claudeSignatureExtras(model string, part sdk.Part) map[string]any {
	if part.ThoughtSignature == "" {
		return nil
	}
	return map[string]any{
		ThoughtSignatureKey:     part.ThoughtSignature,
		claudeSignatureModelKey: model,
		claudeSignedPartKey:     signedPartDigest(part),
	}
}

func signedPartsForModel(history message.MessageList, model string) map[string]bool {
	trusted := make(map[string]bool)
	for _, msg := range history {
		assistant, ok := msg.(*message.Assistant)
		if !ok || assistant == nil {
			continue
		}
		for _, block := range assistant.Content {
			var extras map[string]any
			switch b := block.(type) {
			case *message.ThinkingBlock:
				if b != nil {
					extras = b.Extras
				}
			case *message.ToolCall:
				if b != nil {
					extras = b.Extras
				}
			case *message.TextBlock:
				if b != nil {
					extras = b.Extras
				}
			}
			origin, _ := extras[claudeSignatureModelKey].(string)
			digest, _ := extras[claudeSignedPartKey].(string)
			if origin == model && digest != "" {
				trusted[digest] = true
			}
		}
	}
	return trusted
}

func prepareClaudeReplay(req *sdk.GenerateContentRequest, history message.MessageList, model string) {
	trusted := signedPartsForModel(history, model)
	contents := make([]sdk.Content, 0, len(req.Contents))
	for _, turn := range req.Contents {
		if turn.Role != "model" {
			contents = append(contents, turn)
			continue
		}
		parts := make([]sdk.Part, 0, len(turn.Parts))
		for _, part := range turn.Parts {
			if part.ThoughtSignature != "" && !trusted[signedPartDigest(part)] {
				part.ThoughtSignature = ""
			}
			if part.Thought && part.ThoughtSignature == "" {
				continue
			}
			parts = append(parts, part)
		}
		if len(parts) > 0 {
			turn.Parts = parts
			contents = append(contents, turn)
		}
	}
	req.Contents = contents
}
