package decision

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/message"
)

// Input is the context evaluated by the decision model: an ordered
// [message.Content] of text, structured data and media blocks.
type Input struct {
	content message.Content
	err     error
}

// Text creates an Input holding a plain text block.
func Text(s string) Input {
	return Input{content: message.Content{&message.TextBlock{Text: s}}}
}

// State creates an Input from a state value.
//
// Strings and byte slices become text. A [message.InputBlock], a
// [message.Content] of input blocks or an [Input] is used as is. A message, or a
// list of messages, contributes the content of each message without its
// reasoning blocks. Any other value is
// encoded as a [message.StructuredBlock] and is treated as plain data, so media
// nested inside it is not detected: pass images and other media as blocks. If
// the value cannot be encoded, or a block is not an input block (for example a
// tool call or thinking), the error is kept and returned by [Input.Err] and
// by evaluation.
func State(v any) Input {
	switch x := v.(type) {
	case nil:
		return Input{}
	case string:
		return Text(x)
	case []byte:
		return Text(string(x))
	case Input:
		return x
	case message.InputBlock:
		return Input{content: message.Content{x}}
	case message.TextBlock:
		return Input{content: message.Content{&x}}
	case message.StructuredBlock:
		return Input{content: message.Content{&x}}
	case message.ImageBlock:
		return Input{content: message.Content{&x}}
	case message.AudioBlock:
		return Input{content: message.Content{&x}}
	case message.VideoBlock:
		return Input{content: message.Content{&x}}
	case message.DocumentBlock:
		return Input{content: message.Content{&x}}
	case message.Block:
		return Input{err: fmt.Errorf("decision: %T is not a valid input block", x)}
	case message.Message:
		return State(withoutThinking(x.GetContent()))
	case []message.Message:
		return State(messagesContent(x))
	case message.MessageList:
		return State(messagesContent(x))
	case message.Content:
		for i, b := range x {
			if _, ok := b.(message.InputBlock); !ok {
				return Input{err: fmt.Errorf("decision: content block %d (%T) is not a valid input block", i, b)}
			}
		}
		return Input{content: slices.Clone(x)}
	default:
		b, err := message.NewStructured(v)
		if err != nil {
			return Input{err: err}
		}
		return Input{content: message.Content{b}}
	}
}

// withoutThinking drops reasoning blocks, which are model-internal and never
// part of what a decision model evaluates.
func withoutThinking(content message.Content) message.Content {
	out := make(message.Content, 0, len(content))
	for _, b := range content {
		if _, ok := b.(*message.ThinkingBlock); !ok {
			out = append(out, b)
		}
	}
	return out
}

func messagesContent(msgs []message.Message) message.Content {
	var content message.Content
	for _, m := range msgs {
		if m != nil {
			content = append(content, withoutThinking(m.GetContent())...)
		}
	}
	return content
}

// Of builds an Input from the given blocks, in order.
func Of(blocks ...message.InputBlock) Input {
	return Input{}.With(blocks...)
}

// With returns a copy of the Input with the blocks appended.
func (in Input) With(blocks ...message.InputBlock) Input {
	content := slices.Clone(in.content)
	for _, b := range blocks {
		content = append(content, b)
	}
	in.content = content
	return in
}

// WithImages returns a copy of Input with the images appended.
func (in Input) WithImages(imgs ...message.ImageBlock) Input {
	blocks := make([]message.InputBlock, len(imgs))
	for i := range imgs {
		img := imgs[i]
		blocks[i] = &img
	}
	return in.With(blocks...)
}

// MarshalJSON encodes the input as its content array, so telemetry and
// persisted requests keep what was evaluated.
func (in Input) MarshalJSON() ([]byte, error) {
	if in.err != nil {
		return nil, in.err
	}
	content := in.content
	if content == nil {
		content = message.Content{}
	}
	return json.Marshal(content)
}

// UnmarshalJSON decodes a content array, rejecting blocks that are not input blocks.
func (in *Input) UnmarshalJSON(data []byte) error {
	var content message.Content
	if err := json.Unmarshal(data, &content); err != nil {
		return err
	}
	decoded := State(content)
	if decoded.err != nil {
		return decoded.err
	}
	*in = decoded
	return nil
}

// Content returns the input blocks, in order.
func (in Input) Content() message.Content { return in.content }

// Err returns the error recorded while building the Input, if any.
func (in Input) Err() error { return in.err }

// Images returns every image block of the input, in order.
func (in Input) Images() []message.ImageBlock {
	var out []message.ImageBlock
	for _, b := range in.content {
		if img, ok := b.(*message.ImageBlock); ok && img != nil {
			out = append(out, *img)
		}
	}
	return out
}

// Documents returns every document block of the input, in order.
func (in Input) Documents() []message.DocumentBlock {
	var out []message.DocumentBlock
	for _, b := range in.content {
		if doc, ok := b.(*message.DocumentBlock); ok && doc != nil {
			out = append(out, *doc)
		}
	}
	return out
}

// Text renders the text and structured blocks as one string, for providers
// that accept only text. See [RenderText].
func (in Input) Text() string { return RenderText(in.content) }

// RenderText joins the text blocks and the indented JSON of the structured
// blocks of content, separated by newlines. Media blocks are skipped.
func RenderText(content message.Content) string {
	var parts []string
	for _, b := range content {
		switch x := b.(type) {
		case *message.TextBlock:
			parts = append(parts, x.Text)
		case *message.StructuredBlock:
			parts = append(parts, x.String())
		}
	}
	return strings.Join(parts, "\n")
}

// HasMedia reports whether content holds any image, audio, video or document
// block, that is, anything that is not text or structured data.
func HasMedia(content message.Content) bool {
	for _, b := range content {
		switch b.(type) {
		case message.MediaContent, *message.DocumentBlock:
			return true
		}
	}
	return false
}

func textContent(s string) message.Content {
	if s == "" {
		return nil
	}
	return message.Content{&message.TextBlock{Text: s}}
}

// QuestionType represents the kind of decision question to evaluate.
type QuestionType string

const (
	// QuestionPredicate represents a binary yes/no decision.
	QuestionPredicate QuestionType = "predicate"
	// QuestionChoice represents a categorical selection among discrete options.
	QuestionChoice QuestionType = "choice"
	// QuestionScore represents an ordinal rating across ordered levels.
	QuestionScore QuestionType = "score"
	// QuestionBox locates a target in an input image and answers with a bounding
	// box. It requires at least one image in [Input.Images()].
	QuestionBox QuestionType = "box"
)

// Option represents a choice alternative in a categorical decision question.
type Option struct {
	Value       string `json:"value"`
	Description string `json:"description"`
}

// Opt creates a new Option with the given value and description.
func Opt(value, description string) Option {
	return Option{
		Value:       value,
		Description: description,
	}
}

// Level represents a rating step or milestone in an ordinal score question.
type Level struct {
	Label       string `json:"label"`
	Description string `json:"description"`
}

// Lvl creates a new Level with the given label and description.
func Lvl(label, description string) Level {
	return Level{
		Label:       label,
		Description: description,
	}
}

// Question is a decision question evaluated against an [Input]. It is sealed:
// the only implementations are [PredicateQuestion], [ChoiceQuestion],
// [ScoreQuestion] and [BoxQuestion], built with [Predicate], [Choice], [Score]
// and [Box].
type Question interface {
	// Meta returns the name and instructions shared by every question kind.
	Meta() QuestionMeta
	// Kind returns the kind of question.
	Kind() QuestionType
	json.Marshaler
	sealedQuestion()
}

// QuestionMeta holds the fields shared by every question kind.
type QuestionMeta struct {
	Name         string          `json:"name"`
	Instructions message.Content `json:"instructions"`
}

// Meta returns the question metadata.
func (m QuestionMeta) Meta() QuestionMeta { return m }

func (QuestionMeta) sealedQuestion() {}

func newMeta(name, instructions string) QuestionMeta {
	return QuestionMeta{Name: name, Instructions: textContent(instructions)}
}

func blocksContent(blocks []message.InputBlock) message.Content {
	content := make(message.Content, len(blocks))
	for i, b := range blocks {
		content[i] = b
	}
	return content
}

// PredicateQuestion is a binary yes/no question.
type PredicateQuestion struct {
	QuestionMeta
	TrueDescription  string `json:"true_description,omitempty"`
	FalseDescription string `json:"false_description,omitempty"`
}

// Kind returns [QuestionPredicate].
func (PredicateQuestion) Kind() QuestionType { return QuestionPredicate }

// WithInstructions returns a copy of the question whose instructions are the
// given blocks, for instructions that mix text with structured data or media.
// Providers that cannot carry media in instructions reject such questions.
func (q PredicateQuestion) WithInstructions(blocks ...message.InputBlock) PredicateQuestion {
	q.Instructions = blocksContent(blocks)
	return q
}

// WithCriteria specifies the conditions under which the predicate evaluates to true vs false.
func (q PredicateQuestion) WithCriteria(trueDesc, falseDesc string) PredicateQuestion {
	q.TrueDescription = trueDesc
	q.FalseDescription = falseDesc
	return q
}

// MarshalJSON encodes the question with its "type" discriminator.
func (q PredicateQuestion) MarshalJSON() ([]byte, error) {
	type plain PredicateQuestion
	return marshalTagged(QuestionPredicate, plain(q))
}

// ChoiceQuestion is a categorical selection among discrete options.
type ChoiceQuestion struct {
	QuestionMeta
	Choices []Option `json:"choices,omitempty"`
}

// Kind returns [QuestionChoice].
func (ChoiceQuestion) Kind() QuestionType { return QuestionChoice }

// WithInstructions returns a copy of the question whose instructions are the
// given blocks. See [PredicateQuestion.WithInstructions].
func (q ChoiceQuestion) WithInstructions(blocks ...message.InputBlock) ChoiceQuestion {
	q.Instructions = blocksContent(blocks)
	return q
}

// MarshalJSON encodes the question with its "type" discriminator.
func (q ChoiceQuestion) MarshalJSON() ([]byte, error) {
	type plain ChoiceQuestion
	return marshalTagged(QuestionChoice, plain(q))
}

// ScoreQuestion is an ordinal rating across ordered levels.
type ScoreQuestion struct {
	QuestionMeta
	Levels []Level `json:"levels,omitempty"`
}

// Kind returns [QuestionScore].
func (ScoreQuestion) Kind() QuestionType { return QuestionScore }

// WithInstructions returns a copy of the question whose instructions are the
// given blocks. See [PredicateQuestion.WithInstructions].
func (q ScoreQuestion) WithInstructions(blocks ...message.InputBlock) ScoreQuestion {
	q.Instructions = blocksContent(blocks)
	return q
}

// MarshalJSON encodes the question with its "type" discriminator.
func (q ScoreQuestion) MarshalJSON() ([]byte, error) {
	type plain ScoreQuestion
	return marshalTagged(QuestionScore, plain(q))
}

// BoxQuestion locates a target in an input image and answers with a
// [BoundingBox].
type BoxQuestion struct {
	QuestionMeta
}

// Kind returns [QuestionBox].
func (BoxQuestion) Kind() QuestionType { return QuestionBox }

// WithInstructions returns a copy of the question whose instructions are the
// given blocks. See [PredicateQuestion.WithInstructions].
func (q BoxQuestion) WithInstructions(blocks ...message.InputBlock) BoxQuestion {
	q.Instructions = blocksContent(blocks)
	return q
}

// MarshalJSON encodes the question with its "type" discriminator.
func (q BoxQuestion) MarshalJSON() ([]byte, error) {
	type plain BoxQuestion
	return marshalTagged(QuestionBox, plain(q))
}

func marshalTagged(kind QuestionType, v any) ([]byte, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	tag, err := json.Marshal(kind)
	if err != nil {
		return nil, err
	}
	if len(data) <= 2 {
		return append(append([]byte(`{"type":`), tag...), '}'), nil
	}
	out := make([]byte, 0, len(data)+len(tag)+10)
	out = append(out, `{"type":`...)
	out = append(out, tag...)
	out = append(out, ',')
	out = append(out, data[1:]...)
	return out, nil
}

// UnmarshalQuestion decodes a question encoded by its MarshalJSON method,
// restoring the concrete type from the "type" field.
func UnmarshalQuestion(data []byte) (Question, error) {
	var head struct {
		Type QuestionType `json:"type"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return nil, err
	}
	switch head.Type {
	case QuestionPredicate:
		var q PredicateQuestion
		if err := json.Unmarshal(data, &q); err != nil {
			return nil, err
		}
		return q, nil
	case QuestionChoice:
		var q ChoiceQuestion
		if err := json.Unmarshal(data, &q); err != nil {
			return nil, err
		}
		return q, nil
	case QuestionScore:
		var q ScoreQuestion
		if err := json.Unmarshal(data, &q); err != nil {
			return nil, err
		}
		return q, nil
	case QuestionBox:
		var q BoxQuestion
		if err := json.Unmarshal(data, &q); err != nil {
			return nil, err
		}
		return q, nil
	default:
		return nil, fmt.Errorf("decision: unknown question type %q", head.Type)
	}
}

// Predicate creates a binary question evaluated as a boolean true/false predicate.
func Predicate(name, instructions string) PredicateQuestion {
	return PredicateQuestion{QuestionMeta: newMeta(name, instructions)}
}

// Choice creates a categorical question with multiple options.
func Choice(name, instructions string, choices ...Option) ChoiceQuestion {
	return ChoiceQuestion{QuestionMeta: newMeta(name, instructions), Choices: choices}
}

// Score creates an ordinal score question with multiple descriptive levels.
func Score(name, instructions string, levels ...Level) ScoreQuestion {
	return ScoreQuestion{QuestionMeta: newMeta(name, instructions), Levels: levels}
}

// Box creates a localization question that finds the target described by
// instructions in an input image and answers with a [BoundingBox].
//
// Box is provider-neutral, but only providers with native localization accept
// it. Others, and the LLM fallback adapter, return an error. Box answers are
// always a box: there is no "not found" result, so pair it with a predicate
// when the target may be absent.
//
// How instructions refer to a specific image is defined by the provider. See
// the provider's documentation (for example the TypeSafe provider addresses
// [Input.Images()] as `images[0]`, `images[1]` and so on).
func Box(name, instructions string) BoxQuestion {
	return BoxQuestion{QuestionMeta: newMeta(name, instructions)}
}
