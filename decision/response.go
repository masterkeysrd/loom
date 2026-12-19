package decision

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/masterkeysrd/loom/message"
)

// Response encapsulates the evaluation results of a decision model.
type Response struct {
	Model   string
	Answers map[string]Answer
	Metrics *message.TokenMetrics
}

// Answer looks up an Answer by the question name.
func (r *Response) Answer(name string) (Answer, bool) {
	if r == nil || r.Answers == nil {
		return nil, false
	}
	ans, ok := r.Answers[name]
	return ans, ok
}

// Predicate looks up the [PredicateAnswer] for the named question.
func (r *Response) Predicate(name string) (PredicateAnswer, bool) {
	ans, ok := answerAs[PredicateAnswer](r, name)
	return ans, ok
}

// Choice looks up the [ChoiceAnswer] for the named question.
func (r *Response) Choice(name string) (ChoiceAnswer, bool) {
	ans, ok := answerAs[ChoiceAnswer](r, name)
	return ans, ok
}

// Score looks up the [ScoreAnswer] for the named question.
func (r *Response) Score(name string) (ScoreAnswer, bool) {
	ans, ok := answerAs[ScoreAnswer](r, name)
	return ans, ok
}

// Box looks up the [BoxAnswer] for the named question.
func (r *Response) Box(name string) (BoxAnswer, bool) {
	ans, ok := answerAs[BoxAnswer](r, name)
	return ans, ok
}

func answerAs[T Answer](r *Response, name string) (T, bool) {
	var zero T
	ans, ok := r.Answer(name)
	if !ok {
		return zero, false
	}
	typed, ok := ans.(T)
	return typed, ok
}

// OptionProbability holds the probability assigned to a specific choice option.
type OptionProbability struct {
	Value       string  `json:"value"`
	Probability float64 `json:"probability"`
}

// LevelProbability holds the probability assigned to a specific score rating level.
type LevelProbability struct {
	Index       int     `json:"index"`
	Label       string  `json:"label"`
	Probability float64 `json:"probability"`
}

// BoundingBox is a rectangle in an image, normalized so it does not depend on
// the image resolution. Providers whose native format differs (for example
// pixel or scaled coordinates) convert to this one. Each edge is a fraction of the image
// size measured from the top-left corner: Left and Right are fractions of the
// width, Top and Bottom are fractions of the height, all in [0, 1].
type BoundingBox struct {
	Top    float64 `json:"top"`
	Bottom float64 `json:"bottom"`
	Left   float64 `json:"left"`
	Right  float64 `json:"right"`
}

// Rect converts the box to pixel coordinates for an image of the given size,
// returning left, top, right and bottom.
func (b BoundingBox) Rect(width, height int) (left, top, right, bottom int) {
	return int(math.Round(b.Left * float64(width))),
		int(math.Round(b.Top * float64(height))),
		int(math.Round(b.Right * float64(width))),
		int(math.Round(b.Bottom * float64(height)))
}

// Answer is the calibrated output for a single evaluated [Question]. It is
// sealed: the only implementations are [PredicateAnswer], [ChoiceAnswer],
// [ScoreAnswer] and [BoxAnswer], each matching the kind of its question.
type Answer interface {
	// Meta returns the fields shared by every answer kind.
	Meta() AnswerMeta
	// Kind returns the kind of question this answer responds to.
	Kind() QuestionType
	json.Marshaler
	sealedAnswer()
}

// AnswerMeta holds the fields shared by every answer kind.
type AnswerMeta struct {
	Name       string  `json:"name"`
	Refused    bool    `json:"refused,omitempty"`
	Confidence float64 `json:"confidence,omitempty"`
}

// Meta returns the answer metadata.
func (m AnswerMeta) Meta() AnswerMeta { return m }

func (AnswerMeta) sealedAnswer() {}

// RefusedAnswer returns the empty refused answer matching the kind of q.
func RefusedAnswer(q Question) Answer {
	return NewAnswer(q.Kind(), q.Meta().Name, true)
}

// NewAnswer returns an empty answer of the given kind. An unknown kind yields a
// [PredicateAnswer].
func NewAnswer(kind QuestionType, name string, refused bool) Answer {
	meta := AnswerMeta{Name: name, Refused: refused}
	switch kind {
	case QuestionChoice:
		return ChoiceAnswer{AnswerMeta: meta}
	case QuestionScore:
		return ScoreAnswer{AnswerMeta: meta}
	case QuestionBox:
		return BoxAnswer{AnswerMeta: meta}
	default:
		return PredicateAnswer{AnswerMeta: meta}
	}
}

// PredicateAnswer is the answer to a [PredicateQuestion].
type PredicateAnswer struct {
	AnswerMeta
	// Probability is the probability that the predicate is true.
	Probability float64 `json:"probability,omitempty"`
}

// Kind returns [QuestionPredicate].
func (PredicateAnswer) Kind() QuestionType { return QuestionPredicate }

// Passed returns true if the answer was not refused and its probability is greater than
// or equal to the specified threshold.
func (a PredicateAnswer) Passed(threshold float64) bool {
	return !a.Refused && a.Probability >= threshold
}

// MarshalJSON encodes the answer with its "type" discriminator.
func (a PredicateAnswer) MarshalJSON() ([]byte, error) {
	type plain PredicateAnswer
	return marshalTagged(QuestionPredicate, plain(a))
}

// ChoiceAnswer is the answer to a [ChoiceQuestion].
type ChoiceAnswer struct {
	AnswerMeta
	// Choice is the selected option value.
	Choice              string              `json:"choice,omitempty"`
	ChoiceProbabilities []OptionProbability `json:"choice_probabilities,omitempty"`
}

// Kind returns [QuestionChoice].
func (ChoiceAnswer) Kind() QuestionType { return QuestionChoice }

// Prob returns the probability for a given choice value, or 0 if the value is not present.
func (a ChoiceAnswer) Prob(value string) float64 {
	for _, cp := range a.ChoiceProbabilities {
		if cp.Value == value {
			return cp.Probability
		}
	}
	return 0
}

// Passed returns true if the answer was not refused and the probability of the
// selected choice is greater than or equal to the specified threshold.
func (a ChoiceAnswer) Passed(threshold float64) bool {
	return !a.Refused && a.Prob(a.Choice) >= threshold
}

// MarshalJSON encodes the answer with its "type" discriminator.
func (a ChoiceAnswer) MarshalJSON() ([]byte, error) {
	type plain ChoiceAnswer
	return marshalTagged(QuestionChoice, plain(a))
}

// ScoreAnswer is the answer to a [ScoreQuestion].
type ScoreAnswer struct {
	AnswerMeta
	// Score is the expected level index.
	Score              float64            `json:"score,omitempty"`
	ScoreProbabilities []LevelProbability `json:"score_probabilities,omitempty"`
}

// Kind returns [QuestionScore].
func (ScoreAnswer) Kind() QuestionType { return QuestionScore }

// NormalizedScore returns the expected score normalized to the range [0.0, 1.0].
// If there are 1 or fewer score levels, it returns 0.
func (a ScoreAnswer) NormalizedScore() float64 {
	if len(a.ScoreProbabilities) <= 1 {
		return 0
	}
	return a.Score / float64(len(a.ScoreProbabilities)-1)
}

// TopLevel returns the LevelProbability with the highest probability.
func (a ScoreAnswer) TopLevel() (LevelProbability, bool) {
	if len(a.ScoreProbabilities) == 0 {
		return LevelProbability{}, false
	}
	top := a.ScoreProbabilities[0]
	for _, lp := range a.ScoreProbabilities[1:] {
		if lp.Probability > top.Probability {
			top = lp
		}
	}
	return top, true
}

// MarshalJSON encodes the answer with its "type" discriminator.
func (a ScoreAnswer) MarshalJSON() ([]byte, error) {
	type plain ScoreAnswer
	return marshalTagged(QuestionScore, plain(a))
}

// BoxAnswer is the answer to a [BoxQuestion].
type BoxAnswer struct {
	AnswerMeta
	// Box is the located bounding box. It is nil when the answer was refused.
	Box *BoundingBox `json:"box,omitempty"`
}

// Kind returns [QuestionBox].
func (BoxAnswer) Kind() QuestionType { return QuestionBox }

// MarshalJSON encodes the answer with its "type" discriminator.
func (a BoxAnswer) MarshalJSON() ([]byte, error) {
	type plain BoxAnswer
	return marshalTagged(QuestionBox, plain(a))
}

// UnmarshalAnswer decodes an answer encoded by its MarshalJSON method,
// restoring the concrete type from the "type" field.
func UnmarshalAnswer(data []byte) (Answer, error) {
	var head struct {
		Type QuestionType `json:"type"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return nil, err
	}
	switch head.Type {
	case QuestionPredicate:
		var a PredicateAnswer
		if err := json.Unmarshal(data, &a); err != nil {
			return nil, err
		}
		return a, nil
	case QuestionChoice:
		var a ChoiceAnswer
		if err := json.Unmarshal(data, &a); err != nil {
			return nil, err
		}
		return a, nil
	case QuestionScore:
		var a ScoreAnswer
		if err := json.Unmarshal(data, &a); err != nil {
			return nil, err
		}
		return a, nil
	case QuestionBox:
		var a BoxAnswer
		if err := json.Unmarshal(data, &a); err != nil {
			return nil, err
		}
		return a, nil
	default:
		return nil, fmt.Errorf("decision: unknown answer type %q", head.Type)
	}
}

// ConfidenceFromProbabilities computes the normalized entropy concentration:
//
//	1 - H(p) / ln(N)
//
// where H(p) = -\sum p_i \ln(p_i) for p_i > 0, clamped to [0.0, 1.0].
// A uniform distribution yields 0.0 (maximum uncertainty), while a deterministic
// distribution yields 1.0 (complete certainty).
func ConfidenceFromProbabilities(probs []float64) float64 {
	n := len(probs)
	if n <= 1 {
		if n == 1 {
			return 1.0
		}
		return 0.0
	}

	var sum float64
	for _, p := range probs {
		if p > 0 {
			sum += p
		}
	}
	if sum <= 0 {
		return 0.0
	}

	var h float64
	for _, p := range probs {
		if p > 0 {
			pn := p / sum
			h -= pn * math.Log(pn)
		}
	}

	maxH := math.Log(float64(n))
	if maxH <= 0 {
		return 1.0
	}

	conf := 1.0 - (h / maxH)
	if conf < 0.0 {
		return 0.0
	}
	if conf > 1.0 {
		return 1.0
	}
	return conf
}
