package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/shared"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var _ decision.Provider = (*Provider)(nil)

// Evaluate executes a decision evaluation request for the given questions using OpenAI's Decisions API.
func (p *Provider) Evaluate(ctx context.Context, request *decision.Request) (*decision.Response, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("openai: client is not initialized")
	}
	if request == nil {
		return nil, fmt.Errorf("decision: request cannot be nil")
	}

	if err := p.validateDecisionRequestProfile(request); err != nil {
		return nil, err
	}

	params, err := toDecisionNewParams(request)
	if err != nil {
		return nil, fmt.Errorf("failed to convert decision request: %w", err)
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": "openai",
				"payload":  params,
			},
		})
	}

	// OpenAI Specific Span Decoration
	span := trace.SpanFromContext(ctx)
	span.SetAttributes(
		attribute.String("openai.api.type", "decisions"),
	)

	res, err := p.client.Decisions.New(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("failed to evaluate decisions: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("empty decision response")
	}

	return toDecisionResponse(request, res), nil
}

func toDecisionNewParams(request *decision.Request) (openai.DecisionNewParams, error) {
	if request == nil {
		return openai.DecisionNewParams{}, fmt.Errorf("decision: request cannot be nil")
	}

	params := openai.DecisionNewParams{
		Model: request.Model,
	}

	// 1. Convert Input
	content := request.Input.Content()
	if !decision.HasMedia(content) {
		params.Input = openai.DecisionNewParamsInputUnion{
			OfString: openai.String(compactInputText(content)),
		}
	} else {
		parts := make([]openai.DecisionInputPartUnionParam, 0, len(content))
		for _, block := range content {
			switch b := block.(type) {
			case *message.TextBlock:
				if b.Text != "" {
					parts = append(parts, openai.DecisionInputPartUnionParam{
						OfInputText: &openai.DecisionInputTextParam{Text: b.Text},
					})
				}
			case *message.StructuredBlock:
				if data, ok := decisionJSONData(b); ok {
					parts = append(parts, openai.DecisionInputPartUnionParam{
						OfInputJSON: &shared.DecisionInputJSONParam{Data: data},
					})
				} else {
					parts = append(parts, openai.DecisionInputPartUnionParam{
						OfInputText: &openai.DecisionInputTextParam{Text: b.String()},
					})
				}
			case *message.ImageBlock:
				imageURL, err := decisionImageURL(request.Model, b)
				if err != nil {
					return openai.DecisionNewParams{}, err
				}
				parts = append(parts, openai.DecisionInputPartUnionParam{
					OfInputImage: &openai.DecisionInputImageParam{ImageURL: imageURL},
				})
			default:
				return openai.DecisionNewParams{}, decisionUnsupportedBlock(request.Model, block)
			}
		}
		params.Input = openai.DecisionNewParamsInputUnion{
			OfDecisionInputMessageArray: []openai.DecisionInputMessageParam{
				{
					Content: openai.DecisionInputMessageContentUnionParam{
						OfParts: parts,
					},
				},
			},
		}
	}

	// 3. Convert Questions
	questions := make([]openai.DecisionNewParamsQuestionUnion, 0, len(request.Questions))
	for i, question := range request.Questions {
		if question == nil {
			return openai.DecisionNewParams{}, fmt.Errorf("question %d cannot be nil", i)
		}
		name := question.Meta().Name
		instr := question.Meta().Instructions
		switch q := question.(type) {
		case decision.PredicateQuestion:
			var criteria []string
			if q.TrueDescription != "" {
				criteria = append(criteria, fmt.Sprintf("True: %s", q.TrueDescription))
			}
			if q.FalseDescription != "" {
				criteria = append(criteria, fmt.Sprintf("False: %s", q.FalseDescription))
			}
			instructions := instr
			if len(criteria) > 0 {
				text := "Criteria:\n" + strings.Join(criteria, "\n")
				if len(instructions) > 0 {
					text = "\n\n" + text
				}
				instructions = append(slices.Clone(instructions), &message.TextBlock{Text: text})
			}
			union, err := predicateInstructions(request.Model, instructions)
			if err != nil {
				return openai.DecisionNewParams{}, fmt.Errorf("question %q: %w", name, err)
			}
			questions = append(questions, openai.DecisionNewParamsQuestionUnion{
				OfPredicate: &openai.DecisionNewParamsQuestionPredicate{
					Name:         openai.String(name),
					Instructions: union,
				},
			})

		case decision.ChoiceQuestion:
			choices := make([]openai.DecisionNewParamsQuestionChoiceChoice, 0, len(q.Choices))
			for _, c := range q.Choices {
				choice := openai.DecisionNewParamsQuestionChoiceChoice{
					Value: openai.DecisionNewParamsQuestionChoiceChoiceValueUnion{
						OfString: openai.String(c.Value),
					},
				}
				if c.Description != "" {
					choice.Description = openai.String(c.Description)
				}
				choices = append(choices, choice)
			}
			union, err := choiceInstructions(request.Model, instr)
			if err != nil {
				return openai.DecisionNewParams{}, fmt.Errorf("question %q: %w", name, err)
			}
			questions = append(questions, openai.DecisionNewParamsQuestionUnion{
				OfChoice: &openai.DecisionNewParamsQuestionChoice{
					Name:         openai.String(name),
					Instructions: union,
					Choices:      choices,
				},
			})

		case decision.ScoreQuestion:
			levels := make([]openai.DecisionNewParamsQuestionScoreLevel, 0, len(q.Levels))
			for _, l := range q.Levels {
				lvl := openai.DecisionNewParamsQuestionScoreLevel{
					Label: l.Label,
				}
				if l.Description != "" {
					lvl.Description = openai.String(l.Description)
				}
				levels = append(levels, lvl)
			}
			union, err := scoreInstructions(request.Model, instr)
			if err != nil {
				return openai.DecisionNewParams{}, fmt.Errorf("question %q: %w", name, err)
			}
			questions = append(questions, openai.DecisionNewParamsQuestionUnion{
				OfScore: &openai.DecisionNewParamsQuestionScore{
					Name:         openai.String(name),
					Instructions: union,
					Levels:       levels,
				},
			})

		default:
			return openai.DecisionNewParams{}, fmt.Errorf("unsupported question type: %s", question.Kind())
		}
	}
	params.Questions = questions

	return params, nil
}

func toDecisionResponse(request *decision.Request, res *openai.Decision) *decision.Response {
	questionTypes := make(map[string]decision.QuestionType)
	if request != nil {
		for _, q := range request.Questions {
			if q != nil {
				questionTypes[q.Meta().Name] = q.Kind()
			}
		}
	}

	answers := make(map[string]decision.Answer, len(res.Answers))
	for _, ansUnion := range res.Answers {
		switch ans := ansUnion.AsAny().(type) {
		case openai.DecisionAnswerPredicate:
			answers[ans.Name] = decision.PredicateAnswer{
				AnswerMeta:  decision.AnswerMeta{Name: ans.Name},
				Probability: ans.Probability,
			}

		case openai.DecisionAnswerChoice:
			choiceProbs := make([]decision.OptionProbability, len(ans.Probabilities))
			for i, item := range ans.Probabilities {
				choiceProbs[i] = decision.OptionProbability{
					Value:       item.Value.AsString(),
					Probability: item.Probability,
				}
			}
			answers[ans.Name] = decision.ChoiceAnswer{
				AnswerMeta:          decision.AnswerMeta{Name: ans.Name, Confidence: ans.Confidence},
				Choice:              ans.Choice.AsString(),
				ChoiceProbabilities: choiceProbs,
			}

		case openai.DecisionAnswerScore:
			scoreProbs := make([]decision.LevelProbability, len(ans.Probabilities))
			for i, item := range ans.Probabilities {
				scoreProbs[i] = decision.LevelProbability{
					Index:       int(item.Value),
					Label:       item.Label,
					Probability: item.Probability,
				}
			}
			answers[ans.Name] = decision.ScoreAnswer{
				AnswerMeta:         decision.AnswerMeta{Name: ans.Name, Confidence: ans.Confidence},
				Score:              ans.Score,
				ScoreProbabilities: scoreProbs,
			}

		case openai.DecisionAnswerRefusal:
			answers[ans.Name] = decision.NewAnswer(questionTypes[ans.Name], ans.Name, true)

		default:
			name := ansUnion.Name
			kind, ok := questionTypes[name]
			if !ok {
				kind = decision.QuestionType(ansUnion.Type)
			}
			if name != "" {
				answers[name] = decision.NewAnswer(kind, name, false)
			}
		}
	}

	model := res.Model
	if model == "" && request != nil {
		model = request.Model
	}

	return &decision.Response{
		Model:   model,
		Answers: answers,
		Metrics: &message.TokenMetrics{
			TotalTokens: int(res.Usage.InputTokens + res.Usage.OutputTokens),
			Tokens: message.TokenDetails{
				Input:  int(res.Usage.InputTokens),
				Output: int(res.Usage.OutputTokens),
			},
		},
	}
}

func (p *Provider) validateDecisionRequestProfile(request *decision.Request) error {
	if p == nil || request == nil {
		return nil
	}
	if err := request.Input.Err(); err != nil {
		return err
	}
	prof, ok := p.GetProfile(request.Model)
	if !ok {
		return nil
	}
	if err := prof.ValidateContentModalities(p.Name(), request.Model, request.Input.Content()); err != nil {
		return err
	}
	for i, q := range request.Questions {
		if q == nil {
			return fmt.Errorf("openai: question %d cannot be nil", i)
		}
		if err := prof.ValidateContentModalities(p.Name(), request.Model, q.Meta().Instructions); err != nil {
			return fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
		}
	}
	return nil
}

// compactInputText joins text blocks and the compact JSON of structured blocks
// with newlines, the string form sent when the input has no media.
func compactInputText(content message.Content) string {
	parts := make([]string, 0, len(content))
	for _, b := range content {
		switch x := b.(type) {
		case *message.TextBlock:
			parts = append(parts, x.Text)
		case *message.StructuredBlock:
			parts = append(parts, string(x.Value))
		}
	}
	return strings.Join(parts, "\n")
}

// decisionJSONData reports whether b can be sent as a native JSON part. The
// API accepts an object or an array of objects only.
func decisionJSONData(b *message.StructuredBlock) (shared.DecisionInputJSONDataUnionParam, bool) {
	var obj map[string]any
	if err := json.Unmarshal(b.Value, &obj); err == nil && obj != nil {
		return shared.DecisionInputJSONDataUnionParam{OfAnyMap: obj}, true
	}
	var arr []map[string]any
	if err := json.Unmarshal(b.Value, &arr); err == nil && arr != nil {
		return shared.DecisionInputJSONDataUnionParam{OfArrayOfValues: arr}, true
	}
	return shared.DecisionInputJSONDataUnionParam{}, false
}

func decisionImageURL(model string, img *message.ImageBlock) (string, error) {
	if img == nil {
		return "", profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is nil")
	}
	if img.URL != "" {
		return img.URL, nil
	}
	if len(img.Data) == 0 {
		return "", profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing both data and url")
	}
	mediaType := img.MIMEType
	if mediaType == "" {
		mediaType = "image/png"
	}
	return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(img.Data), nil
}

func decisionUnsupportedBlock(model string, block message.Block) error {
	switch block.(type) {
	case *message.AudioBlock:
		return profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "openai decisions do not support audio inputs")
	case *message.VideoBlock:
		return profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo, "openai decisions do not support video inputs")
	case *message.DocumentBlock:
		return profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "openai decisions do not support document inputs")
	default:
		return fmt.Errorf("openai: unsupported content block %T", block)
	}
}

// questionParts converts instructions to question input parts, which can carry
// text, images and JSON.
func questionParts(model string, content message.Content) ([]shared.DecisionQuestionInputPartUnionParam, error) {
	parts := make([]shared.DecisionQuestionInputPartUnionParam, 0, len(content))
	for _, block := range content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b.Text != "" {
				parts = append(parts, shared.DecisionQuestionInputPartUnionParam{
					OfInputText: &shared.DecisionQuestionInputTextParam{Text: b.Text},
				})
			}
		case *message.StructuredBlock:
			if data, ok := decisionJSONData(b); ok {
				parts = append(parts, shared.DecisionQuestionInputPartUnionParam{
					OfInputJSON: &shared.DecisionInputJSONParam{Data: data},
				})
			} else {
				parts = append(parts, shared.DecisionQuestionInputPartUnionParam{
					OfInputText: &shared.DecisionQuestionInputTextParam{Text: b.String()},
				})
			}
		case *message.ImageBlock:
			imageURL, err := decisionImageURL(model, b)
			if err != nil {
				return nil, err
			}
			parts = append(parts, shared.DecisionQuestionInputPartUnionParam{
				OfInputImage: &shared.DecisionQuestionInputImageParam{ImageURL: imageURL},
			})
		default:
			return nil, decisionUnsupportedBlock(model, block)
		}
	}
	return parts, nil
}

// plainInstructions returns the instructions as one string when they hold only
// text, and false when they hold structured data or media that need parts.
func plainInstructions(content message.Content) (string, bool) {
	for _, b := range content {
		if _, ok := b.(*message.TextBlock); !ok {
			return "", false
		}
	}
	return content.Text(), true
}

func predicateInstructions(model string, c message.Content) (openai.DecisionNewParamsQuestionPredicateInstructionsUnion, error) {
	if text, ok := plainInstructions(c); ok {
		return openai.DecisionNewParamsQuestionPredicateInstructionsUnion{OfString: openai.String(text)}, nil
	}
	parts, err := questionParts(model, c)
	return openai.DecisionNewParamsQuestionPredicateInstructionsUnion{OfDecisionQuestionInputPartArray: parts}, err
}

func choiceInstructions(model string, c message.Content) (openai.DecisionNewParamsQuestionChoiceInstructionsUnion, error) {
	if text, ok := plainInstructions(c); ok {
		return openai.DecisionNewParamsQuestionChoiceInstructionsUnion{OfString: openai.String(text)}, nil
	}
	parts, err := questionParts(model, c)
	return openai.DecisionNewParamsQuestionChoiceInstructionsUnion{OfDecisionQuestionInputPartArray: parts}, err
}

func scoreInstructions(model string, c message.Content) (openai.DecisionNewParamsQuestionScoreInstructionsUnion, error) {
	if text, ok := plainInstructions(c); ok {
		return openai.DecisionNewParamsQuestionScoreInstructionsUnion{OfString: openai.String(text)}, nil
	}
	parts, err := questionParts(model, c)
	return openai.DecisionNewParamsQuestionScoreInstructionsUnion{OfDecisionQuestionInputPartArray: parts}, err
}
