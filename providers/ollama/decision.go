package loomollama

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/ollama/ollama/api"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var _ decision.Provider = (*Provider)(nil)

// Evaluate executes a decision evaluation request for the given questions using
// Ollama's native SystemOne API.
func (p *Provider) Evaluate(ctx context.Context, request *decision.Request) (*decision.Response, error) {
	if p == nil || p.client == nil {
		return nil, errors.New("ollama client is not initialized")
	}
	if request == nil {
		return nil, errors.New("decision request cannot be nil")
	}

	if err := p.validateDecisionProfile(request); err != nil {
		return nil, err
	}

	sysReq, err := toSystemOneRequest(request)
	if err != nil {
		return nil, fmt.Errorf("failed to build systemone request: %w", err)
	}

	// Decorate OTel span with ollama.api.type = "systemone"
	span := trace.SpanFromContext(ctx)
	attrs := []attribute.KeyValue{
		attribute.String("ollama.api.type", "systemone"),
	}
	if p.baseURL != nil {
		attrs = append(attrs, attribute.String("server.address", p.baseURL.Hostname()))
		if portStr := p.baseURL.Port(); portStr != "" {
			if port, err := strconv.Atoi(portStr); err == nil {
				attrs = append(attrs, attribute.Int("server.port", port))
			}
		} else if p.baseURL.Scheme == "https" {
			attrs = append(attrs, attribute.Int("server.port", 443))
		} else if p.baseURL.Scheme == "http" {
			attrs = append(attrs, attribute.Int("server.port", 80))
		}
	}
	span.SetAttributes(attrs...)

	sysResp, err := p.client.SystemOne(ctx, sysReq)
	if err != nil {
		return nil, fmt.Errorf("failed to execute systemone call: %w", err)
	}
	if sysResp == nil {
		return nil, errors.New("received nil response from ollama systemone")
	}

	return toDecisionResponse(sysResp, request)
}

func (p *Provider) validateDecisionProfile(request *decision.Request) error {
	if err := request.Input.Err(); err != nil {
		return err
	}
	prof, ok := p.lookupAuthoritativeCachedProfile(request.Model)
	if !ok {
		return nil
	}
	if !prof.Capabilities.Decision && (prof.Capabilities.Completion || prof.Capabilities.Embedding || prof.HasInputModalities()) {
		return profile.NewUnsupportedCapabilityError(p.Name(), request.Model, "decision", "model profile does not support decision evaluation")
	}
	if err := prof.ValidateContentModalities(p.Name(), request.Model, request.Input.Content()); err != nil {
		return err
	}
	for i, q := range request.Questions {
		if q == nil {
			return fmt.Errorf("ollama: question %d cannot be nil", i)
		}
		if err := prof.ValidateContentModalities(p.Name(), request.Model, q.Meta().Instructions); err != nil {
			return fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
		}
	}
	return nil
}

// SystemOneExtensionID identifies the [SystemOne] request extension.
const SystemOneExtensionID = "ollama.systemone"

// SystemOne configures an Ollama SystemOne decision request.
type SystemOne struct {
	// Runner selects the runner that serves the decision model.
	Runner string
}

// ExtensionID returns [SystemOneExtensionID].
func (SystemOne) ExtensionID() string { return SystemOneExtensionID }

func systemOneRunner(request *decision.Request) string {
	switch ext := request.Extensions[SystemOneExtensionID].(type) {
	case SystemOne:
		return ext.Runner
	case *SystemOne:
		if ext != nil {
			return ext.Runner
		}
	}
	return ""
}

// encodeDecisionBlock returns the JSON a text or structured block contributes
// to the state or to question instructions.
func encodeDecisionBlock(block message.Block) (json.RawMessage, bool, error) {
	switch b := block.(type) {
	case *message.TextBlock:
		data, err := json.Marshal(b.Text)
		return data, true, err
	case *message.StructuredBlock:
		if len(b.Value) == 0 {
			return json.RawMessage("null"), true, nil
		}
		return b.Value, true, nil
	default:
		return nil, false, nil
	}
}

// encodeDecisionContent encodes the text and structured blocks of content:
// nothing is an empty string, one block is its value, several are an array.
// Media blocks are skipped; callers handle them separately.
func encodeDecisionContent(content message.Content) (json.RawMessage, error) {
	var values []json.RawMessage
	for _, block := range content {
		v, ok, err := encodeDecisionBlock(block)
		if err != nil {
			return nil, err
		}
		if ok {
			values = append(values, v)
		}
	}
	switch len(values) {
	case 0:
		return json.Marshal("")
	case 1:
		return values[0], nil
	default:
		return json.Marshal(values)
	}
}

// validateDecisionBlocks rejects the media Ollama SystemOne cannot carry:
// audio and video anywhere, and images that are not inline bytes in the input.
// Images are not accepted in question instructions.
func validateDecisionBlocks(model string, content message.Content, allowImages bool) error {
	for _, block := range content {
		switch b := block.(type) {
		case *message.ImageBlock:
			if !allowImages {
				return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityImage, "ollama systemone accepts images only in the input, not in question instructions")
			}
			if b == nil || len(b.Data) == 0 {
				if b != nil && strings.TrimSpace(b.URL) != "" {
					return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityImage, "ollama systemone only supports inline image data, not URLs")
				}
				return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityImage, "image block is empty: missing both data and url")
			}
		case *message.AudioBlock:
			return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityAudio, "ollama systemone does not support audio inputs")
		case *message.VideoBlock:
			return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityVideo, "ollama systemone does not support video inputs")
		case *message.DocumentBlock:
			return profile.NewUnsupportedModalityError("ollama", model, profile.ModalityPDF, "ollama systemone does not support document inputs")
		case *message.TextBlock, *message.StructuredBlock:
		default:
			return fmt.Errorf("ollama: unsupported content block %T", block)
		}
	}
	return nil
}

func toSystemOneRequest(request *decision.Request) (*api.SystemOneRequest, error) {
	if err := request.Input.Err(); err != nil {
		return nil, err
	}
	if err := validateDecisionBlocks(request.Model, request.Input.Content(), true); err != nil {
		return nil, err
	}
	for i, q := range request.Questions {
		if q == nil {
			return nil, fmt.Errorf("ollama: question %d cannot be nil", i)
		}
		if err := validateDecisionBlocks(request.Model, q.Meta().Instructions, false); err != nil {
			return nil, fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
		}
	}

	stateRaw, err := encodeDecisionContent(request.Input.Content())
	if err != nil {
		return nil, fmt.Errorf("failed to marshal state: %w", err)
	}

	var images []api.ImageData
	for _, img := range request.Input.Images() {
		images = append(images, api.ImageData(img.Data))
	}

	// Questions
	questions := new(api.SystemOneQuestions)
	_ = questions.UnmarshalJSON([]byte("{}"))

	for _, question := range request.Questions {
		name := question.Meta().Name
		instBytes, err := encodeDecisionContent(question.Meta().Instructions)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal instructions for question %q: %w", name, err)
		}

		soq := api.SystemOneQuestion{
			Instructions: json.RawMessage(instBytes),
		}

		switch q := question.(type) {
		case decision.PredicateQuestion:
			soq.Type = "noul"
			if q.TrueDescription != "" || q.FalseDescription != "" {
				crit := make(map[string]string)
				if q.TrueDescription != "" {
					crit["true"] = q.TrueDescription
				}
				if q.FalseDescription != "" {
					crit["false"] = q.FalseDescription
				}
				critBytes, err := json.Marshal(crit)
				if err != nil {
					return nil, fmt.Errorf("failed to marshal criteria for question %q: %w", name, err)
				}
				soq.Criteria = json.RawMessage(critBytes)
			}

		case decision.ChoiceQuestion:
			soq.Type = "choice"
			var buf bytes.Buffer
			buf.WriteByte('{')
			for i, c := range q.Choices {
				if i > 0 {
					buf.WriteByte(',')
				}
				keyBytes, err := json.Marshal(c.Value)
				if err != nil {
					return nil, fmt.Errorf("failed to marshal choice value %q in question %q: %w", c.Value, name, err)
				}
				buf.Write(keyBytes)
				buf.WriteByte(':')
				if c.Description != "" {
					descBytes, err := json.Marshal(c.Description)
					if err != nil {
						return nil, fmt.Errorf("failed to marshal choice description in question %q: %w", name, err)
					}
					buf.Write(descBytes)
				} else {
					buf.WriteString("null")
				}
			}
			buf.WriteByte('}')
			soq.Criteria = json.RawMessage(buf.Bytes())

		case decision.ScoreQuestion:
			soq.Type = "score"
			criteriaList := make([]string, len(q.Levels))
			for i, lvl := range q.Levels {
				if lvl.Description != "" {
					criteriaList[i] = lvl.Label + ": " + lvl.Description
				} else {
					criteriaList[i] = lvl.Label
				}
			}
			critBytes, err := json.Marshal(criteriaList)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal criteria for question %q: %w", name, err)
			}
			soq.Criteria = json.RawMessage(critBytes)

		default:
			return nil, fmt.Errorf("unsupported question type %q for question %q", question.Kind(), name)
		}

		questions.Set(name, soq)
	}

	sysReq := &api.SystemOneRequest{
		Model:     request.Model,
		State:     stateRaw,
		Images:    images,
		Questions: questions,
	}

	sysReq.Runner = systemOneRunner(request)

	return sysReq, nil
}

type baseAnswer struct {
	Type string `json:"type"`
}

type rawNoulAnswer struct {
	Type       string  `json:"type"`
	Noul       float64 `json:"noul"`
	Confidence float64 `json:"confidence,omitempty"`
}

type rawChoiceAnswer struct {
	Type          string             `json:"type"`
	Choice        string             `json:"choice"`
	Probabilities map[string]float64 `json:"probabilities"`
	Confidence    float64            `json:"confidence"`
}

type rawScoreAnswer struct {
	Type          string             `json:"type"`
	Score         float64            `json:"score"`
	Legend        map[string]string  `json:"legend"`
	Probabilities map[string]float64 `json:"probabilities"`
	Confidence    float64            `json:"confidence"`
}

func toDecisionResponse(sysResp *api.SystemOneResponse, request *decision.Request) (*decision.Response, error) {
	questionMap := make(map[string]decision.Question, len(request.Questions))
	for _, q := range request.Questions {
		questionMap[q.Meta().Name] = q
	}

	answers := make(map[string]decision.Answer)

	if sysResp.Answers != nil {
		for name, rawJSON := range sysResp.Answers.All() {
			var base baseAnswer
			if err := json.Unmarshal(rawJSON, &base); err != nil {
				return nil, fmt.Errorf("failed to unmarshal answer %q: %w", name, err)
			}

			// Fallback type from request question if empty in response
			ansType := base.Type
			if ansType == "" {
				if q, ok := questionMap[name]; ok {
					switch q.Kind() {
					case decision.QuestionPredicate:
						ansType = "noul"
					case decision.QuestionChoice:
						ansType = "choice"
					case decision.QuestionScore:
						ansType = "score"
					}
				}
			}

			switch ansType {
			case "noul":
				var raw rawNoulAnswer
				if err := json.Unmarshal(rawJSON, &raw); err != nil {
					return nil, fmt.Errorf("failed to unmarshal noul answer %q: %w", name, err)
				}
				ans := decision.PredicateAnswer{
					AnswerMeta:  decision.AnswerMeta{Name: name},
					Probability: raw.Noul,
				}
				if raw.Confidence > 0 {
					ans.Confidence = raw.Confidence
				}
				answers[name] = ans

			case "choice":
				var raw rawChoiceAnswer
				if err := json.Unmarshal(rawJSON, &raw); err != nil {
					return nil, fmt.Errorf("failed to unmarshal choice answer %q: %w", name, err)
				}
				ans := decision.ChoiceAnswer{
					AnswerMeta: decision.AnswerMeta{Name: name, Confidence: raw.Confidence},
					Choice:     raw.Choice,
				}

				var choiceProbs []decision.OptionProbability
				if q, ok := questionMap[name].(decision.ChoiceQuestion); ok && len(q.Choices) > 0 {
					seen := make(map[string]bool, len(q.Choices))
					for _, c := range q.Choices {
						var prob float64
						if raw.Probabilities != nil {
							prob = raw.Probabilities[c.Value]
						}
						choiceProbs = append(choiceProbs, decision.OptionProbability{
							Value:       c.Value,
							Probability: prob,
						})
						seen[c.Value] = true
					}
					if len(choiceProbs) < len(raw.Probabilities) {
						var extraKeys []string
						for k := range raw.Probabilities {
							if !seen[k] {
								extraKeys = append(extraKeys, k)
							}
						}
						sort.Strings(extraKeys)
						for _, k := range extraKeys {
							choiceProbs = append(choiceProbs, decision.OptionProbability{
								Value:       k,
								Probability: raw.Probabilities[k],
							})
						}
					}
				} else if len(raw.Probabilities) > 0 {
					keys := make([]string, 0, len(raw.Probabilities))
					for k := range raw.Probabilities {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					for _, k := range keys {
						choiceProbs = append(choiceProbs, decision.OptionProbability{
							Value:       k,
							Probability: raw.Probabilities[k],
						})
					}
				}
				ans.ChoiceProbabilities = choiceProbs
				answers[name] = ans

			case "score":
				var raw rawScoreAnswer
				if err := json.Unmarshal(rawJSON, &raw); err != nil {
					return nil, fmt.Errorf("failed to unmarshal score answer %q: %w", name, err)
				}
				ans := decision.ScoreAnswer{
					AnswerMeta: decision.AnswerMeta{Name: name, Confidence: raw.Confidence},
					Score:      raw.Score,
				}

				var scoreProbs []decision.LevelProbability
				if q, ok := questionMap[name].(decision.ScoreQuestion); ok && len(q.Levels) > 0 {
					scoreProbs = make([]decision.LevelProbability, len(q.Levels))
					for i := 0; i < len(q.Levels); i++ {
						var prob float64
						if raw.Probabilities != nil {
							prob = raw.Probabilities[strconv.Itoa(i)]
						}
						scoreProbs[i] = decision.LevelProbability{
							Index:       i,
							Label:       q.Levels[i].Label,
							Probability: prob,
						}
					}
				} else if len(raw.Legend) > 0 {
					scoreProbs = make([]decision.LevelProbability, len(raw.Legend))
					for i := 0; i < len(raw.Legend); i++ {
						idxStr := strconv.Itoa(i)
						var prob float64
						if raw.Probabilities != nil {
							prob = raw.Probabilities[idxStr]
						}
						scoreProbs[i] = decision.LevelProbability{
							Index:       i,
							Label:       raw.Legend[idxStr],
							Probability: prob,
						}
					}
				}
				ans.ScoreProbabilities = scoreProbs
				answers[name] = ans

			default:
				return nil, fmt.Errorf("unsupported answer type %q for question %q", ansType, name)
			}
		}
	}

	metrics := &message.TokenMetrics{
		TotalTokens: sysResp.Usage.InputTokens + sysResp.Usage.OutputTokens,
		Tokens: message.TokenDetails{
			Input:  sysResp.Usage.InputTokens,
			Output: sysResp.Usage.OutputTokens,
		},
	}
	if sysResp.PromptEvalCachedCount != nil {
		metrics.Tokens.CacheRead = *sysResp.PromptEvalCachedCount
	}

	modelName := sysResp.Model
	if modelName == "" {
		modelName = request.Model
	}

	return &decision.Response{
		Model:   modelName,
		Answers: answers,
		Metrics: metrics,
	}, nil
}
