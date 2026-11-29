package loomgenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai/interactions/models/decisions"
	"google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

var _ decision.Provider = (*Provider)(nil)

// Evaluate executes a decision evaluation request for the given questions using Google GenAI's Decisions API.
func (p *Provider) Evaluate(ctx context.Context, req *decision.Request) (*decision.Response, error) {
	if p == nil || p.client == nil || p.client.Decisions == nil {
		return nil, fmt.Errorf("genai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("decision: request cannot be nil")
	}

	if err := p.validateDecisionRequestProfile(req); err != nil {
		return nil, err
	}

	body, err := toCreateDecisionRequest(req)
	if err != nil {
		return nil, fmt.Errorf("genai: build decision request: %w", err)
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": providerName,
				"payload":  body,
			},
		})
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(
		attribute.String("genai.api.type", "decisions"),
	)

	res, err := p.client.Decisions.Create(ctx, operations.CreateDecisionRequest{
		Body: body,
	})
	if err != nil {
		return nil, fmt.Errorf("genai: create decision: %w", err)
	}
	if res == nil || res.CreateDecisionResponse == nil {
		return nil, fmt.Errorf("genai: empty decision response")
	}

	return toDecisionResponse(req, res.CreateDecisionResponse), nil
}

func toCreateDecisionRequest(req *decision.Request) (decisions.CreateDecisionRequest, error) {
	if req == nil {
		return decisions.CreateDecisionRequest{}, fmt.Errorf("decision: request cannot be nil")
	}

	model := strings.TrimSpace(req.Model)
	if model == "" {
		return decisions.CreateDecisionRequest{}, fmt.Errorf("model cannot be empty")
	}
	if !strings.Contains(model, "/") {
		model = "models/" + model
	}

	if len(req.Questions) == 0 {
		return decisions.CreateDecisionRequest{}, fmt.Errorf("at least one decision question is required")
	}

	var stateText string
	switch v := req.Input.State.(type) {
	case string:
		stateText = v
	case nil:
		stateText = ""
	default:
		data, err := json.Marshal(v)
		if err != nil {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("marshal input state to JSON: %w", err)
		}
		stateText = string(data)
	}

	var input decisions.Input
	if len(req.Input.Images) == 0 {
		input = decisions.NewInput(stateText)
	} else {
		contents := make([]decisions.DecisionInputContent, 0, 1+len(req.Input.Images))
		if stateText != "" {
			contents = append(contents, decisions.NewDecisionInputContent(interactions.TextContent{
				Text: stateText,
			}))
		}
		for _, img := range req.Input.Images {
			var imgContent interactions.ImageContent
			if img.URL != "" {
				url := img.URL
				imgContent.URI = &url
				if img.MIMEType != "" {
					mt := interactions.ImageContentMimeType(img.MIMEType)
					imgContent.MimeType = &mt
				}
			} else if len(img.Data) > 0 {
				encoded := base64.StdEncoding.EncodeToString(img.Data)
				imgContent.Data = &encoded
				mimeType := img.MIMEType
				if mimeType == "" {
					mimeType = "image/png"
				}
				mt := interactions.ImageContentMimeType(mimeType)
				imgContent.MimeType = &mt
			} else {
				return decisions.CreateDecisionRequest{}, profile.NewUnsupportedModalityError(providerName, req.Model, profile.ModalityImage, "image block is empty: missing both data and url")
			}
			contents = append(contents, decisions.NewDecisionInputContent(imgContent))
		}
		input = decisions.NewInput(contents)
	}

	questions := make(map[string]decisions.Question, len(req.Questions))
	for _, q := range req.Questions {
		if q.Name == "" {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("question name cannot be empty")
		}
		if _, exists := questions[q.Name]; exists {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("duplicate question name: %q", q.Name)
		}

		switch q.Type {
		case decision.QuestionPredicate:
			nq := decisions.NoulQuestion{
				Instructions: decisions.NewNoulQuestionInstructions(q.Instructions),
			}
			if q.TrueDescription != "" || q.FalseDescription != "" {
				criteria := &decisions.NoulCriteria{}
				if q.TrueDescription != "" {
					td := q.TrueDescription
					criteria.TrueDescription = &td
				}
				if q.FalseDescription != "" {
					fd := q.FalseDescription
					criteria.FalseDescription = &fd
				}
				nq.Criteria = criteria
			}
			questions[q.Name] = decisions.NewQuestion(nq)

		case decision.QuestionChoice:
			criteria := make(map[string]string, len(q.Choices))
			for _, c := range q.Choices {
				criteria[c.Value] = c.Description
			}
			questions[q.Name] = decisions.NewQuestion(decisions.ChoiceQuestion{
				Instructions: decisions.NewChoiceQuestionInstructions(q.Instructions),
				Criteria:     criteria,
			})

		case decision.QuestionScore:
			criteria := make([]string, len(q.Levels))
			for i, l := range q.Levels {
				switch {
				case l.Label != "" && l.Description != "":
					criteria[i] = l.Label + ": " + l.Description
				case l.Description != "":
					criteria[i] = l.Description
				default:
					criteria[i] = l.Label
				}
			}
			questions[q.Name] = decisions.NewQuestion(decisions.ScoreQuestion{
				Instructions: decisions.NewScoreQuestionInstructions(q.Instructions),
				Criteria:     criteria,
			})

		default:
			return decisions.CreateDecisionRequest{}, fmt.Errorf("unsupported question type: %s", q.Type)
		}
	}

	return decisions.CreateDecisionRequest{
		Model:     model,
		Input:     input,
		Questions: questions,
	}, nil
}

func toDecisionResponse(req *decision.Request, res *decisions.CreateDecisionResponse) *decision.Response {
	questionByName := make(map[string]decision.Question)
	if req != nil {
		for _, q := range req.Questions {
			questionByName[q.Name] = q
		}
	}

	blocked := res.PromptFeedback != nil && res.PromptFeedback.BlockReason != nil
	answers := make(map[string]decision.Answer, len(res.Answers))

	for name, ans := range res.Answers {
		switch {
		case ans.NoulAnswer != nil:
			answers[name] = decision.Answer{
				Name:        name,
				Type:        decision.QuestionPredicate,
				Probability: ans.NoulAnswer.Noul,
				Confidence:  ans.NoulAnswer.Confidence,
			}

		case ans.ChoiceAnswer != nil:
			answers[name] = decision.Answer{
				Name:                name,
				Type:                decision.QuestionChoice,
				Choice:              ans.ChoiceAnswer.Choice,
				Confidence:          ans.ChoiceAnswer.Confidence,
				ChoiceProbabilities: toChoiceProbabilities(questionByName[name], ans.ChoiceAnswer.Probabilities),
			}

		case ans.ScoreAnswer != nil:
			answers[name] = decision.Answer{
				Name:               name,
				Type:               decision.QuestionScore,
				Score:              ans.ScoreAnswer.Score,
				Confidence:         ans.ScoreAnswer.Confidence,
				ScoreProbabilities: toScoreProbabilities(questionByName[name], ans.ScoreAnswer.Probabilities, ans.ScoreAnswer.Legend),
			}

		default:
			var qType decision.QuestionType
			if q, ok := questionByName[name]; ok {
				qType = q.Type
			}
			answers[name] = decision.Answer{
				Name:    name,
				Type:    qType,
				Refused: blocked,
			}
		}
	}

	if blocked && req != nil {
		for _, q := range req.Questions {
			if _, ok := answers[q.Name]; !ok {
				answers[q.Name] = decision.Answer{
					Name:    q.Name,
					Type:    q.Type,
					Refused: true,
				}
			}
		}
	}

	var metrics *message.TokenMetrics
	if res.Usage != nil {
		var input, output, cached, reasoning, total int
		if res.Usage.TotalInputTokens != nil {
			input = *res.Usage.TotalInputTokens
		}
		if res.Usage.TotalOutputTokens != nil {
			output = *res.Usage.TotalOutputTokens
		}
		if res.Usage.TotalCachedTokens != nil {
			cached = *res.Usage.TotalCachedTokens
		}
		if res.Usage.TotalThoughtTokens != nil {
			reasoning = *res.Usage.TotalThoughtTokens
		}
		if res.Usage.TotalTokens != nil {
			total = *res.Usage.TotalTokens
		} else {
			total = input + output + reasoning
		}
		metrics = &message.TokenMetrics{
			TotalTokens: total,
			Tokens: message.TokenDetails{
				Input:     input,
				Output:    output,
				CacheRead: cached,
				Reasoning: reasoning,
			},
		}
	}

	model := ""
	if req != nil {
		model = req.Model
	}

	return &decision.Response{
		Model:   model,
		Answers: answers,
		Metrics: metrics,
	}
}

func toChoiceProbabilities(q decision.Question, probs map[string]float64) []decision.OptionProbability {
	if len(probs) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(probs))
	out := make([]decision.OptionProbability, 0, len(probs))
	for _, c := range q.Choices {
		if p, ok := probs[c.Value]; ok {
			out = append(out, decision.OptionProbability{
				Value:       c.Value,
				Probability: p,
			})
			seen[c.Value] = true
		}
	}
	var extra []string
	for k := range probs {
		if !seen[k] {
			extra = append(extra, k)
		}
	}
	sort.Strings(extra)
	for _, k := range extra {
		out = append(out, decision.OptionProbability{
			Value:       k,
			Probability: probs[k],
		})
	}
	return out
}

func toScoreProbabilities(q decision.Question, probs map[string]float64, legend map[string]string) []decision.LevelProbability {
	if len(probs) == 0 {
		return nil
	}
	out := make([]decision.LevelProbability, 0, len(probs))
	for k, p := range probs {
		idx, err := strconv.Atoi(k)
		label := ""
		if err == nil && idx >= 0 && idx < len(q.Levels) && q.Levels[idx].Label != "" {
			label = q.Levels[idx].Label
		} else if legendLabel, ok := legend[k]; ok && legendLabel != "" {
			label = legendLabel
		} else {
			label = k
		}
		out = append(out, decision.LevelProbability{
			Index:       idx,
			Label:       label,
			Probability: p,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Index != out[j].Index {
			return out[i].Index < out[j].Index
		}
		return out[i].Label < out[j].Label
	})
	return out
}

func (p *Provider) validateDecisionRequestProfile(req *decision.Request) error {
	if p == nil || req == nil {
		return nil
	}
	prof, ok := p.lookupProfile(req.Model)
	if !ok {
		return nil
	}
	if len(req.Input.Images) > 0 && prof.HasInputModalities() && !prof.SupportsInputModality(profile.ModalityImage) {
		return profile.NewUnsupportedModalityError(p.Name(), req.Model, profile.ModalityImage, "model profile does not list image input modality")
	}
	return validateDecisionStateModalities(p.Name(), req.Model, prof, req.Input.State)
}

func validateDecisionStateModalities(providerName, model string, prof profile.Profile, state any) error {
	if state == nil || !prof.HasInputModalities() {
		return nil
	}
	switch s := state.(type) {
	case string:
		if s != "" && !prof.SupportsInputModality(profile.ModalityText) {
			return profile.NewUnsupportedModalityError(providerName, model, profile.ModalityText, "model profile does not list text input modality")
		}
	case message.Message:
		if s != nil {
			return prof.ValidateContentModalities(providerName, model, s.GetContent())
		}
	case []message.Message:
		return prof.ValidateMessagesModalities(providerName, model, s)
	case message.Content:
		return prof.ValidateContentModalities(providerName, model, s)
	case []message.Block:
		return prof.ValidateContentModalities(providerName, model, message.Content(s))
	case message.Block:
		if s != nil {
			return prof.ValidateContentModalities(providerName, model, message.Content{s})
		}
	default:
		if !prof.SupportsInputModality(profile.ModalityText) {
			return profile.NewUnsupportedModalityError(providerName, model, profile.ModalityText, "model profile does not list text input modality")
		}
	}
	return nil
}
