package loomgenai

import (
	"context"
	"encoding/base64"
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

	content := req.Input.Content()
	var input decisions.Input
	if !decision.HasMedia(content) {
		input = decisions.NewInput(compactInputText(content))
	} else {
		contents := make([]decisions.DecisionInputContent, 0, len(content))
		for _, block := range content {
			switch b := block.(type) {
			case *message.TextBlock:
				if b.Text != "" {
					contents = append(contents, decisions.NewDecisionInputContent(interactions.TextContent{Text: b.Text}))
				}
			case *message.StructuredBlock:
				contents = append(contents, decisions.NewDecisionInputContent(interactions.TextContent{Text: string(b.Value)}))
			case *message.ImageBlock:
				imgContent, err := decisionImageContent(req.Model, b)
				if err != nil {
					return decisions.CreateDecisionRequest{}, err
				}
				contents = append(contents, decisions.NewDecisionInputContent(imgContent))
			case *message.AudioBlock:
				audio, err := decisionAudioContent(req.Model, b)
				if err != nil {
					return decisions.CreateDecisionRequest{}, err
				}
				contents = append(contents, decisions.NewDecisionInputContent(audio))
			case *message.VideoBlock:
				video, err := decisionVideoContent(req.Model, b)
				if err != nil {
					return decisions.CreateDecisionRequest{}, err
				}
				contents = append(contents, decisions.NewDecisionInputContent(video))
			case *message.DocumentBlock:
				doc, err := decisionDocumentContent(req.Model, b)
				if err != nil {
					return decisions.CreateDecisionRequest{}, err
				}
				contents = append(contents, decisions.NewDecisionInputContent(doc))
			default:
				return decisions.CreateDecisionRequest{}, decisionUnsupportedBlock(req.Model, block)
			}
		}
		input = decisions.NewInput(contents)
	}

	questions := make(map[string]decisions.Question, len(req.Questions))
	for i, question := range req.Questions {
		if question == nil {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("question %d cannot be nil", i)
		}
		name := question.Meta().Name
		if name == "" {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("question name cannot be empty")
		}
		if _, exists := questions[name]; exists {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("duplicate question name: %q", name)
		}

		instructions, err := decisionInstructions(req.Model, question.Meta().Instructions)
		if err != nil {
			return decisions.CreateDecisionRequest{}, fmt.Errorf("question %q: %w", name, err)
		}

		switch q := question.(type) {
		case decision.PredicateQuestion:
			nq := decisions.NoulQuestion{
				Instructions: decisions.NewNoulQuestionInstructions(instructions),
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
			questions[name] = decisions.NewQuestion(nq)

		case decision.ChoiceQuestion:
			criteria := make(map[string]string, len(q.Choices))
			for _, c := range q.Choices {
				criteria[c.Value] = c.Description
			}
			questions[name] = decisions.NewQuestion(decisions.ChoiceQuestion{
				Instructions: decisions.NewChoiceQuestionInstructions(instructions),
				Criteria:     criteria,
			})

		case decision.ScoreQuestion:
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
			questions[name] = decisions.NewQuestion(decisions.ScoreQuestion{
				Instructions: decisions.NewScoreQuestionInstructions(instructions),
				Criteria:     criteria,
			})

		default:
			return decisions.CreateDecisionRequest{}, fmt.Errorf("unsupported question type: %s", question.Kind())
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
			questionByName[q.Meta().Name] = q
		}
	}

	blocked := res.PromptFeedback != nil && res.PromptFeedback.BlockReason != nil
	answers := make(map[string]decision.Answer, len(res.Answers))

	for name, ans := range res.Answers {
		switch {
		case ans.NoulAnswer != nil:
			answers[name] = decision.PredicateAnswer{
				AnswerMeta:  decision.AnswerMeta{Name: name, Confidence: ans.NoulAnswer.Confidence},
				Probability: ans.NoulAnswer.Noul,
			}

		case ans.ChoiceAnswer != nil:
			cq, _ := questionByName[name].(decision.ChoiceQuestion)
			answers[name] = decision.ChoiceAnswer{
				AnswerMeta:          decision.AnswerMeta{Name: name, Confidence: ans.ChoiceAnswer.Confidence},
				Choice:              ans.ChoiceAnswer.Choice,
				ChoiceProbabilities: toChoiceProbabilities(cq.Choices, ans.ChoiceAnswer.Probabilities),
			}

		case ans.ScoreAnswer != nil:
			sq, _ := questionByName[name].(decision.ScoreQuestion)
			answers[name] = decision.ScoreAnswer{
				AnswerMeta:         decision.AnswerMeta{Name: name, Confidence: ans.ScoreAnswer.Confidence},
				Score:              ans.ScoreAnswer.Score,
				ScoreProbabilities: toScoreProbabilities(sq.Levels, ans.ScoreAnswer.Probabilities, ans.ScoreAnswer.Legend),
			}

		default:
			var qType decision.QuestionType
			if q, ok := questionByName[name]; ok {
				qType = q.Kind()
			}
			answers[name] = decision.NewAnswer(qType, name, blocked)
		}
	}

	if blocked && req != nil {
		for _, q := range req.Questions {
			if q == nil {
				continue
			}
			if _, ok := answers[q.Meta().Name]; !ok {
				answers[q.Meta().Name] = decision.RefusedAnswer(q)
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

func toChoiceProbabilities(choices []decision.Option, probs map[string]float64) []decision.OptionProbability {
	if len(probs) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(probs))
	out := make([]decision.OptionProbability, 0, len(probs))
	for _, c := range choices {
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

func toScoreProbabilities(levels []decision.Level, probs map[string]float64, legend map[string]string) []decision.LevelProbability {
	if len(probs) == 0 {
		return nil
	}
	out := make([]decision.LevelProbability, 0, len(probs))
	for k, p := range probs {
		idx, err := strconv.Atoi(k)
		label := ""
		if err == nil && idx >= 0 && idx < len(levels) && levels[idx].Label != "" {
			label = levels[idx].Label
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
	if err := req.Input.Err(); err != nil {
		return err
	}
	prof, ok := p.lookupProfile(req.Model)
	if !ok {
		return nil
	}
	if err := prof.ValidateContentModalities(p.Name(), req.Model, req.Input.Content()); err != nil {
		return err
	}
	for i, q := range req.Questions {
		if q == nil {
			return fmt.Errorf("genai: question %d cannot be nil", i)
		}
		if err := prof.ValidateContentModalities(p.Name(), req.Model, q.Meta().Instructions); err != nil {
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

func decisionImageContent(model string, img *message.ImageBlock) (interactions.ImageContent, error) {
	var imgContent interactions.ImageContent
	if img == nil {
		return imgContent, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, "image block is nil")
	}
	switch {
	case img.URL != "":
		url := img.URL
		imgContent.URI = &url
		if img.MIMEType != "" {
			mt := interactions.ImageContentMimeType(img.MIMEType)
			imgContent.MimeType = &mt
		}
	case len(img.Data) > 0:
		encoded := base64.StdEncoding.EncodeToString(img.Data)
		imgContent.Data = &encoded
		mimeType := img.MIMEType
		if mimeType == "" {
			mimeType = "image/png"
		}
		mt := interactions.ImageContentMimeType(mimeType)
		imgContent.MimeType = &mt
	default:
		return imgContent, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, "image block is empty: missing both data and url")
	}
	return imgContent, nil
}

func decisionAudioContent(model string, audio *message.AudioBlock) (interactions.AudioContent, error) {
	var out interactions.AudioContent
	if audio == nil {
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "audio block is nil")
	}
	switch {
	case audio.URL != "":
		url := audio.URL
		out.URI = &url
	case len(audio.Data) > 0:
		if audio.MIMEType == "" {
			return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "audio data requires a MIME type")
		}
		encoded := base64.StdEncoding.EncodeToString(audio.Data)
		out.Data = &encoded
	case audio.FileID != "":
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "the genai decision API accepts audio by URL or inline data, not by file ID")
	default:
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "audio block is empty: missing both data and url")
	}
	if audio.MIMEType != "" {
		mt := interactions.AudioContentMimeType(audio.MIMEType)
		out.MimeType = &mt
	}
	return out, nil
}

func decisionVideoContent(model string, video *message.VideoBlock) (interactions.VideoContent, error) {
	var out interactions.VideoContent
	if video == nil {
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "video block is nil")
	}
	switch {
	case video.URL != "":
		url := video.URL
		out.URI = &url
	case len(video.Data) > 0:
		if video.MIMEType == "" {
			return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "video data requires a MIME type")
		}
		encoded := base64.StdEncoding.EncodeToString(video.Data)
		out.Data = &encoded
	case video.FileID != "":
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "the genai decision API accepts video by URL or inline data, not by file ID")
	default:
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "video block is empty: missing both data and url")
	}
	if video.MIMEType != "" {
		mt := interactions.VideoContentMimeType(video.MIMEType)
		out.MimeType = &mt
	}
	return out, nil
}

func decisionDocumentContent(model string, doc *message.DocumentBlock) (interactions.DocumentContent, error) {
	var out interactions.DocumentContent
	if doc == nil {
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "document block is nil")
	}
	switch {
	case doc.URL != "":
		url := doc.URL
		out.URI = &url
	case len(doc.Data) > 0:
		if doc.MIMEType == "" {
			return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "document data requires a MIME type")
		}
		encoded := base64.StdEncoding.EncodeToString(doc.Data)
		out.Data = &encoded
	case doc.FileID != "":
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "the genai decision API accepts documents by URL or inline data, not by file ID")
	default:
		return out, profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "document block is empty: missing both data and url")
	}
	if doc.MIMEType != "" {
		mt := interactions.DocumentContentMimeType(doc.MIMEType)
		out.MimeType = &mt
	}
	return out, nil
}

func decisionUnsupportedBlock(model string, block message.Block) error {
	switch block.(type) {
	case *message.AudioBlock:
		return profile.NewUnsupportedModalityError(providerName, model, profile.ModalityAudio, "the genai decision API accepts only text in question instructions; pass audio in the input")
	case *message.VideoBlock:
		return profile.NewUnsupportedModalityError(providerName, model, profile.ModalityVideo, "the genai decision API accepts only text in question instructions; pass video in the input")
	case *message.DocumentBlock:
		return profile.NewUnsupportedModalityError(providerName, model, profile.ModalityPDF, "the genai decision API accepts only text in question instructions; pass documents in the input")
	default:
		return fmt.Errorf("genai: unsupported content block %T", block)
	}
}

// decisionInstructions renders question instructions as text. The decision API
// accepts only text instructions, so media is rejected and structured data is
// sent as its JSON text.
func decisionInstructions(model string, content message.Content) (string, error) {
	for _, block := range content {
		switch block.(type) {
		case *message.TextBlock, *message.StructuredBlock:
		case *message.ImageBlock:
			return "", profile.NewUnsupportedModalityError(providerName, model, profile.ModalityImage, "the genai decision API accepts only text in question instructions; pass images in the input")
		default:
			return "", decisionUnsupportedBlock(model, block)
		}
	}
	return decision.RenderText(content), nil
}
