package loomcopilot

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var _ decision.Provider = (*Provider)(nil)

// DecisionExtensionID is the unique extension ID for [DecisionOptions].
const DecisionExtensionID = "copilot.decision"

const (
	minDecisionTimeoutMs = 250
	maxDecisionTimeoutMs = 30000
)

// DecisionOptions configures Copilot-specific parameters for a [decision.Request]
// via [decision.WithExtensionOption] or [decision.Request.Extensions].
type DecisionOptions struct {
	// Purpose is a static identifier of the calling feature used only for
	// runtime telemetry (never sent to the model).
	Purpose string `json:"purpose,omitempty"`
	// TimeoutMs sets the end-to-end deadline in milliseconds (250–30000).
	// When nil, the Copilot runtime default (5000 ms) applies.
	TimeoutMs *int32 `json:"timeout_ms,omitempty"`
	// SelectionID selects an account returned by account.getAllUsers.
	SelectionID string `json:"selection_id,omitempty"`
	// GitHubToken overrides the account token for this request.
	GitHubToken string `json:"github_token,omitempty"`
}

// ExtensionID returns [DecisionExtensionID].
func (DecisionOptions) ExtensionID() string { return DecisionExtensionID }

// Evaluate executes a sessionless decision evaluation request using the
// Copilot SDK's `decisions.ask` RPC (`Client.Decisions().Ask`).
//
// When the Copilot runtime rejects the request, the returned error wraps
// [*copilot.DecisionError] so callers can inspect its Kind and Data via
// [errors.As].
func (p *Provider) Evaluate(ctx context.Context, request *decision.Request) (*decision.Response, error) {
	if p == nil || p.mgr == nil {
		return nil, fmt.Errorf("copilot: provider is not initialized")
	}
	if request == nil {
		return nil, fmt.Errorf("decision: request cannot be nil")
	}

	if err := p.validateDecisionRequestProfile(request); err != nil {
		return nil, err
	}

	askReq, err := toDecisionsAskRequest(request)
	if err != nil {
		return nil, fmt.Errorf("copilot: convert decision request: %w", err)
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": "copilot",
				"payload":  askReq,
			},
		})
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(
		attribute.String("copilot.api.type", "decisions"),
	)

	res, err := p.mgr.askDecision(ctx, askReq)
	if err != nil {
		return nil, fmt.Errorf("copilot: evaluate decisions: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("copilot: empty decision response")
	}

	return toDecisionResponse(request, res), nil
}

func (p *Provider) validateDecisionRequestProfile(request *decision.Request) error {
	if err := request.Input.Err(); err != nil {
		return err
	}
	if request.Model == "" {
		return nil
	}
	prof, ok := p.GetProfile(request.Model)
	if !ok {
		return nil
	}
	if !prof.Capabilities.Decision && (prof.Capabilities.Completion || prof.Capabilities.Embedding) {
		return profile.NewUnsupportedCapabilityError(p.Name(), request.Model, "decision", "model profile has Decision=false")
	}
	if err := prof.ValidateContentModalities(p.Name(), request.Model, request.Input.Content()); err != nil {
		return err
	}
	for i, q := range request.Questions {
		if q == nil {
			return fmt.Errorf("copilot: question %d cannot be nil", i)
		}
		if err := prof.ValidateContentModalities(p.Name(), request.Model, q.Meta().Instructions); err != nil {
			return fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
		}
	}
	return nil
}

func extractDecisionOptions(req *decision.Request) DecisionOptions {
	if req == nil || req.Extensions == nil {
		return DecisionOptions{}
	}
	switch v := req.Extensions[DecisionExtensionID].(type) {
	case DecisionOptions:
		return v
	case *DecisionOptions:
		if v != nil {
			return *v
		}
	}
	return DecisionOptions{}
}

func toDecisionsAskRequest(request *decision.Request) (*rpc.DecisionsAskRequest, error) {
	if request == nil {
		return nil, fmt.Errorf("decision: request cannot be nil")
	}
	if len(request.Questions) == 0 {
		return nil, fmt.Errorf("at least one question is required")
	}

	ctxPayload, err := toDecisionContext(request.Model, request.Input.Content())
	if err != nil {
		return nil, err
	}

	questions := make([]rpc.DecisionQuestion, 0, len(request.Questions))
	seenNames := make(map[string]struct{}, len(request.Questions))
	for i, q := range request.Questions {
		if q == nil {
			return nil, fmt.Errorf("question %d cannot be nil", i)
		}
		name := q.Meta().Name
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("question %d name cannot be empty", i)
		}
		if _, dup := seenNames[name]; dup {
			return nil, fmt.Errorf("duplicate question name %q", name)
		}
		seenNames[name] = struct{}{}

		instr, err := toDecisionInstructionText(request.Model, q.Meta().Instructions)
		if err != nil {
			return nil, fmt.Errorf("question %q instructions: %w", name, err)
		}

		switch typed := q.(type) {
		case decision.PredicateQuestion:
			dq := rpc.DecisionQuestionBoolean{
				Name:         name,
				Instructions: instr,
			}
			if typed.TrueDescription != "" {
				dq.WhenTrue = new(typed.TrueDescription)
			}
			if typed.FalseDescription != "" {
				dq.WhenFalse = new(typed.FalseDescription)
			}
			questions = append(questions, dq)

		case decision.ChoiceQuestion:
			if len(typed.Choices) == 0 {
				return nil, fmt.Errorf("question %q: choice question requires at least one option", name)
			}
			opts := make([]rpc.DecisionOption, 0, len(typed.Choices))
			for _, c := range typed.Choices {
				if !isValidDecisionOptionValue(c.Value) {
					return nil, fmt.Errorf("question %q: invalid choice value %q (must match [A-Za-z0-9._:/@-]{1,64})", name, c.Value)
				}
				opt := rpc.DecisionOption{Value: c.Value}
				if c.Description != "" {
					opt.Description = new(c.Description)
				}
				opts = append(opts, opt)
			}
			questions = append(questions, rpc.DecisionQuestionChoice{
				Name:         name,
				Instructions: instr,
				Options:      opts,
			})

		case decision.ScoreQuestion:
			if len(typed.Levels) == 0 {
				return nil, fmt.Errorf("question %q: score question requires at least one level", name)
			}
			levels := make([]rpc.DecisionLevel, 0, len(typed.Levels))
			for _, l := range typed.Levels {
				lvl := rpc.DecisionLevel{Label: l.Label}
				if l.Description != "" {
					lvl.Description = new(l.Description)
				}
				levels = append(levels, lvl)
			}
			questions = append(questions, rpc.DecisionQuestionScore{
				Name:         name,
				Instructions: instr,
				Levels:       levels,
			})

		default:
			return nil, fmt.Errorf("unsupported decision question type %q", q.Kind())
		}
	}

	req := &rpc.DecisionsAskRequest{
		Context:   ctxPayload,
		Questions: questions,
	}
	if model := strings.TrimSpace(request.Model); model != "" {
		req.Model = &model
	}

	opts := extractDecisionOptions(request)
	if opts.Purpose != "" {
		req.Purpose = new(opts.Purpose)
	}
	if opts.SelectionID != "" {
		req.SelectionID = new(opts.SelectionID)
	}
	if opts.GitHubToken != "" {
		req.GitHubToken = new(opts.GitHubToken)
	}
	if opts.TimeoutMs != nil {
		ms := *opts.TimeoutMs
		if ms < minDecisionTimeoutMs || ms > maxDecisionTimeoutMs {
			return nil, fmt.Errorf("timeout_ms %d out of allowed range [%d, %d]", ms, minDecisionTimeoutMs, maxDecisionTimeoutMs)
		}
		req.TimeoutMs = new(ms)
	}

	return req, nil
}

func toDecisionContext(model string, content message.Content) (rpc.DecisionContext, error) {
	if len(content) == 0 {
		return nil, fmt.Errorf("decision input cannot be empty")
	}

	var (
		textParts  []string
		structured []*message.StructuredBlock
	)
	for _, block := range content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil && b.Text != "" {
				textParts = append(textParts, b.Text)
			}
		case *message.StructuredBlock:
			if b != nil && len(b.Value) > 0 {
				structured = append(structured, b)
			}
		default:
			return nil, decisionUnsupportedBlock(model, block)
		}
	}

	if len(textParts) == 0 && len(structured) == 1 {
		val, ok := decodeDecisionJSONContext(structured[0].Value)
		if !ok {
			return nil, fmt.Errorf("structured decision context must be a JSON object or array of JSON objects")
		}
		return rpc.DecisionContextJSON{Value: val}, nil
	}

	parts := make([]string, 0, len(content))
	for _, block := range content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil && b.Text != "" {
				parts = append(parts, b.Text)
			}
		case *message.StructuredBlock:
			if b != nil && len(b.Value) > 0 {
				parts = append(parts, string(b.Value))
			}
		}
	}
	if len(parts) == 0 {
		return nil, fmt.Errorf("decision input cannot be empty")
	}
	return rpc.DecisionContextText{Text: strings.Join(parts, "\n")}, nil
}

func decodeDecisionJSONContext(raw json.RawMessage) (any, bool) {
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err == nil && obj != nil {
		return obj, true
	}
	var arr []map[string]any
	if err := json.Unmarshal(raw, &arr); err == nil && arr != nil {
		for _, elem := range arr {
			if elem == nil {
				return nil, false
			}
		}
		return arr, true
	}
	return nil, false
}

func toDecisionInstructionText(model string, content message.Content) (string, error) {
	parts := make([]string, 0, len(content))
	for _, block := range content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil && b.Text != "" {
				parts = append(parts, b.Text)
			}
		case *message.StructuredBlock:
			if b != nil && len(b.Value) > 0 {
				parts = append(parts, string(b.Value))
			}
		default:
			return "", decisionUnsupportedBlock(model, block)
		}
	}
	return strings.Join(parts, "\n"), nil
}

func decisionUnsupportedBlock(model string, block message.Block) error {
	switch block.(type) {
	case *message.ImageBlock:
		return profile.NewUnsupportedModalityError("copilot", model, profile.ModalityImage, "copilot decisions only support text and JSON context")
	case *message.AudioBlock:
		return profile.NewUnsupportedModalityError("copilot", model, profile.ModalityAudio, "copilot decisions only support text and JSON context")
	case *message.VideoBlock:
		return profile.NewUnsupportedModalityError("copilot", model, profile.ModalityVideo, "copilot decisions only support text and JSON context")
	case *message.DocumentBlock:
		return profile.NewUnsupportedModalityError("copilot", model, profile.ModalityPDF, "copilot decisions only support text and JSON context")
	default:
		return fmt.Errorf("copilot: unsupported decision content block %T", block)
	}
}

// isValidDecisionOptionValue validates the Copilot SDK rule for choice option
// identifiers: letters, digits, and "._:/@-", 1–64 characters.
func isValidDecisionOptionValue(v string) bool {
	if len(v) == 0 || len(v) > 64 {
		return false
	}
	for i := 0; i < len(v); i++ {
		c := v[i]
		isAlphaNum := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
		isAllowedPunct := c == '.' || c == '_' || c == ':' || c == '/' || c == '@' || c == '-'
		if !isAlphaNum && !isAllowedPunct {
			return false
		}
	}
	return true
}

func toDecisionResponse(request *decision.Request, res *rpc.DecisionsAskResult) *decision.Response {
	questionTypes := make(map[string]decision.QuestionType)
	if request != nil {
		for _, q := range request.Questions {
			if q != nil {
				questionTypes[q.Meta().Name] = q.Kind()
			}
		}
	}

	answers := make(map[string]decision.Answer, len(res.Answers))
	for _, raw := range res.Answers {
		switch ans := raw.(type) {
		case *rpc.DecisionAnswerBoolean:
			if ans != nil {
				answers[ans.Name] = decision.PredicateAnswer{
					AnswerMeta:  decision.AnswerMeta{Name: ans.Name},
					Probability: ans.Probability,
				}
			}
		case rpc.DecisionAnswerBoolean:
			answers[ans.Name] = decision.PredicateAnswer{
				AnswerMeta:  decision.AnswerMeta{Name: ans.Name},
				Probability: ans.Probability,
			}

		case *rpc.DecisionAnswerChoice:
			if ans != nil {
				answers[ans.Name] = toChoiceAnswer(*ans)
			}
		case rpc.DecisionAnswerChoice:
			answers[ans.Name] = toChoiceAnswer(ans)

		case *rpc.DecisionAnswerScore:
			if ans != nil {
				answers[ans.Name] = toScoreAnswer(*ans)
			}
		case rpc.DecisionAnswerScore:
			answers[ans.Name] = toScoreAnswer(ans)

		case *rpc.DecisionAnswerRefused:
			if ans != nil {
				answers[ans.Name] = decision.NewAnswer(questionTypes[ans.Name], ans.Name, true)
			}
		case rpc.DecisionAnswerRefused:
			answers[ans.Name] = decision.NewAnswer(questionTypes[ans.Name], ans.Name, true)
		}
	}

	model := res.Model
	if model == "" && request != nil {
		model = request.Model
	}

	var metrics *message.TokenMetrics
	if res.Usage != nil || res.LatencyMs > 0 {
		metrics = &message.TokenMetrics{}
		if res.Usage != nil {
			// DecisionUsage.InputTokens already includes cached and cache-write tokens,
			// and OutputTokens already includes reasoning tokens.
			metrics.Tokens.Input = int(res.Usage.InputTokens)
			metrics.Tokens.Output = int(res.Usage.OutputTokens)
			metrics.TotalTokens = int(res.Usage.InputTokens + res.Usage.OutputTokens)
			if res.Usage.CachedInputTokens != nil {
				metrics.Tokens.CacheRead = int(*res.Usage.CachedInputTokens)
			}
			if res.Usage.CacheWriteTokens != nil {
				metrics.Tokens.CacheWrite = int(*res.Usage.CacheWriteTokens)
			}
			if res.Usage.ReasoningTokens != nil {
				metrics.Tokens.Reasoning = int(*res.Usage.ReasoningTokens)
			}
		}
		if res.LatencyMs > 0 {
			metrics.Timing.Total = time.Duration(res.LatencyMs) * time.Millisecond
		}
	}

	return &decision.Response{
		Model:   model,
		Answers: answers,
		Metrics: metrics,
	}
}

func toChoiceAnswer(ans rpc.DecisionAnswerChoice) decision.ChoiceAnswer {
	probs := make([]decision.OptionProbability, len(ans.Probabilities))
	for i, item := range ans.Probabilities {
		probs[i] = decision.OptionProbability{
			Value:       item.Value,
			Probability: item.Probability,
		}
	}
	return decision.ChoiceAnswer{
		AnswerMeta:          decision.AnswerMeta{Name: ans.Name, Confidence: ans.Confidence},
		Choice:              ans.Value,
		ChoiceProbabilities: probs,
	}
}

func toScoreAnswer(ans rpc.DecisionAnswerScore) decision.ScoreAnswer {
	probs := make([]decision.LevelProbability, len(ans.Probabilities))
	for i, item := range ans.Probabilities {
		probs[i] = decision.LevelProbability{
			Index:       i,
			Label:       item.Label,
			Probability: item.Probability,
		}
	}
	return decision.ScoreAnswer{
		AnswerMeta:         decision.AnswerMeta{Name: ans.Name, Confidence: ans.Confidence},
		Score:              ans.Score,
		ScoreProbabilities: probs,
	}
}
