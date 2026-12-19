package loomtypesafe

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/internal/collection"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var (
	_ decision.Provider = (*Provider)(nil)
	_ profile.Provider  = (*Provider)(nil)
)

const (
	// DefaultBaseURL is the default TypeSafe AI API base URL.
	DefaultBaseURL = "https://api.typesafe.ai"

	// MaxBodySize is the maximum uncompressed request payload size allowed (32 MiB).
	MaxBodySize = 32 * 1024 * 1024

	// CompressionThreshold is the minimum body size in bytes to trigger gzip compression (1 KiB).
	CompressionThreshold = 1024

	// LongContextExtensionID is the unique identifier for the LongContext extension.
	LongContextExtensionID = "typesafe.long_context"
)

// LongContext enables the TypeSafe-Danger-Zone-Long-Context: true request header,
// raising context limits from 64k per-request / 32k per-question to 262k tokens.
type LongContext struct {
	Enabled bool `json:"enabled"`
}

// ExtensionID returns the extension identifier for LongContext.
func (LongContext) ExtensionID() string { return LongContextExtensionID }

// Provider implements decision.Provider and profile.Provider for TypeSafe AI.
type Provider struct {
	apiKey     string
	baseURL    *url.URL
	httpClient *http.Client
	compress   bool
	maxRetries int
	overrides  sync.Map

	longContext bool
}

// Name returns the provider identifier "typesafe".
func (p *Provider) Name() string {
	return "typesafe"
}

// ModelInfo describes a model returned by the TypeSafe AI models endpoint.
type ModelInfo struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	ReleaseDate string `json:"release_date"`
}

// ListModels queries the TypeSafe AI /v1/models endpoint to list available models.
func (p *Provider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if p == nil {
		return nil, errors.New("typesafe: provider is not initialized")
	}

	endpoint := p.endpointURL("/v1/models")
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create list models request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+p.apiKey)

	resp, err := p.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to execute list models request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("typesafe API error (status %d): %s", resp.StatusCode, apiErrorMessage(body))
	}

	var res modelMetadataList
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
		return nil, fmt.Errorf("failed to decode list models response: %w", err)
	}
	models := make([]ModelInfo, len(res.Models))
	for i, m := range res.Models {
		models[i] = ModelInfo{Name: m.Name, Description: m.Description, ReleaseDate: m.ReleaseDate}
	}
	return models, nil
}

// Evaluate executes a decision evaluation request for the given questions using
// TypeSafe AI's System One API endpoint (/v1/systemone).
func (p *Provider) Evaluate(ctx context.Context, request *decision.Request) (*decision.Response, error) {
	if p == nil {
		return nil, errors.New("typesafe: provider is not initialized")
	}
	if request == nil {
		return nil, errors.New("typesafe: decision request cannot be nil")
	}
	if err := request.Input.Err(); err != nil {
		return nil, err
	}
	if err := p.validateRequest(request); err != nil {
		return nil, err
	}

	assets := newAssetSet()
	stateJSON, err := encodeContent(request.Input.Content(), assets)
	if err != nil {
		return nil, err
	}

	var questions collection.OrderedMap[string, question]
	for _, q := range request.Questions {
		wire, err := toWireQuestion(q, assets)
		if err != nil {
			return nil, err
		}
		questions.Set(q.Meta().Name, wire)
	}
	wireAssets, uploads := assets.build()

	sysReq := systemOneRequest{
		State:     stateJSON,
		Model:     request.Model,
		Questions: questions,
		Assets:    wireAssets,
	}

	uncompressedBody, err := json.Marshal(sysReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal systemone request: %w", err)
	}

	contentType := "application/json"
	if len(uploads) > 0 {
		uncompressedBody, contentType, err = buildMultipartBody(uncompressedBody, uploads)
		if err != nil {
			return nil, err
		}
	}

	if len(uncompressedBody) > MaxBodySize {
		return nil, fmt.Errorf("request body size (%d bytes) exceeds maximum allowed size (%d bytes)", len(uncompressedBody), MaxBodySize)
	}

	var bodyBytes []byte
	isGzip := false
	if p.compress && len(uploads) == 0 && len(uncompressedBody) >= CompressionThreshold {
		var gzBuf bytes.Buffer
		gw := gzip.NewWriter(&gzBuf)
		if _, err := gw.Write(uncompressedBody); err != nil {
			return nil, fmt.Errorf("failed to compress request body: %w", err)
		}
		if err := gw.Close(); err != nil {
			return nil, fmt.Errorf("failed to close gzip writer: %w", err)
		}
		bodyBytes = gzBuf.Bytes()
		isGzip = true
	} else {
		bodyBytes = uncompressedBody
	}

	usesImages := assets.len() > 0 || hasBoxQuestion(request.Questions)

	isLongContext := p.longContext
	switch ext := request.Extensions[LongContextExtensionID].(type) {
	case LongContext:
		isLongContext = ext.Enabled
	case *LongContext:
		if ext != nil {
			isLongContext = ext.Enabled
		}
	}

	span := trace.SpanFromContext(ctx)
	attrs := []attribute.KeyValue{
		attribute.String("typesafe.api.type", "systemone"),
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

	endpoint := p.endpointURL("/v1/systemone")

	resp, err := p.doWithRetry(ctx, func() (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, fmt.Errorf("failed to create systemone request: %w", err)
		}
		req.Header.Set("Authorization", "Bearer "+p.apiKey)
		req.Header.Set("Content-Type", contentType)
		if isGzip {
			req.Header.Set("Content-Encoding", "gzip")
		}
		if usesImages {
			req.Header.Set(ImagesHeader, "true")
		}
		if isLongContext {
			req.Header.Set("TypeSafe-Danger-Zone-Long-Context", "true")
		}
		return req, nil
	})
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("failed to execute systemone request: %w", err)
	}

	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("typesafe API error (status %d): %s", resp.StatusCode, apiErrorMessage(body))
	}

	var sysResp systemOneResponse
	if err := json.NewDecoder(resp.Body).Decode(&sysResp); err != nil {
		return nil, fmt.Errorf("failed to decode systemone response: %w", err)
	}

	return toDecisionResponse(&sysResp, request)
}

func apiErrorMessage(body []byte) string {
	var legacy struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(body, &legacy) == nil && legacy.Error != "" {
		return legacy.Error
	}

	var bad httpBadRequestError
	if json.Unmarshal(body, &bad) == nil && len(bad.Detail) > 0 {
		var text string
		if json.Unmarshal(bad.Detail, &text) == nil && text != "" {
			return text
		}

		var obj struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(bad.Detail, &obj) == nil && obj.Message != "" {
			return obj.Message
		}

		var issues []validationError
		if json.Unmarshal(bad.Detail, &issues) == nil && len(issues) > 0 {
			parts := make([]string, len(issues))
			for i, issue := range issues {
				loc := make([]string, len(issue.Loc))
				for j, l := range issue.Loc {
					loc[j] = jsonValueText(l)
				}
				parts[i] = strings.Join(loc, ".") + ": " + issue.Msg
			}
			return strings.Join(parts, "; ")
		}
	}

	return string(body)
}

func jsonString(s string) jsonValue {
	b, _ := json.Marshal(s)
	return b
}

func toWireQuestion(q decision.Question, assets *assetSet) (question, error) {
	if q == nil {
		return question{}, errors.New("question cannot be nil")
	}
	name := q.Meta().Name
	instructions, err := encodeContent(q.Meta().Instructions, assets)
	if err != nil {
		return question{}, fmt.Errorf("question %q: %w", name, err)
	}
	switch q := q.(type) {
	case decision.PredicateQuestion:
		wire := &noulQuestion{Instructions: instructions}
		if q.TrueDescription != "" || q.FalseDescription != "" {
			criteria := &noulCriteria{}
			if q.TrueDescription != "" {
				criteria.True = jsonString(q.TrueDescription)
			}
			if q.FalseDescription != "" {
				criteria.False = jsonString(q.FalseDescription)
			}
			wire.Criteria = criteria
		}
		return question{Noul: wire}, nil

	case decision.ChoiceQuestion:
		wire := &choiceQuestion{Instructions: instructions}
		for _, c := range q.Choices {
			if c.Description != "" {
				wire.Criteria.Set(c.Value, jsonString(c.Description))
			} else {
				wire.Criteria.Set(c.Value, jsonValue("null"))
			}
		}
		return question{Choice: wire}, nil

	case decision.ScoreQuestion:
		wire := &scoreQuestion{
			Instructions: instructions,
			Criteria:     make([]jsonValue, len(q.Levels)),
		}
		for i, lvl := range q.Levels {
			if lvl.Description != "" {
				wire.Criteria[i] = jsonString(lvl.Label + ": " + lvl.Description)
			} else {
				wire.Criteria[i] = jsonString(lvl.Label)
			}
		}
		return question{Score: wire}, nil

	case decision.BoxQuestion:
		return question{Box: &boxQuestion{Instructions: instructions}}, nil

	default:
		return question{}, fmt.Errorf("unsupported question type %q for question %q", q.Kind(), name)
	}
}

func jsonValueText(v jsonValue) string {
	var s string
	if err := json.Unmarshal(v, &s); err == nil {
		return s
	}
	return string(v)
}

func toDecisionResponse(sysResp *systemOneResponse, request *decision.Request) (*decision.Response, error) {
	questionMap := make(map[string]decision.Question, len(request.Questions))
	for _, q := range request.Questions {
		questionMap[q.Meta().Name] = q
	}

	answers := make(map[string]decision.Answer, sysResp.Answers.Len())

	for name, wire := range sysResp.Answers.Entries() {
		switch {
		case wire.Noul != nil:
			answers[name] = decision.PredicateAnswer{
				AnswerMeta:  decision.AnswerMeta{Name: name},
				Probability: wire.Noul.Noul,
			}

		case wire.Choice != nil:
			raw := wire.Choice
			ans := decision.ChoiceAnswer{
				AnswerMeta: decision.AnswerMeta{Name: name, Confidence: raw.Confidence},
				Choice:     raw.Choice,
			}

			var choiceProbs []decision.OptionProbability
			if q, ok := questionMap[name].(decision.ChoiceQuestion); ok && len(q.Choices) > 0 {
				seen := make(map[string]bool, len(q.Choices))
				for _, c := range q.Choices {
					prob, _ := raw.Probabilities.Get(c.Value)
					choiceProbs = append(choiceProbs, decision.OptionProbability{
						Value:       c.Value,
						Probability: prob,
					})
					seen[c.Value] = true
				}
				var extraKeys []string
				for _, k := range raw.Probabilities.Keys() {
					if !seen[k] {
						extraKeys = append(extraKeys, k)
					}
				}
				sort.Strings(extraKeys)
				for _, k := range extraKeys {
					prob, _ := raw.Probabilities.Get(k)
					choiceProbs = append(choiceProbs, decision.OptionProbability{Value: k, Probability: prob})
				}
			} else if raw.Probabilities.Len() > 0 {
				keys := raw.Probabilities.Keys()
				sort.Strings(keys)
				for _, k := range keys {
					prob, _ := raw.Probabilities.Get(k)
					choiceProbs = append(choiceProbs, decision.OptionProbability{Value: k, Probability: prob})
				}
			}
			ans.ChoiceProbabilities = choiceProbs
			answers[name] = ans

		case wire.Score != nil:
			raw := wire.Score
			ans := decision.ScoreAnswer{
				AnswerMeta: decision.AnswerMeta{Name: name, Confidence: raw.Confidence},
				Score:      raw.Score,
			}

			var scoreProbs []decision.LevelProbability
			if q, ok := questionMap[name].(decision.ScoreQuestion); ok && len(q.Levels) > 0 {
				scoreProbs = make([]decision.LevelProbability, len(q.Levels))
				for i := range q.Levels {
					prob, _ := raw.Probabilities.Get(strconv.Itoa(i))
					scoreProbs[i] = decision.LevelProbability{
						Index:       i,
						Label:       q.Levels[i].Label,
						Probability: prob,
					}
				}
			} else if raw.Legend.Len() > 0 {
				scoreProbs = make([]decision.LevelProbability, raw.Legend.Len())
				for i := range scoreProbs {
					idx := strconv.Itoa(i)
					label, _ := raw.Legend.Get(idx)
					prob, _ := raw.Probabilities.Get(idx)
					scoreProbs[i] = decision.LevelProbability{
						Index:       i,
						Label:       jsonValueText(label),
						Probability: prob,
					}
				}
			}
			ans.ScoreProbabilities = scoreProbs
			answers[name] = ans

		case wire.Box != nil:
			ans := decision.BoxAnswer{
				AnswerMeta: decision.AnswerMeta{Name: name},
				Box: &decision.BoundingBox{
					Top:    wire.Box.Box.Top,
					Bottom: wire.Box.Box.Bottom,
					Left:   wire.Box.Box.Left,
					Right:  wire.Box.Box.Right,
				},
			}
			if wire.Box.Confidence != nil {
				ans.Confidence = *wire.Box.Confidence
			}
			answers[name] = ans

		default:
			return nil, fmt.Errorf("unsupported answer type for question %q", name)
		}
	}

	metrics := &message.TokenMetrics{
		TotalTokens: sysResp.Usage.InputTokens + sysResp.Usage.OutputTokens,
		Tokens: message.TokenDetails{
			Input:  sysResp.Usage.InputTokens,
			Output: sysResp.Usage.OutputTokens,
		},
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

// validateRequest checks request against the model profile and the provider's
// wire constraints.
func (p *Provider) validateRequest(request *decision.Request) error {
	for i, q := range request.Questions {
		if q == nil {
			return fmt.Errorf("typesafe: question %d cannot be nil", i)
		}
	}
	if prof, ok := p.GetProfile(request.Model); ok {
		if hasKnownCapabilities(prof) && !prof.Capabilities.Decision {
			return profile.NewUnsupportedCapabilityError(p.Name(), request.Model, "decision", "model profile has Decision=false")
		}
		if err := prof.ValidateContentModalities(p.Name(), request.Model, request.Input.Content()); err != nil {
			return err
		}
		for _, q := range request.Questions {
			if err := prof.ValidateContentModalities(p.Name(), request.Model, q.Meta().Instructions); err != nil {
				return fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
			}
		}
	}

	if err := p.validateContent(request.Model, request.Input.Content()); err != nil {
		return err
	}
	for _, q := range request.Questions {
		if err := p.validateContent(request.Model, q.Meta().Instructions); err != nil {
			return fmt.Errorf("question %q instructions: %w", q.Meta().Name, err)
		}
	}

	return p.validateBoxQuestions(request)
}

func hasKnownCapabilities(p profile.Profile) bool {
	c := p.Capabilities
	return c.Completion || c.Decision || c.Embedding || c.Attachment || c.Reasoning || c.ToolCall || c.Temperature || len(p.Modalities.Inputs) > 0 || len(p.Modalities.Outputs) > 0
}

func (p *Provider) endpointURL(path string) string {
	u := *p.baseURL
	if strings.HasSuffix(u.Path, "/") && strings.HasPrefix(path, "/") {
		u.Path += path[1:]
	} else if !strings.HasSuffix(u.Path, "/") && !strings.HasPrefix(path, "/") {
		u.Path += "/" + path
	} else {
		u.Path += path
	}
	return u.String()
}
