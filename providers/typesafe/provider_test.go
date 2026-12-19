package loomtypesafe_test

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

func TestEvaluateAllQuestionTypes(t *testing.T) {
	var receivedBody []byte
	var authHeader string
	var contentTypeHeader string

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/systemone" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		authHeader = r.Header.Get("Authorization")
		contentTypeHeader = r.Header.Get("Content-Type")

		var err error
		receivedBody, err = io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		resp := map[string]any{
			"model": loomtypesafe.ModelJevLatest,
			"answers": map[string]any{
				"is_support": map[string]any{
					"type": "noul",
					"noul": 0.92,
				},
				"urgency": map[string]any{
					"type":       "choice",
					"choice":     "high",
					"confidence": 0.85,
					"probabilities": map[string]float64{
						"high": 0.85,
						"low":  0.15,
					},
				},
				"quality": map[string]any{
					"type":       "score",
					"score":      2.0,
					"confidence": 0.90,
					"probabilities": map[string]float64{
						"0": 0.05,
						"1": 0.15,
						"2": 0.80,
					},
				},
			},
			"usage": map[string]any{
				"input_tokens":  150,
				"output_tokens": 40,
			},
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	p, err := loomtypesafe.New("test-api-key", loomtypesafe.WithBaseURL(server.URL),
		loomtypesafe.WithCompression(false))
	if err != nil {
		t.Fatalf("failed to create provider: %v", err)
	}

	req := &decision.Request{
		Model: loomtypesafe.ModelJevLatest,
		Input: decision.Text("User: Help, my account is locked!"),
		Questions: []decision.Question{
			decision.Predicate("is_support", "Is this a support request?").
				WithCriteria("User needs help", "User is chatting"),
			decision.Choice("urgency", "What is the ticket urgency?",
				decision.Opt("high", "Urgent request"),
				decision.Opt("low", ""), // Empty description should serialize to null
			),
			decision.Score("quality", "Rate request clarity",
				decision.Lvl("Poor", "Confusing"),
				decision.Lvl("Fair", "Acceptable"),
				decision.Lvl("Good", "Clear and complete"),
			),
		},
	}

	resp, err := p.Evaluate(context.Background(), req)
	if err != nil {
		t.Fatalf("unexpected evaluate error: %v", err)
	}

	// Verify headers
	if authHeader != "Bearer test-api-key" {
		t.Errorf("expected Authorization 'Bearer test-api-key', got %q", authHeader)
	}
	if contentTypeHeader != "application/json" {
		t.Errorf("expected Content-Type 'application/json', got %q", contentTypeHeader)
	}

	// Verify request JSON structure
	var parsedReq struct {
		State     any `json:"state"`
		Model     string
		Questions map[string]struct {
			Type         string          `json:"type"`
			Instructions string          `json:"instructions"`
			Criteria     json.RawMessage `json:"criteria"`
		} `json:"questions"`
	}
	if err := json.Unmarshal(receivedBody, &parsedReq); err != nil {
		t.Fatalf("failed to parse request JSON: %v", err)
	}

	if parsedReq.Model != loomtypesafe.ModelJevLatest {
		t.Errorf("expected model %q, got %q", loomtypesafe.ModelJevLatest, parsedReq.Model)
	}
	if parsedReq.State != "User: Help, my account is locked!" {
		t.Errorf("expected state text, got %v", parsedReq.State)
	}

	// Verify Predicate question structure
	predQ, ok := parsedReq.Questions["is_support"]
	if !ok {
		t.Fatal("missing question is_support")
	}
	if predQ.Type != "noul" {
		t.Errorf("expected type 'noul', got %q", predQ.Type)
	}
	var predCrit map[string]string
	if err := json.Unmarshal(predQ.Criteria, &predCrit); err != nil {
		t.Fatalf("failed to parse predicate criteria: %v", err)
	}
	if predCrit["true"] != "User needs help" || predCrit["false"] != "User is chatting" {
		t.Errorf("unexpected predicate criteria: %v", predCrit)
	}

	// Verify Choice question structure and null description preservation
	choiceQ, ok := parsedReq.Questions["urgency"]
	if !ok {
		t.Fatal("missing question urgency")
	}
	if choiceQ.Type != "choice" {
		t.Errorf("expected type 'choice', got %q", choiceQ.Type)
	}
	var choiceCrit map[string]*string
	if err := json.Unmarshal(choiceQ.Criteria, &choiceCrit); err != nil {
		t.Fatalf("failed to parse choice criteria: %v", err)
	}
	if choiceCrit["high"] == nil || *choiceCrit["high"] != "Urgent request" {
		t.Errorf("expected high to have description 'Urgent request', got %v", choiceCrit["high"])
	}
	if choiceCrit["low"] != nil {
		t.Errorf("expected low to have null description, got %v", *choiceCrit["low"])
	}

	// Verify Score question structure
	scoreQ, ok := parsedReq.Questions["quality"]
	if !ok {
		t.Fatal("missing question quality")
	}
	if scoreQ.Type != "score" {
		t.Errorf("expected type 'score', got %q", scoreQ.Type)
	}
	var scoreCrit []string
	if err := json.Unmarshal(scoreQ.Criteria, &scoreCrit); err != nil {
		t.Fatalf("failed to parse score criteria: %v", err)
	}
	expectedScoreCrit := []string{"Poor: Confusing", "Fair: Acceptable", "Good: Clear and complete"}
	if len(scoreCrit) != len(expectedScoreCrit) {
		t.Fatalf("expected %d score criteria, got %d", len(expectedScoreCrit), len(scoreCrit))
	}
	for i, c := range expectedScoreCrit {
		if scoreCrit[i] != c {
			t.Errorf("expected criteria[%d]=%q, got %q", i, c, scoreCrit[i])
		}
	}

	// Verify Response mappings
	if resp.Model != loomtypesafe.ModelJevLatest {
		t.Errorf("expected response model %q, got %q", loomtypesafe.ModelJevLatest, resp.Model)
	}

	// Verify is_support answer
	ansSupport, ok := resp.Predicate("is_support")
	if !ok {
		t.Fatal("missing answer for is_support")
	}
	if ansSupport.Probability != 0.92 {
		t.Errorf("expected probability 0.92, got %f", ansSupport.Probability)
	}
	if ansSupport.Confidence != 0 {
		t.Errorf("expected no confidence for a noul answer, got %f", ansSupport.Confidence)
	}

	// Verify urgency answer
	ansUrgency, ok := resp.Choice("urgency")
	if !ok {
		t.Fatal("missing answer for urgency")
	}
	if ansUrgency.Choice != "high" {
		t.Errorf("expected choice 'high', got %q", ansUrgency.Choice)
	}
	if ansUrgency.Prob(ansUrgency.Choice) != 0.85 {
		t.Errorf("expected choice probability 0.85, got %f", ansUrgency.Prob(ansUrgency.Choice))
	}
	if len(ansUrgency.ChoiceProbabilities) != 2 {
		t.Fatalf("expected 2 choice probabilities, got %d", len(ansUrgency.ChoiceProbabilities))
	}
	if ansUrgency.ChoiceProbabilities[0].Value != "high" || ansUrgency.ChoiceProbabilities[0].Probability != 0.85 {
		t.Errorf("unexpected choice probability for high: %v", ansUrgency.ChoiceProbabilities[0])
	}
	if ansUrgency.ChoiceProbabilities[1].Value != "low" || ansUrgency.ChoiceProbabilities[1].Probability != 0.15 {
		t.Errorf("unexpected choice probability for low: %v", ansUrgency.ChoiceProbabilities[1])
	}

	// Verify quality answer
	ansQuality, ok := resp.Score("quality")
	if !ok {
		t.Fatal("missing answer for quality")
	}
	if ansQuality.Score != 2.0 {
		t.Errorf("expected score 2.0, got %f", ansQuality.Score)
	}
	if len(ansQuality.ScoreProbabilities) != 3 {
		t.Fatalf("expected 3 score probabilities, got %d", len(ansQuality.ScoreProbabilities))
	}
	if ansQuality.ScoreProbabilities[2].Index != 2 || ansQuality.ScoreProbabilities[2].Label != "Good" || ansQuality.ScoreProbabilities[2].Probability != 0.80 {
		t.Errorf("unexpected score level 2: %v", ansQuality.ScoreProbabilities[2])
	}

	// Verify metrics
	if resp.Metrics == nil {
		t.Fatal("expected non-nil Metrics")
	}
	if resp.Metrics.TotalTokens != 190 {
		t.Errorf("expected TotalTokens 190, got %d", resp.Metrics.TotalTokens)
	}
	if resp.Metrics.Tokens.Input != 150 {
		t.Errorf("expected input tokens 150, got %d", resp.Metrics.Tokens.Input)
	}
	if resp.Metrics.Tokens.Output != 40 {
		t.Errorf("expected output tokens 40, got %d", resp.Metrics.Tokens.Output)
	}
}

func TestEvaluateLongContextHeader(t *testing.T) {
	var receivedHeader string

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedHeader = r.Header.Get("TypeSafe-Danger-Zone-Long-Context")
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model":   loomtypesafe.ModelJevLatest,
			"answers": map[string]any{},
		})
	}))
	defer server.Close()

	p, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL(server.URL))
	if err != nil {
		t.Fatalf("failed to create provider: %v", err)
	}

	t.Run("with LongContext extension enabled", func(t *testing.T) {
		receivedHeader = ""
		req := &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Input: decision.Text("long prompt"),
		}
		decision.WithExtensionOption(loomtypesafe.LongContext{Enabled: true})(req)

		_, err := p.Evaluate(context.Background(), req)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if receivedHeader != "true" {
			t.Errorf("expected header 'true', got %q", receivedHeader)
		}
	})

	t.Run("without LongContext option", func(t *testing.T) {
		receivedHeader = ""
		req := &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Input: decision.Text("standard prompt"),
		}

		_, err := p.Evaluate(context.Background(), req)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if receivedHeader != "" {
			t.Errorf("expected empty header, got %q", receivedHeader)
		}
	})
}

func TestEvaluateGzipCompression(t *testing.T) {
	var isGzipEncoding bool
	var decompressedPayload []byte

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		encoding := r.Header.Get("Content-Encoding")
		isGzipEncoding = encoding == "gzip"

		var bodyReader io.Reader = r.Body
		if isGzipEncoding {
			gzReader, err := gzip.NewReader(r.Body)
			if err != nil {
				http.Error(w, fmt.Sprintf("gzip error: %v", err), http.StatusBadRequest)
				return
			}
			defer func() { _ = gzReader.Close() }()
			bodyReader = gzReader
		}

		var err error
		decompressedPayload, err = io.ReadAll(bodyReader)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model":   loomtypesafe.ModelJevLatest,
			"answers": map[string]any{},
		})
	}))
	defer server.Close()

	largeText := strings.Repeat("Long repetitive text for compression test. ", 50) // > 1 KiB

	t.Run("compresses when >= 1KiB and compress enabled", func(t *testing.T) {
		isGzipEncoding = false
		decompressedPayload = nil

		p, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL(server.URL),
			loomtypesafe.WithCompression(true))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		req := &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Input: decision.Text(largeText),
		}

		_, err = p.Evaluate(context.Background(), req)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if !isGzipEncoding {
			t.Error("expected request to have Content-Encoding: gzip")
		}

		var payload map[string]any
		if err := json.Unmarshal(decompressedPayload, &payload); err != nil {
			t.Fatalf("failed to parse decompressed JSON: %v", err)
		}
		if payload["state"] != largeText {
			t.Errorf("decompressed state does not match")
		}
	})

	t.Run("does not compress when compress disabled", func(t *testing.T) {
		isGzipEncoding = false
		decompressedPayload = nil

		p, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL(server.URL),
			loomtypesafe.WithCompression(false))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		req := &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Input: decision.Text(largeText),
		}

		_, err = p.Evaluate(context.Background(), req)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if isGzipEncoding {
			t.Error("expected request NOT to have Content-Encoding: gzip when compression disabled")
		}
	})
}

func TestEvaluateRetriesOn429And529(t *testing.T) {
	var attempts atomic.Int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		att := attempts.Add(1)
		switch att {
		case 1:
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests) // 429
			_, _ = w.Write([]byte(`{"error": "rate limit exceeded"}`))
		case 2:
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(529) // 529 Overloaded
			_, _ = w.Write([]byte(`{"error": "engine overloaded"}`))
		default:
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model":   loomtypesafe.ModelJevLatest,
				"answers": map[string]any{},
			})
		}
	}))
	defer server.Close()

	p, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL(server.URL),
		loomtypesafe.WithMaxRetries(3))
	if err != nil {
		t.Fatalf("failed to create provider: %v", err)
	}

	req := &decision.Request{
		Model: loomtypesafe.ModelJevLatest,
		Input: decision.Text("test query"),
	}

	resp, err := p.Evaluate(context.Background(), req)
	if err != nil {
		t.Fatalf("expected evaluate to succeed after retries, got err: %v", err)
	}
	if resp == nil {
		t.Fatal("expected non-nil response")
	}
	if attempts.Load() != 3 {
		t.Errorf("expected 3 total attempts, got %d", attempts.Load())
	}

	// Test retries exhaustion
	t.Run("exhausts retries and returns error", func(t *testing.T) {
		failServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error": "quota permanently exceeded"}`))
		}))
		defer failServer.Close()

		failP, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL(failServer.URL),
			loomtypesafe.WithMaxRetries(2))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		_, err = failP.Evaluate(context.Background(), req)
		if err == nil {
			t.Fatal("expected error when retries exhausted, got nil")
		}
		if !strings.Contains(err.Error(), "429") || !strings.Contains(err.Error(), "quota permanently exceeded") {
			t.Errorf("expected status 429 and error message in %q", err.Error())
		}
	})
}

func TestEvaluateRejectsUnsupportedImageFormats(t *testing.T) {
	p, err := loomtypesafe.New("test-key", loomtypesafe.WithBaseURL("https://api.typesafe.ai"))
	if err != nil {
		t.Fatalf("failed to create provider: %v", err)
	}

	req := &decision.Request{
		Model: loomtypesafe.ModelJevLatest,
		Input: decision.Text("analyze this").WithImages(message.ImageBlock{
			Data: []byte("fake-image-bytes"),
		}),
	}

	_, err = p.Evaluate(context.Background(), req)
	if err == nil {
		t.Fatal("expected error when images provided, got nil")
	}
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("expected errors.Is(err, profile.ErrUnsupportedModality) to be true, got: %v", err)
	}
	if !strings.Contains(err.Error(), "unsupported content type") {
		t.Errorf("expected error containing 'unsupported content type', got: %v", err)
	}
}

func TestListModels(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet {
				http.Error(w, "invalid method", http.StatusMethodNotAllowed)
				return
			}
			if r.URL.Path != "/v1/models" {
				http.Error(w, "invalid path", http.StatusNotFound)
				return
			}
			if r.Header.Get("Authorization") != "Bearer list-key" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}

			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"models": []map[string]any{
					{
						"name":         "jev-latest",
						"description":  "Latest Jev System One model",
						"release_date": "2026-09-01",
					},
					{
						"name":         "jev-preview",
						"description":  "Preview Jev System One model",
						"release_date": "2026-10-01",
					},
				},
			})
		}))
		defer server.Close()

		p, err := loomtypesafe.New("list-key", loomtypesafe.WithBaseURL(server.URL))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		models, err := p.ListModels(context.Background())
		if err != nil {
			t.Fatalf("unexpected ListModels error: %v", err)
		}
		if len(models) != 2 {
			t.Fatalf("expected 2 models, got %d", len(models))
		}
		if models[0].Name != "jev-latest" || models[0].Description != "Latest Jev System One model" {
			t.Errorf("unexpected model 0: %+v", models[0])
		}
		if models[1].Name != "jev-preview" || models[1].ReleaseDate != "2026-10-01" {
			t.Errorf("unexpected model 1: %+v", models[1])
		}
	})

	t.Run("non-2xx error handling", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`{"error": "forbidden access"}`))
		}))
		defer server.Close()

		p, err := loomtypesafe.New("list-key", loomtypesafe.WithBaseURL(server.URL))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		_, err = p.ListModels(context.Background())
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "403") || !strings.Contains(err.Error(), "forbidden access") {
			t.Errorf("unexpected error format: %v", err)
		}
	})
}

func TestEvaluateEdgeCases(t *testing.T) {
	t.Run("nil provider error", func(t *testing.T) {
		var p *loomtypesafe.Provider
		_, err := p.Evaluate(context.Background(), &decision.Request{})
		if err == nil {
			t.Fatal("expected error for nil provider")
		}
	})

	t.Run("nil request error", func(t *testing.T) {
		p, _ := loomtypesafe.New("key")
		_, err := p.Evaluate(context.Background(), nil)
		if err == nil {
			t.Fatal("expected error for nil request")
		}
	})

	t.Run("predicate question with empty criteria omits criteria field", func(t *testing.T) {
		var body []byte
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model":   loomtypesafe.ModelJevLatest,
				"answers": map[string]any{},
			})
		}))
		defer server.Close()

		p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(server.URL),
			loomtypesafe.WithCompression(false))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		req := &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Questions: []decision.Question{
				decision.Predicate("flag", "Is it flagged?"), // No criteria specified
			},
		}

		_, err = p.Evaluate(context.Background(), req)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if strings.Contains(string(body), `"criteria"`) {
			t.Errorf("expected criteria to be omitted when empty, got body: %s", string(body))
		}
	})

	t.Run("integration with decision.NewModel", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": loomtypesafe.ModelJevLatest,
				"answers": map[string]any{
					"check": map[string]any{
						"type": "noul",
						"noul": 0.99,
					},
				},
				"usage": map[string]any{
					"input_tokens":  50,
					"output_tokens": 10,
				},
			})
		}))
		defer server.Close()

		p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(server.URL),
			loomtypesafe.WithCompression(false))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		m, err := decision.NewModel(p, loomtypesafe.ModelJevLatest, nil)
		if err != nil {
			t.Fatalf("unexpected error creating decision.Model: %v", err)
		}

		ans, err := m.Check(context.Background(), decision.Text("Hello"), "Is this greeting?")
		if err != nil {
			t.Fatalf("unexpected Check error: %v", err)
		}
		if !ans.Passed(0.9) {
			t.Errorf("expected Passed(0.9) to be true, probability is %f", ans.Probability)
		}
	})
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func newMockOKClient(calls *atomic.Int32) *http.Client {
	return &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if calls != nil {
				calls.Add(1)
			}
			body := `{"model":"jev-latest","answers":{"ok":{"type":"noul","noul":0.9}}}`
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(body)),
			}, nil
		}),
	}
}

func TestProfileOverrides(t *testing.T) {
	p, err := loomtypesafe.New("test-key")
	if err != nil {
		t.Fatalf("failed to create provider: %v", err)
	}

	custom := profile.Profile{
		ID:   loomtypesafe.ModelJevLatest,
		Name: "Custom Jev",
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
		Capabilities: profile.Capabilities{
			Decision: false,
		},
	}
	p.OverrideProfile(loomtypesafe.ModelJevLatest, custom)

	got, ok := p.GetProfile(loomtypesafe.ModelJevLatest)
	if !ok {
		t.Fatal("expected GetProfile to return true for overridden model")
	}
	if got.Name != "Custom Jev" || got.Capabilities.Decision {
		t.Errorf("unexpected overridden profile: %+v", got)
	}
}

func TestEvaluateValidation(t *testing.T) {
	t.Run("wire rejects Input.Images() for unknown model and permissive override", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		p.OverrideProfile("custom-image-claimed", profile.Profile{
			ID: "custom-image-claimed",
			Modalities: profile.Modalities{
				Inputs: []profile.Modality{profile.ModalityText, profile.ModalityImage},
			},
			Capabilities: profile.Capabilities{Decision: true},
		})

		for _, modelID := range []string{"unknown-custom-model", "custom-image-claimed"} {
			req := &decision.Request{
				Model: modelID,
				Input: decision.Text("analyze").WithImages(message.ImageBlock{
					URL: "https://example.com/a.png",
				}),
			}
			_, err := p.Evaluate(context.Background(), req)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Errorf("model %q: expected ErrUnsupportedModality, got %v", modelID, err)
			}
		}
		if calls.Load() != 0 {
			t.Errorf("expected 0 HTTP calls on validation failure, got %d", calls.Load())
		}
	})

	t.Run("rejects unsupported media in the input", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		cases := []struct {
			name     string
			model    string
			state    any
			modality profile.Modality
		}{
			{
				name:     "audio block",
				model:    "custom-unknown",
				state:    &message.AudioBlock{URL: "https://example.com/audio.mp3"},
				modality: profile.ModalityAudio,
			},
			{
				name:     "audio inside a message",
				model:    loomtypesafe.ModelJevLatest,
				state:    message.NewUser(&message.TextBlock{Text: "hi"}, &message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}),
				modality: profile.ModalityAudio,
			},
			{
				name:     "video inside a message list",
				model:    loomtypesafe.ModelJevLatest,
				state:    message.MessageList{message.NewUser(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"})},
				modality: profile.ModalityVideo,
			},
			{
				name:     "value video block",
				model:    "custom-unknown",
				state:    message.VideoBlock{URL: "https://example.com/v.mp4"},
				modality: profile.ModalityVideo,
			},
			{
				name:     "image that is not inline bytes",
				model:    loomtypesafe.ModelJevLatest,
				state:    message.NewUserImage(nil, "image/png"),
				modality: profile.ModalityImage,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				req := &decision.Request{
					Model: tc.model,
					Input: decision.State(tc.state),
				}
				_, err := p.Evaluate(context.Background(), req)
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality, got %v", err)
				}
				var modErr *profile.UnsupportedModalityError
				if !errors.As(err, &modErr) {
					t.Fatalf("expected *profile.UnsupportedModalityError, got %T", err)
				}
				if modErr.Modality != tc.modality {
					t.Errorf("expected modality %q, got %q", tc.modality, modErr.Modality)
				}
			})
		}

		if calls.Load() != 0 {
			t.Errorf("expected 0 HTTP calls when the input contains unsupported media, got %d", calls.Load())
		}
	})

	t.Run("rejects documents and tool calls as input", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		for name, state := range map[string]any{
			"document block":   &message.DocumentBlock{Data: []byte("%PDF"), MIMEType: "application/pdf"},
			"message document": message.NewUserDocument([]byte("hello"), "text/plain"),
		} {
			t.Run(name, func(t *testing.T) {
				_, err := p.Evaluate(context.Background(), &decision.Request{
					Model:     loomtypesafe.ModelJevLatest,
					Input:     decision.State(state),
					Questions: []decision.Question{decision.Predicate("a", "?")},
				})
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality, got %v", err)
				}
			})
		}

		_, err = p.Evaluate(context.Background(), &decision.Request{
			Model: loomtypesafe.ModelJevLatest,
			Input: decision.State(message.Content{&message.ToolCall{Name: "x"}}),
		})
		if err == nil || !strings.Contains(err.Error(), "not a valid input block") {
			t.Fatalf("expected a not-a-valid-input-block error, got %v", err)
		}
		if calls.Load() != 0 {
			t.Errorf("expected 0 HTTP calls, got %d", calls.Load())
		}
	})

	t.Run("profile Decision=false rejects request with ErrUnsupportedCapability", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		p.OverrideProfile("non-decision-model", profile.Profile{
			ID: "non-decision-model",
			Modalities: profile.Modalities{
				Inputs: []profile.Modality{profile.ModalityText},
			},
			Capabilities: profile.Capabilities{
				Completion: true,
				Decision:   false,
			},
		})

		req := &decision.Request{
			Model: "non-decision-model",
			Input: decision.Text("classify this"),
		}
		_, err = p.Evaluate(context.Background(), req)
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability, got %v", err)
		}
		var capErr *profile.UnsupportedCapabilityError
		if !errors.As(err, &capErr) {
			t.Fatalf("expected *profile.UnsupportedCapabilityError, got %T", err)
		}
		if capErr.Capability != "decision" {
			t.Errorf("expected capability 'decision', got %q", capErr.Capability)
		}
		if calls.Load() != 0 {
			t.Errorf("expected 0 HTTP calls on capability rejection, got %d", calls.Load())
		}
	})

	t.Run("profile lacking text input modality rejects text state", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		p.OverrideProfile("image-only-decision", profile.Profile{
			ID: "image-only-decision",
			Modalities: profile.Modalities{
				Inputs: []profile.Modality{profile.ModalityImage},
			},
			Capabilities: profile.Capabilities{
				Decision: true,
			},
		})

		for _, state := range []any{
			"hello world",
			message.NewUserText("hello"),
			&message.TextBlock{Text: "hello"},
		} {
			req := &decision.Request{
				Model: "image-only-decision",
				Input: decision.State(state),
			}
			_, err := p.Evaluate(context.Background(), req)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Errorf("state %T: expected ErrUnsupportedModality, got %v", state, err)
			}
		}
		if calls.Load() != 0 {
			t.Errorf("expected 0 HTTP calls, got %d", calls.Load())
		}
	})

	t.Run("allows text, thinking blocks, nil optional media fields, and unknown model text passthrough", func(t *testing.T) {
		var calls atomic.Int32
		p, err := loomtypesafe.New("test-key", loomtypesafe.WithCompression(false),
			loomtypesafe.WithHTTPClient(newMockOKClient(&calls)))
		if err != nil {
			t.Fatalf("failed to create provider: %v", err)
		}

		type stateWithNilMedia struct {
			Note  string
			Image *message.ImageBlock
		}

		validStates := []struct {
			model string
			state any
		}{
			{
				model: loomtypesafe.ModelJevLatest,
				state: message.MessageList{
					message.NewSystemText("system instructions"),
					message.NewUserText("user input"),
					&message.Assistant{
						Content: message.Content{
							&message.ThinkingBlock{Thinking: "internal reasoning"},
							&message.TextBlock{Text: "assistant reply"},
						},
					},
				},
			},
			{
				model: loomtypesafe.ModelJevLatest,
				state: stateWithNilMedia{Note: "safe", Image: nil},
			},
			{
				model: "unlisted-future-jev-model",
				state: "plain text for unknown model",
			},
		}

		for _, tc := range validStates {
			req := &decision.Request{
				Model: tc.model,
				Input: decision.State(tc.state),
				Questions: []decision.Question{
					decision.Predicate("ok", "Is this ok?"),
				},
			}
			resp, err := p.Evaluate(context.Background(), req)
			if err != nil {
				t.Fatalf("unexpected error for model %q: %v", tc.model, err)
			}
			if resp == nil {
				t.Fatalf("expected non-nil response for model %q", tc.model)
			}
		}
		if calls.Load() != int32(len(validStates)) {
			t.Errorf("expected %d HTTP calls, got %d", len(validStates), calls.Load())
		}
	})
}
