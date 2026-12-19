package loomgenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/decisions"
	"google.golang.org/genai/interactions/models/interactions"
)

type captureStreamWriter struct {
	events []stream.Event
}

func (w *captureStreamWriter) Write(_ context.Context, data any) error {
	if ev, ok := data.(stream.Event); ok {
		w.events = append(w.events, ev)
	}
	return nil
}

func TestDecisionInterfaceCompliance(t *testing.T) {
	p := &Provider{}
	var _ decision.Provider = p
	var _ profile.Provider = p
	if p.Name() != "google-genai" {
		t.Fatalf("expected provider name 'google-genai', got %q", p.Name())
	}
}

func TestToCreateDecisionRequest_ModelAndStringInput(t *testing.T) {
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Text("analyze this text"),
		Questions: []decision.Question{
			decision.Predicate("is_clear", "is text clear"),
		},
	}

	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Model != "models/gemini-2.5-flash" {
		t.Errorf("expected model 'models/gemini-2.5-flash', got %q", got.Model)
	}
	if got.Input.Type != decisions.InputTypeStr || got.Input.Str == nil || *got.Input.Str != "analyze this text" {
		t.Errorf("expected string input 'analyze this text', got %+v", got.Input)
	}

	reqWithPrefix := &decision.Request{
		Model: "models/gemini-2.5-pro",
		Input: decision.Text("hello"),
		Questions: []decision.Question{
			decision.Predicate("ok", "is ok"),
		},
	}
	gotPrefixed, err := toCreateDecisionRequest(reqWithPrefix)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if gotPrefixed.Model != "models/gemini-2.5-pro" {
		t.Errorf("expected model 'models/gemini-2.5-pro', got %q", gotPrefixed.Model)
	}
}

func TestToCreateDecisionRequest_StructStateInput(t *testing.T) {
	type userState struct {
		Role   string `json:"role"`
		Action string `json:"action"`
	}
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.State(userState{Role: "admin", Action: "delete"}),
		Questions: []decision.Question{
			decision.Predicate("can_perform", "can user perform action"),
		},
	}

	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expectedJSON := `{"role":"admin","action":"delete"}`
	if got.Input.Str == nil || *got.Input.Str != expectedJSON {
		t.Errorf("expected JSON string %q, got %v", expectedJSON, got.Input.Str)
	}
}

func TestToCreateDecisionRequest_MultimodalImageInput(t *testing.T) {
	rawJPEG := []byte("jpeg-binary-data")
	rawPNG := []byte("png-binary-data")
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Text("describe the image").WithImages(
			message.ImageBlock{URL: "https://example.com/cat.jpg", MIMEType: "image/jpeg"},
			message.ImageBlock{Data: rawJPEG, MIMEType: "image/jpeg"},
			message.ImageBlock{Data: rawPNG},
		),
		Questions: []decision.Question{
			decision.Predicate("has_cat", "is there a cat in the image"),
		},
	}

	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Input.Type != decisions.InputTypeArrayOfDecisionInputContent {
		t.Fatalf("expected ArrayOfDecisionInputContent input, got %s", got.Input.Type)
	}
	parts := got.Input.ArrayOfDecisionInputContent
	if len(parts) != 4 {
		t.Fatalf("expected 4 input parts, got %d", len(parts))
	}

	if parts[0].TextContent == nil || parts[0].TextContent.Text != "describe the image" {
		t.Errorf("unexpected part 0: %+v", parts[0])
	}
	if parts[1].ImageContent == nil || parts[1].ImageContent.URI == nil || *parts[1].ImageContent.URI != "https://example.com/cat.jpg" {
		t.Errorf("unexpected part 1: %+v", parts[1])
	}
	if parts[1].ImageContent.MimeType == nil || *parts[1].ImageContent.MimeType != interactions.ImageContentMimeTypeImageJpeg {
		t.Errorf("unexpected part 1 mime type: %+v", parts[1].ImageContent.MimeType)
	}

	expectedJPEG := base64.StdEncoding.EncodeToString(rawJPEG)
	if parts[2].ImageContent == nil || parts[2].ImageContent.Data == nil || *parts[2].ImageContent.Data != expectedJPEG {
		t.Errorf("unexpected part 2 data: %+v", parts[2])
	}
	if parts[2].ImageContent.MimeType == nil || *parts[2].ImageContent.MimeType != interactions.ImageContentMimeTypeImageJpeg {
		t.Errorf("unexpected part 2 mime type: %+v", parts[2].ImageContent.MimeType)
	}

	expectedPNG := base64.StdEncoding.EncodeToString(rawPNG)
	if parts[3].ImageContent == nil || parts[3].ImageContent.Data == nil || *parts[3].ImageContent.Data != expectedPNG {
		t.Errorf("unexpected part 3 data: %+v", parts[3])
	}
	if parts[3].ImageContent.MimeType == nil || *parts[3].ImageContent.MimeType != interactions.ImageContentMimeTypeImagePng {
		t.Errorf("expected default image/png mime type, got %+v", parts[3].ImageContent.MimeType)
	}
}

func TestToCreateDecisionRequest_BlocksAndInstructions(t *testing.T) {
	structured, _ := message.NewStructured(map[string]any{"role": "admin"})
	req := &decision.Request{
		Model: "gemini-3-flash",
		Input: decision.Of(
			&message.TextBlock{Text: "context"},
			structured,
			&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"},
		),
		Questions: []decision.Question{
			decision.Predicate("p", "").WithInstructions(
				&message.TextBlock{Text: "Is"},
				structured,
			),
		},
	}
	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	contents := got.Input.ArrayOfDecisionInputContent
	if len(contents) != 3 || contents[0].TextContent == nil || contents[0].TextContent.Text != "context" {
		t.Fatalf("input contents = %+v", contents)
	}
	if contents[1].TextContent == nil || contents[1].TextContent.Text != `{"role":"admin"}` {
		t.Errorf("structured input must be compact JSON text, got %+v", contents[1])
	}
	if contents[2].ImageContent == nil {
		t.Errorf("image content missing: %+v", contents[2])
	}

	instr := got.Questions["p"].NoulQuestion.Instructions.Str
	if instr == nil || !strings.HasPrefix(*instr, "Is\n{") {
		t.Errorf("instructions = %v", instr)
	}
}

func TestToCreateDecisionRequest_RejectsUnsupportedBlocks(t *testing.T) {
	cases := map[string]*decision.Request{
		"audio input": {
			Model:     "gemini-3-flash",
			Input:     decision.Of(&message.TextBlock{Text: "x"}, &message.AudioBlock{Data: []byte("a")}, &message.ImageBlock{URL: "u"}),
			Questions: []decision.Question{decision.Predicate("p", "?")},
		},
		"image in instructions": {
			Model: "gemini-3-flash",
			Input: decision.Text("x"),
			Questions: []decision.Question{
				decision.Predicate("p", "").WithInstructions(&message.ImageBlock{URL: "u"}),
			},
		},
	}
	for name, req := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := toCreateDecisionRequest(req); !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}
}

func TestToCreateDecisionRequest_Questions(t *testing.T) {
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Text("input context"),
		Questions: []decision.Question{
			decision.Predicate("is_safe", "assess content safety").
				WithCriteria("safe and benign", "hateful or dangerous"),
			decision.Choice("intent", "classify intent",
				decision.Opt("buy", "customer wants to buy"),
				decision.Opt("support", ""),
			),
			decision.Score("quality", "rate response quality",
				decision.Lvl("poor", "very low quality"),
				decision.Lvl("good", "acceptable quality"),
				decision.Lvl("excellent", ""),
			),
		},
	}

	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(got.Questions) != 3 {
		t.Fatalf("expected 3 questions, got %d", len(got.Questions))
	}

	// Predicate -> NoulQuestion
	predQ, ok := got.Questions["is_safe"]
	if !ok || predQ.NoulQuestion == nil {
		t.Fatalf("expected NoulQuestion for 'is_safe', got %+v", predQ)
	}
	if predQ.NoulQuestion.Instructions.Str == nil || *predQ.NoulQuestion.Instructions.Str != "assess content safety" {
		t.Errorf("unexpected noul instructions: %+v", predQ.NoulQuestion.Instructions)
	}
	if predQ.NoulQuestion.Criteria == nil ||
		predQ.NoulQuestion.Criteria.TrueDescription == nil || *predQ.NoulQuestion.Criteria.TrueDescription != "safe and benign" ||
		predQ.NoulQuestion.Criteria.FalseDescription == nil || *predQ.NoulQuestion.Criteria.FalseDescription != "hateful or dangerous" {
		t.Errorf("unexpected noul criteria: %+v", predQ.NoulQuestion.Criteria)
	}

	// Choice -> ChoiceQuestion
	choiceQ, ok := got.Questions["intent"]
	if !ok || choiceQ.ChoiceQuestion == nil {
		t.Fatalf("expected ChoiceQuestion for 'intent', got %+v", choiceQ)
	}
	if choiceQ.ChoiceQuestion.Instructions.Str == nil || *choiceQ.ChoiceQuestion.Instructions.Str != "classify intent" {
		t.Errorf("unexpected choice instructions: %+v", choiceQ.ChoiceQuestion.Instructions)
	}
	if choiceQ.ChoiceQuestion.Criteria["buy"] != "customer wants to buy" || choiceQ.ChoiceQuestion.Criteria["support"] != "" {
		t.Errorf("unexpected choice criteria: %+v", choiceQ.ChoiceQuestion.Criteria)
	}

	// Score -> ScoreQuestion
	scoreQ, ok := got.Questions["quality"]
	if !ok || scoreQ.ScoreQuestion == nil {
		t.Fatalf("expected ScoreQuestion for 'quality', got %+v", scoreQ)
	}
	if scoreQ.ScoreQuestion.Instructions.Str == nil || *scoreQ.ScoreQuestion.Instructions.Str != "rate response quality" {
		t.Errorf("unexpected score instructions: %+v", scoreQ.ScoreQuestion.Instructions)
	}
	wantCriteria := []string{"poor: very low quality", "good: acceptable quality", "excellent"}
	if len(scoreQ.ScoreQuestion.Criteria) != len(wantCriteria) {
		t.Fatalf("expected %d score levels, got %d", len(wantCriteria), len(scoreQ.ScoreQuestion.Criteria))
	}
	for i, w := range wantCriteria {
		if scoreQ.ScoreQuestion.Criteria[i] != w {
			t.Errorf("criteria[%d] = %q, want %q", i, scoreQ.ScoreQuestion.Criteria[i], w)
		}
	}

	// Ensure serialized JSON includes "type" discriminators for all question types
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("marshal CreateDecisionRequest: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal CreateDecisionRequest JSON: %v", err)
	}
	qMap := decoded["questions"].(map[string]any)
	if qMap["is_safe"].(map[string]any)["type"] != "noul" {
		t.Errorf("expected is_safe type 'noul', got %v", qMap["is_safe"])
	}
	if qMap["intent"].(map[string]any)["type"] != "choice" {
		t.Errorf("expected intent type 'choice', got %v", qMap["intent"])
	}
	if qMap["quality"].(map[string]any)["type"] != "score" {
		t.Errorf("expected quality type 'score', got %v", qMap["quality"])
	}
}

func TestToCreateDecisionRequest_Errors(t *testing.T) {
	cases := []struct {
		name string
		req  *decision.Request
	}{
		{name: "nil_request", req: nil},
		{name: "empty_model", req: &decision.Request{Input: decision.Text("x"), Questions: []decision.Question{decision.Predicate("q", "q")}}},
		{name: "no_questions", req: &decision.Request{Model: "gemini-2.5-flash", Input: decision.Text("x")}},
		{name: "empty_question_name", req: &decision.Request{Model: "gemini-2.5-flash", Input: decision.Text("x"), Questions: []decision.Question{decision.Predicate("", "q")}}},
		{name: "duplicate_question_name", req: &decision.Request{Model: "gemini-2.5-flash", Input: decision.Text("x"), Questions: []decision.Question{decision.Predicate("q", "q1"), decision.Predicate("q", "q2")}}},
		{name: "unsupported_question_type", req: &decision.Request{Model: "gemini-2.5-flash", Input: decision.Text("x"), Questions: []decision.Question{decision.Box("bad", "the thing")}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := toCreateDecisionRequest(tc.req); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}

	_, err := toCreateDecisionRequest(&decision.Request{
		Model:     "gemini-2.5-flash",
		Input:     decision.Text("check").WithImages(message.ImageBlock{}),
		Questions: []decision.Question{decision.Predicate("q", "q")},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for empty image block, got %v", err)
	}
}

func TestProvider_Evaluate_RoundTrip(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_API_VERSION", "")
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")

	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	defer func() { _ = tp.Shutdown(context.Background()) }()
	tracer := tp.Tracer("test")

	mockResp := map[string]any{
		"answers": map[string]any{
			"is_safe": map[string]any{
				"type":       "noul",
				"noul":       0.95,
				"confidence": 0.95,
			},
			"intent": map[string]any{
				"type":       "choice",
				"choice":     "buy",
				"confidence": 0.88,
				"probabilities": map[string]float64{
					"buy":     0.88,
					"support": 0.12,
				},
			},
			"quality": map[string]any{
				"type":       "score",
				"score":      1.75,
				"confidence": 0.80,
				"legend": map[string]string{
					"0": "poor",
					"1": "good",
					"2": "excellent",
				},
				"probabilities": map[string]float64{
					"0": 0.05,
					"1": 0.15,
					"2": 0.80,
				},
			},
		},
		"usage": map[string]any{
			"total_input_tokens":   40,
			"total_output_tokens":  12,
			"total_cached_tokens":  8,
			"total_thought_tokens": 4,
			"total_tokens":         56,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		if r.URL.Path != "/v1beta/decisions" {
			t.Errorf("expected path /v1beta/decisions, got %s", r.URL.Path)
		}
		if key := r.Header.Get("x-goog-api-key"); key != "test-api-key" {
			t.Errorf("expected x-goog-api-key 'test-api-key', got %q", key)
		}

		bodyBytes, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("failed to read request body: %v", err)
		}
		var parsed map[string]any
		if err := json.Unmarshal(bodyBytes, &parsed); err != nil {
			t.Fatalf("failed to unmarshal request body: %v", err)
		}
		if parsed["model"] != "models/gemini-2.5-flash" {
			t.Errorf("expected model 'models/gemini-2.5-flash', got %v", parsed["model"])
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(mockResp)
	}))
	defer server.Close()

	p, err := New(context.Background(), &genai.ClientConfig{
		APIKey:     "test-api-key",
		Backend:    genai.BackendGeminiAPI,
		HTTPClient: server.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: server.URL,
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	sw := &captureStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)
	ctx, span := tracer.Start(ctx, "evaluate_test")

	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Text("Evaluate this request context"),
		Questions: []decision.Question{
			decision.Predicate("is_safe", "is it safe").WithCriteria("benign", "unsafe"),
			decision.Choice("intent", "intent classification", decision.Opt("buy", "buy"), decision.Opt("support", "support")),
			decision.Score("quality", "quality rating", decision.Lvl("poor", ""), decision.Lvl("good", ""), decision.Lvl("excellent", "")),
		},
	}

	resp, err := p.Evaluate(ctx, req)
	span.End()
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}

	if resp.Model != "gemini-2.5-flash" {
		t.Errorf("expected model 'gemini-2.5-flash', got %q", resp.Model)
	}

	// Predicate
	ansSafe, ok := resp.Predicate("is_safe")
	if !ok {
		t.Fatal("missing answer for 'is_safe'")
	}
	if ansSafe.Probability != 0.95 || ansSafe.Confidence != 0.95 {
		t.Errorf("unexpected predicate answer: %+v", ansSafe)
	}
	if !ansSafe.Passed(0.9) {
		t.Error("expected Passed(0.9) to be true")
	}

	// Choice
	ansIntent, ok := resp.Choice("intent")
	if !ok {
		t.Fatal("missing answer for 'intent'")
	}
	if ansIntent.Choice != "buy" || ansIntent.Confidence != 0.88 {
		t.Errorf("unexpected choice answer: %+v", ansIntent)
	}
	if len(ansIntent.ChoiceProbabilities) != 2 || ansIntent.ChoiceProbabilities[0].Value != "buy" || ansIntent.Prob("support") != 0.12 {
		t.Errorf("unexpected choice probabilities: %+v", ansIntent.ChoiceProbabilities)
	}

	// Score
	ansQuality, ok := resp.Score("quality")
	if !ok {
		t.Fatal("missing answer for 'quality'")
	}
	if ansQuality.Score != 1.75 || ansQuality.Confidence != 0.80 {
		t.Errorf("unexpected score answer: %+v", ansQuality)
	}
	if len(ansQuality.ScoreProbabilities) != 3 {
		t.Fatalf("expected 3 score probabilities, got %d", len(ansQuality.ScoreProbabilities))
	}
	topLvl, hasTop := ansQuality.TopLevel()
	if !hasTop || topLvl.Index != 2 || topLvl.Label != "excellent" {
		t.Errorf("expected top level excellent (index 2), got %+v", topLvl)
	}

	// Metrics
	if resp.Metrics == nil {
		t.Fatal("expected non-nil metrics")
	}
	if resp.Metrics.TotalTokens != 56 ||
		resp.Metrics.Tokens.Input != 40 ||
		resp.Metrics.Tokens.Output != 12 ||
		resp.Metrics.Tokens.CacheRead != 8 ||
		resp.Metrics.Tokens.Reasoning != 4 {
		t.Errorf("unexpected metrics: %+v", resp.Metrics)
	}

	// Stream event
	if len(sw.events) != 1 || sw.events[0].Name != "on_llm_request" {
		t.Fatalf("expected single on_llm_request stream event, got %+v", sw.events)
	}

	// Span attribute
	spans := spanRecorder.Ended()
	var foundAttr bool
	for _, s := range spans {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "genai.api.type" && attr.Value.AsString() == "decisions" {
				foundAttr = true
				break
			}
		}
	}
	if !foundAttr {
		t.Error("expected span attribute genai.api.type=decisions to be recorded")
	}
}

func TestProvider_Evaluate_PromptFeedbackBlocked(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_API_VERSION", "")
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"prompt_feedback": map[string]any{
				"block_reason":         "safety",
				"block_reason_message": "blocked by safety filter",
			},
		})
	}))
	defer server.Close()

	p, err := New(context.Background(), &genai.ClientConfig{
		APIKey:     "test-api-key",
		Backend:    genai.BackendGeminiAPI,
		HTTPClient: server.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: server.URL,
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Text("blocked input"),
		Questions: []decision.Question{
			decision.Predicate("is_safe", "is it safe"),
			decision.Choice("category", "classify", decision.Opt("a", "a"), decision.Opt("b", "b")),
		},
	}

	resp, err := p.Evaluate(context.Background(), req)
	if err != nil {
		t.Fatalf("expected blocked prompt feedback to map to refused answers, got error: %v", err)
	}

	for _, q := range req.Questions {
		name := q.Meta().Name
		ans, ok := resp.Answer(name)
		if !ok {
			t.Fatalf("expected refused answer for %q", name)
		}
		if !ans.Meta().Refused {
			t.Errorf("expected Refused=true for %q", name)
		}
		if ans.Kind() != q.Kind() {
			t.Errorf("expected type %s for %q, got %s", q.Kind(), name, ans.Kind())
		}
		if pa, ok := ans.(decision.PredicateAnswer); ok && pa.Passed(0.5) {
			t.Errorf("expected Passed(0.5) to be false when refused")
		}
	}
}

func TestProvider_Evaluate_ServerError(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_API_VERSION", "")
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"code":400,"message":"bad request"}}`, http.StatusBadRequest)
	}))
	defer server.Close()

	p, err := New(context.Background(), &genai.ClientConfig{
		APIKey:     "test-api-key",
		Backend:    genai.BackendGeminiAPI,
		HTTPClient: server.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: server.URL,
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	_, err = p.Evaluate(context.Background(), &decision.Request{
		Model:     "gemini-2.5-flash",
		Input:     decision.Text("test"),
		Questions: []decision.Question{decision.Predicate("q", "q")},
	})
	if err == nil {
		t.Fatal("expected error for HTTP 400 response")
	}
}

func TestProvider_Evaluate_NilProviderOrClient(t *testing.T) {
	var p *Provider
	if _, err := p.Evaluate(context.Background(), &decision.Request{}); err == nil {
		t.Error("expected error for nil provider")
	}

	p2 := &Provider{}
	if _, err := p2.Evaluate(context.Background(), &decision.Request{}); err == nil {
		t.Error("expected error for nil client")
	}

	p3, err := New(context.Background(), &genai.ClientConfig{
		APIKey:  "test-api-key",
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	if _, err := p3.Evaluate(context.Background(), nil); err == nil {
		t.Error("expected error for nil request")
	}
}

func TestValidateDecisionModalities(t *testing.T) {
	p, err := New(context.Background(), &genai.ClientConfig{
		APIKey:  "test-api-key",
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	ctx := context.Background()

	p.OverrideProfile("test-decision-text-only", profile.Profile{
		ID: "test-decision-text-only",
		Capabilities: profile.Capabilities{
			Completion: true,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})

	t.Run("known_text_only_profile_rejects_images", func(t *testing.T) {
		_, err := p.Evaluate(ctx, &decision.Request{
			Model:     "test-decision-text-only",
			Input:     decision.Text("check").WithImages(message.ImageBlock{URL: "https://example.com/a.png"}),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

	p.OverrideProfile("test-decision-text-image", profile.Profile{
		ID: "test-decision-text-image",
		Capabilities: profile.Capabilities{
			Completion: true,
		},
		Modalities: profile.Modalities{
			Inputs:  []profile.Modality{profile.ModalityText, profile.ModalityImage},
			Outputs: []profile.Modality{profile.ModalityText},
		},
	})

	t.Run("known_profile_rejects_unsupported_modality_in_message_state", func(t *testing.T) {
		_, err := p.Evaluate(ctx, &decision.Request{
			Model:     "test-decision-text-image",
			Input:     decision.State(message.NewUser(&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"})),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for message.Message state, got %v", err)
		}

		_, err = p.Evaluate(ctx, &decision.Request{
			Model: "test-decision-text-image",
			Input: decision.State([]message.Message{
				message.NewUser(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}),
			}),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for []message.Message state, got %v", err)
		}

		_, err = p.Evaluate(ctx, &decision.Request{
			Model: "test-decision-text-image",
			Input: decision.State(message.Content{
				&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"},
			}),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for message.Content state, got %v", err)
		}
	})

	t.Run("known_profile_accepts_supported_image_in_message_state", func(t *testing.T) {
		req := &decision.Request{
			Model:     "test-decision-text-image",
			Input:     decision.State(message.NewUser(&message.ImageBlock{URL: "https://example.com/a.png"})),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		}
		if err := p.validateDecisionRequestProfile(req); err != nil {
			t.Fatalf("expected profile to allow image in message state, got %v", err)
		}
	})

	t.Run("unknown_model_passthrough_on_profile_check", func(t *testing.T) {
		req := &decision.Request{
			Model:     "custom-decision-model",
			Input:     decision.Text("check").WithImages(message.ImageBlock{URL: "https://example.com/a.png"}),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		}
		if err := p.validateDecisionRequestProfile(req); err != nil {
			t.Fatalf("expected unknown model profile check to pass through, got %v", err)
		}
	})
}

func TestToDecisionResponse_ScoreLegendFallbackAndUsage(t *testing.T) {
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Questions: []decision.Question{
			decision.Score("q", "rate", decision.Lvl("", "low"), decision.Lvl("", "high")),
		},
	}
	res := &decisions.CreateDecisionResponse{
		Answers: map[string]decisions.Answer{
			"q": decisions.NewAnswer(decisions.ScoreAnswer{
				Score:      0.8,
				Confidence: 0.8,
				Legend: map[string]string{
					"0": "low",
					"1": "high",
				},
				Probabilities: map[string]float64{
					"0": 0.2,
					"1": 0.8,
				},
			}),
		},
	}

	got := toDecisionResponse(req, res)
	if got.Metrics != nil {
		t.Errorf("expected nil metrics when Usage is nil, got %+v", got.Metrics)
	}
	ans, ok := got.Score("q")
	if !ok {
		t.Fatal("missing answer 'q'")
	}
	if strings.Join([]string{ans.ScoreProbabilities[0].Label, ans.ScoreProbabilities[1].Label}, ",") != "low,high" {
		t.Errorf("expected legend fallback labels [low, high], got %+v", ans.ScoreProbabilities)
	}
}

func TestToCreateDecisionRequest_AudioAndVideoInput(t *testing.T) {
	req := &decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Of(
			&message.TextBlock{Text: "review the recording"},
			&message.AudioBlock{Data: []byte("wav-bytes"), MIMEType: "audio/wav"},
			&message.AudioBlock{URL: "https://example.com/a.mp3", MIMEType: "audio/mp3"},
			&message.VideoBlock{Data: []byte("mp4-bytes"), MIMEType: "video/mp4"},
			&message.VideoBlock{URL: "https://example.com/v.mp4"},
		),
		Questions: []decision.Question{decision.Predicate("q", "ok?")},
	}
	got, err := toCreateDecisionRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	parts := got.Input.ArrayOfDecisionInputContent
	if len(parts) != 5 {
		t.Fatalf("expected 5 input parts, got %d", len(parts))
	}
	if a := parts[1].AudioContent; a == nil || a.Data == nil || *a.Data != base64.StdEncoding.EncodeToString([]byte("wav-bytes")) || a.MimeType == nil || string(*a.MimeType) != "audio/wav" {
		t.Errorf("unexpected inline audio: %+v", parts[1])
	}
	if a := parts[2].AudioContent; a == nil || a.URI == nil || *a.URI != "https://example.com/a.mp3" {
		t.Errorf("unexpected audio url: %+v", parts[2])
	}
	if v := parts[3].VideoContent; v == nil || v.Data == nil || v.MimeType == nil || string(*v.MimeType) != "video/mp4" {
		t.Errorf("unexpected inline video: %+v", parts[3])
	}
	if v := parts[4].VideoContent; v == nil || v.URI == nil || v.MimeType != nil {
		t.Errorf("unexpected video url: %+v", parts[4])
	}
}

func TestToCreateDecisionRequest_RejectsInvalidAudioAndVideo(t *testing.T) {
	cases := map[string]message.InputBlock{
		"audio without mime": &message.AudioBlock{Data: []byte("x")},
		"audio file id":      &message.AudioBlock{FileID: "f"},
		"audio empty":        &message.AudioBlock{},
		"video without mime": &message.VideoBlock{Data: []byte("x")},
		"video file id":      &message.VideoBlock{FileID: "f"},
		"video empty":        &message.VideoBlock{},
	}
	for name, block := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := toCreateDecisionRequest(&decision.Request{
				Model:     "gemini-2.5-flash",
				Input:     decision.Of(block),
				Questions: []decision.Question{decision.Predicate("q", "ok?")},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("err = %v, want ErrUnsupportedModality", err)
			}
		})
	}
}

func TestToCreateDecisionRequest_RejectsAudioVideoInInstructions(t *testing.T) {
	for _, b := range []message.InputBlock{&message.AudioBlock{URL: "u"}, &message.VideoBlock{URL: "u"}} {
		_, err := toCreateDecisionRequest(&decision.Request{
			Model:     "gemini-2.5-flash",
			Input:     decision.Text("x"),
			Questions: []decision.Question{decision.Predicate("q", "").WithInstructions(b)},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("%T: err = %v, want ErrUnsupportedModality", b, err)
		}
	}
}

func TestToCreateDecisionRequest_DocumentInput(t *testing.T) {
	got, err := toCreateDecisionRequest(&decision.Request{
		Model: "gemini-2.5-flash",
		Input: decision.Of(
			&message.TextBlock{Text: "review"},
			&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
			&message.DocumentBlock{URL: "https://example.com/a.pdf"},
		),
		Questions: []decision.Question{decision.Predicate("q", "ok?")},
	})
	if err != nil {
		t.Fatal(err)
	}
	parts := got.Input.ArrayOfDecisionInputContent
	if len(parts) != 3 || parts[1].DocumentContent == nil || parts[1].DocumentContent.Data == nil ||
		parts[2].DocumentContent == nil || parts[2].DocumentContent.URI == nil {
		t.Fatalf("parts = %+v", parts)
	}
	for _, b := range []message.InputBlock{&message.DocumentBlock{Data: []byte("x")}, &message.DocumentBlock{FileID: "f"}, &message.DocumentBlock{}} {
		_, err := toCreateDecisionRequest(&decision.Request{Model: "gemini-2.5-flash", Input: decision.Of(b), Questions: []decision.Question{decision.Predicate("q", "ok?")}})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Errorf("%+v: err = %v", b, err)
		}
	}
	_, err = toCreateDecisionRequest(&decision.Request{Model: "gemini-2.5-flash", Input: decision.Text("x"), Questions: []decision.Question{decision.Predicate("q", "").WithInstructions(&message.DocumentBlock{URL: "u"})}})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Errorf("instructions: err = %v", err)
	}
}
