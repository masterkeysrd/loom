package loomopenai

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
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/param"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func TestInterfaceCompliance(t *testing.T) {
	p := &Provider{}
	var _ decision.Provider = p
	var _ profile.Provider = p
	if p.Name() != "openai" {
		t.Fatalf("expected provider name 'openai', got %q", p.Name())
	}
}

func TestToDecisionNewParams_StringInput(t *testing.T) {
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("analyze this text"),
		Questions: []decision.Question{
			decision.Predicate("is_clear", "is text clear"),
		},
	}
	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if params.Model != "gpt-6-luna" {
		t.Errorf("expected model 'gpt-6-luna', got %q", params.Model)
	}
	if param.IsOmitted(params.Input.OfString) || params.Input.OfString.Value != "analyze this text" {
		t.Errorf("expected input string 'analyze this text', got %v", params.Input.OfString)
	}
	if len(params.Input.OfDecisionInputMessageArray) != 0 {
		t.Errorf("expected 0 messages in OfDecisionInputMessageArray, got %d", len(params.Input.OfDecisionInputMessageArray))
	}
}

func TestToDecisionNewParams_StructStateInput(t *testing.T) {
	type userState struct {
		Role   string `json:"role"`
		Action string `json:"action"`
	}
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.State(userState{Role: "admin", Action: "delete"}),
		Questions: []decision.Question{
			decision.Predicate("can_perform", "can user perform action"),
		},
	}
	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expectedJSON := `{"role":"admin","action":"delete"}`
	if params.Input.OfString.Value != expectedJSON {
		t.Errorf("expected JSON string %q, got %q", expectedJSON, params.Input.OfString.Value)
	}
}

func TestToDecisionNewParams_MultimodalImageInput(t *testing.T) {
	rawJPEG := []byte("jpeg-binary-data")
	rawPNG := []byte("png-binary-data")
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("describe the image").WithImages(
			message.ImageBlock{URL: "https://example.com/cat.jpg"},
			message.ImageBlock{Data: rawJPEG, MIMEType: "image/jpeg"},
			message.ImageBlock{Data: rawPNG}, // default to image/png
		),
		Questions: []decision.Question{
			decision.Predicate("has_cat", "is there a cat in the image"),
		},
	}

	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if !param.IsOmitted(params.Input.OfString) {
		t.Errorf("expected OfString to be omitted for multimodal input, got %v", params.Input.OfString)
	}

	if len(params.Input.OfDecisionInputMessageArray) != 1 {
		t.Fatalf("expected 1 message in OfDecisionInputMessageArray, got %d", len(params.Input.OfDecisionInputMessageArray))
	}

	msg := params.Input.OfDecisionInputMessageArray[0]
	parts := msg.Content.OfParts
	if len(parts) != 4 {
		t.Fatalf("expected 4 parts (1 text + 3 images), got %d", len(parts))
	}

	// Part 0: text
	if parts[0].OfInputText == nil || parts[0].OfInputText.Text != "describe the image" {
		t.Errorf("expected part 0 text 'describe the image', got %+v", parts[0].OfInputText)
	}

	// Part 1: URL image
	if parts[1].OfInputImage == nil || parts[1].OfInputImage.ImageURL != "https://example.com/cat.jpg" {
		t.Errorf("expected part 1 image URL 'https://example.com/cat.jpg', got %+v", parts[1].OfInputImage)
	}

	// Part 2: base64 JPEG
	expectedJPEGURL := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(rawJPEG)
	if parts[2].OfInputImage == nil || parts[2].OfInputImage.ImageURL != expectedJPEGURL {
		t.Errorf("expected part 2 image URL %q, got %+v", expectedJPEGURL, parts[2].OfInputImage)
	}

	// Part 3: base64 PNG (defaulted)
	expectedPNGURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(rawPNG)
	if parts[3].OfInputImage == nil || parts[3].OfInputImage.ImageURL != expectedPNGURL {
		t.Errorf("expected part 3 image URL %q, got %+v", expectedPNGURL, parts[3].OfInputImage)
	}
}

func TestToDecisionNewParams_StructuredAndMediaParts(t *testing.T) {
	object, _ := message.NewStructured(map[string]any{"role": "admin"})
	scalar, _ := message.NewStructured(42)
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Of(
			&message.TextBlock{Text: "context"},
			object,
			scalar,
			&message.ImageBlock{URL: "https://example.com/a.png"},
		),
		Questions: []decision.Question{decision.Predicate("p", "ok?")},
	}
	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	msgs := params.Input.OfDecisionInputMessageArray
	if len(msgs) != 1 {
		t.Fatalf("messages = %d", len(msgs))
	}
	parts := msgs[0].Content.OfParts
	if len(parts) != 4 {
		t.Fatalf("parts = %d", len(parts))
	}
	if parts[0].OfInputText == nil || parts[0].OfInputText.Text != "context" {
		t.Errorf("part 0 = %+v", parts[0])
	}
	if parts[1].OfInputJSON == nil || parts[1].OfInputJSON.Data.OfAnyMap["role"] != "admin" {
		t.Errorf("an object must be a native JSON part, got %+v", parts[1])
	}
	if parts[2].OfInputText == nil || parts[2].OfInputText.Text != "42" {
		t.Errorf("a scalar must fall back to text, got %+v", parts[2])
	}
	if parts[3].OfInputImage == nil || parts[3].OfInputImage.ImageURL != "https://example.com/a.png" {
		t.Errorf("part 3 = %+v", parts[3])
	}
}

func TestToDecisionNewParams_InstructionsWithMedia(t *testing.T) {
	object, _ := message.NewStructured([]map[string]any{{"id": 1}})
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("photo"),
		Questions: []decision.Question{
			decision.Predicate("same", "").WithInstructions(
				&message.TextBlock{Text: "Is it the person in"},
				&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"},
				object,
			).WithCriteria("same person", ""),
			decision.Choice("plain", "pick one", decision.Opt("a", "")),
		},
	}
	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	parts := params.Questions[0].OfPredicate.Instructions.OfDecisionQuestionInputPartArray
	if len(parts) != 4 {
		t.Fatalf("instruction parts = %d", len(parts))
	}
	wantURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("png"))
	if parts[1].OfInputImage == nil || parts[1].OfInputImage.ImageURL != wantURL {
		t.Errorf("image part = %+v", parts[1])
	}
	if parts[2].OfInputJSON == nil || len(parts[2].OfInputJSON.Data.OfArrayOfValues) != 1 {
		t.Errorf("an array of objects must be a native JSON part, got %+v", parts[2])
	}
	if last := parts[3].OfInputText; last == nil || !strings.Contains(last.Text, "True: same person") {
		t.Errorf("criteria must follow the instruction parts, got %+v", parts[3])
	}

	if got := params.Questions[1].OfChoice.Instructions.OfString.Value; got != "pick one" {
		t.Errorf("text-only instructions must stay a string, got %q", got)
	}
}

func TestToDecisionNewParams_RejectsAudioAndVideo(t *testing.T) {
	for name, block := range map[string]message.InputBlock{
		"audio": &message.AudioBlock{Data: []byte("a")},
		"video": &message.VideoBlock{Data: []byte("v")},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := toDecisionNewParams(&decision.Request{
				Model:     "gpt-6-luna",
				Input:     decision.Of(&message.TextBlock{Text: "x"}, block),
				Questions: []decision.Question{decision.Predicate("p", "?")},
			})
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality, got %v", err)
			}
		})
	}

	_, err := toDecisionNewParams(&decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("x"),
		Questions: []decision.Question{
			decision.Predicate("p", "").WithInstructions(&message.AudioBlock{Data: []byte("a")}),
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected audio in instructions to be rejected, got %v", err)
	}
}

func TestToDecisionNewParams_Questions(t *testing.T) {
	req := &decision.Request{
		Model: "gpt-6-luna",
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
				decision.Lvl("excellent", "outstanding quality"),
			),
		},
	}

	params, err := toDecisionNewParams(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(params.Questions) != 3 {
		t.Fatalf("expected 3 questions, got %d", len(params.Questions))
	}

	// Predicate question
	predQ := params.Questions[0].OfPredicate
	if predQ == nil {
		t.Fatalf("expected question 0 to be predicate")
	}
	if predQ.Name.Value != "is_safe" {
		t.Errorf("expected name 'is_safe', got %q", predQ.Name.Value)
	}
	if !strings.Contains(predQ.Instructions.OfString.Value, "assess content safety") {
		t.Errorf("expected instructions to contain base prompt, got %q", predQ.Instructions.OfString.Value)
	}
	if !strings.Contains(predQ.Instructions.OfString.Value, "safe and benign") || !strings.Contains(predQ.Instructions.OfString.Value, "hateful or dangerous") {
		t.Errorf("expected instructions to contain criteria, got %q", predQ.Instructions.OfString.Value)
	}

	// Choice question
	choiceQ := params.Questions[1].OfChoice
	if choiceQ == nil {
		t.Fatalf("expected question 1 to be choice")
	}
	if choiceQ.Name.Value != "intent" {
		t.Errorf("expected name 'intent', got %q", choiceQ.Name.Value)
	}
	if choiceQ.Instructions.OfString.Value != "classify intent" {
		t.Errorf("expected instructions 'classify intent', got %q", choiceQ.Instructions.OfString.Value)
	}
	if len(choiceQ.Choices) != 2 {
		t.Fatalf("expected 2 choices, got %d", len(choiceQ.Choices))
	}
	if choiceQ.Choices[0].Value.OfString.Value != "buy" || choiceQ.Choices[0].Description.Value != "customer wants to buy" {
		t.Errorf("unexpected choice 0: %+v", choiceQ.Choices[0])
	}
	if choiceQ.Choices[1].Value.OfString.Value != "support" || !param.IsOmitted(choiceQ.Choices[1].Description) {
		t.Errorf("unexpected choice 1: %+v", choiceQ.Choices[1])
	}

	// Score question
	scoreQ := params.Questions[2].OfScore
	if scoreQ == nil {
		t.Fatalf("expected question 2 to be score")
	}
	if scoreQ.Name.Value != "quality" {
		t.Errorf("expected name 'quality', got %q", scoreQ.Name.Value)
	}
	if scoreQ.Instructions.OfString.Value != "rate response quality" {
		t.Errorf("expected instructions 'rate response quality', got %q", scoreQ.Instructions.OfString.Value)
	}
	if len(scoreQ.Levels) != 3 {
		t.Fatalf("expected 3 levels, got %d", len(scoreQ.Levels))
	}
	if scoreQ.Levels[0].Label != "poor" || scoreQ.Levels[0].Description.Value != "very low quality" {
		t.Errorf("unexpected level 0: %+v", scoreQ.Levels[0])
	}
	if scoreQ.Levels[2].Label != "excellent" || scoreQ.Levels[2].Description.Value != "outstanding quality" {
		t.Errorf("unexpected level 2: %+v", scoreQ.Levels[2])
	}
}

func TestToDecisionNewParams_UnsupportedQuestionType(t *testing.T) {
	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("test"),
		Questions: []decision.Question{
			decision.Box("bad", "the thing"),
		},
	}
	_, err := toDecisionNewParams(req)
	if err == nil {
		t.Fatalf("expected error for unsupported question type, got nil")
	}
}

func TestProvider_Evaluate_RoundTrip(t *testing.T) {
	// Setup trace exporter
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	otel.SetTracerProvider(tp)
	tracer := tp.Tracer("test")

	mockResp := map[string]any{
		"model": "gpt-6-luna",
		"answers": []map[string]any{
			{
				"name":        "is_safe",
				"type":        "predicate",
				"probability": 0.95,
			},
			{
				"name":       "intent",
				"type":       "choice",
				"choice":     "buy",
				"confidence": 0.88,
				"probabilities": []map[string]any{
					{"value": "buy", "probability": 0.88},
					{"value": "support", "probability": 0.12},
				},
			},
			{
				"name":       "quality",
				"type":       "score",
				"score":      2.0,
				"confidence": 0.92,
				"probabilities": []map[string]any{
					{"value": 0, "label": "poor", "probability": 0.05},
					{"value": 1, "label": "good", "probability": 0.15},
					{"value": 2, "label": "excellent", "probability": 0.80},
				},
			},
			{
				"name": "refused_q",
				"type": "refusal",
			},
		},
		"usage": map[string]any{
			"input_tokens":          40,
			"input_tokens_details":  map[string]any{},
			"output_tokens":         12,
			"output_tokens_details": map[string]any{},
			"total_tokens":          52,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("expected POST, got %s", r.Method)
		}
		if !strings.HasSuffix(r.URL.Path, "/decisions") {
			t.Errorf("expected path to end with /decisions, got %s", r.URL.Path)
		}
		if auth := r.Header.Get("Authorization"); auth != "Bearer test" {
			t.Errorf("expected Authorization: Bearer test, got %q", auth)
		}

		bodyBytes, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("failed to read body: %v", err)
		}
		var parsedBody map[string]any
		if err := json.Unmarshal(bodyBytes, &parsedBody); err != nil {
			t.Errorf("failed to parse request json: %v", err)
		}
		if parsedBody["model"] != "gpt-6-luna" {
			t.Errorf("expected model 'gpt-6-luna', got %v", parsedBody["model"])
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(mockResp)
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test"),
	)
	p := New(&client)

	ctx, span := tracer.Start(context.Background(), "evaluate_test")

	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("Evaluate this request context"),
		Questions: []decision.Question{
			decision.Predicate("is_safe", "is it safe"),
			decision.Choice("intent", "intent classification", decision.Opt("buy", "buy"), decision.Opt("support", "support")),
			decision.Score("quality", "quality rating", decision.Lvl("poor", ""), decision.Lvl("good", ""), decision.Lvl("excellent", "")),
			decision.Predicate("refused_q", "some sensitive question"),
		},
	}

	resp, err := p.Evaluate(ctx, req)
	span.End()

	if err != nil {
		t.Fatalf("unexpected error from Evaluate: %v", err)
	}

	if resp.Model != "gpt-6-luna" {
		t.Errorf("expected model 'gpt-6-luna', got %q", resp.Model)
	}

	// 1. Predicate answer
	ansSafe, ok := resp.Predicate("is_safe")
	if !ok {
		t.Fatalf("missing answer for 'is_safe'")
	}
	if ansSafe.Probability != 0.95 {
		t.Errorf("expected probability 0.95, got %f", ansSafe.Probability)
	}
	if !ansSafe.Passed(0.9) {
		t.Errorf("expected Passed(0.9) to be true")
	}

	// 2. Choice answer
	ansIntent, ok := resp.Choice("intent")
	if !ok {
		t.Fatalf("missing answer for 'intent'")
	}
	if ansIntent.Choice != "buy" {
		t.Errorf("expected choice 'buy', got %q", ansIntent.Choice)
	}
	if ansIntent.Confidence != 0.88 {
		t.Errorf("expected confidence 0.88, got %f", ansIntent.Confidence)
	}
	if len(ansIntent.ChoiceProbabilities) != 2 {
		t.Fatalf("expected 2 choice probabilities, got %d", len(ansIntent.ChoiceProbabilities))
	}
	if ansIntent.Prob("buy") != 0.88 || ansIntent.Prob("support") != 0.12 {
		t.Errorf("unexpected choice probabilities: %+v", ansIntent.ChoiceProbabilities)
	}

	// 3. Score answer
	ansQuality, ok := resp.Score("quality")
	if !ok {
		t.Fatalf("missing answer for 'quality'")
	}
	if ansQuality.Score != 2.0 {
		t.Errorf("expected score 2.0, got %f", ansQuality.Score)
	}
	if ansQuality.Confidence != 0.92 {
		t.Errorf("expected confidence 0.92, got %f", ansQuality.Confidence)
	}
	if len(ansQuality.ScoreProbabilities) != 3 {
		t.Fatalf("expected 3 score probabilities, got %d", len(ansQuality.ScoreProbabilities))
	}
	topLvl, hasTop := ansQuality.TopLevel()
	if !hasTop || topLvl.Label != "excellent" || topLvl.Index != 2 {
		t.Errorf("expected top level excellent (index 2), got %+v", topLvl)
	}

	// 4. Refused answer
	ansRefused, ok := resp.Answer("refused_q")
	if !ok {
		t.Fatalf("missing answer for 'refused_q'")
	}
	if !ansRefused.Meta().Refused {
		t.Errorf("expected Refused to be true")
	}
	if ansRefused.Kind() != decision.QuestionPredicate {
		t.Errorf("expected type predicate from request question type matching, got %s", ansRefused.Kind())
	}

	// Metrics
	if resp.Metrics == nil {
		t.Fatalf("expected non-nil metrics")
	}
	if resp.Metrics.TotalTokens != 52 {
		t.Errorf("expected total tokens 52, got %d", resp.Metrics.TotalTokens)
	}
	if resp.Metrics.Tokens.Input != 40 || resp.Metrics.Tokens.Output != 12 {
		t.Errorf("expected input: 40, output: 12, got %+v", resp.Metrics.Tokens)
	}

	// Verify span attribute
	spans := spanRecorder.Ended()
	foundAttr := false
	for _, s := range spans {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "openai.api.type" && attr.Value.AsString() == "decisions" {
				foundAttr = true
				break
			}
		}
	}
	if !foundAttr {
		t.Errorf("expected span attribute openai.api.type=decisions to be recorded")
	}
}

func TestProvider_Evaluate_Error(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error": {"message": "Internal error"}}`))
	}))
	defer server.Close()

	client := openai.NewClient(
		option.WithBaseURL(server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test"),
	)
	p := New(&client)

	req := &decision.Request{
		Model: "gpt-6-luna",
		Input: decision.Text("test"),
		Questions: []decision.Question{
			decision.Predicate("test_q", "test instructions"),
		},
	}

	_, err := p.Evaluate(context.Background(), req)
	if err == nil {
		t.Fatalf("expected error from Evaluate, got nil")
	}
}

func TestProvider_Evaluate_NilProviderOrClient(t *testing.T) {
	var p *Provider
	_, err := p.Evaluate(context.Background(), &decision.Request{})
	if err == nil {
		t.Errorf("expected error for nil provider")
	}

	p2 := &Provider{}
	_, err = p2.Evaluate(context.Background(), &decision.Request{})
	if err == nil {
		t.Errorf("expected error for nil client")
	}

	client := openai.NewClient(option.WithAPIKey("test"))
	p3 := New(&client)
	_, err = p3.Evaluate(context.Background(), nil)
	if err == nil {
		t.Errorf("expected error for nil request")
	}
}

func TestProvider_GetProfile_GPT6LunaDecisionOverride(t *testing.T) {
	client := openai.NewClient(option.WithAPIKey("test"))
	p := New(&client)

	profile, ok := p.GetProfile("gpt-6-luna")
	if !ok {
		t.Fatal("expected profile for gpt-6-luna to exist")
	}
	if !profile.Capabilities.Completion {
		t.Error("expected gpt-6-luna Completion capability to be true")
	}
	if !profile.Capabilities.Decision {
		t.Error("expected gpt-6-luna Decision capability to be true via staticProfileOverrides")
	}
}

func TestValidateDecisionModalities(t *testing.T) {
	client := openai.NewClient(option.WithAPIKey("test"))
	p := New(&client)
	ctx := context.Background()

	t.Run("wire_empty_image_rejected", func(t *testing.T) {
		_, err := toDecisionNewParams(&decision.Request{
			Model:     "custom-decision-model",
			Input:     decision.Text("check").WithImages(message.ImageBlock{}),
			Questions: []decision.Question{decision.Predicate("q", "q")},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
	})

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

	t.Run("known_profile_rejects_unsupported_modality_in_message_state", func(t *testing.T) {
		_, err := p.Evaluate(ctx, &decision.Request{
			Model: "gpt-6-luna",
			Input: decision.State(message.NewUser(&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"})),
			Questions: []decision.Question{
				decision.Predicate("q", "q"),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for message.Message state, got %v", err)
		}

		_, err = p.Evaluate(ctx, &decision.Request{
			Model: "gpt-6-luna",
			Input: decision.State([]message.Message{
				message.NewUser(&message.VideoBlock{Data: []byte("vid"), MIMEType: "video/mp4"}),
			}),
			Questions: []decision.Question{
				decision.Predicate("q", "q"),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for []message.Message state, got %v", err)
		}

		_, err = p.Evaluate(ctx, &decision.Request{
			Model: "gpt-6-luna",
			Input: decision.State(message.Content{
				&message.AudioBlock{Data: []byte("aud"), MIMEType: "audio/wav"},
			}),
			Questions: []decision.Question{
				decision.Predicate("q", "q"),
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for message.Content state, got %v", err)
		}
	})

	t.Run("known_profile_accepts_supported_image_in_message_state", func(t *testing.T) {
		req := &decision.Request{
			Model: "gpt-6-luna",
			Input: decision.State(message.NewUser(&message.ImageBlock{URL: "https://example.com/a.png"})),
			Questions: []decision.Question{
				decision.Predicate("q", "q"),
			},
		}
		if err := p.validateDecisionRequestProfile(req); err != nil {
			t.Fatalf("expected gpt-6-luna to allow image in message state, got %v", err)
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

func TestToDecisionNewParams_RejectsDocuments(t *testing.T) {
	_, err := toDecisionNewParams(&decision.Request{
		Model:     "gpt-6-luna",
		Input:     decision.Of(&message.DocumentBlock{URL: "u"}),
		Questions: []decision.Question{decision.Predicate("q", "ok?")},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("err = %v", err)
	}
}
