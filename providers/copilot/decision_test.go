package loomcopilot

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func TestToDecisionsAskRequest_ContextAndQuestions(t *testing.T) {
	t.Run("text context with boolean, choice, score, and options", func(t *testing.T) {
		timeout := int32(2500)
		req := &decision.Request{
			Model: "gpt-6-luna-decisions",
			Input: decision.Text("Please cancel my invoice immediately."),
			Questions: []decision.Question{
				decision.Predicate("is_urgent", "Is this urgent?").
					WithCriteria("Customer wants immediate action", "Routine inquiry"),
				decision.Choice("department", "Route to department",
					decision.Option{Value: "billing", Description: "Invoices and payments"},
					decision.Option{Value: "tech-support/tier:1", Description: "Technical issues"},
				),
				decision.Score("severity", "Rate severity",
					decision.Level{Label: "Low", Description: "Minor"},
					decision.Level{Label: "High", Description: "Critical"},
				),
			},
			Extensions: map[string]decision.Extension{
				DecisionExtensionID: DecisionOptions{
					Purpose:     "loom.route",
					TimeoutMs:   &timeout,
					SelectionID: "acct-1",
					GitHubToken: "gho_test",
				},
			},
		}

		got, err := toDecisionsAskRequest(req)
		if err != nil {
			t.Fatalf("toDecisionsAskRequest failed: %v", err)
		}
		if got.Model == nil || *got.Model != "gpt-6-luna-decisions" {
			t.Fatalf("model = %v", got.Model)
		}
		txt, ok := got.Context.(rpc.DecisionContextText)
		if !ok || txt.Text != "Please cancel my invoice immediately." {
			t.Fatalf("context = %#v", got.Context)
		}
		if got.Purpose == nil || *got.Purpose != "loom.route" {
			t.Fatalf("purpose = %v", got.Purpose)
		}
		if got.TimeoutMs == nil || *got.TimeoutMs != 2500 {
			t.Fatalf("timeoutMs = %v", got.TimeoutMs)
		}
		if got.SelectionID == nil || *got.SelectionID != "acct-1" {
			t.Fatalf("selectionId = %v", got.SelectionID)
		}
		if got.GitHubToken == nil || *got.GitHubToken != "gho_test" {
			t.Fatalf("gitHubToken = %v", got.GitHubToken)
		}
		if len(got.Questions) != 3 {
			t.Fatalf("len(Questions) = %d, want 3", len(got.Questions))
		}

		bq, ok := got.Questions[0].(rpc.DecisionQuestionBoolean)
		if !ok || bq.Name != "is_urgent" || bq.WhenTrue == nil || *bq.WhenTrue != "Customer wants immediate action" || bq.WhenFalse == nil || *bq.WhenFalse != "Routine inquiry" {
			t.Fatalf("boolean question = %#v", got.Questions[0])
		}
		cq, ok := got.Questions[1].(rpc.DecisionQuestionChoice)
		if !ok || len(cq.Options) != 2 || cq.Options[1].Value != "tech-support/tier:1" {
			t.Fatalf("choice question = %#v", got.Questions[1])
		}
		sq, ok := got.Questions[2].(rpc.DecisionQuestionScore)
		if !ok || len(sq.Levels) != 2 || sq.Levels[0].Label != "Low" || sq.Levels[1].Description == nil || *sq.Levels[1].Description != "Critical" {
			t.Fatalf("score question = %#v", got.Questions[2])
		}
	})

	t.Run("structured JSON object and array of objects map to DecisionContextJSON", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			in   decision.Input
		}{
			{"object", decision.State(map[string]any{"user": "alice", "plan": "pro"})},
			{"array of objects", decision.State([]map[string]any{{"id": 1}, {"id": 2}})},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := toDecisionsAskRequest(&decision.Request{
					Input:     tc.in,
					Questions: []decision.Question{decision.Predicate("ok", "Valid?")},
				})
				if err != nil {
					t.Fatalf("toDecisionsAskRequest failed: %v", err)
				}
				if got.Model != nil {
					t.Fatalf("expected omitted model to stay nil, got %v", *got.Model)
				}
				if _, ok := got.Context.(rpc.DecisionContextJSON); !ok {
					t.Fatalf("expected DecisionContextJSON, got %T", got.Context)
				}
			})
		}
	})

	t.Run("strict validation errors", func(t *testing.T) {
		badTimeoutLow := int32(100)
		badTimeoutHigh := int32(60000)

		cases := []struct {
			name    string
			req     *decision.Request
			wantErr error
			substr  string
		}{
			{
				name: "non-object JSON context",
				req: &decision.Request{
					Input:     decision.State([]string{"a", "b"}),
					Questions: []decision.Question{decision.Predicate("ok", "Valid?")},
				},
				substr: "JSON object or array of JSON objects",
			},
			{
				name: "image input rejected",
				req: &decision.Request{
					Input:     decision.State(message.Content{&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"}}),
					Questions: []decision.Question{decision.Predicate("ok", "Valid?")},
				},
				wantErr: profile.ErrUnsupportedModality,
			},
			{
				name: "audio input rejected",
				req: &decision.Request{
					Input:     decision.State(message.Content{&message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}}),
					Questions: []decision.Question{decision.Predicate("ok", "Valid?")},
				},
				wantErr: profile.ErrUnsupportedModality,
			},
			{
				name: "media in question instructions rejected",
				req: &decision.Request{
					Input: decision.Text("hello"),
					Questions: []decision.Question{
						decision.PredicateQuestion{
							QuestionMeta: decision.QuestionMeta{
								Name:         "q1",
								Instructions: message.Content{&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"}},
							},
						},
					},
				},
				wantErr: profile.ErrUnsupportedModality,
			},
			{
				name: "box question rejected",
				req: &decision.Request{
					Input:     decision.Text("hello"),
					Questions: []decision.Question{decision.Box("loc", "Locate")},
				},
				substr: "unsupported decision question type",
			},
			{
				name: "invalid choice option value",
				req: &decision.Request{
					Input: decision.Text("hello"),
					Questions: []decision.Question{
						decision.Choice("dept", "Pick", decision.Option{Value: "bad option!"}),
					},
				},
				substr: "invalid choice value",
			},
			{
				name: "duplicate question names",
				req: &decision.Request{
					Input: decision.Text("hello"),
					Questions: []decision.Question{
						decision.Predicate("dup", "Q1"),
						decision.Predicate("dup", "Q2"),
					},
				},
				substr: "duplicate question name",
			},
			{
				name: "timeout too low",
				req: &decision.Request{
					Input:      decision.Text("hello"),
					Questions:  []decision.Question{decision.Predicate("q", "Q?")},
					Extensions: map[string]decision.Extension{DecisionExtensionID: &DecisionOptions{TimeoutMs: &badTimeoutLow}},
				},
				substr: "out of allowed range",
			},
			{
				name: "timeout too high",
				req: &decision.Request{
					Input:      decision.Text("hello"),
					Questions:  []decision.Question{decision.Predicate("q", "Q?")},
					Extensions: map[string]decision.Extension{DecisionExtensionID: &DecisionOptions{TimeoutMs: &badTimeoutHigh}},
				},
				substr: "out of allowed range",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := toDecisionsAskRequest(tc.req)
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
					t.Fatalf("err = %v, want errors.Is(%v)", err, tc.wantErr)
				}
				if tc.substr != "" && !strings.Contains(err.Error(), tc.substr) {
					t.Fatalf("err = %q, want substring %q", err.Error(), tc.substr)
				}
			})
		}
	})
}

func TestCopilotDecisionEvaluateAndDiscovery(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	t.Cleanup(func() {
		otel.SetTracerProvider(prevTP)
		_ = tp.Shutdown(context.Background())
	})

	p, logPath := newTestProvider(t, "basic")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Discover decision models and confirm separation from chat models.
	decModels, err := p.ListDecisionModels(ctx)
	if err != nil {
		t.Fatalf("ListDecisionModels failed: %v", err)
	}
	if len(decModels) != 1 || decModels[0].ID != "gpt-6-luna-decisions" {
		t.Fatalf("unexpected decision models: %+v", decModels)
	}
	if !decModels[0].Capabilities.Decision || decModels[0].Capabilities.Completion {
		t.Fatalf("unexpected decision capabilities: %+v", decModels[0].Capabilities)
	}
	if decModels[0].Limits.Context != 32768 {
		t.Fatalf("expected Context=32768, got %d", decModels[0].Limits.Context)
	}

	// Decision-only model must be rejected by Stream().
	if _, err := p.Stream(ctx, &llm.Request{
		Model:    "gpt-6-luna-decisions",
		Messages: []message.Message{message.NewUser(&message.TextBlock{Text: "hi"})},
	}); !errors.Is(err, profile.ErrUnsupportedCapability) {
		t.Fatalf("expected ErrUnsupportedCapability from Stream on decision model, got %v", err)
	}

	// Chat-only model discovered via ListModels must be rejected by Evaluate().
	if _, err := p.ListModels(ctx); err != nil {
		t.Fatalf("ListModels failed: %v", err)
	}
	if _, err := p.Evaluate(ctx, &decision.Request{
		Model:     "gpt-5",
		Input:     decision.Text("hi"),
		Questions: []decision.Question{decision.Predicate("q", "Q?")},
	}); !errors.Is(err, profile.ErrUnsupportedCapability) {
		t.Fatalf("expected ErrUnsupportedCapability from Evaluate on chat model, got %v", err)
	}

	// 2. End-to-end Evaluate via decision.NewModel (boolean, choice, score, refused).
	m, err := decision.NewModel(p, "gpt-6-luna-decisions", nil)
	if err != nil {
		t.Fatalf("decision.NewModel failed: %v", err)
	}

	sw := &testStreamWriter{}
	sctx, span := tp.Tracer("test").Start(stream.WithWriter(ctx, sw), "copilot_decision_test")
	timeout := int32(4000)
	resp, err := m.EvaluateWithOptions(sctx, decision.Text("Please refund invoice #42"), []decision.Question{
		decision.Predicate("is_refund", "Is this a refund request?"),
		decision.Choice("dept", "Select department",
			decision.Option{Value: "billing"},
			decision.Option{Value: "support"},
		),
		decision.Score("urgency", "Rate urgency",
			decision.Level{Label: "Low"},
			decision.Level{Label: "Medium"},
			decision.Level{Label: "High"},
		),
		decision.Predicate("refused_q", "Refused question"),
	}, decision.WithExtensionOption(DecisionOptions{
		Purpose:   "loom.test",
		TimeoutMs: &timeout,
	}))
	span.End()
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}

	if resp.Model != "gpt-6-luna-decisions" {
		t.Fatalf("resp.Model = %q, want gpt-6-luna-decisions", resp.Model)
	}
	pred, ok := resp.Predicate("is_refund")
	if !ok || pred.Probability != 0.91 {
		t.Fatalf("unexpected predicate answer: %+v (ok=%v)", pred, ok)
	}
	ch, ok := resp.Choice("dept")
	if !ok || ch.Choice != "billing" || ch.Confidence != 0.84 || len(ch.ChoiceProbabilities) != 2 {
		t.Fatalf("unexpected choice answer: %+v (ok=%v)", ch, ok)
	}
	sc, ok := resp.Score("urgency")
	if !ok || sc.Score != 1.8 || sc.Confidence != 0.78 || len(sc.ScoreProbabilities) != 3 || sc.ScoreProbabilities[2].Index != 2 || sc.ScoreProbabilities[2].Label != "High" {
		t.Fatalf("unexpected score answer: %+v (ok=%v)", sc, ok)
	}
	ref, ok := resp.Predicate("refused_q")
	if !ok || !ref.Refused {
		t.Fatalf("expected refused PredicateAnswer, got %+v (ok=%v)", ref, ok)
	}

	if resp.Metrics == nil ||
		resp.Metrics.Tokens.Input != 120 ||
		resp.Metrics.Tokens.Output != 18 ||
		resp.Metrics.TotalTokens != 138 ||
		resp.Metrics.Tokens.CacheRead != 40 ||
		resp.Metrics.Tokens.CacheWrite != 10 ||
		resp.Metrics.Tokens.Reasoning != 6 ||
		resp.Metrics.Timing.Total != 42*time.Millisecond {
		t.Fatalf("unexpected metrics: %+v", resp.Metrics)
	}

	if !slices.Contains(sw.events, "on_llm_request") {
		t.Fatalf("expected on_llm_request stream event, got %v", sw.events)
	}

	foundAttr := false
	for _, s := range spanRecorder.Ended() {
		for _, attr := range s.Attributes() {
			if string(attr.Key) == "copilot.api.type" && attr.Value.AsString() == "decisions" {
				foundAttr = true
			}
		}
	}
	if !foundAttr {
		t.Error("expected OTel span attribute copilot.api.type=decisions")
	}

	// Verify wire payload sent to mock CLI.
	log := readMockLog(t, logPath)
	var wirePayload map[string]any
	for _, line := range strings.Split(log, "\n") {
		if raw, ok := strings.CutPrefix(line, "DECISIONS_ASK:"); ok {
			if err := json.Unmarshal([]byte(raw), &wirePayload); err != nil {
				t.Fatalf("unmarshal DECISIONS_ASK log: %v", err)
			}
		}
	}
	if wirePayload == nil {
		t.Fatalf("expected DECISIONS_ASK log entry, got:\n%s", log)
	}
	if wirePayload["purpose"] != "loom.test" || wirePayload["timeoutMs"] != float64(4000) {
		t.Fatalf("unexpected wire payload: %#v", wirePayload)
	}
}

func TestCopilotDecisionPreservesDecisionError(t *testing.T) {
	p, _ := newTestProvider(t, "decision_error")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	_, err := p.Evaluate(ctx, &decision.Request{
		Model:     "gpt-6-luna-decisions",
		Input:     decision.Text("hello"),
		Questions: []decision.Question{decision.Predicate("ok", "Valid?")},
	})
	if err == nil {
		t.Fatal("expected DecisionError, got nil")
	}

	var decErr *copilot.DecisionError
	if !errors.As(err, &decErr) {
		t.Fatalf("expected *copilot.DecisionError via errors.As, got %T (%v)", err, err)
	}
	if decErr.Kind != rpc.DecisionErrorKindRateLimited {
		t.Fatalf("Kind = %q, want %q", decErr.Kind, rpc.DecisionErrorKindRateLimited)
	}
	if decErr.Data.RetryAfterMs == nil || *decErr.Data.RetryAfterMs != 1500 {
		t.Fatalf("RetryAfterMs = %v, want 1500", decErr.Data.RetryAfterMs)
	}
}
