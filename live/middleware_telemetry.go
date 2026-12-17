package live

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"sync"
	"time"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/telemetry"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/semconv/v1.41.0/genaiconv"
	"go.opentelemetry.io/otel/trace"
)

// TelemetryMiddleware returns a [Middleware] that instruments live sessions
// using the loom/telemetry facade. It starts a client span named "live {model}"
// when [Provider.ConnectLive] is called, tracks turns, tool calls,
// interruptions, and aggregated token usage across events, and records duration
// and token metrics when the transport closes or terminates with an error.
func TelemetryMiddleware(provider Provider) Middleware {
	return func(next Connector) Connector {
		return func(ctx context.Context, req *ConnectRequest) (Transport, error) {
			opName := telemetry.OpGenerateContent
			var rawName string
			if provider != nil {
				rawName = provider.Name()
			}
			providerName := getProviderName(rawName)

			var modelName string
			if req != nil {
				modelName = req.Model
			}

			spanName := "live"
			if modelName != "" {
				spanName = fmt.Sprintf("live %s", modelName)
			}
			ctx, span := telemetry.Start(ctx, spanName, trace.WithSpanKind(trace.SpanKindClient))

			attrs := []attribute.KeyValue{
				telemetry.WithOperation(opName),
				telemetry.WithProvider(string(providerName)),
				telemetry.WithModel(modelName),
				telemetry.WithStream(true),
			}
			if req != nil {
				if req.Config.Voice != "" {
					attrs = append(attrs, attribute.String("live.voice", req.Config.Voice))
				}
				if len(req.Config.Modalities) > 0 {
					mods := make([]string, len(req.Config.Modalities))
					for i, mod := range req.Config.Modalities {
						mods[i] = string(mod)
					}
					attrs = append(attrs, attribute.StringSlice("live.modalities", mods))
				}
				if mime := req.Config.InputFormat.MIMEType(); mime != "" {
					attrs = append(attrs, attribute.String("live.input_format", mime))
				}
				if mime := req.Config.OutputFormat.MIMEType(); mime != "" {
					attrs = append(attrs, attribute.String("live.output_format", mime))
				}
				if req.Config.TurnDetection != nil && req.Config.TurnDetection.Mode != "" {
					attrs = append(attrs, attribute.String("live.turn_detection.mode", req.Config.TurnDetection.Mode))
				}
			}

			if threadID, ok := ctx.Value(telemetry.KeyLoomThreadID).(string); ok {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			} else if threadID := span.SpanContext().TraceID().String(); threadID != "" {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			}

			span.SetAttributes(attrs...)

			if telemetry.ShouldRecordContent(ctx) && req != nil {
				if req.Input.Instructions != "" {
					telemetry.RecordContent(ctx, span, telemetry.KeyContentSystemPrompt, []byte(req.Input.Instructions))
				}
				if len(req.Input.Tools) > 0 {
					if defs, err := json.Marshal(req.Input.Tools); err == nil {
						span.SetAttributes(telemetry.KeyContentToolDefs.String(string(defs)))
					}
				}
			}

			startTime := time.Now()
			transport, err := next(ctx, req)
			if err != nil {
				span.RecordError(err)
				span.SetStatus(codes.Error, err.Error())
				span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
				telemetry.RecordDuration(ctx, time.Since(startTime), opName, providerName, telemetry.WithModel(modelName))
				span.End()
				return nil, err
			}

			return &telemetryTransport{
				inner:        transport,
				ctx:          ctx,
				span:         span,
				opName:       opName,
				providerName: providerName,
				model:        modelName,
				startTime:    startTime,
			}, nil
		}
	}
}

type telemetryTransport struct {
	inner        Transport
	ctx          context.Context
	span         telemetry.Span
	opName       genaiconv.OperationNameAttr
	providerName genaiconv.ProviderNameAttr
	model        string
	startTime    time.Time

	mu             sync.Mutex
	sessionID      string
	turns          int64
	toolCalls      int64
	interrupts     int64
	turnTokens     message.TokenMetrics
	hasTurnMetrics bool
	totalTokens    message.TokenMetrics
	hasMetrics     bool
	firstChunk     bool
	lastChunkTime  time.Time

	finishOnce sync.Once
}

func (t *telemetryTransport) Send(ctx context.Context, msgs ...message.Message) error {
	err := t.inner.Send(ctx, msgs...)
	if err != nil {
		t.recordError(err)
	}
	return err
}

func (t *telemetryTransport) Commit(ctx context.Context) error {
	err := t.inner.Commit(ctx)
	if err != nil {
		t.recordError(err)
	}
	return err
}

func (t *telemetryTransport) Interrupt(ctx context.Context) error {
	err := t.inner.Interrupt(ctx)
	if err != nil {
		t.recordError(err)
	}
	return err
}

func (t *telemetryTransport) Events() iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		var lastErr error
		defer func() {
			if lastErr != nil {
				t.finish()
			}
		}()

		for ev, err := range t.inner.Events() {
			if err != nil {
				lastErr = err
				t.recordError(err)
				if !yield(ev, err) {
					return
				}
				continue
			}

			lastErr = nil
			t.observeEvent(ev)
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (t *telemetryTransport) Close() error {
	err := t.inner.Close()
	if err != nil {
		t.recordError(err)
	}
	t.finish()
	return err
}

func (t *telemetryTransport) observeEvent(ev Event) {
	if ev == nil {
		return
	}

	now := time.Now()
	var recordFirst bool
	var firstElapsed time.Duration
	var recordPerChunk bool
	var chunkElapsed time.Duration

	t.mu.Lock()
	switch e := ev.(type) {
	case *ReadyEvent:
		if e.SessionID != "" {
			t.sessionID = e.SessionID
		}
	case *ChunkEvent:
		if !t.firstChunk {
			t.firstChunk = true
			recordFirst = true
			firstElapsed = now.Sub(t.startTime)
		} else {
			recordPerChunk = true
			chunkElapsed = now.Sub(t.lastChunkTime)
		}
		t.lastChunkTime = now

		for _, blk := range e.Chunk.Content {
			if _, ok := blk.(*message.ToolCall); ok {
				t.toolCalls++
			}
		}
		if e.Chunk.Metrics != nil {
			t.turnTokens = *e.Chunk.Metrics
			t.hasTurnMetrics = true
		}
	case *TurnCompleteEvent:
		t.turns++
		if e.Metrics != nil {
			t.turnTokens = *e.Metrics
			t.hasTurnMetrics = true
		}
		if t.hasTurnMetrics {
			t.totalTokens = t.totalTokens.Add(t.turnTokens)
			t.hasMetrics = true
			t.turnTokens = message.TokenMetrics{}
			t.hasTurnMetrics = false
		}
	case *InterruptedEvent:
		t.interrupts++
		if t.hasTurnMetrics {
			t.totalTokens = t.totalTokens.Add(t.turnTokens)
			t.hasMetrics = true
			t.turnTokens = message.TokenMetrics{}
			t.hasTurnMetrics = false
		}
	}
	t.mu.Unlock()

	if recordFirst {
		telemetry.RecordTimeToFirstChunk(t.ctx, firstElapsed, t.opName, t.providerName, telemetry.WithModel(t.model))
		t.span.SetAttributes(telemetry.KeyGenAIResponseTimeToFirst.Float64(firstElapsed.Seconds()))
	} else if recordPerChunk {
		telemetry.RecordTimePerOutputChunk(t.ctx, chunkElapsed, t.opName, t.providerName, telemetry.WithModel(t.model))
	}
}

func (t *telemetryTransport) recordError(err error) {
	if err == nil {
		return
	}
	t.span.RecordError(err)
	t.span.SetStatus(codes.Error, err.Error())
	t.span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
}

func (t *telemetryTransport) finish() {
	t.finishOnce.Do(func() {
		t.mu.Lock()
		if t.hasTurnMetrics {
			t.totalTokens = t.totalTokens.Add(t.turnTokens)
			t.hasMetrics = true
			t.turnTokens = message.TokenMetrics{}
			t.hasTurnMetrics = false
		}
		sessionID := t.sessionID
		turns := t.turns
		toolCalls := t.toolCalls
		interrupts := t.interrupts
		totalTokens := t.totalTokens
		hasMetrics := t.hasMetrics
		t.mu.Unlock()

		duration := time.Since(t.startTime)
		finalAttrs := []attribute.KeyValue{
			telemetry.WithModel(t.model),
		}
		if sessionID != "" {
			t.span.SetAttributes(telemetry.WithResponseID(sessionID))
		}
		t.span.SetAttributes(
			attribute.Int64("live.turns", turns),
			attribute.Int64("live.tool_calls", toolCalls),
			attribute.Int64("live.interrupts", interrupts),
		)

		telemetry.RecordDuration(t.ctx, duration, t.opName, t.providerName, finalAttrs...)
		if hasMetrics && (totalTokens.TotalTokens > 0 || totalTokens.Tokens.Input > 0 || totalTokens.Tokens.Output > 0) {
			if totalTokens.Tokens.Input > 0 {
				telemetry.RecordTokenUsage(t.ctx, int64(totalTokens.Tokens.Input), t.opName, t.providerName, telemetry.TokenTypeInput, finalAttrs...)
				t.span.SetAttributes(telemetry.WithInputTokens(totalTokens.Tokens.Input))
			}
			if totalTokens.Tokens.Output > 0 {
				telemetry.RecordTokenUsage(t.ctx, int64(totalTokens.Tokens.Output), t.opName, t.providerName, telemetry.TokenTypeOutput, finalAttrs...)
				t.span.SetAttributes(telemetry.WithOutputTokens(totalTokens.Tokens.Output))
			}
			if totalTokens.Tokens.Reasoning > 0 {
				t.span.SetAttributes(telemetry.WithReasoningTokens(totalTokens.Tokens.Reasoning))
			}
			if totalTokens.Tokens.CacheRead > 0 {
				t.span.SetAttributes(telemetry.WithCacheReadTokens(totalTokens.Tokens.CacheRead))
			}
			if totalTokens.Tokens.CacheWrite > 0 {
				t.span.SetAttributes(telemetry.WithCacheWriteTokens(totalTokens.Tokens.CacheWrite))
			}
		}

		t.span.End()
	})
}

func getProviderName(name string) genaiconv.ProviderNameAttr {
	switch name {
	case "openai":
		return telemetry.ProviderOpenAI
	case "anthropic":
		return telemetry.ProviderAnthropic
	case "google-genai", "google", "genai", "gemini":
		return telemetry.ProviderGCPGemini
	default:
		return genaiconv.ProviderNameAttr(name)
	}
}
