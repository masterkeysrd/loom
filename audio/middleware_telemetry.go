package audio

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/telemetry"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/semconv/v1.41.0/genaiconv"
	"go.opentelemetry.io/otel/trace"
)

// SpeechTelemetryMiddleware returns a [SpeechMiddleware] that instruments speech
// synthesis using the loom/telemetry facade. It records standard GenAI spans,
// time-to-first-chunk, duration, and token usage metrics.
func SpeechTelemetryMiddleware(provider SpeechProvider) SpeechMiddleware {
	return func(next SpeechStreamer) SpeechStreamer {
		return func(ctx context.Context, req *SpeechRequest) (SpeechStream, error) {
			opName := telemetry.OpGenerateContent
			var rawName string
			if provider != nil {
				rawName = provider.Name()
			}
			providerName := getProviderName(rawName)

			spanName := fmt.Sprintf("synthesize_speech %s", req.Model)
			ctx, span := telemetry.Start(ctx, spanName, trace.WithSpanKind(trace.SpanKindClient))

			attrs := []attribute.KeyValue{
				telemetry.WithOperation(opName),
				telemetry.WithProvider(string(providerName)),
				telemetry.WithModel(req.Model),
				telemetry.WithStream(true),
			}
			if req.Output.Voice != "" {
				attrs = append(attrs, attribute.String("audio.voice", req.Output.Voice))
			}
			if req.Output.Format != "" {
				attrs = append(attrs, attribute.String("audio.format", req.Output.Format))
			}
			if req.Output.Language != "" {
				attrs = append(attrs, attribute.String("audio.language", req.Output.Language))
			}
			if req.Output.SampleRate > 0 {
				attrs = append(attrs, attribute.Int("audio.sample_rate", req.Output.SampleRate))
			}
			if req.Output.Speed != nil {
				attrs = append(attrs, attribute.Float64("audio.speed", *req.Output.Speed))
			}

			if threadID, ok := ctx.Value(telemetry.KeyLoomThreadID).(string); ok {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			} else if threadID := span.SpanContext().TraceID().String(); threadID != "" {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			}

			span.SetAttributes(attrs...)

			if telemetry.ShouldRecordContent(ctx) {
				if req.Input.Text != "" {
					telemetry.RecordContent(ctx, span, attribute.Key("audio.input_text"), []byte(req.Input.Text))
				}
				if req.Input.Instructions != "" {
					telemetry.RecordContent(ctx, span, attribute.Key("audio.instructions"), []byte(req.Input.Instructions))
				}
			}

			startTime := time.Now()
			audioStream, err := next(ctx, req)
			if err != nil {
				span.RecordError(err)
				span.SetStatus(codes.Error, err.Error())
				span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
				span.End()
				return nil, err
			}

			return func(yield func(SpeechChunk, error) bool) {
				var firstChunkReceived bool
				var lastChunkTime time.Time
				var outputBytes int64
				var totalTokens message.TokenMetrics
				var hasMetrics bool

				defer func() {
					duration := time.Since(startTime)
					finalAttrs := []attribute.KeyValue{
						telemetry.WithModel(req.Model),
					}
					span.SetAttributes(attribute.Int64("audio.output_bytes", outputBytes))

					telemetry.RecordDuration(ctx, duration, opName, providerName, finalAttrs...)
					if hasMetrics && (totalTokens.TotalTokens > 0 || totalTokens.Tokens.Input > 0 || totalTokens.Tokens.Output > 0) {
						if totalTokens.Tokens.Input > 0 {
							telemetry.RecordTokenUsage(ctx, int64(totalTokens.Tokens.Input), opName, providerName, telemetry.TokenTypeInput, finalAttrs...)
							span.SetAttributes(telemetry.WithInputTokens(totalTokens.Tokens.Input))
						}
						if totalTokens.Tokens.Output > 0 {
							telemetry.RecordTokenUsage(ctx, int64(totalTokens.Tokens.Output), opName, providerName, telemetry.TokenTypeOutput, finalAttrs...)
							span.SetAttributes(telemetry.WithOutputTokens(totalTokens.Tokens.Output))
						}
					}

					span.End()
				}()

				for chunk, err := range audioStream {
					now := time.Now()
					if err != nil {
						span.RecordError(err)
						span.SetStatus(codes.Error, err.Error())
						span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
						if !yield(chunk, err) {
							return
						}
						continue
					}

					if !firstChunkReceived {
						firstChunkReceived = true
						elapsed := now.Sub(startTime)
						telemetry.RecordTimeToFirstChunk(ctx, elapsed, opName, providerName, telemetry.WithModel(req.Model))
						span.SetAttributes(telemetry.KeyGenAIResponseTimeToFirst.Float64(elapsed.Seconds()))
					} else {
						telemetry.RecordTimePerOutputChunk(ctx, now.Sub(lastChunkTime), opName, providerName, telemetry.WithModel(req.Model))
					}
					lastChunkTime = now

					outputBytes += int64(len(chunk.Data))

					if chunk.Metrics != nil {
						hasMetrics = true
						totalTokens.TotalTokens = chunk.Metrics.TotalTokens
						totalTokens.Tokens.Input = chunk.Metrics.Tokens.Input
						totalTokens.Tokens.Output = chunk.Metrics.Tokens.Output
						totalTokens.Tokens.CacheRead = chunk.Metrics.Tokens.CacheRead
						totalTokens.Tokens.CacheWrite = chunk.Metrics.Tokens.CacheWrite
						totalTokens.Tokens.Reasoning = chunk.Metrics.Tokens.Reasoning
					}

					if !yield(chunk, err) {
						return
					}
				}
			}, nil
		}
	}
}

// TranscriptionTelemetryMiddleware returns a [TranscriptionMiddleware] that instruments
// audio transcription using the loom/telemetry facade. It records standard GenAI
// spans, time-to-first-chunk, duration, and token usage metrics.
func TranscriptionTelemetryMiddleware(provider TranscriptionProvider) TranscriptionMiddleware {
	return func(next TranscriptionStreamer) TranscriptionStreamer {
		return func(ctx context.Context, req *TranscriptionRequest) (TranscriptionStream, error) {
			opName := telemetry.OpGenerateContent
			var rawName string
			if provider != nil {
				rawName = provider.Name()
			}
			providerName := getProviderName(rawName)

			spanName := fmt.Sprintf("transcribe_audio %s", req.Model)
			ctx, span := telemetry.Start(ctx, spanName, trace.WithSpanKind(trace.SpanKindClient))

			attrs := []attribute.KeyValue{
				telemetry.WithOperation(opName),
				telemetry.WithProvider(string(providerName)),
				telemetry.WithModel(req.Model),
				telemetry.WithStream(true),
				attribute.Int("audio.input_bytes", len(req.Input.Audio.Data)),
				attribute.Bool("audio.translate", req.Config.Translate),
				attribute.Bool("audio.diarize", req.Config.Diarize),
			}
			if req.Input.Language != "" {
				attrs = append(attrs, attribute.String("audio.language", req.Input.Language))
			}
			if req.Input.Audio.MIMEType != "" {
				attrs = append(attrs, attribute.String("audio.mime_type", req.Input.Audio.MIMEType))
			}

			if threadID, ok := ctx.Value(telemetry.KeyLoomThreadID).(string); ok {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			} else if threadID := span.SpanContext().TraceID().String(); threadID != "" {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			}

			span.SetAttributes(attrs...)

			if telemetry.ShouldRecordContent(ctx) {
				if req.Input.Prompt != "" {
					telemetry.RecordContent(ctx, span, attribute.Key("audio.prompt"), []byte(req.Input.Prompt))
				}
			}

			startTime := time.Now()
			txStream, err := next(ctx, req)
			if err != nil {
				span.RecordError(err)
				span.SetStatus(codes.Error, err.Error())
				span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
				span.End()
				return nil, err
			}

			return func(yield func(TranscriptionChunk, error) bool) {
				var firstChunkReceived bool
				var lastChunkTime time.Time
				var detectedLanguage string
				var totalTokens message.TokenMetrics
				var hasMetrics bool
				var transcript strings.Builder

				defer func() {
					duration := time.Since(startTime)
					finalAttrs := []attribute.KeyValue{
						telemetry.WithModel(req.Model),
					}
					if detectedLanguage != "" {
						span.SetAttributes(attribute.String("audio.detected_language", detectedLanguage))
					}
					if telemetry.ShouldRecordContent(ctx) && transcript.Len() > 0 {
						telemetry.RecordContent(ctx, span, attribute.Key("audio.transcript"), []byte(transcript.String()))
					}

					telemetry.RecordDuration(ctx, duration, opName, providerName, finalAttrs...)
					if hasMetrics && (totalTokens.TotalTokens > 0 || totalTokens.Tokens.Input > 0 || totalTokens.Tokens.Output > 0) {
						if totalTokens.Tokens.Input > 0 {
							telemetry.RecordTokenUsage(ctx, int64(totalTokens.Tokens.Input), opName, providerName, telemetry.TokenTypeInput, finalAttrs...)
							span.SetAttributes(telemetry.WithInputTokens(totalTokens.Tokens.Input))
						}
						if totalTokens.Tokens.Output > 0 {
							telemetry.RecordTokenUsage(ctx, int64(totalTokens.Tokens.Output), opName, providerName, telemetry.TokenTypeOutput, finalAttrs...)
							span.SetAttributes(telemetry.WithOutputTokens(totalTokens.Tokens.Output))
						}
					}

					span.End()
				}()

				for chunk, err := range txStream {
					now := time.Now()
					if err != nil {
						span.RecordError(err)
						span.SetStatus(codes.Error, err.Error())
						span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
						if !yield(chunk, err) {
							return
						}
						continue
					}

					if !firstChunkReceived {
						firstChunkReceived = true
						elapsed := now.Sub(startTime)
						telemetry.RecordTimeToFirstChunk(ctx, elapsed, opName, providerName, telemetry.WithModel(req.Model))
						span.SetAttributes(telemetry.KeyGenAIResponseTimeToFirst.Float64(elapsed.Seconds()))
					} else {
						telemetry.RecordTimePerOutputChunk(ctx, now.Sub(lastChunkTime), opName, providerName, telemetry.WithModel(req.Model))
					}
					lastChunkTime = now

					if chunk.Language != "" {
						detectedLanguage = chunk.Language
					}
					if chunk.Text != "" {
						transcript.WriteString(chunk.Text)
					}

					if chunk.Metrics != nil {
						hasMetrics = true
						totalTokens.TotalTokens = chunk.Metrics.TotalTokens
						totalTokens.Tokens.Input = chunk.Metrics.Tokens.Input
						totalTokens.Tokens.Output = chunk.Metrics.Tokens.Output
						totalTokens.Tokens.CacheRead = chunk.Metrics.Tokens.CacheRead
						totalTokens.Tokens.CacheWrite = chunk.Metrics.Tokens.CacheWrite
						totalTokens.Tokens.Reasoning = chunk.Metrics.Tokens.Reasoning
					}

					if !yield(chunk, err) {
						return
					}
				}
			}, nil
		}
	}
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
