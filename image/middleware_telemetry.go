package image

import (
	"context"
	"fmt"
	"time"

	"github.com/masterkeysrd/loom/telemetry"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/semconv/v1.41.0/genaiconv"
	"go.opentelemetry.io/otel/trace"
)

// TelemetryMiddleware returns a [Middleware] that instruments image generation
// using the loom/telemetry facade. It records standard GenAI spans and metrics.
func TelemetryMiddleware(provider Provider) Middleware {
	return func(next Generator) Generator {
		return func(ctx context.Context, req *Request) (*Response, error) {
			opName := telemetry.OpGenerateContent
			providerName := getProviderName(provider.Name())

			// Span name MUST be "generate_images {model}"
			spanName := fmt.Sprintf("generate_images %s", req.Model)
			ctx, span := telemetry.Start(ctx, spanName, trace.WithSpanKind(trace.SpanKindClient))

			// Base attributes
			attrs := []attribute.KeyValue{
				telemetry.WithOperation(opName),
				telemetry.WithProvider(string(providerName)),
				telemetry.WithModel(req.Model),
				attribute.Int("image.input_image_count", len(req.Input.Images)),
				attribute.Bool("image.has_mask", req.Input.Mask != nil),
			}
			if req.Output.Count > 0 {
				attrs = append(attrs, attribute.Int("image.count", req.Output.Count))
			}
			if req.Output.Size != "" {
				attrs = append(attrs, attribute.String("image.size", req.Output.Size))
			}
			if req.Output.AspectRatio != "" {
				attrs = append(attrs, attribute.String("image.aspect_ratio", req.Output.AspectRatio))
			}
			if req.Output.Quality != "" {
				attrs = append(attrs, attribute.String("image.quality", req.Output.Quality))
			}
			if req.Output.Format != "" {
				attrs = append(attrs, attribute.String("image.format", req.Output.Format))
			}

			// Map conversation ID from loom thread ID if available
			if threadID, ok := ctx.Value(telemetry.KeyLoomThreadID).(string); ok {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			} else if threadID := span.SpanContext().TraceID().String(); threadID != "" {
				attrs = append(attrs, telemetry.WithConversationID(threadID))
			}

			span.SetAttributes(attrs...)

			// Record prompt content only if opt-in
			if telemetry.ShouldRecordContent(ctx) {
				if req.Input.Prompt != "" {
					telemetry.RecordContent(ctx, span, attribute.Key("image.prompt"), []byte(req.Input.Prompt))
				}
				if req.Input.NegativePrompt != "" {
					telemetry.RecordContent(ctx, span, attribute.Key("image.negative_prompt"), []byte(req.Input.NegativePrompt))
				}
			}

			startTime := time.Now()
			resp, err := next(ctx, req)
			duration := time.Since(startTime)

			if err != nil {
				span.RecordError(err)
				span.SetStatus(codes.Error, err.Error())
				span.SetAttributes(telemetry.WithErrorType(fmt.Sprintf("%T", err)))
				span.End()
				return nil, err
			}

			// Final attributes
			finalAttrs := []attribute.KeyValue{
				telemetry.WithModel(req.Model),
			}
			if resp != nil {
				span.SetAttributes(attribute.Int("image.output_count", len(resp.Images)))
				if resp.Model != "" {
					finalAttrs = append(finalAttrs, telemetry.WithResponseModel(resp.Model))
					span.SetAttributes(telemetry.WithResponseModel(resp.Model))
				}
			}

			// Record final metrics
			telemetry.RecordDuration(ctx, duration, opName, providerName, finalAttrs...)
			if resp != nil && resp.Metrics != nil && (resp.Metrics.TotalTokens > 0 || resp.Metrics.Tokens.Input > 0 || resp.Metrics.Tokens.Output > 0) {
				if resp.Metrics.Tokens.Input > 0 {
					telemetry.RecordTokenUsage(ctx, int64(resp.Metrics.Tokens.Input), opName, providerName, telemetry.TokenTypeInput, finalAttrs...)
					span.SetAttributes(telemetry.WithInputTokens(resp.Metrics.Tokens.Input))
				}
				if resp.Metrics.Tokens.Output > 0 {
					telemetry.RecordTokenUsage(ctx, int64(resp.Metrics.Tokens.Output), opName, providerName, telemetry.TokenTypeOutput, finalAttrs...)
					span.SetAttributes(telemetry.WithOutputTokens(resp.Metrics.Tokens.Output))
				}
			}

			span.End()
			return resp, nil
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
