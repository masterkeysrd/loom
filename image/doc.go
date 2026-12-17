// Package image provides a unified abstraction for generating and editing
// images across dedicated image generation backends and image-capable LLMs.
//
// An [image.Model] wraps a concrete [Provider] (or adapts an image-capable
// [*llm.Model] via [FromLLM]) and supports:
//   - Text-to-image generation and image-to-image editing with optional masks ([Input])
//   - Portable output configuration for count, dimensions, aspect ratio, quality, and format ([OutputConfig])
//   - Provider-specific extensions ([Extension])
//   - Agent tool exposure via [Model.AsTool]
//   - Composable middleware for OpenTelemetry tracing, metrics, and cost estimation
package image
