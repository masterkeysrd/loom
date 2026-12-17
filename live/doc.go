// Package live provides a unified abstraction for full-duplex bidirectional
// voice and multimodal sessions across real-time backends such as Gemini Live
// and the OpenAI Realtime API.
//
// A [Model] wraps a [Provider] and manages connection setup via [Model.Connect],
// returning a concrete [*Session] over a [Transport] that supports:
//   - Concurrent full-duplex input ([Session.Send], [Session.Commit], [Session.Interrupt])
//     and streaming output ([Session.Events])
//   - Portable audio format ([AudioFormat]), modality, voice, transcription, and
//     turn-detection ([TurnDetection]) configuration
//   - Provider-specific extensions ([Extension])
//   - Optional automatic execution of bound [*tool.Tool] calls with immediate
//     cancellation on [*ToolCancelEvent] and [*InterruptedEvent] ([Model.WithAutoTools])
//   - Optional local conversation history capture ([Model.WithHistory], [Session.History])
//   - Transparent [stream.Writer] forwarding, profile cost estimation, and
//     OpenTelemetry instrumentation via [TelemetryMiddleware]
package live
