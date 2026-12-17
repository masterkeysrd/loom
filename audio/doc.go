// Package audio provides a unified, stream-first abstraction for text-to-speech
// (TTS) synthesis and speech-to-text (STT) transcription across dedicated audio
// backends and audio-capable LLMs.
//
// A [SpeechModel] wraps a [SpeechProvider] (or adapts an audio-capable
// [*llm.Model] via [SpeechFromLLM]), and a [TranscriptionModel] wraps a
// [TranscriptionProvider] (or adapts an [*llm.Model] via [TranscriptionFromLLM]),
// supporting:
//   - Stream-first synthesis and transcription via iter.Seq2 iterators ([SpeechStream], [TranscriptionStream])
//   - Blocking aggregation via [SpeechModel.Invoke] and [TranscriptionModel.Invoke]
//   - Portable speech output ([SpeechOutputConfig]) and transcription ([TranscriptionConfig]) options
//   - Provider-specific extensions ([Extension])
//   - Agent tool exposure via [SpeechModel.AsTool] and [TranscriptionModel.AsTool]
//   - Composable middleware for OpenTelemetry tracing, metrics, and cost estimation
package audio
