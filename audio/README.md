# audio

The `audio` package provides a unified, stream-first **Text-to-Speech (TTS)** and **Speech-to-Text (STT)** abstraction across dedicated audio backends and audio-capable LLMs in Go.

---

## Core Abstractions

| Type | Description |
|---|---|
| `SpeechProvider` | Interface for concrete TTS backends implementing `SynthesizeSpeech(ctx, *SpeechRequest) (SpeechStream, error)`. |
| `SpeechModel` | High-level wrapper around a `SpeechProvider` and model identifier with immutable configuration (`WithOutput`, `WithExtension`, `WithProfile`, `WithMiddleware`), cost estimation, `Stream`, `Invoke`, and `AsTool`. |
| `SpeechRequest` / `Text` | Provider-agnostic TTS request carrying `Model`, `Input` (`SpeechInput`), `Output` (`SpeechOutputConfig`), and `Extensions` (plus `audio.Text(text)` helper). |
| `SpeechResponse` | Aggregated TTS result containing `Data`, `MIMEType`, `*message.TokenMetrics`, `Metadata`, and `Block()` (`*message.AudioBlock`). |
| `TranscriptionProvider` | Interface for concrete STT backends implementing `TranscribeAudio(ctx, *TranscriptionRequest) (TranscriptionStream, error)`. |
| `TranscriptionModel` | High-level wrapper around a `TranscriptionProvider` and model identifier with immutable configuration (`WithTranscriptionConfig`, `WithExtension`, `WithProfile`, `WithMiddleware`), cost estimation, `Stream`, `Invoke`, and `AsTool`. |
| `TranscriptionRequest` / `Clip` / `ClipURL` | Provider-agnostic STT request carrying `Model`, `Input` (`TranscriptionInput`), `Config` (`TranscriptionConfig`), and `Extensions` (plus `audio.Clip(data, mime)` and `audio.ClipURL(url, mime)` helpers). |
| `TranscriptionResponse` | Aggregated STT result containing `Text`, `Language`, `Duration`, `[]Segment`, `[]Word`, `*message.TokenMetrics`, and `Metadata`. |
| `SpeechFromLLM` / `TranscriptionFromLLM` | Adapts any audio-capable `*llm.Model` into a `*SpeechModel` or `*TranscriptionModel` while preserving its `profile.Profile`. |
| `AsTool` | Exposes `*SpeechModel` (`synthesize_speech`) or `*TranscriptionModel` (`transcribe_audio`) as a callable `*tool.Tool`. |

---

## Code Examples

### Streaming & Blocking Speech Synthesis (TTS)

```go
tts, err := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
    Output: audio.SpeechOutputConfig{
        Voice:  "alloy",
        Format: "mp3",
    },
})
if err != nil {
    log.Fatal(err)
}

// Stream audio chunks as they arrive
stream, err := tts.Stream(ctx, audio.Text("Hello from Loom!"))
if err != nil {
    log.Fatal(err)
}
for chunk, err := range stream {
    if err != nil {
        log.Fatal(err)
    }
    _, _ = outFile.Write(chunk.Data)
}

// Or block and collect a complete SpeechResponse
resp, err := tts.Invoke(ctx, audio.Text("Hello from Loom!"))
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("hello.mp3", resp.Data, 0o644)
```

### Streaming & Blocking Transcription (STT)

```go
stt, err := audio.NewTranscriptionModel(provider, "gpt-4o-transcribe", &audio.TranscriptionModelConfig{
    Config: audio.TranscriptionConfig{
        Timestamps: []audio.TimestampGranularity{audio.TimestampWord},
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := stt.Invoke(ctx, audio.Clip(wavBytes, "audio/wav"))
if err != nil {
    log.Fatal(err)
}
fmt.Println(resp.Text)
```

### Adapting an Audio-Capable LLM

```go
llmModel, err := llm.NewModel(genaiProvider, "gemini-2.5-flash-preview-tts", nil)
if err != nil {
    log.Fatal(err)
}

speechModel, err := audio.SpeechFromLLM(llmModel)
if err != nil {
    log.Fatal(err)
}

resp, err := speechModel.Invoke(ctx, audio.Text("Welcome aboard."))
```

### Exposing as Agent Tools

```go
ttsTool, err := speechModel.AsTool()
if err != nil {
    log.Fatal(err)
}

sttTool, err := transcriptionModel.AsTool()
if err != nil {
    log.Fatal(err)
}

agentModel := chatModel.BindTools(ttsTool, sttTool)
```

---

## Observability & Stream Events

1. **OpenTelemetry**: `SpeechTelemetryMiddleware` and `TranscriptionTelemetryMiddleware` are attached by default by `NewSpeechModel` and `NewTranscriptionModel`. Calls record client spans named `synthesize_speech {model}` or `transcribe_audio {model}` with `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.time_to_first_chunk`, `audio.*` attributes, and duration/TTFC/token metrics. Prompt/input text and transcripts are recorded only when `telemetry.WithContentRecording(ctx)` is enabled.
2. **Token Cost Estimation**: If the provider implements `profile.Provider` (or a profile is attached via `WithProfile`, `SpeechFromLLM`, or `TranscriptionFromLLM`), `Stream` and `Invoke` populate `Metrics.Cost` and `Metrics.TotalCost`.
3. **Stream Events**: When a `stream.Writer` is present in `ctx`, `SpeechModel.Stream` emits real-time `on_audio_speech_chunk` events (cloned `SpeechChunk` values) and `TranscriptionModel.Stream` emits real-time `on_audio_transcription_chunk` events (cloned `TranscriptionChunk` values) for each chunk; `SpeechModel.Invoke` and `TranscriptionModel.Invoke` additionally emit final `on_audio_speech` and `on_audio_transcription` events carrying the assembled response, all with source `audio:{model}`.
