---
title: "Audio synthesis and transcription"
---

The `audio` package provides a unified, stream-first **Text-to-Speech (TTS)** (`SpeechModel`) and **Speech-to-Text (STT)** (`TranscriptionModel`) API across dedicated audio endpoints and audio-capable LLMs in Go. Built on `iter.Seq2` streams, it supports low-latency audio playback, timestamped and diarized transcription, and zero-boilerplate agent tools.

## Quickstart: Stream-First Speech Synthesis

```go
tts, err := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
    Output: audio.SpeechOutputConfig{Voice: "alloy", Format: "mp3"},
})
if err != nil {
    log.Fatal(err)
}

// 1. Stream chunks as audio bytes arrive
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

// 2. Or block with Invoke for the assembled SpeechResponse
resp, err := tts.Invoke(ctx, &audio.SpeechRequest{
    Input: audio.SpeechInput{
        Text:         "All systems nominal.",
        Instructions: "Speak calmly and clearly.",
    },
})
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("assembled.mp3", resp.Data, 0o644)
audioBlock := resp.Block() // defensive *message.AudioBlock copy
```

---

## Speech-to-Text (`TranscriptionModel`)

`TranscriptionModel` streams incremental `TranscriptionChunk` deltas via `Stream` and consolidates `Text`, `Segments`, `Words`, `Duration`, and `Language` via `Invoke`.

```go
stt, err := audio.NewTranscriptionModel(provider, "gpt-transcribe", &audio.TranscriptionModelConfig{
    Config: audio.TranscriptionConfig{
        Timestamps: []audio.TimestampGranularity{audio.TimestampSegment, audio.TimestampWord},
        Diarize:    true,
    },
})
if err != nil {
    log.Fatal(err)
}

// 1. Stream incremental transcript chunks
stream, err := stt.Stream(ctx, audio.Clip(wav, "audio/wav"))
if err != nil {
    log.Fatal(err)
}
for chunk, err := range stream {
    if err != nil {
        log.Fatal(err)
    }
    fmt.Print(chunk.Text)
}

// 2. Or block with Invoke for timestamps, speakers, and vocabulary hints
resp, err := stt.Invoke(ctx, &audio.TranscriptionRequest{
    Input: audio.TranscriptionInput{
        Audio:    message.AudioBlock{Data: wav, MIMEType: "audio/wav"},
        Prompt:   "Loom, OpenTelemetry, gRPC",
        Language: "es",
    },
    Config: audio.TranscriptionConfig{
        Timestamps: []audio.TimestampGranularity{audio.TimestampSegment, audio.TimestampWord},
        Diarize:    true,
    },
})
for _, seg := range resp.Segments {
    fmt.Printf("[%s -> %s] %s: %s\n", seg.Start, seg.End, seg.Speaker, seg.Text)
}
```

Use `audio.ClipURL("https://example.com/audio.mp3", "audio/mpeg")` for remote URLs on backends that support them (OpenAI requires inline bytes via `audio.Clip`). Set `Config.Translate: true` on backends that support translation, such as [`audio.TranscriptionFromLLM`](#bridging-conversational-models-speechfromllm--transcriptionfromllm).

---

## Provider Extensions (`loomopenai`)

Attach OpenAI-specific parameters via `WithExtension` or `Extensions` using `loomopenai.SpeechOptions` (`/v1/audio/speech`) and `loomopenai.TranscriptionOptions` (`/v1/audio/transcriptions`). See the [OpenAI Provider guide](./providers/openai.md) for authentication, formats, and model profiles.

```go
provider, err := loomopenai.NewDefaultProvider()

// TTS: custom VoiceID and SSE streaming with token usage metrics
tts, _ := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
    Output: audio.SpeechOutputConfig{Voice: "alloy", Format: "mp3"},
})
tts = tts.WithExtension(loomopenai.SpeechOptions{
    VoiceID:      "voice_123", // overrides Output.Voice with a custom voice ID
    StreamFormat: "sse",       // "audio" (default raw bytes) or "sse" (emits Metrics)
})

// STT: vocabulary hints, language filters, VAD chunking, and response formats
stt, _ := audio.NewTranscriptionModel(provider, "gpt-transcribe", nil)
stt = stt.WithExtension(loomopenai.TranscriptionOptions{
    Keywords:         []string{"Loom", "OpenTelemetry", "gRPC"},
    Languages:        []string{"en", "es"},
    ChunkingStrategy: "auto", // "auto" or "server_vad"
})

req := audio.Clip(wav, "audio/wav")
req.Extensions = map[string]audio.Extension{
    loomopenai.TranscriptionExtensionID: loomopenai.TranscriptionOptions{
        ResponseFormat: "verbose_json", // or "diarized_json", "text", "srt", "vtt"
    },
}
resp, err := stt.Invoke(ctx, req)
```

> **Note:** OpenAI's `/v1/audio/translations` endpoint is deprecated, so setting `TranscriptionConfig.Translate: true` on `loomopenai.Provider` returns an error. Use `audio.TranscriptionFromLLM` with an audio-capable LLM to translate speech into English.

---

## Bridging Conversational Models (`SpeechFromLLM` & `TranscriptionFromLLM`)

Wrap audio-capable `*llm.Model` instances (such as Gemini TTS, Lyria 3, or Gemini STT) behind `*audio.SpeechModel` and `*audio.TranscriptionModel` using `audio.SpeechFromLLM` and `audio.TranscriptionFromLLM` (or `NewSpeechLLMProvider` / `NewTranscriptionLLMProvider`). See the [Google Gemini Provider guide](./providers/google.md) for setup and `AudioGeneration` options.

```go
genaiProvider, err := loomgenai.NewDefaultProvider(ctx)

// 1. Speech synthesis with Gemini TTS
ttsLLM, _ := llm.NewModel(genaiProvider, "gemini-3.1-flash-tts-preview", nil)
tts, _ := audio.SpeechFromLLM(ttsLLM, &audio.SpeechModelConfig{
    Extensions: map[string]audio.Extension{
        loomgenai.AudioGenerationExtensionID: loomgenai.AudioGeneration{
            Voice: "Kore", LanguageCode: "en-US",
        },
    },
})
speechResp, err := tts.Invoke(ctx, audio.Text("Welcome to Loom's audio pipeline."))

// 2. Music generation with Lyria 3
lyriaLLM, _ := llm.NewModel(genaiProvider, "lyria-3-clip-preview", nil)
lyria, _ := audio.SpeechFromLLM(lyriaLLM, &audio.SpeechModelConfig{
    Extensions: map[string]audio.Extension{
        loomgenai.AudioGenerationExtensionID: loomgenai.AudioGeneration{},
    },
})
trackResp, err := lyria.Invoke(ctx, audio.Text("Upbeat synthwave track with warm analog pads."))

// 3. Transcription or translation (Config.Translate: true) with Gemini
sttLLM, _ := llm.NewModel(genaiProvider, "gemini-3.5-flash-lite", nil)
stt, _ := audio.TranscriptionFromLLM(sttLLM)
transcript, err := stt.Invoke(ctx, audio.Clip(wav, "audio/wav"))
```

Both adapters preserve the wrapped model's name and `profile.Profile`, forward `llm.Extension` entries, and stream results cleanly (`SpeechFromLLM` skips interim thought audio where `Extras["thought"] == true`).

---

## Using as Agent Tools (`AsTool`)

Export any `*SpeechModel` or `*TranscriptionModel` as a schema-validated `*tool.Tool` via `AsTool` (defaults: `"synthesize_speech"` and `"transcribe_audio"`):

```go
ttsTool, err := tts.AsTool()
sttTool, err := stt.AsTool(audio.ToolConfig{
    Name:        "transcribe_recording",
    Title:       "Transcribe Recording",
    Description: "Transcribes an audio URL or base64 audio clip into text.",
    ToolOptions: []tool.Option{tool.WithAnnotation(tool.Annotation{IsReadOnly: true})},
})

agentModel := chatModel.BindTools(ttsTool, sttTool)
container := tool.NewContainer(ttsTool, sttTool)
```

`SpeechToolOutput` implements `tool.ContentProvider` (returning the synthesized `*message.AudioBlock`), and `TranscriptionToolOutput` implements `tool.TextContentProvider` (returning the transcript alongside structured segments/words). See [Tools and streaming](./tools.md).

---

## Middleware, Graph Streaming & Telemetry

- **Middleware (`WithMiddleware`) & Cost Estimation**: `SpeechMiddleware` (`func(SpeechStreamer) SpeechStreamer`) and `TranscriptionMiddleware` (`func(TranscriptionStreamer) TranscriptionStreamer`) execute outermost-first. `Stream` merges model defaults underneath the request without mutating it, and automatically resolves `profile.Profile` (overridable via `WithProfile`) to populate `Metrics.Cost`, `Metrics.TotalCost`, `Metrics.CostTier`, and `Metrics.Priced`.
- **Graph Streaming Events**: When a `stream.Writer` is attached to `ctx`, `Stream` emits cloned `on_audio_speech_chunk` / `on_audio_transcription_chunk` events per chunk, and `Invoke` emits a final `on_audio_speech` / `on_audio_transcription` event carrying the assembled response (all tagged with source `audio:{model}`).
- **OpenTelemetry**: `NewSpeechModel` and `NewTranscriptionModel` attach `SpeechTelemetryMiddleware` and `TranscriptionTelemetryMiddleware` by default, recording `SpanKindClient` spans (`synthesize_speech {model}`, `transcribe_audio {model}`) with `gen_ai.response.time_to_first_chunk` (TTFC), duration/TTFC/token histograms, and `audio.*` attributes. Prompt/transcript attributes require opt-in via `telemetry.WithContentRecording(ctx)`. See [Observability](./observability.md).

---

## Compact Reference

### When to use `audio` vs. conversational `llm`

| Dimension | Dedicated `audio` Package | Conversational `llm` Package |
|---|---|---|
| **Primary Task** | Stream-first TTS and STT (timestamps, diarization, translation) | Multi-turn spoken or music dialogue mixed with text and tools |
| **Target Models** | Dedicated endpoints (`gpt-4o-mini-tts`, `gpt-transcribe`) or adapted LLMs (`SpeechFromLLM` / `TranscriptionFromLLM`) | Native multimodal LLMs (`gemini-3.1-flash-tts-preview`, `lyria-3-clip-preview`, `gpt-audio`) |
| **Input / Output** | `SpeechRequest` / `TranscriptionRequest` -> `SpeechStream` / `TranscriptionStream` & `Response` | `[]message.Message` -> `message.Assistant` (`AudioBlock.ID` replay) |
| **Agent Tools** | Built-in `(*SpeechModel).AsTool()` / `(*TranscriptionModel).AsTool()` | Manual tool wrapper required |

Use `audio` for uniform, stream-first synthesis and transcription; use `llm` directly (see [Conversations and messages](./conversations.md)) for multi-turn audio dialogue, `AudioBlock.ID` replay, or Gemini thought signatures across turns.

### Core Types

- **TTS**: `SpeechProvider` (`SynthesizeSpeech`), `SpeechModel` (`NewSpeechModel`, `Stream`, `Invoke`, `WithConfig`/`WithOutput`/`WithExtension`/`WithProfile`/`WithMiddleware`), `SpeechRequest` (`audio.Text`), `SpeechInput` (`Text`, `Instructions`), `SpeechOutputConfig` (`Voice`, `Format`, `Speed`, `Language`, `SampleRate`), `SpeechChunk`, `SpeechResponse` (`Data`, `MIMEType`, `Block()`, `Metrics`, `Metadata`).
- **STT**: `TranscriptionProvider` (`TranscribeAudio`), `TranscriptionModel` (`NewTranscriptionModel`, `Stream`, `Invoke`, `WithConfig`/`WithTranscriptionConfig`/`WithExtension`/`WithProfile`/`WithMiddleware`), `TranscriptionRequest` (`audio.Clip`, `audio.ClipURL`), `TranscriptionInput` (`Audio`, `Prompt`, `Language`), `TranscriptionConfig` (`Timestamps`, `Diarize`, `Translate`), `TranscriptionChunk`, `TranscriptionResponse` (`Text`, `Language`, `Duration`, `Segments`, `Words`, `Metrics`, `Metadata`).
- **Extensions**: All provider options implement `audio.Extension` (`ExtensionID() string`).
