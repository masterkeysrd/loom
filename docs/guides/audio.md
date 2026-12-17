---
title: "Audio synthesis and transcription"
---

The `audio` package provides a unified, stream-first **Text-to-Speech (TTS)** (`SpeechModel`) and **Speech-to-Text (STT)** (`TranscriptionModel`) abstraction across dedicated audio backends and audio-capable LLMs in Go.

While conversational models can exchange spoken audio or music inside multi-turn chat transcripts via the `llm` package (see [Conversations and messages](./conversations.md)), dedicated audio pipelines—such as streaming low-latency voice playback, transcribing recordings with word/segment timestamps and speaker diarization, or giving a text-only agent voice and listening tools—benefit from focused streaming contracts built around `iter.Seq2` iterators, portable audio parameters, and raw audio payloads.

---

## 1. Choosing `audio` vs. Conversational `llm`

| Dimension | Dedicated `audio` Package | Conversational `llm` Package |
|---|---|---|
| **Primary Task** | Stream-first TTS synthesis and STT transcription (timestamps, diarization, translation) | Multi-turn spoken or music dialogue interleaved with text and tool calls |
| **Target Models** | Dedicated audio endpoints (`gpt-4o-mini-tts`, `gpt-transcribe`, `whisper-1`) or adapted LLMs via `SpeechFromLLM` / `TranscriptionFromLLM` | Native multimodal audio LLMs (`gemini-3.1-flash-tts-preview`, `lyria-3-clip-preview`, `gpt-audio`) |
| **Input Model** | `audio.SpeechRequest` (`audio.Text(...)`) and `audio.TranscriptionRequest` (`audio.Clip(...)`, `audio.ClipURL(...)`) | `[]message.Message` conversation history |
| **Output Model** | `SpeechStream` / `SpeechResponse` (`Data`, `MIMEType`, `Block()`) and `TranscriptionStream` / `TranscriptionResponse` (`Text`, `Segments`, `Words`, `Duration`, `Language`) | `message.Assistant` (`Content` blocks, `resp.Audio()`, `AudioBlock.ID` replay) |
| **Streaming** | Stream-first `iter.Seq2` chunks (`SpeechChunk`, `TranscriptionChunk`); `Stream` emits `on_audio_speech_chunk` / `on_audio_transcription_chunk` and `Invoke` emits `on_audio_speech` / `on_audio_transcription` events | Coalesced `*message.AudioBlock` chunks via `message.AssistantAggregator` |
| **Agent Tool Use** | Directly exportable via `(*SpeechModel).AsTool()` and `(*TranscriptionModel).AsTool()` | Requires wrapping manually as a tool |

Use `audio` when you want a uniform, stream-first API for speech synthesis or audio transcription. Use `llm` directly when your application relies on multi-turn audio conversations, server-side audio IDs (`AudioBlock.ID`), or Gemini thought signatures across turns.

---

## 2. Core Types

All provider-specific extensions implement `audio.Extension` (`ExtensionID() string`).

### Speech Synthesis (TTS)

- **`SpeechProvider`**: The backend interface implementing `Name() string` and `SynthesizeSpeech(ctx context.Context, req *SpeechRequest) (SpeechStream, error)`, where `SpeechStream` is `iter.Seq2[SpeechChunk, error]`.
- **`SpeechModel`**: High-level immutable wrapper around a `SpeechProvider` and model ID. Constructed with `audio.NewSpeechModel(provider, name, config)` and configured via fluent cloning methods (`WithConfig`, `WithOutput`, `WithExtension`, `WithProfile`, `WithMiddleware`). Execute calls with `Stream(ctx, req)` or `Invoke(ctx, req)`.
- **`SpeechInput`**: Plain Go struct carrying `Text string` and optional speaking style `Instructions string`.
- **`SpeechOutputConfig`**: Portable output controls (`Voice`, `Format`, `Speed`, `Language`, `SampleRate`). Zero values leave provider defaults intact; non-zero fields in `req.Output` merge onto `SpeechModelConfig.Output` during `Stream` and `Invoke` without mutating the caller's request.
- **`SpeechRequest`**: The 4-field provider-agnostic TTS request struct (plus `audio.Text(text string) *SpeechRequest` for simple text-to-speech calls):
  - `Model string` (defaults to `model.Name()` when empty)
  - `Input SpeechInput`
  - `Output SpeechOutputConfig`
  - `Extensions map[string]Extension` (merged on top of `SpeechModelConfig.Extensions`)
- **`SpeechChunk`**: A single streamed audio fragment containing `Data []byte`, `MIMEType string`, `Done bool`, `Metrics *message.TokenMetrics`, and `Metadata map[string]any`.
- **`SpeechResponse`**: Assembled TTS output returned by `Invoke`, carrying `Model`, `Data []byte`, `MIMEType string`, `Metrics *message.TokenMetrics`, and `Metadata map[string]any`:
  - `resp.Block() *message.AudioBlock` returns a `*message.AudioBlock` with a defensive copy of `Data` (or `nil` if `resp` is `nil`).

### Audio Transcription (STT)

- **`TranscriptionProvider`**: The backend interface implementing `Name() string` and `TranscribeAudio(ctx context.Context, req *TranscriptionRequest) (TranscriptionStream, error)`, where `TranscriptionStream` is `iter.Seq2[TranscriptionChunk, error]`.
- **`TranscriptionModel`**: High-level immutable wrapper around a `TranscriptionProvider` and model ID. Constructed with `audio.NewTranscriptionModel(provider, name, config)` and configured via fluent cloning methods (`WithConfig`, `WithTranscriptionConfig`, `WithExtension`, `WithProfile`, `WithMiddleware`). Execute calls with `Stream(ctx, req)` or `Invoke(ctx, req)`.
- **`TranscriptionInput`**: Plain Go struct carrying `Audio message.AudioBlock`, an optional guiding `Prompt string`, and an optional source `Language string` hint.
- **`TranscriptionConfig`**: Portable transcription controls:
  - `Timestamps []TimestampGranularity` (`audio.TimestampSegment`, `audio.TimestampWord`)
  - `Diarize bool` (enables speaker identification on segments)
  - `Translate bool` (translates non-English speech into English)
- **`TranscriptionRequest`**: The 4-field provider-agnostic STT request struct, plus `audio.Clip(data []byte, mimeType string) *TranscriptionRequest` (clones `data`) and `audio.ClipURL(url, mimeType string) *TranscriptionRequest`:
  - `Model string` (defaults to `model.Name()` when empty)
  - `Input TranscriptionInput`
  - `Config TranscriptionConfig` (merged on top of `TranscriptionModelConfig.Config`)
  - `Extensions map[string]Extension` (merged on top of `TranscriptionModelConfig.Extensions`)
- **`TranscriptionChunk`**: A single streamed transcription fragment carrying incremental delta `Text string`, `Segments []Segment`, `Words []Word`, `Language string`, `Duration time.Duration`, `Done bool`, `Metrics *message.TokenMetrics`, and `Metadata map[string]any`.
- **`TranscriptionResponse`**: Assembled STT output returned by `Invoke`, carrying `Model`, `Text`, `Language`, `Duration`, `Segments []Segment` (`ID`, `Start`, `End`, `Text`, `Speaker`), `Words []Word` (`Start`, `End`, `Word`), `Metrics`, and `Metadata`.

---

## 3. Speech Synthesis (TTS) — Streaming & Blocking

`SpeechModel` is stream-first: `tts.Stream` yields `SpeechChunk` values as soon as audio bytes arrive for low-latency playback, while `tts.Invoke` drains the stream and returns an assembled `*audio.SpeechResponse`.

### Streaming Playback and Blocking Assembly

```go
package main

import (
    "context"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
)

func synthesize(ctx context.Context, provider audio.SpeechProvider) {
    tts, err := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
        Output: audio.SpeechOutputConfig{
            Voice:  "alloy",
            Format: "mp3",
        },
    })
    if err != nil {
        log.Fatal(err)
    }

    // 1. Stream audio chunks as they arrive for low-latency playback or piping
    stream, err := tts.Stream(ctx, audio.Text("Hello from Loom!"))
    if err != nil {
        log.Fatal(err)
    }

    outFile, err := os.Create("streamed.mp3")
    if err != nil {
        log.Fatal(err)
    }
    defer outFile.Close()

    for chunk, err := range stream {
        if err != nil {
            log.Fatal(err)
        }
        if len(chunk.Data) > 0 {
            if _, err := outFile.Write(chunk.Data); err != nil {
                log.Fatal(err)
            }
        }
    }

    // 2. Or block with Invoke to collect the full SpeechResponse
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

    // Convert directly into a *message.AudioBlock (defensive copy)
    audioBlock := resp.Block()
    _ = audioBlock
}
```

### OpenAI (`/v1/audio/speech`)

When targeting OpenAI's dedicated speech synthesis endpoint (`/v1/audio/speech`) with models such as `gpt-4o-mini-tts` or `tts-1`, configure portable voice, format, and speed via `audio.SpeechOutputConfig`, and attach `loomopenai.SpeechOptions` via `WithExtension` or `SpeechRequest.Extensions` for OpenAI-specific options (`VoiceID` for custom voice IDs instead of built-in `Output.Voice`, and `StreamFormat` for `"audio"` raw bytes or `"sse"` base64 delta events with usage metrics):

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

func synthesizeOpenAI(ctx context.Context) {
    provider, err := loomopenai.NewDefaultProvider()
    if err != nil {
        log.Fatal(err)
    }

    tts, err := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
        Output: audio.SpeechOutputConfig{
            Voice:  "alloy",
            Format: "mp3",
        },
    })
    if err != nil {
        log.Fatal(err)
    }

    // Optional OpenAI-specific speech parameters
    tts = tts.WithExtension(loomopenai.SpeechOptions{
        VoiceID:      "voice_123", // overrides Output.Voice with a custom OpenAI voice ID
        StreamFormat: "sse",       // "audio" (default raw stream) or "sse" (emits token metrics)
    })

    resp, err := tts.Invoke(ctx, &audio.SpeechRequest{
        Input: audio.SpeechInput{
            Text:         "Hello from Loom's OpenAI speech pipeline.",
            Instructions: "Speak warmly and clearly.",
        },
    })
    if err != nil {
        log.Fatal(err)
    }
    _ = os.WriteFile("openai_speech.mp3", resp.Data, 0o644)
    if resp.Metrics != nil {
        fmt.Printf("Tokens: %d\n", resp.Metrics.TotalTokens)
    }
}
```

See the [OpenAI Provider guide](./providers/openai.md) for authentication, formats, and model profiles.

### Google GenAI via `audio.SpeechFromLLM`

To drive Gemini TTS (`gemini-3.1-flash-tts-preview`) or Lyria 3 music generation (`lyria-3-clip-preview`) behind the uniform `*audio.SpeechModel` interface, wrap an `*llm.Model` with `audio.SpeechFromLLM` (or `audio.NewSpeechLLMProvider` if you only need an `audio.SpeechProvider`; see the [Google Gemini Provider guide](./providers/google.md) for setup and `AudioGeneration` details):

```go
import (
    "context"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
    "github.com/masterkeysrd/loom/llm"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()

// Uses GOOGLE_API_KEY or GEMINI_API_KEY from environment
genaiProvider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

// 1. Speech synthesis with Gemini TTS
ttsLLM, err := llm.NewModel(genaiProvider, "gemini-3.1-flash-tts-preview", nil)
if err != nil {
    log.Fatal(err)
}

tts, err := audio.SpeechFromLLM(ttsLLM, &audio.SpeechModelConfig{
    Extensions: map[string]audio.Extension{
        loomgenai.AudioGenerationExtensionID: loomgenai.AudioGeneration{
            Voice:        "Kore",
            LanguageCode: "en-US",
        },
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := tts.Invoke(ctx, &audio.SpeechRequest{
    Input: audio.SpeechInput{
        Text:         "Welcome to Loom's audio pipeline.",
        Instructions: "Speak warmly at a measured pace.",
    },
})
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("gemini_tts.pcm", resp.Data, 0o644)

// 2. Music clip generation with Lyria 3
lyriaLLM, err := llm.NewModel(genaiProvider, "lyria-3-clip-preview", nil)
if err != nil {
    log.Fatal(err)
}

lyria, err := audio.SpeechFromLLM(lyriaLLM, &audio.SpeechModelConfig{
    Extensions: map[string]audio.Extension{
        loomgenai.AudioGenerationExtensionID: loomgenai.AudioGeneration{},
    },
})
if err != nil {
    log.Fatal(err)
}

track, err := lyria.Invoke(ctx, audio.Text("Upbeat synthwave track with warm analog pads."))
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("synthwave.mp3", track.Data, 0o644)
```

`SpeechFromLLM` preserves the underlying model's name and `profile.Profile`, turns `SpeechInput.Instructions` into a system message and `SpeechInput.Text` into a user message, forwards any `llm.Extension` entries (such as `loomgenai.AudioGeneration`) on `SpeechRequest.Extensions`, skips interim thought audio (`Extras["thought"] == true`), and emits each non-thought `*message.AudioBlock` (including nested `ServerToolResult` audio blocks) as a `SpeechChunk`.

---

## 4. Audio Transcription (STT) — Streaming, Timestamps, Diarization & Translation

`TranscriptionModel` provides both `Stream` for incremental transcript deltas and `Invoke` for a consolidated `*audio.TranscriptionResponse` containing `Text`, `Segments`, `Words`, `Duration`, and `Language`.

### Streaming, Timestamps, Diarization & Translation

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
    "github.com/masterkeysrd/loom/message"
)

func transcribe(ctx context.Context, provider audio.TranscriptionProvider) {
    wav, err := os.ReadFile("meeting.wav")
    if err != nil {
        log.Fatal(err)
    }

    stt, err := audio.NewTranscriptionModel(provider, "gpt-transcribe", &audio.TranscriptionModelConfig{
        Config: audio.TranscriptionConfig{
            Timestamps: []audio.TimestampGranularity{
                audio.TimestampSegment,
                audio.TimestampWord,
            },
            Diarize: true,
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
    fmt.Println()

    // 2. Or block with Invoke with vocabulary hints and a source language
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
    if err != nil {
        log.Fatal(err)
    }

    fmt.Printf("Language: %s, Duration: %s\n", resp.Language, resp.Duration)
    fmt.Printf("Transcript: %s\n", resp.Text)
    for _, seg := range resp.Segments {
        fmt.Printf("[%s -> %s] %s: %s\n", seg.Start, seg.End, seg.Speaker, seg.Text)
    }
}
```

Use `audio.ClipURL("https://example.com/audio.mp3", "audio/mpeg")` instead of `audio.Clip` when referencing a remote audio URL supported by the backend (note that OpenAI requires inline bytes via `audio.Clip`). Set `Config.Translate: true` on backends that support translation, such as [`audio.TranscriptionFromLLM`](#google-genai-via-audiotranscriptionfromllm).

### OpenAI (`/v1/audio/transcriptions`)

When targeting OpenAI's dedicated transcription endpoint (`/v1/audio/transcriptions`), prefer the modern `gpt-transcribe` model (or `gpt-4o-transcribe`, `gpt-4o-transcribe-diarize`, `whisper-1`). Configure timestamps and diarization through `audio.TranscriptionConfig`, and pass `loomopenai.TranscriptionOptions` via `WithExtension` or `TranscriptionRequest.Extensions` for OpenAI-specific parameters such as `Keywords`, `Languages`, `ChunkingStrategy` (`"auto"` or `"server_vad"`), and `ResponseFormat`:

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

func transcribeOpenAI(ctx context.Context) {
    provider, err := loomopenai.NewDefaultProvider()
    if err != nil {
        log.Fatal(err)
    }

    stt, err := audio.NewTranscriptionModel(provider, "gpt-transcribe", nil)
    if err != nil {
        log.Fatal(err)
    }

    // Stream incremental transcript deltas with OpenAI-specific hints
    stt = stt.WithExtension(loomopenai.TranscriptionOptions{
        Keywords:         []string{"Loom", "OpenTelemetry", "gRPC"},
        Languages:        []string{"en", "es"},
        ChunkingStrategy: "auto", // "auto" or "server_vad"
    })

    wav, err := os.ReadFile("meeting.wav")
    if err != nil {
        log.Fatal(err)
    }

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
    fmt.Println()

    // Or request a non-streaming response format (e.g. "verbose_json", "diarized_json", "text", "srt", "vtt")
    req := audio.Clip(wav, "audio/wav")
    req.Extensions = map[string]audio.Extension{
        loomopenai.TranscriptionExtensionID: loomopenai.TranscriptionOptions{
            ResponseFormat: "verbose_json",
        },
    }
    resp, err := stt.Invoke(ctx, req)
    if err != nil {
        log.Fatal(err)
    }
    fmt.Printf("Language: %s, Duration: %s\n", resp.Language, resp.Duration)
}
```

> **Note:** OpenAI's `/v1/audio/translations` endpoint is deprecated, so setting `TranscriptionConfig.Translate: true` on `loomopenai.Provider` returns an error. Use `audio.TranscriptionFromLLM` with an audio-capable LLM to translate spoken audio into English. See the [OpenAI Provider guide](./providers/openai.md) for all `TranscriptionOptions` fields and model details.

### Google GenAI via `audio.TranscriptionFromLLM`

To transcribe or translate (`Config.Translate: true`) audio using a multimodal Gemini model such as `gemini-3.5-flash-lite` behind `*audio.TranscriptionModel`, wrap the `*llm.Model` with `audio.TranscriptionFromLLM` (or `audio.NewTranscriptionLLMProvider`; see the [Google Gemini Provider guide](./providers/google.md)):

```go
import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/audio"
    "github.com/masterkeysrd/loom/llm"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()

genaiProvider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

geminiLLM, err := llm.NewModel(genaiProvider, "gemini-3.5-flash-lite", nil)
if err != nil {
    log.Fatal(err)
}

stt, err := audio.TranscriptionFromLLM(geminiLLM)
if err != nil {
    log.Fatal(err)
}

wav, _ := os.ReadFile("interview.wav")
resp, err := stt.Invoke(ctx, audio.Clip(wav, "audio/wav"))
if err != nil {
    log.Fatal(err)
}
fmt.Println(resp.Text)
```

`TranscriptionFromLLM` builds a multimodal `*message.User` containing a verbatim transcription (or English translation when `Config.Translate` is true, incorporating `Input.Language` and `Input.Prompt`) alongside the input `*message.AudioBlock`, forwards any `llm.Extension` entries, and streams `TextBlock` deltas as `TranscriptionChunk` values while preserving the model's `profile.Profile`.

---

## 5. Exposing as Agent Tools (`AsTool`)

Any text or coding agent can synthesize speech or transcribe audio on demand by exposing a `*SpeechModel` or `*TranscriptionModel` as a standard Loom `*tool.Tool` via `AsTool`:

- **`(*SpeechModel).AsTool(cfg ...ToolConfig)`**: Registers a schema-validated tool (default name `"synthesize_speech"`, title `"Speech Synthesizer"`). `SpeechToolInput` accepts `text` (required, non-empty), `instructions`, `voice`, `format`, and `language`. It returns `SpeechToolOutput` (`MIMEType`, `Bytes`, `Metadata`), which implements `tool.ContentProvider` so the synthesized `*message.AudioBlock` is delivered directly inside the tool response message content.
- **`(*TranscriptionModel).AsTool(cfg ...ToolConfig)`**: Registers a schema-validated tool (default name `"transcribe_audio"`, title `"Audio Transcriber"`). `TranscriptionToolInput` accepts `audio_url` or `audio_base64` (at least one required, with base64 validation), `mime_type`, `prompt`, `language`, and `translate`. It returns `TranscriptionToolOutput` (`Text`, `Language`, `DurationSeconds`, `Segments`, `Words`, `Metadata`), which implements `tool.TextContentProvider` so the transcribed text is delivered in the tool message content alongside structured metadata.

```go
import (
    "log"

    "github.com/masterkeysrd/loom/audio"
    "github.com/masterkeysrd/loom/tool"
)

// Default tools: "synthesize_speech" and "transcribe_audio"
ttsTool, err := speechModel.AsTool()
if err != nil {
    log.Fatal(err)
}

sttTool, err := transcriptionModel.AsTool(audio.ToolConfig{
    Name:        "transcribe_recording",
    Title:       "Transcribe Recording",
    Description: "Transcribes an audio URL or base64 audio clip into text.",
    ToolOptions: []tool.Option{
        tool.WithAnnotation(tool.Annotation{IsReadOnly: true}),
    },
})
if err != nil {
    log.Fatal(err)
}

// Bind to an agent model and register in a tool.Container
agentModel := chatModel.BindTools(ttsTool, sttTool)
container := tool.NewContainer(ttsTool, sttTool)
```

See [Tools and streaming](./tools.md) for executing `tool.Container` calls inside agent loops and graph workflows.

---

## 6. Middleware, Profile Cost Estimation & OpenTelemetry

### Middleware Chains (`WithMiddleware`)

Both `SpeechModel` (`SpeechMiddleware = func(SpeechStreamer) SpeechStreamer`) and `TranscriptionModel` (`TranscriptionMiddleware = func(TranscriptionStreamer) TranscriptionStreamer`) support composable middleware. Middleware executes in the order added (the first added middleware is outermost):

```go
loggedTTS := tts.WithMiddleware(func(next audio.SpeechStreamer) audio.SpeechStreamer {
    return func(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
        log.Printf("synthesizing %d chars with %s", len(req.Input.Text), req.Model)
        return next(ctx, req)
    }
})
```

Before invoking the middleware chain, `Stream` merges `SpeechModelConfig` / `TranscriptionModelConfig` defaults underneath the request and defaults an empty `req.Model` to `model.Name()` without mutating the caller's struct.

### Profile Cost Estimation

If the underlying provider implements `profile.Provider` (including models adapted via `SpeechFromLLM` and `TranscriptionFromLLM`), `NewSpeechModel` and `NewTranscriptionModel` automatically resolve the model's `profile.Profile`. You can also attach or override a profile explicitly with `WithProfile(prof)`.

Whenever a streamed `SpeechChunk` or `TranscriptionChunk` carries non-nil `Metrics`, `Stream` (and therefore `Invoke`) calls `profile.Estimate(chunk.Metrics.Tokens)` and populates `Metrics.Cost`, `Metrics.TotalCost`, `Metrics.CostTier`, and `Metrics.Priced`:

```go
resp, err := tts.Invoke(ctx, audio.Text("Checking token cost estimation."))
if err != nil {
    log.Fatal(err)
}

if resp.Metrics != nil && resp.Metrics.Priced {
    fmt.Printf("Tokens: %d, Estimated cost: %s\n", resp.Metrics.TotalTokens, resp.Metrics.TotalCost)
}
```

### OpenTelemetry & Stream Events

`NewSpeechModel` attaches `audio.SpeechTelemetryMiddleware(provider)` and `NewTranscriptionModel` attaches `audio.TranscriptionTelemetryMiddleware(provider)` by default:

- **OpenTelemetry Client Spans**: Records a `SpanKindClient` span named `synthesize_speech {model}` or `transcribe_audio {model}` with:
  - Standard GenAI attributes: `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.conversation.id` (mapped from `telemetry.KeyLoomThreadID` or the active trace ID), `gen_ai.response.time_to_first_chunk` (TTFC in seconds), `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, and `error.type` on failure.
  - Speech attributes: `audio.voice`, `audio.format`, `audio.language`, `audio.sample_rate`, `audio.speed`, and `audio.output_bytes`.
  - Transcription attributes: `audio.input_bytes`, `audio.translate`, `audio.diarize`, `audio.language`, `audio.mime_type`, and `audio.detected_language`.
  - Opt-in content recording: `audio.input_text` and `audio.instructions` (speech), and `audio.prompt` and `audio.transcript` (transcription), are recorded only when `telemetry.WithContentRecording(ctx)` is enabled.
- **OpenTelemetry Metrics**: Emits GenAI operation duration (`telemetry.RecordDuration`), time-to-first-chunk (`telemetry.RecordTimeToFirstChunk`), time-per-output-chunk (`telemetry.RecordTimePerOutputChunk`), and input/output token usage histograms.
- **Stream Writer Events**: When a `stream.Writer` is attached to `ctx`:
  - `SpeechModel.Stream` emits an `on_audio_speech_chunk` `stream.Event` carrying a defensively cloned `audio.SpeechChunk` for each yielded chunk, and `SpeechModel.Invoke` emits a final `on_audio_speech` `stream.Event` carrying the assembled `*audio.SpeechResponse`.
  - `TranscriptionModel.Stream` emits an `on_audio_transcription_chunk` `stream.Event` carrying a defensively cloned `audio.TranscriptionChunk` for each yielded chunk, and `TranscriptionModel.Invoke` emits a final `on_audio_transcription` `stream.Event` carrying the assembled `*audio.TranscriptionResponse`.
  - All events carry source metadata `audio:{model}` (using `profile.Name` when present, or `model.Name()`).

---

## Next Steps

- Review [Conversations and messages](./conversations.md) for `AudioBlock` handling and conversational audio generation.
- Explore [Google Gemini Provider](./providers/google.md) and [OpenAI Provider](./providers/openai.md) for provider authentication, profiles, and audio extensions.
- Learn how to wire custom tools into agent graphs in [Tools and streaming](./tools.md) and inspect traces in [Observability](./observability.md).
