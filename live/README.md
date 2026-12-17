# live

The `live` package provides a unified, full-duplex abstraction for real-time bidirectional voice and multimodal sessions (such as **Gemini Live** and the **OpenAI Realtime API**) in Go.

---

## Core Abstractions

| Type | Description |
|---|---|
| `Provider` | Interface for concrete live backends implementing `ConnectLive(ctx, *ConnectRequest) (Transport, error)`. |
| `Transport` | Minimal bidirectional wire abstraction (`Send`, `Commit`, `Interrupt`, `Events`, `Close`) using standard `...message.Message` values. |
| `Model` | High-level wrapper around a `Provider` and model identifier with immutable configuration (`WithInstructions`, `WithSessionConfig`, `WithExtension`, `WithAutoTools`, `WithHistory`, `BindTools`), cost estimation, and `Connect`. |
| `ConnectRequest` | Lean connection request carrying `Model`, `Input` (`SessionInput`), `Config` (`SessionConfig`), and `Extensions`. |
| `SessionConfig` / `AudioFormat` / `TurnDetection` | Portable settings for modalities, voice, audio encoding/sample rate (`MIMEType()`), input/output transcription, and VAD turn-taking. |
| `Session` | Active bidirectional session providing mutex-serialized `Send`/`Commit`/`Interrupt`, `Events()`, optional `History()`, and idempotent `Close()`. |
| `Event` | Sealed interface for inbound session events: `*ReadyEvent`, `*ChunkEvent`, `*TranscriptEvent`, `*VADEvent`, `*InterruptedEvent`, `*ToolCancelEvent`, `*ToolResultEvent`, `*TurnCompleteEvent`, `*ResumptionEvent`, and `*GoAwayEvent`. |

---

## Code Examples

### Connecting and Streaming Bidirectional Audio

```go
model, err := live.NewModel(provider, "gemini-2.5-flash-live", &live.ModelConfig{
    Instructions: "You are a concise voice assistant.",
    Config: live.SessionConfig{
        Modalities:   []profile.Modality{profile.ModalityAudio},
        Voice:        "Kore",
        InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 16000},
        OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
        TranscribeIn: true,
        TurnDetection: &live.TurnDetection{
            Mode:            "auto",
            SilenceDuration: 500 * time.Millisecond,
        },
    },
})
if err != nil {
    log.Fatal(err)
}

session, err := model.Connect(ctx, nil)
if err != nil {
    log.Fatal(err)
}
defer session.Close()

// Send microphone PCM frames concurrently while reading inbound events
go func() {
    for pcmFrame := range micFrames {
        _ = session.Send(ctx, message.NewUser(&message.AudioBlock{
            Data:     pcmFrame,
            MIMEType: "audio/pcm;rate=16000",
        }))
    }
}()

for ev, err := range session.Events() {
    if err != nil {
        log.Fatal(err)
    }
    switch e := ev.(type) {
    case *live.ChunkEvent:
        for _, blk := range e.Chunk.Content {
            if aud, ok := blk.(*message.AudioBlock); ok {
                playAudio(aud.Data)
            }
        }
    case *live.InterruptedEvent:
        stopAudioPlayback()
    case *live.TranscriptEvent:
        if e.Final {
            fmt.Printf("[%s]: %s\n", e.Role, e.Text)
        }
    }
}
```

### Automatic Tool Execution & Conversation History

```go
agentLive := model.
    BindTools(weatherTool).
    WithAutoTools(true).
    WithHistory(true)

session, err := agentLive.Connect(ctx, nil)
if err != nil {
    log.Fatal(err)
}
defer session.Close()

for ev, err := range session.Events() {
    if err != nil {
        log.Fatal(err)
    }
    if res, ok := ev.(*live.ToolResultEvent); ok {
        fmt.Printf("Executed %d tool(s)\n", len(res.Results))
    }
}

// Retrieve discrete user messages, transcripts, tool results, and aggregated assistant turns
history := session.History()
```

When `WithAutoTools(true)` is enabled, bound `*tool.Tool` calls received in `*ChunkEvent` are executed with per-call cancellable contexts; `*ToolCancelEvent` or `*InterruptedEvent` cancels matching in-flight tools immediately and discards stale results.

---

## Observability & Stream Events

1. **OpenTelemetry**: `TelemetryMiddleware` is attached by default when calling `live.NewModel`. Each session opens a client span named `live {model}` with `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.id`, `live.*` configuration and counters (`live.turns`, `live.tool_calls`, `live.interrupts`), time-to-first-chunk, duration, and aggregated token usage metrics. Instructions and tool definitions are recorded only when `telemetry.WithContentRecording(ctx)` is enabled.
2. **Token Cost Estimation**: If the provider implements `profile.Provider` (or a profile is attached via `WithProfile`), `Session.Events` populates `Cost` and `TotalCost` on `*ChunkEvent` (`Chunk.Metrics`) and `*TurnCompleteEvent` (`Metrics`).
3. **Stream Events**: When a `stream.Writer` is present in `ctx`, `Session.Events` forwards `*ChunkEvent` as `message.AssistantChunk` (routed by `graph.Stream` as `on_llm_chunk`) and all other `Event` values as `stream.Event{Name: "on_live_event", Data: ev}` with source `live:{model}`.
