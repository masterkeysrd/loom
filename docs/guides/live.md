---
title: "Live bidirectional sessions"
---

The `live` package provides a unified, full-duplex bidirectional abstraction for real-time voice and multimodal sessions (Gemini Live, OpenAI Realtime) over a single persistent connection. Unlike half-duplex `llm` turns or stateless `audio` streams, `live` handles simultaneous audio/video streaming, server VAD, barge-in interruption, and cancellable tool calls.

## Quickstart

```go
package main

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

func main() {
	ctx := context.Background()
	provider, err := loomgenai.NewDefaultProvider(ctx)
	if err != nil {
		log.Fatal(err)
	}

	model, err := live.NewModel(provider, "gemini-3.1-flash-live-preview", &live.ModelConfig{
		Instructions: "You are a helpful, concise voice assistant.",
		Config: live.SessionConfig{
			Modalities:    []profile.Modality{profile.ModalityAudio},
			Voice:         "Kore",
			InputFormat:   live.AudioFormat{Encoding: "pcm16", SampleRate: 16000},
			OutputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
			TranscribeIn:  true,
			TranscribeOut: true,
			TurnDetection: &live.TurnDetection{Mode: "auto", SilenceDuration: 500 * time.Millisecond},
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	session, err := model.Connect(ctx, nil) // nil uses ModelConfig defaults
	if err != nil {
		log.Fatal(err)
	}
	defer session.Close()

	if err := session.Send(ctx, message.NewUserText("Say hello in one short sentence.")); err != nil {
		log.Fatal(err)
	}

	for ev, err := range session.Events() {
		if err != nil {
			log.Fatal(err)
		}
		switch e := ev.(type) {
		case *live.ChunkEvent:
			for _, blk := range e.Chunk.Content {
				if aud, ok := blk.(*message.AudioBlock); ok {
					playPCM24k(aud.Data)
				}
			}
		case *live.TranscriptEvent:
			if e.Final {
				fmt.Printf("[%s]: %s\n", e.Role, e.Text)
			}
		case *live.InterruptedEvent:
			stopAudioPlayback()
		case *live.TurnCompleteEvent:
			return
		}
	}
}
```

## Sending Realtime Audio, Images, Turns & Control Signals

`Session.Send`, `Commit`, and `Interrupt` serialize writes internally with a mutex, so one goroutine can stream microphone/camera frames while another sends text turns, mid-session system instructions, or manual tool results. Operations on a closed session return `live.ErrSessionClosed`.

```go
// 1. Stream raw PCM audio and camera frames concurrently
_ = session.Send(ctx, message.NewUser(
	&message.AudioBlock{Data: pcmChunk, MIMEType: "audio/pcm;rate=16000"},
	&message.ImageBlock{Data: jpegFrame, MIMEType: "image/jpeg"},
))

// 2. Send a discrete text turn or push dynamic system instructions
_ = session.Send(ctx, message.NewUserText("What is on my desk right now?"))
_ = session.Send(ctx, message.NewSystemText("Switch to concise bullet-point answers."))

// 3. Send batched *message.Tool results when handling tool calls manually
_ = session.Send(ctx, &message.Tool{
	ToolCallID: "call_1",
	Name:       "lookup_inventory",
	Content:    message.Content{&message.TextBlock{Text: `{"in_stock": 12}`}},
})

// 4. Manual turn commit (TurnDetection.Mode == "manual") & explicit barge-in
_ = session.Commit(ctx)    // finalize buffered user audio turn
_ = session.Interrupt(ctx) // cancel in-flight auto-tools and interrupt server output
```

## Provider Options (`loomgenai.LiveOptions` & `loomopenai.RealtimeOptions`)

Pass provider-specific settings implementing `live.Extension` via `model.WithExtension(...)` or `ConnectRequest.Extensions` (see [Google Gemini Provider](./providers/google.md) and [OpenAI Provider](./providers/openai.md)). You can test both providers interactively with the runnable web/CLI console: `go run ./examples/live -provider genai -web`.

```go
// Google Gemini Live (gemini-3.1-flash-live-preview) — LiveExtensionID = "google-genai.live"
geminiProvider, _ := loomgenai.NewDefaultProvider(ctx)
geminiModel, _ := live.NewModel(geminiProvider, "gemini-3.1-flash-live-preview", nil)
geminiModel = geminiModel.WithExtension(loomgenai.LiveOptions{
	LanguageCode:             "en-US",
	EnableAffectiveDialog:    new(true),
	ProactiveAudio:           new(true),
	ContextWindowCompression: true,
	Thinking:                 &llm.ThinkingConfig{Enabled: true, Budget: 1024},
	ResumptionHandle:         savedHandle, // optional handle from *live.ResumptionEvent
})

// OpenAI Realtime (gpt-realtime) — RealtimeExtensionID = "openai.realtime"
openaiProvider, _ := loomopenai.NewDefaultProvider()
openaiModel, _ := live.NewModel(openaiProvider, "gpt-realtime", &live.ModelConfig{
	Config: live.SessionConfig{
		Modalities:   []profile.Modality{profile.ModalityText, profile.ModalityAudio},
		Voice:        "marin",
		InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
		OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
	},
})
openaiModel = openaiModel.WithExtension(loomopenai.RealtimeOptions{
	NoiseReduction:     "near_field",     // "near_field" or "far_field"
	SemanticVAD:        true,             // semantic_vad instead of server_vad
	Eagerness:          "medium",         // "low", "medium", "high", "auto"
	TranscriptionModel: "gpt-transcribe", // or "gpt-live-transcribe", "gpt-realtime-whisper"
	Speed:              new(1.05),
	MaxOutputTokens:    1024,
})
```

## Auto-Tools & Barge-In Cancellation (`WithAutoTools`)

`BindTools` registers both tool definitions and executable handlers (use `BindToolDefs` to advertise definitions without local handlers). With `WithAutoTools(true)`, `Session.Events()` executes tool calls in per-call cancellable goroutines: `*live.ToolCancelEvent` cancels matching IDs, `*live.InterruptedEvent` or `session.Interrupt(ctx)` cancels all in-flight calls and discards their outputs, and non-cancellation errors return `*message.Tool{IsError: true}` before yielding `*live.ToolResultEvent` (see [Tools and streaming](./tools.md)).

```go
type weatherInput struct {
	City string `json:"city" jsonschema:"City to look up"`
}

weatherTool, _ := tool.New("get_weather", "Get Weather", "Get current weather for a city",
	func(ctx context.Context, in weatherInput) (string, error) {
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		default:
			return fmt.Sprintf("68F and clear in %s", in.City), nil
		}
	},
)

agentModel := baseModel.BindTools(weatherTool).WithAutoTools(true)
session, _ := agentModel.Connect(ctx, nil)
defer session.Close()

for ev, err := range session.Events() {
	if err != nil {
		log.Fatal(err)
	}
	switch e := ev.(type) {
	case *live.ToolResultEvent:
		fmt.Printf("Sent %d tool result(s)\n", len(e.Results))
	case *live.ToolCancelEvent:
		fmt.Printf("Cancelled in-flight tools: %v\n", e.IDs)
	}
}
```

## Graph Streaming, History & Telemetry

- **Graph streaming & history**: When a `stream.Writer` is on `ctx` (such as inside `graph.Stream`), `Session.Events()` forwards `*live.ChunkEvent` as `on_llm_chunk` (`graph.EventLLMChunk`) and all other `live.Event` values as `on_live_event` tagged with `stream.Metadata{Source: "live:" + sourceName}`. Enabling `WithHistory(true)` records seeded `ConnectRequest.Input.History`, non-audio-only user/tool messages, finalized user transcripts, and aggregated assistant turns into `session.History()` (`message.MessageList`) for downstream nodes and checkpoints (see [Graph workflows](./graphs.md)).
- **Telemetry & cost estimation**: `live.NewModel` attaches `live.TelemetryMiddleware(provider)` by default, emitting a `live {model}` client span (`gen_ai.*`, `live.*`, optional `telemetry.WithContentRecording(ctx)`) and OTel duration/TTFC/token metrics (see [Observability](./observability.md)). If the provider implements `profile.Provider` (or via `WithProfile`), `profile.Estimate` populates cost fields on `*ChunkEvent` and `*TurnCompleteEvent` metrics. Custom middleware composes via `WithMiddleware`.

```go
func liveVoiceNode(provider live.Provider) graph.NodeFunc[VoiceState] {
	base, _ := live.NewModel(provider, "gemini-3.1-flash-live-preview", nil)
	// live.NewModel attaches live.TelemetryMiddleware(provider) automatically;
	// add custom middleware with base.WithMiddleware(...)
	configured := base.WithAutoTools(true).WithHistory(true)

	return func(ctx context.Context, state VoiceState) (graph.Command[VoiceState], error) {
		session, err := configured.Connect(ctx, &live.ConnectRequest{
			Input: live.SessionInput{History: state.Messages},
		})
		if err != nil {
			return nil, err
		}
		defer session.Close()

		for _, err := range session.Events() {
			if err != nil {
				return nil, err
			}
		}
		captured := session.History()
		return graph.Update(func(s VoiceState) VoiceState { s.Messages = captured; return s }), nil
	}
}

// Consuming forwarded live events from graph.Stream:
events, _ := compiledGraph.Stream(ctx, graph.Update(func(s VoiceState) VoiceState { return s }), nil)
for ev, err := range events {
	switch ev.Event {
	case graph.EventLLMChunk: // "on_llm_chunk" from *live.ChunkEvent
		chunk := ev.Data.(message.AssistantChunk)
		_ = chunk
	case "on_live_event": // all other live.Event values (*VADEvent, *TranscriptEvent, etc.)
		liveEv := ev.Data.(live.Event)
		_ = liveEv
	}
}
```

## Reference

### When to Use `live` vs. `llm` vs. `audio`

| Dimension | `live` Package | Conversational `llm` ([guide](./conversations.md)) | Dedicated `audio` ([guide](./audio.md)) |
|---|---|---|---|
| **Model** | Full-duplex session (`Send` + `Events` concurrently) | Half-duplex turn-by-turn `Stream` / `Invoke` | Stateless TTS (`SpeechModel`) & STT (`TranscriptionModel`) |
| **Target APIs** | Gemini Live (`gemini-3.1-flash-live-preview`), OpenAI Realtime (`gpt-realtime`) | Chat / Responses (`gpt-5`, `gemini-3.5-flash-lite`, `claude-*`) | `/v1/audio/speech`, `/v1/audio/transcriptions`, adapted LLMs |
| **Turn-Taking & Barge-In** | Server/manual VAD (`TurnDetection`), `*InterruptedEvent`, `Interrupt` | Caller manages turns sequentially | None (single request per call) |
| **Tools & Graph** | `WithAutoTools(true)` with barge-in cancel; `on_llm_chunk` & `on_live_event` | Manual or graph-loop tool dispatch | Exportable via `AsTool()`; `on_audio_*` events |

### Sealed `live.Event` Types

| Event Type | Key Fields | Meaning |
|---|---|---|
| `*live.ReadyEvent` | `SessionID string` | Remote live session established and ready |
| `*live.ChunkEvent` | `Chunk message.AssistantChunk` | Streaming assistant fragment (audio, text, thinking, tool calls, `Metrics`) |
| `*live.TranscriptEvent` | `Role message.Role`, `Text string`, `Final bool` | Incremental or finalized speech transcript (`RoleUser` / `RoleAssistant`) |
| `*live.VADEvent` | `Speaking bool` | Voice activity detection transition (`true` start, `false` end) |
| `*live.InterruptedEvent` | `Reason string` | Active turn interrupted (barge-in or explicit `Interrupt`) |
| `*live.ToolCancelEvent` | `IDs []string` | Server requested immediate cancellation of in-flight tool call IDs |
| `*live.ToolResultEvent` | `Results []*message.Tool` | Emitted after `WithAutoTools(true)` runs and sends tool results |
| `*live.TurnCompleteEvent` | `Metrics *message.TokenMetrics` | End of assistant turn with optional turn token usage |
| `*live.ResumptionEvent` | `Handle string` | Opaque resumption handle for reconnecting an ongoing session |
| `*live.GoAwayEvent` | `TimeLeft time.Duration` | Server warning that the connection will close soon |
