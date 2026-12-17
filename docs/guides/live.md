---
title: "Live bidirectional sessions"
---

The `live` package provides a unified, **full-duplex bidirectional** abstraction for real-time voice and multimodal sessions—such as **Gemini Live** and the **OpenAI Realtime API**—in Go.

While conversational `llm` calls follow a half-duplex request/response turn cycle and the `audio` package handles stateless TTS/STT streams (see [Conversations and messages](./conversations.md) and [Audio synthesis and transcription](./audio.md)), real-time voice assistants, live camera/screen copilots, and interactive telephony agents require simultaneous upstream audio/video streaming, server-side Voice Activity Detection (VAD), instant barge-in interruption, and cancellable tool execution over a single persistent session.

---

## 1. Choosing `live` vs. `llm` and `audio`

| Dimension | `live` Package | Conversational `llm` Package | Dedicated `audio` Package |
|---|---|---|---|
| **Communication Model** | Full-duplex persistent session (`Send` + `Events` concurrently) | Half-duplex turn-by-turn `Stream` / `Invoke` | Stateless single-shot TTS synthesis (`SpeechModel`) & STT transcription (`TranscriptionModel`) |
| **Target APIs** | Gemini Live (`gemini-3.1-flash-live-preview`), OpenAI Realtime (`gpt-realtime`) | Chat / Responses APIs (`gpt-5`, `gemini-2.5-flash`, `claude-*`) | `/v1/audio/speech`, `/v1/audio/transcriptions`, adapted LLMs |
| **Turn-Taking & Barge-In** | Server or manual VAD (`TurnDetection`), `*VADEvent`, `*InterruptedEvent`, `Session.Interrupt` | Caller manages turns sequentially | None (single request per call) |
| **Tool Execution** | Optional `WithAutoTools(true)` with per-call cancellation on `*ToolCancelEvent` / `*InterruptedEvent` | Manual or graph-loop tool dispatch between turns | Exportable as tools via `AsTool()` |
| **Graph & History Integration** | `WithHistory(true)` produces `message.MessageList`; forwards `on_llm_chunk` & `on_live_event` | Native `[]message.Message` state | Emits `on_audio_speech*` / `on_audio_transcription*` |

Use `live` when your application streams raw microphone/camera frames and audio playback simultaneously with low-latency interruption handling. Use `llm` for turn-based multimodal reasoning or `audio` for standalone synthesis and transcription pipelines.

---

## 2. Core Types

All provider-specific live options implement `live.Extension` (`ExtensionID() string`).

- **`Provider`**: The backend interface implementing `Name() string` and `ConnectLive(ctx context.Context, req *ConnectRequest) (Transport, error)`.
- **`Transport`**: Minimal bidirectional wire abstraction over a live connection:
  - `Send(ctx context.Context, msgs ...message.Message) error`
  - `Commit(ctx context.Context) error`
  - `Interrupt(ctx context.Context) error`
  - `Events() iter.Seq2[Event, error]`
  - `Close() error`
- **`Model`**: High-level immutable wrapper around a `Provider` and model ID. Constructed with `live.NewModel(provider, name, config)` and configured via fluent cloning methods:
  - `WithConfig(ModelConfig)`, `WithInstructions(string)`, `WithSessionConfig(SessionConfig)`, `WithExtension(Extension)`
  - `BindTools(...*tool.Tool)`, `BindToolDefs(...tool.Definition)`
  - `WithAutoTools(bool)`, `WithHistory(bool)`
  - `WithMiddleware(...Middleware)`, `WithProfile(*profile.Profile)`
  - Open a session with `Connect(ctx, req) (*Session, error)` (passing `nil` uses `ModelConfig` defaults).
- **`ConnectRequest`**: The 4-field provider-agnostic connection request:
  - `Model string` (defaults to `model.Name()` when empty)
  - `Input SessionInput` (`Instructions string`, `Tools []tool.Definition`, `History message.MessageList`)
  - `Config SessionConfig` (merged on top of `ModelConfig.Config` during `Connect` without mutating `req`)
  - `Extensions map[string]Extension` (merged on top of `ModelConfig.Extensions`)
- **`SessionConfig`**: Portable session settings:
  - `Modalities []profile.Modality` (e.g., `profile.ModalityAudio`, `profile.ModalityText`)
  - `Voice string` (e.g., `"Kore"`, `"Puck"`, `"alloy"`, `"marin"`)
  - `InputFormat AudioFormat` and `OutputFormat AudioFormat` (`Encoding`, `SampleRate`, `Channels`, plus `MIMEType() string` returning canonical types like `"audio/pcm;rate=16000"`, `"audio/pcmu"`, `"audio/pcma"`)
  - `TranscribeIn bool` and `TranscribeOut bool`
  - `TurnDetection *TurnDetection` (`Mode` `"auto"` or `"manual"`, `SilenceDuration time.Duration`, `Interruptible *bool`)
- **`*Session`**: Active full-duplex session returned by `model.Connect(ctx, req)`:
  - `Send(ctx context.Context, msgs ...message.Message) error` (mutex-serialized across concurrent callers)
  - `Commit(ctx context.Context) error` (signals end of user audio turn in `"manual"` turn detection)
  - `Interrupt(ctx context.Context) error` (cancels in-flight auto-tools and sends remote interrupt)
  - `Events() iter.Seq2[Event, error]` (streams inbound transport events plus synthesized `*ToolResultEvent` values)
  - `History() message.MessageList` (deep clone of captured conversation turns when `WithHistory(true)` is enabled)
  - `Close() error` (idempotent; cancels context and in-flight tools, waits for background tool goroutines, closes transport; operations on a closed session return `live.ErrSessionClosed`)

### Sealed `live.Event` Types

`Session.Events()` yields values implementing the sealed `live.Event` interface:

| Event Type | Key Fields | Meaning |
|---|---|---|
| `*live.ReadyEvent` | `SessionID string` | Remote live session is established and ready for input |
| `*live.ChunkEvent` | `Chunk message.AssistantChunk` | Streaming assistant fragment (audio, text, thinking, tool calls, `Done`, `Metrics`) |
| `*live.TranscriptEvent` | `Role message.Role`, `Text string`, `Final bool` | Incremental or finalized speech transcript for `RoleUser` or `RoleAssistant` |
| `*live.VADEvent` | `Speaking bool` | Voice activity detection transition (`true` on speech start, `false` on speech end) |
| `*live.InterruptedEvent` | `Reason string` | Current assistant turn was interrupted (barge-in or explicit `Interrupt`) |
| `*live.ToolCancelEvent` | `IDs []string` | Server requested immediate cancellation of specific in-flight tool call IDs |
| `*live.ToolResultEvent` | `Results []*message.Tool` | Emitted locally after `WithAutoTools(true)` executes and transmits tool results |
| `*live.TurnCompleteEvent` | `Metrics *message.TokenMetrics` | Marks the end of an assistant turn with optional turn token usage |
| `*live.ResumptionEvent` | `Handle string` | Opaque resumption handle for reconnecting an ongoing session |
| `*live.GoAwayEvent` | `TimeLeft time.Duration` | Server warning that the connection will terminate soon |

---

## 3. Sending Normal `message` Types

`Session.Send` accepts standard `...message.Message` values rather than a bespoke wire frame API. Because `Send`, `Commit`, and `Interrupt` serialize writes internally with a mutex, you can safely stream microphone audio from a dedicated goroutine while sending text turns, camera frames, system updates, or tool responses from another.

```go
package main

import (
	"context"
	"log"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
)

func sendMultimodalInputs(ctx context.Context, session *live.Session, pcmChunk, jpegFrame []byte) {
	// 1. Stream PCM audio and/or camera image frames in real time
	if err := session.Send(ctx, message.NewUser(
		&message.AudioBlock{
			Data:     pcmChunk,
			MIMEType: "audio/pcm;rate=16000",
		},
		&message.ImageBlock{
			Data:     jpegFrame,
			MIMEType: "image/jpeg",
		},
	)); err != nil {
		log.Fatal(err)
	}

	// 2. Send a discrete text turn
	if err := session.Send(ctx, message.NewUserText("What is on my desk right now?")); err != nil {
		log.Fatal(err)
	}

	// 3. Push mid-session system instructions dynamically
	if err := session.Send(ctx, message.NewSystemText("Switch to concise bullet-point answers.")); err != nil {
		log.Fatal(err)
	}

	// 4. Send batched *message.Tool results when managing tool calls manually
	res1 := &message.Tool{
		ToolCallID: "call_1",
		Name:       "lookup_inventory",
		Content:    message.Content{&message.TextBlock{Text: `{"in_stock": 12}`}},
	}
	res2 := &message.Tool{
		ToolCallID: "call_2",
		Name:       "lookup_price",
		Content:    message.Content{&message.TextBlock{Text: `{"usd": 29.99}`}},
	}
	if err := session.Send(ctx, res1, res2); err != nil {
		log.Fatal(err)
	}
}
```

### Manual Turn Control & Barge-In (`Commit` and `Interrupt`)

- **Manual turn commit**: When `TurnDetection.Mode` is `"manual"` (for example, push-to-talk), call `session.Commit(ctx)` after streaming the user's audio buffer to tell the server to finalize the input turn and generate a response.
- **Explicit interruption**: Call `session.Interrupt(ctx)` when a local UI button or audio threshold triggers barge-in. `Session.Interrupt` immediately cancels any in-flight automatic tool executions and sends the interruption signal over the transport.

---

## 4. Provider Quickstarts

Both quickstarts use the same portable `live.Model` and `*live.Session` loop. Provider-specific settings can be passed through `WithExtension` or `ConnectRequest.Extensions` using types implementing `live.Extension`.

### Google Gemini Live (`gemini-3.1-flash-live-preview`)

Construct a Google GenAI provider (`GOOGLE_API_KEY` or `GEMINI_API_KEY`) and connect to `gemini-3.1-flash-live-preview`. See the [Google Gemini Provider guide](./providers/google.md) for authentication and client options.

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

func runGeminiLive(ctx context.Context, micFrames <-chan []byte) {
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

	// Stream microphone PCM16 16kHz frames concurrently
	go func() {
		for pcm := range micFrames {
			if err := session.Send(ctx, message.NewUser(&message.AudioBlock{
				Data:     pcm,
				MIMEType: "audio/pcm;rate=16000",
			})); err != nil {
				return
			}
		}
	}()

	for ev, err := range session.Events() {
		if err != nil {
			log.Fatal(err)
		}
		switch e := ev.(type) {
		case *live.ReadyEvent:
			fmt.Printf("Connected (session=%s)\n", e.SessionID)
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
		case *live.GoAwayEvent:
			log.Printf("Server closing soon (time left: %s)", e.TimeLeft)
		}
	}
}
```

#### Gemini Live Provider Extension (`loomgenai.LiveOptions`)

Pass `loomgenai.LiveOptions` (`LiveExtensionID = "google-genai.live"`) via `model.WithExtension(...)` or `ConnectRequest.Extensions` to configure Gemini Live-specific features such as session resumption, affective dialog, proactive audio, sliding-window context compression, thinking, media resolution, sampling controls, and explicit VAD signals:

```go
model = model.WithExtension(loomgenai.LiveOptions{
	LanguageCode:             "en-US",
	EnableAffectiveDialog:    new(true),
	ProactiveAudio:           new(true),
	ContextWindowCompression: true,
	Thinking:                 &llm.ThinkingConfig{Enabled: true, Budget: 1024},
	ResumptionHandle:         savedHandle, // optional handle from *live.ResumptionEvent
})
```

### OpenAI Realtime (`gpt-realtime`)

Construct an OpenAI provider (`OPENAI_API_KEY`) and connect to `gpt-realtime`. See the [OpenAI Provider guide](./providers/openai.md) for authentication and client options.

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
	loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

func runOpenAIRealtime(ctx context.Context, micFrames <-chan []byte) {
	provider, err := loomopenai.NewDefaultProvider()
	if err != nil {
		log.Fatal(err)
	}

	model, err := live.NewModel(provider, "gpt-realtime", &live.ModelConfig{
		Instructions: "You are a responsive real-time voice agent.",
		Config: live.SessionConfig{
			Modalities:    []profile.Modality{profile.ModalityText, profile.ModalityAudio},
			Voice:         "marin",
			InputFormat:   live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
			OutputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
			TranscribeIn:  true,
			TranscribeOut: true,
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

	go func() {
		for pcm := range micFrames {
			if err := session.Send(ctx, message.NewUser(&message.AudioBlock{
				Data:     pcm,
				MIMEType: "audio/pcm;rate=24000",
			})); err != nil {
				return
			}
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
					playPCM24k(aud.Data)
				}
			}
		case *live.VADEvent:
			fmt.Printf("User speaking: %v\n", e.Speaking)
		case *live.InterruptedEvent:
			stopAudioPlayback()
		case *live.TurnCompleteEvent:
			if e.Metrics != nil {
				fmt.Printf("Turn tokens: %d\n", e.Metrics.TotalTokens)
			}
		}
	}
}
```

#### OpenAI Realtime Provider Extension (`loomopenai.RealtimeOptions`)

Pass `loomopenai.RealtimeOptions` (`RealtimeExtensionID = "openai.realtime"`) via `model.WithExtension(...)` or `ConnectRequest.Extensions` to configure OpenAI Realtime features such as input noise reduction, semantic VAD eagerness, input transcription models, output speed, custom voice IDs (`VoiceID`), and `MaxOutputTokens`:

```go
model = model.WithExtension(loomopenai.RealtimeOptions{
	NoiseReduction:     "near_field",     // "near_field" or "far_field"
	SemanticVAD:        true,             // use semantic_vad instead of server_vad
	Eagerness:          "medium",         // "low", "medium", "high", "auto"
	TranscriptionModel: "gpt-transcribe", // e.g. "gpt-transcribe", "gpt-live-transcribe", "gpt-realtime-whisper"
	Speed:              new(1.05),
	MaxOutputTokens:    1024,
})
```

---

## 5. Auto-Tool Execution & Barge-In Cancellation (`WithAutoTools`)

Live models can execute tools mid-conversation without blocking the audio receive loop.

- **`BindTools(...*tool.Tool)`**: Registers both the `tool.Definition` descriptors (advertised in `ConnectRequest.Input.Tools`) and executable handlers in a `tool.Container`.
- **`BindToolDefs(...tool.Definition)`**: Advertises tool definitions without binding local handlers (use this when your application executes tools manually and sends `*message.Tool` back via `session.Send`).
- **`WithAutoTools(true)`**: Enables automatic background execution of bound `*tool.Tool` calls whenever `*live.ChunkEvent` delivers `*message.ToolCall` blocks:
  - Each tool call runs with its own cancellable `context.Context` derived from the session context.
  - On `*live.ToolCancelEvent`, `Session` cancels only the in-flight tool contexts matching `e.IDs`.
  - On `*live.InterruptedEvent` (such as user barge-in) or `session.Interrupt(ctx)`, `Session` cancels **all** in-flight tool contexts immediately.
  - Results from cancelled tools are discarded rather than sent upstream. Non-cancelled results are transmitted via `session.Send` and yielded from `session.Events()` as a `*live.ToolResultEvent`.

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/tool"
)

type weatherInput struct {
	City string `json:"city" jsonschema:"City to look up"`
}

func connectWithAutoTools(ctx context.Context, provider live.Provider) {
	weatherTool, err := tool.New("get_weather", "Get Weather", "Get current weather for a city",
		func(ctx context.Context, in weatherInput) (string, error) {
			// Respect ctx.Done() so barge-in or ToolCancelEvent aborts work cleanly
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			default:
				return fmt.Sprintf("68F and clear in %s", in.City), nil
			}
		},
	)
	if err != nil {
		log.Fatal(err)
	}

	baseModel, err := live.NewModel(provider, "gemini-3.1-flash-live-preview", nil)
	if err != nil {
		log.Fatal(err)
	}

	agentModel := baseModel.
		BindTools(weatherTool).
		WithAutoTools(true)

	session, err := agentModel.Connect(ctx, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer session.Close()

	for ev, err := range session.Events() {
		if err != nil {
			log.Fatal(err)
		}
		switch e := ev.(type) {
		case *live.ToolResultEvent:
			fmt.Printf("Sent %d automatic tool result(s)\n", len(e.Results))
		case *live.ToolCancelEvent:
			fmt.Printf("Cancelled in-flight tools: %v\n", e.IDs)
		case *live.InterruptedEvent:
			fmt.Printf("Interrupted (%s); in-flight tools cancelled\n", e.Reason)
		}
	}
}
```

> **Note.** If a bound tool handler returns a non-cancellation error, `WithAutoTools` converts it into an error `*message.Tool` (`IsError: true`) and sends it back to the model so the voice session can recover gracefully.

---

## 6. Graph Streaming & History Handoff (`WithHistory` + `stream.Writer`)

The `live` package integrates directly with Loom's `stream` and `graph` packages so a live voice node can participate in multi-step agent workflows and checkpoints (see [Graph workflows](./graphs.md)).

### Automatic `stream.Writer` Forwarding

When `Session.Events()` is consumed with a `stream.Writer` attached to the session `context.Context` (such as inside `graph.Stream`), `Session` automatically tags writes with `stream.Metadata{Source: "live:" + sourceName}` (using `profile.Name` when present, or the model name) and forwards events as follows:

- **`*live.ChunkEvent`** is written as a cloned `message.AssistantChunk`, which `graph.Stream` routes as `on_llm_chunk` (`graph.EventLLMChunk`).
- **All other `live.Event` values** (`*ReadyEvent`, `*TranscriptEvent`, `*VADEvent`, `*InterruptedEvent`, `*ToolCancelEvent`, `*ToolResultEvent`, `*TurnCompleteEvent`, `*ResumptionEvent`, `*GoAwayEvent`) are written as `stream.Event{Name: "on_live_event", Data: ev}`, which `graph.Stream` surfaces with `Event: "on_live_event"`.

### Conversation History Capture (`WithHistory`)

Enabling `model.WithHistory(true)` instructs `*live.Session` to build a clean, checkpoint-ready `message.MessageList` accessible via `session.History()`:

- **Seeded prior turns**: Any `ConnectRequest.Input.History` passed to `Connect` is cloned into the initial history.
- **Outbound user & tool messages**: Sent `*message.User` messages (with text, images, or non-realtime audio) and `*message.Tool` messages are recorded, while raw realtime audio-only `*message.User` PCM frames are skipped so streaming microphone chunks do not bloat checkpoints.
- **Transcripts**: Finalized user `*live.TranscriptEvent` entries (`Role == message.RoleUser && Final`) are appended as `*message.User` messages and deduplicated if they match the preceding sent user text.
- **Assistant turns**: Streaming `*live.ChunkEvent` deltas are aggregated via `message.AssistantAggregator` and flushed into `*message.Assistant` messages on `*live.TurnCompleteEvent` (`Done: true`, with turn `Metrics`) or `*live.InterruptedEvent` (`Done: false`).

```go
package main

import (
	"context"

	"github.com/masterkeysrd/loom/graph"
	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
)

type VoiceState struct {
	Messages message.MessageList `json:"messages"`
}

func (s VoiceState) Copy() VoiceState {
	cp := s
	if s.Messages != nil {
		cp.Messages = make(message.MessageList, len(s.Messages))
		copy(cp.Messages, s.Messages)
	}
	return cp
}

func liveVoiceNode(liveModel *live.Model) graph.NodeFunc[VoiceState] {
	configured := liveModel.
		WithAutoTools(true).
		WithHistory(true)

	return func(ctx context.Context, state VoiceState) (graph.Command[VoiceState], error) {
		// Connect using the node ctx (which carries graph's stream.Writer during Graph.Stream)
		session, err := configured.Connect(ctx, &live.ConnectRequest{
			Input: live.SessionInput{
				History: state.Messages,
			},
		})
		if err != nil {
			return nil, err
		}
		defer session.Close()

		// Drain session events; ChunkEvent -> on_llm_chunk, other events -> on_live_event
		for _, err := range session.Events() {
			if err != nil {
				return nil, err
			}
		}

		// Hand off captured turns to downstream graph nodes & checkpointers
		captured := session.History()
		return graph.Update(func(s VoiceState) VoiceState {
			s.Messages = captured
			return s
		}), nil
	}
}
```

---

## 7. Middleware, Cost Estimation & OpenTelemetry

### Middleware & Profile Cost Estimation

- **Custom Middleware**: Compose `live.Middleware` (`func(live.Connector) live.Connector`) with `model.WithMiddleware(...)` to intercept connection setup or wrap the returned `live.Transport`. Middleware executes in the order added.
- **Cost Estimation**: If the `Provider` implements `profile.Provider` (or you attach a profile via `model.WithProfile(prof)`), `Session.Events()` automatically calls `profile.Estimate` on non-nil `Metrics` in `*ChunkEvent` (`Chunk.Metrics`) and `*TurnCompleteEvent` (`Metrics`), populating `Cost`, `TotalCost`, `CostTier`, and `Priced`.

### OpenTelemetry (`live.TelemetryMiddleware`)

`live.NewModel` attaches `live.TelemetryMiddleware(provider)` automatically, providing built-in tracing and metrics via `loom/telemetry` (see [Observability](./observability.md)):

- **Client Span (`live {model}`)**: Opens a `SpanKindClient` span when `ConnectLive` is called and closes it when the transport closes or terminates with a stream error:
  - Standard GenAI attributes: `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.request.stream = true`, `gen_ai.conversation.id` (from `telemetry.KeyLoomThreadID` or the active trace ID), `gen_ai.response.id` (populated from `*live.ReadyEvent.SessionID`), `gen_ai.response.time_to_first_chunk`, and `error.type` on failure.
  - Live session attributes: `live.voice`, `live.modalities`, `live.input_format`, `live.output_format`, and `live.turn_detection.mode`.
  - Session counters recorded at close: `live.turns`, `live.tool_calls`, and `live.interrupts`.
  - Aggregated token attributes across turns: `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, reasoning tokens, and cache read/write tokens.
  - Opt-in content recording: When `telemetry.WithContentRecording(ctx)` is enabled, `ConnectRequest.Input.Instructions` (`gen_ai.system_instructions`) and `ConnectRequest.Input.Tools` (`gen_ai.tool.definitions`) are recorded on the span.
- **OpenTelemetry Metrics**: Emits GenAI session duration (`telemetry.RecordDuration`), time-to-first-chunk (`telemetry.RecordTimeToFirstChunk`), time-per-output-chunk (`telemetry.RecordTimePerOutputChunk`), and aggregated input/output token usage (`telemetry.RecordTokenUsage`).

---

## Next Steps

- Explore [Google Gemini Provider](./providers/google.md) and [OpenAI Provider](./providers/openai.md) for provider authentication, models, and client configuration.
- Review [Conversations and messages](./conversations.md) for `AudioBlock`, `ImageBlock`, `Tool`, and `AssistantChunk` details.
- Learn how to combine live sessions with multi-step state and persistence in [Graph workflows](./graphs.md) and [Tools and streaming](./tools.md).
- Configure tracing and metrics exporters in [Observability](./observability.md).
