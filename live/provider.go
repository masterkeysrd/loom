package live

import (
	"context"
	"fmt"
	"iter"
	"slices"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
)

// Extension is the interface that all provider-specific configurations must
// implement to be passed in a [ConnectRequest].
type Extension interface {
	// ExtensionID returns a unique identifier for this extension type.
	ExtensionID() string
}

// Provider is the abstraction over a concrete full-duplex live session backend
// (e.g., Gemini Live, OpenAI Realtime). Implementations translate a
// [ConnectRequest] into an active bidirectional [Transport].
type Provider interface {
	// Name returns an identifier for the provider (e.g., "openai", "google-genai").
	Name() string

	// ConnectLive establishes a bidirectional live session transport.
	ConnectLive(ctx context.Context, req *ConnectRequest) (Transport, error)
}

// Transport is the minimal wire abstraction over a live bidirectional session.
// Implementations handle encoding outbound [message.Message] values and decoding
// inbound server frames into typed [Event] values.
type Transport interface {
	Send(ctx context.Context, msgs ...message.Message) error
	Commit(ctx context.Context) error
	Interrupt(ctx context.Context) error
	Events() iter.Seq2[Event, error]
	Close() error
}

// ConnectRequest is the provider-agnostic configuration used to establish a
// live session via [Provider.ConnectLive] or [Model.Connect].
type ConnectRequest struct {
	Model      string
	Input      SessionInput
	Config     SessionConfig
	Extensions map[string]Extension
}

// SessionInput carries the initial prompt instructions, callable tool
// definitions, and optional prior conversation history for a live session.
type SessionInput struct {
	Instructions string              `json:"instructions,omitempty"`
	Tools        []tool.Definition   `json:"tools,omitempty"`
	History      message.MessageList `json:"history,omitempty"`
}

// AudioFormat describes the encoding, sample rate, and channel count for raw
// audio streams sent to or received from a live session.
type AudioFormat struct {
	Encoding   string `json:"encoding,omitempty"`    // e.g. "pcm16", "pcmu", "pcma"
	SampleRate int    `json:"sample_rate,omitempty"` // e.g. 16000, 24000
	Channels   int    `json:"channels,omitempty"`    // default 1
}

// MIMEType returns the canonical MIME type string for the audio format
// (e.g. "audio/pcm;rate=24000", "audio/pcmu", "audio/pcma").
func (f AudioFormat) MIMEType() string {
	enc := strings.ToLower(strings.TrimSpace(f.Encoding))
	switch enc {
	case "":
		if f.SampleRate > 0 {
			return fmt.Sprintf("audio/pcm;rate=%d", f.SampleRate)
		}
		return ""
	case "pcm16", "pcm", "l16":
		if f.SampleRate > 0 {
			return fmt.Sprintf("audio/pcm;rate=%d", f.SampleRate)
		}
		return "audio/pcm"
	case "pcmu", "ulaw", "g711_ulaw":
		return "audio/pcmu"
	case "pcma", "alaw", "g711_alaw":
		return "audio/pcma"
	default:
		if strings.Contains(enc, "/") {
			return enc
		}
		if f.SampleRate > 0 {
			return fmt.Sprintf("audio/%s;rate=%d", enc, f.SampleRate)
		}
		return "audio/" + enc
	}
}

// TurnDetection configures voice activity detection (VAD) and turn-taking
// behavior for a live session.
type TurnDetection struct {
	Mode            string        `json:"mode,omitempty"`             // "auto" or "manual"
	SilenceDuration time.Duration `json:"silence_duration,omitempty"` // e.g. 500ms
	Interruptible   *bool         `json:"interruptible,omitempty"`    // allow barge-in
}

// SessionConfig specifies portable modalities, voice, audio formats,
// transcription, and turn-detection settings for a live session.
type SessionConfig struct {
	Modalities    []profile.Modality `json:"modalities,omitempty"` // e.g. [ModalityAudio] or [ModalityText, ModalityAudio]
	Voice         string             `json:"voice,omitempty"`      // e.g. "Kore", "Puck", "alloy", "marin"
	InputFormat   AudioFormat        `json:"input_format,omitempty"`
	OutputFormat  AudioFormat        `json:"output_format,omitempty"`
	TranscribeIn  bool               `json:"transcribe_in,omitempty"`
	TranscribeOut bool               `json:"transcribe_out,omitempty"`
	TurnDetection *TurnDetection     `json:"turn_detection,omitempty"`
}

// Event is the sealed interface for all inbound events emitted by a live
// [Transport] or [Session].
type Event interface {
	isLiveEvent()
}

// ReadyEvent indicates that the remote live session is established and ready.
type ReadyEvent struct {
	SessionID string
}

func (*ReadyEvent) isLiveEvent() {}

// ChunkEvent carries a streaming assistant fragment (audio, text, thinking,
// tool calls, completion marker, and token metrics).
type ChunkEvent struct {
	Chunk message.AssistantChunk
}

func (*ChunkEvent) isLiveEvent() {}

// TranscriptEvent carries an incremental or final speech transcript for a
// participant role.
type TranscriptEvent struct {
	Role  message.Role
	Text  string
	Final bool
}

func (*TranscriptEvent) isLiveEvent() {}

// VADEvent signals voice activity detection transitions.
type VADEvent struct {
	Speaking bool
}

func (*VADEvent) isLiveEvent() {}

// InterruptedEvent indicates that the current assistant turn was interrupted
// (for example, by user barge-in or explicit interruption).
type InterruptedEvent struct {
	Reason string
}

func (*InterruptedEvent) isLiveEvent() {}

// ToolCancelEvent requests immediate cancellation of the specified in-flight
// tool call IDs.
type ToolCancelEvent struct {
	IDs []string
}

func (*ToolCancelEvent) isLiveEvent() {}

// ToolResultEvent reports tool execution results produced during a session.
type ToolResultEvent struct {
	Results []*message.Tool
}

func (*ToolResultEvent) isLiveEvent() {}

// TurnCompleteEvent marks the end of an assistant turn and carries optional
// token usage metrics.
type TurnCompleteEvent struct {
	Metrics *message.TokenMetrics
}

func (*TurnCompleteEvent) isLiveEvent() {}

// ResumptionEvent provides an opaque handle that can be used to resume a
// live session across reconnects.
type ResumptionEvent struct {
	Handle string
}

func (*ResumptionEvent) isLiveEvent() {}

// GoAwayEvent warns that the server will soon terminate the connection.
type GoAwayEvent struct {
	TimeLeft time.Duration
}

func (*GoAwayEvent) isLiveEvent() {}

// Connector is the functional unit that opens a live [Transport] from a
// [ConnectRequest]. It is the core function wrapped by [Middleware].
type Connector func(context.Context, *ConnectRequest) (Transport, error)

// Middleware wraps a [Connector] to implement cross-cutting concerns such as
// telemetry, logging, or request enrichment.
type Middleware func(Connector) Connector

func cloneTurnDetection(td *TurnDetection) *TurnDetection {
	if td == nil {
		return nil
	}
	cp := *td
	if td.Interruptible != nil {
		v := *td.Interruptible
		cp.Interruptible = &v
	}
	return &cp
}

func cloneSessionConfig(cfg SessionConfig) SessionConfig {
	cp := cfg
	if len(cfg.Modalities) > 0 {
		cp.Modalities = slices.Clone(cfg.Modalities)
	}
	cp.TurnDetection = cloneTurnDetection(cfg.TurnDetection)
	return cp
}

func mergeAudioFormat(dst *AudioFormat, src AudioFormat) {
	if src.Encoding != "" {
		dst.Encoding = src.Encoding
	}
	if src.SampleRate > 0 {
		dst.SampleRate = src.SampleRate
	}
	if src.Channels > 0 {
		dst.Channels = src.Channels
	}
}

func mergeSessionConfig(dst *SessionConfig, src SessionConfig) {
	if len(src.Modalities) > 0 {
		dst.Modalities = slices.Clone(src.Modalities)
	}
	if src.Voice != "" {
		dst.Voice = src.Voice
	}
	mergeAudioFormat(&dst.InputFormat, src.InputFormat)
	mergeAudioFormat(&dst.OutputFormat, src.OutputFormat)
	if src.TranscribeIn {
		dst.TranscribeIn = true
	}
	if src.TranscribeOut {
		dst.TranscribeOut = true
	}
	if src.TurnDetection != nil {
		if dst.TurnDetection == nil {
			dst.TurnDetection = cloneTurnDetection(src.TurnDetection)
		} else {
			if src.TurnDetection.Mode != "" {
				dst.TurnDetection.Mode = src.TurnDetection.Mode
			}
			if src.TurnDetection.SilenceDuration > 0 {
				dst.TurnDetection.SilenceDuration = src.TurnDetection.SilenceDuration
			}
			if src.TurnDetection.Interruptible != nil {
				v := *src.TurnDetection.Interruptible
				dst.TurnDetection.Interruptible = &v
			}
		}
	}
}
