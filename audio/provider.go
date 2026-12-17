package audio

import (
	"context"
	"iter"
	"slices"
	"time"

	"github.com/masterkeysrd/loom/message"
)

// Extension is the interface that all provider-specific configurations must
// implement to be passed in a [SpeechRequest] or [TranscriptionRequest].
type Extension interface {
	// ExtensionID returns a unique identifier for this extension type.
	ExtensionID() string
}

// SpeechStream is an iterator over [SpeechChunk] values produced by a [SpeechProvider].
type SpeechStream = iter.Seq2[SpeechChunk, error]

// SpeechProvider is the abstraction over a concrete text-to-speech backend
// (e.g., OpenAI Audio Speech, ElevenLabs, or an adapted audio-capable LLM).
type SpeechProvider interface {
	// Name returns an identifier for the provider (e.g., "openai", "google-genai").
	Name() string

	// SynthesizeSpeech streams synthesized audio chunks for the given request.
	SynthesizeSpeech(ctx context.Context, req *SpeechRequest) (SpeechStream, error)
}

// SpeechInput describes the text and optional style instructions for speech synthesis.
type SpeechInput struct {
	Text         string `json:"text"`
	Instructions string `json:"instructions,omitempty"`
}

// SpeechOutputConfig specifies portable output parameters for speech synthesis.
// Zero values indicate provider defaults.
type SpeechOutputConfig struct {
	Voice      string   `json:"voice,omitempty"`
	Format     string   `json:"format,omitempty"`
	Speed      *float64 `json:"speed,omitempty"`
	Language   string   `json:"language,omitempty"`
	SampleRate int      `json:"sample_rate,omitempty"`
}

// SpeechRequest is the provider-agnostic input to a text-to-speech call.
type SpeechRequest struct {
	Model      string
	Input      SpeechInput
	Output     SpeechOutputConfig
	Extensions map[string]Extension
}

// Text constructs a [*SpeechRequest] with text in [SpeechInput].
func Text(text string) *SpeechRequest {
	return &SpeechRequest{
		Input: SpeechInput{Text: text},
	}
}

// SpeechChunk represents a single streamed fragment of synthesized audio.
type SpeechChunk struct {
	Data     []byte                `json:"data,omitempty"`
	MIMEType string                `json:"mime_type,omitempty"`
	Done     bool                  `json:"done,omitempty"`
	Metrics  *message.TokenMetrics `json:"metrics,omitempty"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// SpeechResponse encapsulates the aggregated audio, token usage metrics, and
// metadata produced by a speech synthesis call.
type SpeechResponse struct {
	Model    string                `json:"model,omitempty"`
	Data     []byte                `json:"data,omitempty"`
	MIMEType string                `json:"mime_type,omitempty"`
	Metrics  *message.TokenMetrics `json:"metrics,omitempty"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// Block converts the synthesized audio into a [*message.AudioBlock] with a
// defensive copy of its byte payload, or returns nil if r is nil.
func (r *SpeechResponse) Block() *message.AudioBlock {
	if r == nil {
		return nil
	}
	return &message.AudioBlock{
		Data:     slices.Clone(r.Data),
		MIMEType: r.MIMEType,
	}
}

// SpeechStreamer is the functional execution unit for processing a [SpeechRequest].
// It is the core function wrapped by [SpeechMiddleware].
type SpeechStreamer func(context.Context, *SpeechRequest) (SpeechStream, error)

// SpeechMiddleware is a function that wraps a [SpeechStreamer], allowing for
// cross-cutting concerns such as logging, telemetry, caching, or rate limiting.
type SpeechMiddleware func(SpeechStreamer) SpeechStreamer

// TranscriptionStream is an iterator over [TranscriptionChunk] values produced by
// a [TranscriptionProvider].
type TranscriptionStream = iter.Seq2[TranscriptionChunk, error]

// TranscriptionProvider is the abstraction over a concrete speech-to-text backend
// (e.g., OpenAI Whisper/Transcriptions, Deepgram, or an adapted audio-capable LLM).
type TranscriptionProvider interface {
	// Name returns an identifier for the provider (e.g., "openai", "google-genai").
	Name() string

	// TranscribeAudio streams transcription chunks for the given audio request.
	TranscribeAudio(ctx context.Context, req *TranscriptionRequest) (TranscriptionStream, error)
}

// TimestampGranularity specifies the detail level of timestamps returned by a
// transcription provider.
type TimestampGranularity string

const (
	TimestampSegment TimestampGranularity = "segment"
	TimestampWord    TimestampGranularity = "word"
)

// Segment represents a timestamped segment of transcribed speech.
type Segment struct {
	ID      string        `json:"id,omitempty"`
	Start   time.Duration `json:"start,omitempty"`
	End     time.Duration `json:"end,omitempty"`
	Text    string        `json:"text"`
	Speaker string        `json:"speaker,omitempty"`
}

// Word represents a timestamped word in a transcription.
type Word struct {
	Start time.Duration `json:"start,omitempty"`
	End   time.Duration `json:"end,omitempty"`
	Word  string        `json:"word"`
}

// TranscriptionInput describes the audio clip and optional guiding prompt or
// source language hint for a transcription request.
type TranscriptionInput struct {
	Audio    message.AudioBlock `json:"audio"`
	Prompt   string             `json:"prompt,omitempty"`
	Language string             `json:"language,omitempty"`
}

// TranscriptionConfig specifies portable behavior options for transcription.
type TranscriptionConfig struct {
	Timestamps []TimestampGranularity `json:"timestamps,omitempty"`
	Diarize    bool                   `json:"diarize,omitempty"`
	Translate  bool                   `json:"translate,omitempty"`
}

// TranscriptionRequest is the provider-agnostic input to a speech-to-text call.
type TranscriptionRequest struct {
	Model      string
	Input      TranscriptionInput
	Config     TranscriptionConfig
	Extensions map[string]Extension
}

// Clip constructs a [*TranscriptionRequest] from raw audio bytes and a MIME type.
func Clip(data []byte, mimeType string) *TranscriptionRequest {
	return &TranscriptionRequest{
		Input: TranscriptionInput{
			Audio: message.AudioBlock{
				Data:     slices.Clone(data),
				MIMEType: mimeType,
			},
		},
	}
}

// ClipURL constructs a [*TranscriptionRequest] referencing an audio URL and MIME type.
func ClipURL(url, mimeType string) *TranscriptionRequest {
	return &TranscriptionRequest{
		Input: TranscriptionInput{
			Audio: message.AudioBlock{
				URL:      url,
				MIMEType: mimeType,
			},
		},
	}
}

// TranscriptionChunk represents a single streamed fragment of a transcription.
// Text carries incremental delta text; providers should emit incremental deltas
// and leave Text empty on the final Done chunk unless emitting a trailing delta
// or a single-shot full transcript.
type TranscriptionChunk struct {
	Text     string                `json:"text,omitempty"`
	Segments []Segment             `json:"segments,omitempty"`
	Words    []Word                `json:"words,omitempty"`
	Language string                `json:"language,omitempty"`
	Duration time.Duration         `json:"duration,omitempty"`
	Done     bool                  `json:"done,omitempty"`
	Metrics  *message.TokenMetrics `json:"metrics,omitempty"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// TranscriptionResponse encapsulates the aggregated transcript, timestamps,
// token usage metrics, and metadata produced by a transcription call.
type TranscriptionResponse struct {
	Model    string                `json:"model,omitempty"`
	Text     string                `json:"text,omitempty"`
	Language string                `json:"language,omitempty"`
	Duration time.Duration         `json:"duration,omitempty"`
	Segments []Segment             `json:"segments,omitempty"`
	Words    []Word                `json:"words,omitempty"`
	Metrics  *message.TokenMetrics `json:"metrics,omitempty"`
	Metadata map[string]any        `json:"metadata,omitempty"`
}

// TranscriptionStreamer is the functional execution unit for processing a
// [TranscriptionRequest]. It is the core function wrapped by [TranscriptionMiddleware].
type TranscriptionStreamer func(context.Context, *TranscriptionRequest) (TranscriptionStream, error)

// TranscriptionMiddleware is a function that wraps a [TranscriptionStreamer], allowing
// for cross-cutting concerns such as logging, telemetry, caching, or rate limiting.
type TranscriptionMiddleware func(TranscriptionStreamer) TranscriptionStreamer

func cloneSpeechOutputConfig(cfg SpeechOutputConfig) SpeechOutputConfig {
	if cfg.Speed != nil {
		spd := *cfg.Speed
		cfg.Speed = &spd
	}
	return cfg
}

func mergeSpeechOutputConfig(dst *SpeechOutputConfig, src SpeechOutputConfig) {
	if src.Voice != "" {
		dst.Voice = src.Voice
	}
	if src.Format != "" {
		dst.Format = src.Format
	}
	if src.Speed != nil {
		spd := *src.Speed
		dst.Speed = &spd
	}
	if src.Language != "" {
		dst.Language = src.Language
	}
	if src.SampleRate > 0 {
		dst.SampleRate = src.SampleRate
	}
}

func cloneTranscriptionConfig(cfg TranscriptionConfig) TranscriptionConfig {
	if len(cfg.Timestamps) > 0 {
		cfg.Timestamps = slices.Clone(cfg.Timestamps)
	}
	return cfg
}

func mergeTranscriptionConfig(dst *TranscriptionConfig, src TranscriptionConfig) {
	if len(src.Timestamps) > 0 {
		dst.Timestamps = slices.Clone(src.Timestamps)
	}
	if src.Diarize {
		dst.Diarize = true
	}
	if src.Translate {
		dst.Translate = true
	}
}
