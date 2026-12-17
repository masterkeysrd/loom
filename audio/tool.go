package audio

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/tool"
)

const (
	defaultSpeechToolName        = "synthesize_speech"
	defaultSpeechToolTitle       = "Speech Synthesizer"
	defaultSpeechToolDescription = "Convert text into spoken audio."

	defaultTranscriptionToolName        = "transcribe_audio"
	defaultTranscriptionToolTitle       = "Audio Transcriber"
	defaultTranscriptionToolDescription = "Transcribe audio from a URL or base64 payload into text."
)

// ToolConfig configures the [*tool.Tool] produced by [SpeechModel.AsTool] or
// [TranscriptionModel.AsTool].
type ToolConfig struct {
	Name        string
	Title       string
	Description string
	ToolOptions []tool.Option
}

// SpeechToolInput defines the JSON-schema arguments accepted by [SpeechModel.AsTool].
type SpeechToolInput struct {
	Text         string `json:"text" jsonschema:"Text to synthesize into spoken audio."`
	Instructions string `json:"instructions,omitempty" jsonschema:"Optional speaking style or delivery instructions."`
	Voice        string `json:"voice,omitempty" jsonschema:"Voice identifier for synthesis."`
	Format       string `json:"format,omitempty" jsonschema:"Output audio format (e.g. mp3, wav, pcm, opus)."`
	Language     string `json:"language,omitempty" jsonschema:"BCP-47 or ISO 639-1 language code."`
}

// Validate enforces that Text is non-empty.
func (in SpeechToolInput) Validate() error {
	if strings.TrimSpace(in.Text) == "" {
		return errors.New("text cannot be empty")
	}
	return nil
}

// SpeechToolOutput is the structured result returned by [SpeechModel.AsTool].
// It implements [tool.ContentProvider] so the synthesized [*message.AudioBlock] is
// delivered directly in tool message content.
type SpeechToolOutput struct {
	MIMEType string         `json:"mime_type,omitempty"`
	Bytes    int            `json:"bytes"`
	Metadata map[string]any `json:"metadata,omitempty"`
	content  message.Content
}

// ToolContent returns the multimodal content blocks produced by the speech tool call.
func (o SpeechToolOutput) ToolContent() message.Content {
	return o.content
}

// AsTool wraps the [SpeechModel] as a callable [*tool.Tool] suitable for
// registration on LLM agents and tool containers.
func (m *SpeechModel) AsTool(cfg ...ToolConfig) (*tool.Tool, error) {
	if m == nil {
		return nil, errors.New("audio: speech model cannot be nil")
	}

	var toolCfg ToolConfig
	if len(cfg) > 0 {
		toolCfg = cfg[0]
	}

	name := toolCfg.Name
	if name == "" {
		name = defaultSpeechToolName
	}
	title := toolCfg.Title
	if title == "" {
		title = defaultSpeechToolTitle
	}
	description := toolCfg.Description
	if description == "" {
		description = defaultSpeechToolDescription
	}

	handler := func(ctx context.Context, in SpeechToolInput) (SpeechToolOutput, error) {
		resp, err := m.Invoke(ctx, &SpeechRequest{
			Input: SpeechInput{
				Text:         in.Text,
				Instructions: in.Instructions,
			},
			Output: SpeechOutputConfig{
				Voice:    in.Voice,
				Format:   in.Format,
				Language: in.Language,
			},
		})
		if err != nil {
			return SpeechToolOutput{}, err
		}

		var content message.Content
		if blk := resp.Block(); blk != nil {
			content = message.Content{blk}
		}

		return SpeechToolOutput{
			MIMEType: resp.MIMEType,
			Bytes:    len(resp.Data),
			Metadata: resp.Metadata,
			content:  content,
		}, nil
	}

	return tool.New(name, title, description, handler, toolCfg.ToolOptions...)
}

// TranscriptionToolInput defines the JSON-schema arguments accepted by
// [TranscriptionModel.AsTool].
type TranscriptionToolInput struct {
	AudioURL    string `json:"audio_url,omitempty" jsonschema:"URL of the audio file to transcribe."`
	AudioBase64 string `json:"audio_base64,omitempty" jsonschema:"Base64-encoded audio payload to transcribe."`
	MIMEType    string `json:"mime_type,omitempty" jsonschema:"MIME type of the audio (e.g. audio/mp3, audio/wav)."`
	Prompt      string `json:"prompt,omitempty" jsonschema:"Optional context or vocabulary hint to guide transcription."`
	Language    string `json:"language,omitempty" jsonschema:"Optional BCP-47 or ISO 639-1 source language code."`
	Translate   bool   `json:"translate,omitempty" jsonschema:"Translate the transcription into English."`
}

// Validate enforces that at least one of AudioURL or AudioBase64 is provided,
// and that AudioBase64 decodes as valid base64 if set.
func (in TranscriptionToolInput) Validate() error {
	hasURL := strings.TrimSpace(in.AudioURL) != ""
	hasB64 := strings.TrimSpace(in.AudioBase64) != ""
	if !hasURL && !hasB64 {
		return errors.New("either audio_url or audio_base64 must be provided")
	}
	if hasB64 {
		if _, err := base64.StdEncoding.DecodeString(strings.TrimSpace(in.AudioBase64)); err != nil {
			return fmt.Errorf("invalid audio_base64: %w", err)
		}
	}
	return nil
}

// TranscriptionToolOutput is the structured result returned by [TranscriptionModel.AsTool].
// It implements [tool.TextContentProvider] so the transcribed text is delivered in
// tool message content alongside structured metadata.
type TranscriptionToolOutput struct {
	Text            string         `json:"text"`
	Language        string         `json:"language,omitempty"`
	DurationSeconds float64        `json:"duration_seconds,omitempty"`
	Segments        []Segment      `json:"segments,omitempty"`
	Words           []Word         `json:"words,omitempty"`
	Metadata        map[string]any `json:"metadata,omitempty"`
}

// TextContent returns the transcribed text for the tool message content.
func (o TranscriptionToolOutput) TextContent() string {
	return o.Text
}

// AsTool wraps the [TranscriptionModel] as a callable [*tool.Tool] suitable for
// registration on LLM agents and tool containers.
func (m *TranscriptionModel) AsTool(cfg ...ToolConfig) (*tool.Tool, error) {
	if m == nil {
		return nil, errors.New("audio: transcription model cannot be nil")
	}

	var toolCfg ToolConfig
	if len(cfg) > 0 {
		toolCfg = cfg[0]
	}

	name := toolCfg.Name
	if name == "" {
		name = defaultTranscriptionToolName
	}
	title := toolCfg.Title
	if title == "" {
		title = defaultTranscriptionToolTitle
	}
	description := toolCfg.Description
	if description == "" {
		description = defaultTranscriptionToolDescription
	}

	handler := func(ctx context.Context, in TranscriptionToolInput) (TranscriptionToolOutput, error) {
		var audioBlock message.AudioBlock
		audioBlock.MIMEType = in.MIMEType
		if b64 := strings.TrimSpace(in.AudioBase64); b64 != "" {
			data, err := base64.StdEncoding.DecodeString(b64)
			if err != nil {
				return TranscriptionToolOutput{}, fmt.Errorf("audio: invalid base64 payload: %w", err)
			}
			audioBlock.Data = data
		} else {
			audioBlock.URL = strings.TrimSpace(in.AudioURL)
		}

		resp, err := m.Invoke(ctx, &TranscriptionRequest{
			Input: TranscriptionInput{
				Audio:    audioBlock,
				Prompt:   in.Prompt,
				Language: in.Language,
			},
			Config: TranscriptionConfig{
				Translate: in.Translate,
			},
		})
		if err != nil {
			return TranscriptionToolOutput{}, err
		}

		return TranscriptionToolOutput{
			Text:            resp.Text,
			Language:        resp.Language,
			DurationSeconds: resp.Duration.Seconds(),
			Segments:        resp.Segments,
			Words:           resp.Words,
			Metadata:        resp.Metadata,
		}, nil
	}

	return tool.New(name, title, description, handler, toolCfg.ToolOptions...)
}
