package loomopenai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/audio"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/shared/constant"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

var (
	_ audio.SpeechProvider        = (*Provider)(nil)
	_ audio.TranscriptionProvider = (*Provider)(nil)
	_ audio.Extension             = (*SpeechOptions)(nil)
	_ audio.Extension             = (*TranscriptionOptions)(nil)
)

const (
	// SpeechExtensionID is the unique extension ID for [SpeechOptions].
	SpeechExtensionID = "openai.speech"
	// TranscriptionExtensionID is the unique extension ID for [TranscriptionOptions].
	TranscriptionExtensionID = "openai.transcription"
)

// SpeechOptions configures OpenAI-specific parameters for speech synthesis
// requests via [audio.SpeechRequest.Extensions] or [audio.SpeechModel.WithExtension].
type SpeechOptions struct {
	VoiceID      string `json:"voice_id,omitempty"`
	StreamFormat string `json:"stream_format,omitempty"`
}

// ExtensionID returns [SpeechExtensionID].
func (SpeechOptions) ExtensionID() string { return SpeechExtensionID }

// TranscriptionOptions configures OpenAI-specific parameters for audio
// transcription requests via [audio.TranscriptionRequest.Extensions] or
// [audio.TranscriptionModel.WithExtension].
type TranscriptionOptions struct {
	Temperature            *float64 `json:"temperature,omitempty"`
	ResponseFormat         string   `json:"response_format,omitempty"`
	ChunkingStrategy       string   `json:"chunking_strategy,omitempty"`
	Keywords               []string `json:"keywords,omitempty"`
	Languages              []string `json:"languages,omitempty"`
	KnownSpeakerNames      []string `json:"known_speaker_names,omitempty"`
	KnownSpeakerReferences []string `json:"known_speaker_references,omitempty"`
	Include                []string `json:"include,omitempty"`
}

// ExtensionID returns [TranscriptionExtensionID].
func (TranscriptionOptions) ExtensionID() string { return TranscriptionExtensionID }

// SynthesizeSpeech streams synthesized speech audio for the given request using
// OpenAI's Audio Speech API.
func (p *Provider) SynthesizeSpeech(ctx context.Context, req *audio.SpeechRequest) (audio.SpeechStream, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("openai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("audio: speech request cannot be nil")
	}
	if strings.TrimSpace(req.Input.Text) == "" {
		return nil, fmt.Errorf("openai: speech input text cannot be empty")
	}

	opts := extractSpeechOptions(req)
	params, mimeType := toAudioSpeechParams(req, opts)

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": p.Name(),
				"payload":  params,
			},
		})
	}

	span := trace.SpanFromContext(ctx)
	span.SetAttributes(attribute.String("openai.api.type", "audio.speech"))

	res, err := p.client.Audio.Speech.New(ctx, params)
	if err != nil {
		return nil, classifyError(p.Name(), req.Model, err)
	}
	if res == nil || res.Body == nil {
		return nil, fmt.Errorf("openai: empty speech response")
	}

	contentType := strings.ToLower(res.Header.Get("Content-Type"))
	if strings.Contains(contentType, "text/event-stream") {
		return streamSpeechSSE(res.Body, mimeType), nil
	}
	return streamSpeechRaw(res.Body, mimeType), nil
}

func streamSpeechRaw(body io.ReadCloser, mimeType string) audio.SpeechStream {
	return func(yield func(audio.SpeechChunk, error) bool) {
		defer func() { _ = body.Close() }()

		buf := make([]byte, 16*1024)
		for {
			n, err := body.Read(buf)
			if n > 0 {
				data := make([]byte, n)
				copy(data, buf[:n])
				if !yield(audio.SpeechChunk{
					Data:     data,
					MIMEType: mimeType,
				}, nil) {
					return
				}
			}
			if err == io.EOF {
				yield(audio.SpeechChunk{
					MIMEType: mimeType,
					Done:     true,
				}, nil)
				return
			}
			if err != nil {
				yield(audio.SpeechChunk{}, fmt.Errorf("openai: read speech stream: %w", err))
				return
			}
		}
	}
}

func streamSpeechSSE(body io.ReadCloser, mimeType string) audio.SpeechStream {
	return func(yield func(audio.SpeechChunk, error) bool) {
		defer func() { _ = body.Close() }()

		reader := bufio.NewReader(body)
		for {
			line, readErr := reader.ReadString('\n')
			if line != "" {
				trimmed := strings.TrimRight(line, "\r\n")
				if after, ok := strings.CutPrefix(trimmed, "data:"); ok {
					payload := strings.TrimSpace(after)
					if payload == "[DONE]" {
						yield(audio.SpeechChunk{
							MIMEType: mimeType,
							Done:     true,
						}, nil)
						return
					}
					if payload != "" {
						var ev struct {
							Type  string `json:"type"`
							Audio string `json:"audio"`
							Usage *struct {
								InputTokens  int64 `json:"input_tokens"`
								OutputTokens int64 `json:"output_tokens"`
								TotalTokens  int64 `json:"total_tokens"`
							} `json:"usage"`
						}
						if err := json.Unmarshal([]byte(payload), &ev); err != nil {
							yield(audio.SpeechChunk{}, fmt.Errorf("openai: decode speech sse event: %w", err))
							return
						}
						switch ev.Type {
						case "speech.audio.delta":
							var decoded []byte
							if ev.Audio != "" {
								var err error
								decoded, err = base64.StdEncoding.DecodeString(ev.Audio)
								if err != nil {
									yield(audio.SpeechChunk{}, fmt.Errorf("openai: decode speech audio delta: %w", err))
									return
								}
							}
							if !yield(audio.SpeechChunk{
								Data:     decoded,
								MIMEType: mimeType,
							}, nil) {
								return
							}
						case "speech.audio.done":
							var metrics *message.TokenMetrics
							if ev.Usage != nil && (ev.Usage.TotalTokens > 0 || ev.Usage.InputTokens > 0 || ev.Usage.OutputTokens > 0) {
								total := int(ev.Usage.TotalTokens)
								if total == 0 {
									total = int(ev.Usage.InputTokens + ev.Usage.OutputTokens)
								}
								metrics = &message.TokenMetrics{
									TotalTokens: total,
									Tokens: message.TokenDetails{
										Input:  int(ev.Usage.InputTokens),
										Output: int(ev.Usage.OutputTokens),
									},
								}
							}
							yield(audio.SpeechChunk{
								MIMEType: mimeType,
								Done:     true,
								Metrics:  metrics,
							}, nil)
							return
						}
					}
				}
			}

			if readErr == io.EOF {
				yield(audio.SpeechChunk{
					MIMEType: mimeType,
					Done:     true,
				}, nil)
				return
			}
			if readErr != nil {
				yield(audio.SpeechChunk{}, fmt.Errorf("openai: read speech sse stream: %w", readErr))
				return
			}
		}
	}
}

func toAudioSpeechParams(req *audio.SpeechRequest, opts SpeechOptions) (openai.AudioSpeechNewParams, string) {
	format, mimeType := normalizeSpeechFormat(req.Output.Format)

	var voice openai.AudioSpeechNewParamsVoiceUnion
	if opts.VoiceID != "" {
		voice = openai.AudioSpeechNewParamsVoiceUnion{
			OfAudioSpeechNewsVoiceID: &openai.AudioSpeechNewParamsVoiceID{
				ID: opts.VoiceID,
			},
		}
	} else {
		v := strings.TrimSpace(req.Output.Voice)
		if v == "" {
			v = "alloy"
		}
		voice = openai.AudioSpeechNewParamsVoiceUnion{
			OfString: openai.String(v),
		}
	}

	params := openai.AudioSpeechNewParams{
		Input:          req.Input.Text,
		Model:          openai.SpeechModel(req.Model),
		Voice:          voice,
		ResponseFormat: format,
	}

	if req.Input.Instructions != "" {
		params.Instructions = openai.String(req.Input.Instructions)
	}
	if req.Output.Speed != nil {
		params.Speed = openai.Float(*req.Output.Speed)
	}
	if opts.StreamFormat != "" {
		params.StreamFormat = openai.AudioSpeechNewParamsStreamFormat(opts.StreamFormat)
	}

	return params, mimeType
}

func normalizeSpeechFormat(format string) (openai.AudioSpeechNewParamsResponseFormat, string) {
	f := strings.ToLower(strings.TrimSpace(format))
	if idx := strings.IndexByte(f, ';'); idx >= 0 {
		f = strings.TrimSpace(f[:idx])
	}
	switch f {
	case "", "mp3", "audio/mpeg", "audio/mp3":
		return openai.AudioSpeechNewParamsResponseFormatMP3, "audio/mpeg"
	case "opus", "audio/opus":
		return openai.AudioSpeechNewParamsResponseFormatOpus, "audio/opus"
	case "aac", "audio/aac":
		return openai.AudioSpeechNewParamsResponseFormatAAC, "audio/aac"
	case "flac", "audio/flac", "audio/x-flac":
		return openai.AudioSpeechNewParamsResponseFormatFLAC, "audio/flac"
	case "wav", "audio/wav", "audio/x-wav", "audio/wave":
		return openai.AudioSpeechNewParamsResponseFormatWAV, "audio/wav"
	case "pcm", "pcm16", "audio/pcm", "audio/l16":
		return openai.AudioSpeechNewParamsResponseFormatPCM, "audio/pcm"
	default:
		trimmed := strings.TrimPrefix(f, "audio/")
		return openai.AudioSpeechNewParamsResponseFormat(trimmed), "audio/" + trimmed
	}
}

func extractSpeechOptions(req *audio.SpeechRequest) SpeechOptions {
	if req == nil || req.Extensions == nil {
		return SpeechOptions{}
	}
	ext, ok := req.Extensions[SpeechExtensionID]
	if !ok || ext == nil {
		return SpeechOptions{}
	}
	switch o := ext.(type) {
	case SpeechOptions:
		return o
	case *SpeechOptions:
		if o != nil {
			return *o
		}
	}
	return SpeechOptions{}
}

// TranscribeAudio transcribes audio using OpenAI's Audio Transcriptions API.
func (p *Provider) TranscribeAudio(ctx context.Context, req *audio.TranscriptionRequest) (audio.TranscriptionStream, error) {
	if p == nil || p.client == nil {
		return nil, fmt.Errorf("openai: client is not initialized")
	}
	if req == nil {
		return nil, fmt.Errorf("audio: transcription request cannot be nil")
	}
	if req.Config.Translate {
		return nil, fmt.Errorf("openai: audio translation endpoint is deprecated; use audio.TranscriptionFromLLM instead")
	}
	if err := p.validateTranscriptionInput(req); err != nil {
		return nil, err
	}

	opts := extractTranscriptionOptions(req)
	mimeType := resolveAudioMIMEType(req.Input.Audio)
	file := openai.File(bytes.NewReader(req.Input.Audio.Data), filenameFromAudioMIME(mimeType), mimeType)
	span := trace.SpanFromContext(ctx)

	params, responseFormat := toAudioTranscriptionParams(req, opts, file)
	if isNonStreamingTranscription(req, responseFormat) {
		return p.transcribeAudioSync(ctx, req, params, responseFormat, span)
	}

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": p.Name(),
				"payload":  params,
			},
		})
	}
	span.SetAttributes(attribute.String("openai.api.type", "audio.transcriptions.stream"))

	txStream := p.client.Audio.Transcriptions.NewStreaming(ctx, params)
	if err := txStream.Err(); err != nil {
		_ = txStream.Close()
		return nil, classifyError(p.Name(), req.Model, err)
	}

	return func(yield func(audio.TranscriptionChunk, error) bool) {
		defer func() { _ = txStream.Close() }()

		var sawDelta bool
		for txStream.Next() {
			event := txStream.Current()
			switch event.Type {
			case "transcript.text.delta":
				ev := event.AsTranscriptTextDelta()
				if ev.Delta != "" {
					sawDelta = true
				}
				if !yield(audio.TranscriptionChunk{
					Text: ev.Delta,
				}, nil) {
					return
				}
			case "transcript.text.segment":
				ev := event.AsTranscriptTextSegment()
				if !yield(audio.TranscriptionChunk{
					Segments: []audio.Segment{
						{
							ID:      ev.ID,
							Start:   secondsToDuration(ev.Start),
							End:     secondsToDuration(ev.End),
							Text:    ev.Text,
							Speaker: ev.Speaker,
						},
					},
				}, nil) {
					return
				}
			case "transcript.text.done":
				ev := event.AsTranscriptTextDone()
				chunk := audio.TranscriptionChunk{
					Done: true,
				}
				if !sawDelta {
					chunk.Text = ev.Text
				}
				if len(ev.Languages) > 0 {
					chunk.Language = ev.Languages[0].Code
				}
				if ev.Usage.TotalTokens > 0 || ev.Usage.InputTokens > 0 || ev.Usage.OutputTokens > 0 {
					total := int(ev.Usage.TotalTokens)
					if total == 0 {
						total = int(ev.Usage.InputTokens + ev.Usage.OutputTokens)
					}
					chunk.Metrics = &message.TokenMetrics{
						TotalTokens: total,
						Tokens: message.TokenDetails{
							Input:  int(ev.Usage.InputTokens),
							Output: int(ev.Usage.OutputTokens),
						},
					}
				}
				if !yield(chunk, nil) {
					return
				}
			}
		}

		if err := txStream.Err(); err != nil {
			yield(audio.TranscriptionChunk{}, classifyError(p.Name(), req.Model, err))
		}
	}, nil
}

func (p *Provider) transcribeAudioSync(
	ctx context.Context,
	req *audio.TranscriptionRequest,
	params openai.AudioTranscriptionNewParams,
	responseFormat string,
	span trace.Span,
) (audio.TranscriptionStream, error) {
	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": p.Name(),
				"payload":  params,
			},
		})
	}
	span.SetAttributes(attribute.String("openai.api.type", "audio.transcriptions"))

	var rawBytes []byte
	if _, err := p.client.Audio.Transcriptions.New(ctx, params, option.WithResponseBodyInto(&rawBytes)); err != nil {
		return nil, classifyError(p.Name(), req.Model, err)
	}

	chunk, err := parseTranscriptionBody(rawBytes, responseFormat)
	if err != nil {
		return nil, err
	}

	return singleTranscriptionChunkStream(chunk), nil
}

func singleTranscriptionChunkStream(chunk audio.TranscriptionChunk) audio.TranscriptionStream {
	return func(yield func(audio.TranscriptionChunk, error) bool) {
		yield(chunk, nil)
	}
}

func parseTranscriptionBody(rawBytes []byte, responseFormat string) (audio.TranscriptionChunk, error) {
	switch responseFormat {
	case "text", "srt", "vtt":
		return audio.TranscriptionChunk{
			Text: string(rawBytes),
			Done: true,
		}, nil

	case "diarized_json":
		var diarized struct {
			Text     string  `json:"text"`
			Duration float64 `json:"duration"`
			Language string  `json:"language"`
			Segments []struct {
				ID      string  `json:"id"`
				Start   float64 `json:"start"`
				End     float64 `json:"end"`
				Text    string  `json:"text"`
				Speaker string  `json:"speaker"`
			} `json:"segments"`
			Usage openai.TranscriptionUsageUnion `json:"usage"`
		}
		if err := json.Unmarshal(rawBytes, &diarized); err != nil {
			return audio.TranscriptionChunk{}, fmt.Errorf("openai: decode diarized transcription response: %w", err)
		}
		segments := make([]audio.Segment, len(diarized.Segments))
		for i, seg := range diarized.Segments {
			segments[i] = audio.Segment{
				ID:      seg.ID,
				Start:   secondsToDuration(seg.Start),
				End:     secondsToDuration(seg.End),
				Text:    seg.Text,
				Speaker: seg.Speaker,
			}
		}
		return audio.TranscriptionChunk{
			Text:     diarized.Text,
			Language: diarized.Language,
			Duration: secondsToDuration(diarized.Duration),
			Segments: segments,
			Metrics:  transcriptionUsageToMetrics(diarized.Usage.InputTokens, diarized.Usage.OutputTokens, diarized.Usage.TotalTokens),
			Done:     true,
		}, nil

	default:
		var res openai.AudioTranscriptionNewResponseUnion
		if err := json.Unmarshal(rawBytes, &res); err != nil {
			return audio.TranscriptionChunk{}, fmt.Errorf("openai: decode transcription response: %w", err)
		}
		language := res.Language
		if language == "" && len(res.Languages) > 0 {
			language = res.Languages[0].Code
		}
		segments := make([]audio.Segment, len(res.Segments))
		for i, seg := range res.Segments {
			segments[i] = audio.Segment{
				ID:    strconv.FormatInt(seg.ID, 10),
				Start: secondsToDuration(seg.Start),
				End:   secondsToDuration(seg.End),
				Text:  seg.Text,
			}
		}
		words := make([]audio.Word, len(res.Words))
		for i, w := range res.Words {
			words[i] = audio.Word{
				Start: secondsToDuration(w.Start),
				End:   secondsToDuration(w.End),
				Word:  w.Word,
			}
		}
		return audio.TranscriptionChunk{
			Text:     res.Text,
			Language: language,
			Duration: secondsToDuration(res.Duration),
			Segments: segments,
			Words:    words,
			Metrics:  transcriptionUsageToMetrics(res.Usage.InputTokens, res.Usage.OutputTokens, res.Usage.TotalTokens),
			Done:     true,
		}, nil
	}
}

func transcriptionUsageToMetrics(inputTokens, outputTokens, totalTokens int64) *message.TokenMetrics {
	if totalTokens == 0 && inputTokens == 0 && outputTokens == 0 {
		return nil
	}
	total := int(totalTokens)
	if total == 0 {
		total = int(inputTokens + outputTokens)
	}
	return &message.TokenMetrics{
		TotalTokens: total,
		Tokens: message.TokenDetails{
			Input:  int(inputTokens),
			Output: int(outputTokens),
		},
	}
}

func (p *Provider) validateTranscriptionInput(req *audio.TranscriptionRequest) error {
	if prof, ok := p.GetProfile(req.Model); ok {
		if prof.HasInputModalities() && !prof.SupportsInputModality(profile.ModalityAudio) {
			return profile.NewUnsupportedModalityError(
				p.Name(),
				req.Model,
				profile.ModalityAudio,
				"model profile does not list audio input modality",
			)
		}
	}

	if len(req.Input.Audio.Data) > 0 {
		return nil
	}
	if req.Input.Audio.URL != "" {
		return profile.NewUnsupportedModalityError(
			p.Name(),
			req.Model,
			profile.ModalityAudio,
			"openai audio transcription API requires inline audio data, not URLs",
		)
	}
	return profile.NewUnsupportedModalityError(
		p.Name(),
		req.Model,
		profile.ModalityAudio,
		"audio block is empty: missing both data and url",
	)
}

func toAudioTranscriptionParams(req *audio.TranscriptionRequest, opts TranscriptionOptions, file io.Reader) (openai.AudioTranscriptionNewParams, string) {
	responseFormat := strings.ToLower(strings.TrimSpace(opts.ResponseFormat))
	if responseFormat == "" {
		if req.Config.Diarize {
			responseFormat = string(openai.AudioResponseFormatDiarizedJSON)
		} else if len(req.Config.Timestamps) > 0 {
			responseFormat = string(openai.AudioResponseFormatVerboseJSON)
		}
	}

	params := openai.AudioTranscriptionNewParams{
		File:  file,
		Model: openai.AudioModel(req.Model),
	}

	if req.Input.Prompt != "" {
		params.Prompt = openai.String(req.Input.Prompt)
	}
	if req.Input.Language != "" {
		params.Language = openai.String(req.Input.Language)
	}
	if opts.Temperature != nil {
		params.Temperature = openai.Float(*opts.Temperature)
	}
	if responseFormat != "" {
		params.ResponseFormat = openai.AudioResponseFormat(responseFormat)
	}
	if len(req.Config.Timestamps) > 0 {
		granularities := make([]string, len(req.Config.Timestamps))
		for i, g := range req.Config.Timestamps {
			granularities[i] = string(g)
		}
		params.TimestampGranularities = granularities
	}
	switch strings.ToLower(strings.TrimSpace(opts.ChunkingStrategy)) {
	case "auto":
		params.ChunkingStrategy = openai.AudioTranscriptionNewParamsChunkingStrategyUnion{
			OfAuto: constant.ValueOf[constant.Auto](),
		}
	case "server_vad":
		params.ChunkingStrategy = openai.AudioTranscriptionNewParamsChunkingStrategyUnion{
			OfAudioTranscriptionNewsChunkingStrategyVadConfig: &openai.AudioTranscriptionNewParamsChunkingStrategyVadConfig{
				Type: "server_vad",
			},
		}
	}
	if len(opts.Keywords) > 0 {
		params.Keywords = opts.Keywords
	}
	if len(opts.Languages) > 0 {
		params.Languages = opts.Languages
	}
	if len(opts.KnownSpeakerNames) > 0 {
		params.KnownSpeakerNames = opts.KnownSpeakerNames
	}
	if len(opts.KnownSpeakerReferences) > 0 {
		params.KnownSpeakerReferences = opts.KnownSpeakerReferences
	}
	if len(opts.Include) > 0 {
		include := make([]openai.TranscriptionInclude, len(opts.Include))
		for i, inc := range opts.Include {
			include[i] = openai.TranscriptionInclude(inc)
		}
		params.Include = include
	}

	return params, responseFormat
}

func isNonStreamingTranscription(req *audio.TranscriptionRequest, responseFormat string) bool {
	if len(req.Config.Timestamps) > 0 || req.Config.Diarize {
		return true
	}
	switch responseFormat {
	case string(openai.AudioResponseFormatVerboseJSON),
		string(openai.AudioResponseFormatDiarizedJSON),
		string(openai.AudioResponseFormatText),
		string(openai.AudioResponseFormatSRT),
		string(openai.AudioResponseFormatVTT):
		return true
	default:
		return false
	}
}

func extractTranscriptionOptions(req *audio.TranscriptionRequest) TranscriptionOptions {
	if req == nil || req.Extensions == nil {
		return TranscriptionOptions{}
	}
	ext, ok := req.Extensions[TranscriptionExtensionID]
	if !ok || ext == nil {
		return TranscriptionOptions{}
	}
	switch o := ext.(type) {
	case TranscriptionOptions:
		return o
	case *TranscriptionOptions:
		if o != nil {
			return *o
		}
	}
	return TranscriptionOptions{}
}

func resolveAudioMIMEType(block message.AudioBlock) string {
	if mimeType := strings.TrimSpace(block.MIMEType); mimeType != "" {
		return mimeType
	}
	if len(block.Data) > 0 {
		if detected := http.DetectContentType(block.Data); strings.HasPrefix(detected, "audio/") {
			return detected
		}
	}
	return "audio/wav"
}

func filenameFromAudioMIME(mimeType string) string {
	mediaType := strings.ToLower(strings.TrimSpace(mimeType))
	if idx := strings.IndexByte(mediaType, ';'); idx >= 0 {
		mediaType = strings.TrimSpace(mediaType[:idx])
	}
	switch mediaType {
	case "audio/wav", "audio/x-wav", "audio/wave":
		return "audio.wav"
	case "audio/mpeg", "audio/mp3":
		return "audio.mp3"
	case "audio/webm", "video/webm":
		return "audio.webm"
	case "audio/ogg", "application/ogg":
		return "audio.ogg"
	case "audio/flac", "audio/x-flac":
		return "audio.flac"
	case "audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aac":
		return "audio.m4a"
	case "audio/mpga":
		return "audio.mpga"
	default:
		return "audio.wav"
	}
}

func secondsToDuration(sec float64) time.Duration {
	if sec <= 0 {
		return 0
	}
	return time.Duration(math.Round(sec * float64(time.Second)))
}
