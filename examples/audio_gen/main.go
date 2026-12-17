// Command audio_gen runs conversational audio/music generation (-mode chat),
// streaming text-to-speech (-mode tts), and streaming speech-to-text (-mode stt)
// across Google GenAI, OpenAI, and Antigravity.
package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/audio"
	loomauth "github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomantigravity "github.com/masterkeysrd/loom/providers/antigravity"
	loomgenai "github.com/masterkeysrd/loom/providers/genai"
	loomopenai "github.com/masterkeysrd/loom/providers/openai"
	"golang.org/x/oauth2"
)

type cliConfig struct {
	mode         string
	provider     string
	model        string
	prompt       string
	input        string
	outDir       string
	voice        string
	format       string
	language     string
	instructions string
	speed        float64
	diarize      bool
	audioOnly    bool
	tokenFile    string
	prod         bool
}

func main() {
	var cfg cliConfig
	flag.StringVar(&cfg.mode, "mode", "chat", "Mode: chat, tts, stt")
	flag.StringVar(&cfg.provider, "provider", "genai", "Provider: genai, openai, antigravity")
	flag.StringVar(&cfg.model, "model", "", "Model ID (chat defaults: lyria-3-clip-preview/gpt-4o-audio-preview/gemini-3.1-flash-tts-preview; tts defaults: gpt-4o-mini-tts/gemini-3.1-flash-tts-preview; stt defaults: gpt-transcribe/gemini-3.5-flash-lite/gemini-3.8-flash)")
	flag.StringVar(&cfg.prompt, "prompt", "", "Single-turn prompt (if omitted in chat/tts, starts an interactive REPL; in stt, optional guiding prompt)")
	flag.StringVar(&cfg.input, "input", "", "Input audio or image file (first-turn attachment in chat mode; audio file in stt mode)")
	flag.StringVar(&cfg.outDir, "out", "./out", "Directory to save generated audio files")
	flag.StringVar(&cfg.voice, "voice", "", "Voice name for Gemini/Antigravity TTS (e.g. Kore, Puck) or OpenAI (e.g. alloy, coral)")
	flag.StringVar(&cfg.format, "format", "", "Audio format (pcm16, wav, mp3, flac, opus, aac; TTS mode defaults to mp3 for OpenAI)")
	flag.StringVar(&cfg.language, "language", "", "BCP-47 / ISO 639-1 language code (e.g. en-US for Gemini/Antigravity TTS, en for STT)")
	flag.StringVar(&cfg.instructions, "instructions", "", "TTS: speaking style instructions")
	flag.Float64Var(&cfg.speed, "speed", 0, "TTS: speaking speed multiplier (e.g. 1.0, 1.25; 0 uses provider default)")
	flag.BoolVar(&cfg.diarize, "diarize", false, "STT: enable speaker diarization")
	flag.BoolVar(&cfg.audioOnly, "audio-only", false, "Gemini/Antigravity: request audio-only output without accompanying text")
	flag.StringVar(&cfg.tokenFile, "token-file", "", "Antigravity token file path (defaults to ~/.config/loom/antigravity_token.json)")
	flag.BoolVar(&cfg.prod, "prod", false, "Antigravity: use production endpoint instead of daily canary")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if err := run(ctx, cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, cfg cliConfig) error {
	switch strings.ToLower(strings.TrimSpace(cfg.mode)) {
	case "", "chat":
		return runChat(ctx, cfg)
	case "tts":
		return runTTS(ctx, cfg)
	case "stt":
		return runSTT(ctx, cfg)
	default:
		return fmt.Errorf("unsupported mode %q (expected chat, tts, or stt)", cfg.mode)
	}
}

func runChat(ctx context.Context, cfg cliConfig) error {
	model, err := buildModel(ctx, cfg)
	if err != nil {
		return err
	}

	var firstAttachment message.Block
	if cfg.input != "" {
		blk, err := loadInputAttachment(cfg.input)
		if err != nil {
			return err
		}
		firstAttachment = blk
	}

	var history message.MessageList
	audioCount := 0

	runTurn := func(prompt string) error {
		var content message.Content
		if prompt != "" {
			content = append(content, &message.TextBlock{Text: prompt})
		}
		if firstAttachment != nil {
			content = append(content, firstAttachment)
			firstAttachment = nil
		}
		userMsg := &message.User{Content: content}
		prevLen := len(history)
		history = append(history, userMsg)

		resp, err := streamTurn(ctx, model, history)
		if err != nil {
			history = history[:prevLen]
			return err
		}
		history = append(history, resp)
		saveAudioBlocks(cfg.outDir, &audioCount, resp)
		return nil
	}

	if cfg.prompt != "" {
		return runTurn(cfg.prompt)
	}

	fmt.Printf("=== Loom Audio Generation (%s / %s) ===\n", cfg.provider, model.Name())
	fmt.Printf("Output directory: %s (type 'exit' to quit)\n", cfg.outDir)

	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n> ")
		if !scanner.Scan() {
			break
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if strings.EqualFold(line, "exit") || strings.EqualFold(line, "quit") {
			break
		}
		if err := runTurn(line); err != nil {
			fmt.Printf("Error: %v\n", err)
		}
	}
	return scanner.Err()
}

func buildModel(ctx context.Context, cfg cliConfig) (*llm.Model, error) {
	switch strings.ToLower(strings.TrimSpace(cfg.provider)) {
	case "genai":
		p, err := loomgenai.NewDefaultProvider(ctx)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "lyria-3-clip-preview"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		isTTS := strings.Contains(strings.ToLower(modelID), "-tts")
		if cfg.voice != "" || cfg.language != "" || cfg.audioOnly || isTTS {
			ext := loomgenai.AudioGeneration{
				Voice:        cfg.voice,
				LanguageCode: cfg.language,
			}
			if cfg.audioOnly || isTTS {
				ext.Modalities = []profile.Modality{profile.ModalityAudio}
			} else {
				ext.Modalities = []profile.Modality{profile.ModalityText, profile.ModalityAudio}
			}
			m = m.WithExtension(ext)
		}
		return m, nil

	case "openai":
		p, err := loomopenai.NewDefaultProvider()
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gpt-4o-audio-preview"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		voice := cfg.voice
		if voice == "" {
			voice = "alloy"
		}
		var ext loomopenai.AudioOutput
		if cfg.format != "" {
			ext = loomopenai.WithAudioOutput(voice, cfg.format)
		} else {
			ext = loomopenai.WithAudioOutput(voice)
		}
		return m.WithExtension(ext), nil

	case "antigravity":
		p, err := newAntigravityProvider(ctx, cfg.tokenFile, cfg.prod)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gemini-3.1-flash-tts-preview"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		isTTS := strings.Contains(strings.ToLower(modelID), "-tts")
		if cfg.voice != "" || cfg.language != "" || cfg.audioOnly || isTTS {
			ext := loomantigravity.AudioGeneration{
				Voice:        cfg.voice,
				LanguageCode: cfg.language,
			}
			if cfg.audioOnly || isTTS {
				ext.Modalities = []profile.Modality{profile.ModalityAudio}
			} else {
				ext.Modalities = []profile.Modality{profile.ModalityText, profile.ModalityAudio}
			}
			m = m.WithExtension(ext)
		}
		return m, nil

	default:
		return nil, fmt.Errorf("unsupported provider %q (expected genai, openai, or antigravity)", cfg.provider)
	}
}

func runTTS(ctx context.Context, cfg cliConfig) error {
	tts, err := buildSpeechModel(ctx, cfg)
	if err != nil {
		return err
	}

	audioCount := 0
	if cfg.prompt != "" {
		return streamSpeechTurn(ctx, tts, cfg, cfg.prompt, &audioCount)
	}

	fmt.Printf("=== Loom Speech Synthesis (%s / %s) ===\n", cfg.provider, tts.Name())
	fmt.Printf("Output directory: %s (type 'exit' to quit)\n", cfg.outDir)

	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n> ")
		if !scanner.Scan() {
			break
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if strings.EqualFold(line, "exit") || strings.EqualFold(line, "quit") {
			break
		}
		if err := streamSpeechTurn(ctx, tts, cfg, line, &audioCount); err != nil {
			fmt.Printf("Error: %v\n", err)
		}
	}
	return scanner.Err()
}

func buildSpeechModel(ctx context.Context, cfg cliConfig) (*audio.SpeechModel, error) {
	if cfg.speed < 0 {
		return nil, fmt.Errorf("speed must be non-negative (got %v)", cfg.speed)
	}
	var speedPtr *float64
	if cfg.speed > 0 {
		s := cfg.speed
		speedPtr = &s
	}

	switch strings.ToLower(strings.TrimSpace(cfg.provider)) {
	case "openai":
		p, err := loomopenai.NewDefaultProvider()
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gpt-4o-mini-tts"
		}
		voice := cfg.voice
		if voice == "" {
			voice = "alloy"
		}
		format := cfg.format
		if format == "" {
			format = "mp3"
		}
		return audio.NewSpeechModel(p, modelID, &audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{
				Voice:    voice,
				Format:   format,
				Speed:    speedPtr,
				Language: cfg.language,
			},
		})

	case "genai":
		p, err := loomgenai.NewDefaultProvider(ctx)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gemini-3.1-flash-tts-preview"
		}
		llmModel, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		isTTS := strings.Contains(strings.ToLower(modelID), "-tts")
		ext := loomgenai.AudioGeneration{
			Voice:        cfg.voice,
			LanguageCode: cfg.language,
		}
		if cfg.audioOnly || isTTS {
			ext.Modalities = []profile.Modality{profile.ModalityAudio}
		} else {
			ext.Modalities = []profile.Modality{profile.ModalityText, profile.ModalityAudio}
		}
		return audio.SpeechFromLLM(llmModel, &audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{
				Voice:    cfg.voice,
				Format:   cfg.format,
				Speed:    speedPtr,
				Language: cfg.language,
			},
			Extensions: map[string]audio.Extension{
				loomgenai.AudioGenerationExtensionID: ext,
			},
		})

	case "antigravity":
		p, err := newAntigravityProvider(ctx, cfg.tokenFile, cfg.prod)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gemini-3.1-flash-tts-preview"
		}
		llmModel, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		isTTS := strings.Contains(strings.ToLower(modelID), "-tts")
		ext := loomantigravity.AudioGeneration{
			Voice:        cfg.voice,
			LanguageCode: cfg.language,
		}
		if cfg.audioOnly || isTTS {
			ext.Modalities = []profile.Modality{profile.ModalityAudio}
		} else {
			ext.Modalities = []profile.Modality{profile.ModalityText, profile.ModalityAudio}
		}
		return audio.SpeechFromLLM(llmModel, &audio.SpeechModelConfig{
			Output: audio.SpeechOutputConfig{
				Voice:    cfg.voice,
				Format:   cfg.format,
				Speed:    speedPtr,
				Language: cfg.language,
			},
			Extensions: map[string]audio.Extension{
				loomantigravity.AudioGenerationExtensionID: ext,
			},
		})

	default:
		return nil, fmt.Errorf("unsupported provider %q (expected genai, openai, or antigravity)", cfg.provider)
	}
}

func streamSpeechTurn(ctx context.Context, tts *audio.SpeechModel, cfg cliConfig, text string, counter *int) error {
	req := &audio.SpeechRequest{
		Input: audio.SpeechInput{
			Text:         text,
			Instructions: cfg.instructions,
		},
	}

	spStream, err := tts.Stream(ctx, req)
	if err != nil {
		return err
	}

	var (
		mimeType      string
		outPath       string
		outFile       *os.File
		bytesWritten  int
		pcmBuf        []byte
		latestMetrics *message.TokenMetrics
	)
	defer func() {
		if outFile != nil {
			_ = outFile.Close()
		}
	}()

	keepRawPCM := strings.EqualFold(strings.TrimSpace(cfg.format), "pcm") ||
		strings.EqualFold(strings.TrimSpace(cfg.format), "pcm16")

	for chunk, err := range spStream {
		if err != nil {
			return err
		}
		if mimeType == "" && chunk.MIMEType != "" {
			mimeType = chunk.MIMEType
		}
		if chunk.Metrics != nil {
			mc := *chunk.Metrics
			latestMetrics = &mc
		}
		if len(chunk.Data) == 0 {
			continue
		}

		if isRawPCMMIME(mimeType) && !keepRawPCM {
			pcmBuf = append(pcmBuf, chunk.Data...)
			continue
		}

		if outFile == nil {
			if err := os.MkdirAll(cfg.outDir, 0o755); err != nil {
				return fmt.Errorf("create output directory %s: %w", cfg.outDir, err)
			}
			*counter++
			ext := extFromAudioMIME(mimeType)
			if ext == ".bin" && cfg.format != "" {
				ext = "." + strings.TrimPrefix(strings.ToLower(strings.TrimSpace(cfg.format)), ".")
			}
			outPath = filepath.Join(cfg.outDir, fmt.Sprintf("speech_%03d%s", *counter, ext))
			f, err := os.Create(outPath)
			if err != nil {
				return fmt.Errorf("create %s: %w", outPath, err)
			}
			outFile = f
		}
		n, err := outFile.Write(chunk.Data)
		bytesWritten += n
		if err != nil {
			return fmt.Errorf("write %s: %w", outPath, err)
		}
	}

	if outFile != nil {
		if err := outFile.Close(); err != nil {
			outFile = nil
			return fmt.Errorf("close %s: %w", outPath, err)
		}
		outFile = nil
		fmt.Printf("[Saved speech: %s (%s, %d bytes)]\n", outPath, mimeType, bytesWritten)
	} else if len(pcmBuf) > 0 {
		if err := os.MkdirAll(cfg.outDir, 0o755); err != nil {
			return fmt.Errorf("create output directory %s: %w", cfg.outDir, err)
		}
		*counter++
		payload := wrapPCMAsWAV(pcmBuf, parsePCMRate(mimeType))
		outPath = filepath.Join(cfg.outDir, fmt.Sprintf("speech_%03d.wav", *counter))
		if err := os.WriteFile(outPath, payload, 0o644); err != nil {
			return fmt.Errorf("write %s: %w", outPath, err)
		}
		fmt.Printf("[Saved speech: %s (%s, %d bytes)]\n", outPath, mimeType, len(payload))
	} else {
		fmt.Println("[No audio chunks returned]")
	}

	if latestMetrics != nil {
		fmt.Printf("\033[90m[Tokens: In=%d, Out=%d, Total=%d]\033[0m\n",
			latestMetrics.Tokens.Input, latestMetrics.Tokens.Output, latestMetrics.TotalTokens)
	}
	return nil
}

func runSTT(ctx context.Context, cfg cliConfig) error {
	inputPath := strings.TrimSpace(cfg.input)
	if inputPath == "" {
		fmt.Print("Audio file path: ")
		scanner := bufio.NewScanner(os.Stdin)
		if scanner.Scan() {
			inputPath = strings.TrimSpace(scanner.Text())
		}
		if err := scanner.Err(); err != nil {
			return err
		}
		if inputPath == "" {
			return errors.New("stt mode requires an input audio file (-input <audio-file>)")
		}
	}

	data, err := os.ReadFile(inputPath)
	if err != nil {
		return fmt.Errorf("read input audio %q: %w", inputPath, err)
	}
	if len(data) == 0 {
		return fmt.Errorf("input audio %q is empty", inputPath)
	}
	mimeType := detectAttachmentMIME(inputPath, data)

	stt, err := buildTranscriptionModel(ctx, cfg)
	if err != nil {
		return err
	}

	req := audio.Clip(data, mimeType)
	req.Input.Language = cfg.language
	req.Input.Prompt = cfg.prompt
	req.Config.Diarize = cfg.diarize

	txStream, err := stt.Stream(ctx, req)
	if err != nil {
		return err
	}

	var (
		textStarted   bool
		segments      []audio.Segment
		detectedLang  string
		duration      time.Duration
		latestMetrics *message.TokenMetrics
	)
	for chunk, err := range txStream {
		if err != nil {
			return err
		}
		if chunk.Text != "" {
			if !textStarted {
				fmt.Printf("\n[%s]:\n", stt.Name())
				textStarted = true
			}
			fmt.Print(chunk.Text)
		}
		if len(chunk.Segments) > 0 {
			segments = append(segments, chunk.Segments...)
		}
		if chunk.Language != "" {
			detectedLang = chunk.Language
		}
		if chunk.Duration > 0 {
			duration = chunk.Duration
		}
		if chunk.Metrics != nil {
			mc := *chunk.Metrics
			latestMetrics = &mc
		}
	}
	if textStarted {
		fmt.Println()
	}

	if len(segments) > 0 {
		fmt.Println("\n[Segments]:")
		for _, seg := range segments {
			if seg.Speaker != "" {
				fmt.Printf("[%s -> %s] %s: %s\n", seg.Start, seg.End, seg.Speaker, seg.Text)
			} else {
				fmt.Printf("[%s -> %s] %s\n", seg.Start, seg.End, seg.Text)
			}
		}
	}
	if detectedLang != "" || duration > 0 {
		fmt.Printf("\033[90m[Language: %s, Duration: %s]\033[0m\n", detectedLang, duration)
	}
	if latestMetrics != nil {
		fmt.Printf("\033[90m[Tokens: In=%d, Out=%d, Total=%d]\033[0m\n",
			latestMetrics.Tokens.Input, latestMetrics.Tokens.Output, latestMetrics.TotalTokens)
	}
	return nil
}

func buildTranscriptionModel(ctx context.Context, cfg cliConfig) (*audio.TranscriptionModel, error) {
	txCfg := &audio.TranscriptionModelConfig{
		Config: audio.TranscriptionConfig{
			Diarize: cfg.diarize,
		},
	}

	switch strings.ToLower(strings.TrimSpace(cfg.provider)) {
	case "openai":
		p, err := loomopenai.NewDefaultProvider()
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gpt-transcribe"
		}
		return audio.NewTranscriptionModel(p, modelID, txCfg)

	case "genai":
		p, err := loomgenai.NewDefaultProvider(ctx)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gemini-3.5-flash-lite"
		}
		llmModel, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		return audio.TranscriptionFromLLM(llmModel, txCfg)

	case "antigravity":
		p, err := newAntigravityProvider(ctx, cfg.tokenFile, cfg.prod)
		if err != nil {
			return nil, err
		}
		modelID := cfg.model
		if modelID == "" {
			modelID = "gemini-3.8-flash"
		}
		llmModel, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, err
		}
		return audio.TranscriptionFromLLM(llmModel, txCfg)

	default:
		return nil, fmt.Errorf("unsupported provider %q (expected genai, openai, or antigravity)", cfg.provider)
	}
}

func newAntigravityProvider(ctx context.Context, tokenFile string, prod bool) (*loomantigravity.Provider, error) {
	if tokenFile == "" {
		if home, err := os.UserHomeDir(); err == nil {
			tokenFile = filepath.Join(home, ".config", "loom", "antigravity_token.json")
		}
	}
	tokenSource := loomauth.EnvTokenSource("ANTIGRAVITY_TOKEN", "GOOGLE_ACCESS_TOKEN")
	if _, err := tokenSource.Token(); err != nil {
		oauthCfg := loomantigravity.NewOAuthConfig(loomantigravity.OAuthOptions{})
		tokenSource = loomauth.NewPersistentTokenSource(ctx, oauthCfg, loomauth.PersistentConfig{
			Load: func() (*oauth2.Token, error) {
				if tokenFile == "" {
					return nil, os.ErrNotExist
				}
				return loomauth.LoadTokenFile(tokenFile)
			},
			Save: func(tok *oauth2.Token) error {
				if tokenFile == "" {
					return nil
				}
				return loomauth.SaveTokenFile(tokenFile, tok)
			},
		})
		if _, err := tokenSource.Token(); err != nil {
			return nil, errors.New("antigravity credentials not found; run `go run ./examples/antigravity --login` or set ANTIGRAVITY_TOKEN")
		}
	}

	agCfg := &loomantigravity.Config{TokenSource: tokenSource}
	if prod {
		agCfg.BaseURL = loomantigravity.DefaultBaseURL
	}
	return loomantigravity.NewProvider(agCfg)
}

func loadInputAttachment(path string) (message.Block, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read input file %q: %w", path, err)
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("input file %q is empty", path)
	}
	mime := detectAttachmentMIME(path, data)
	if strings.HasPrefix(mime, "audio/") {
		return &message.AudioBlock{Data: data, MIMEType: mime}, nil
	}
	return &message.ImageBlock{Data: data, MIMEType: mime}, nil
}

func detectAttachmentMIME(path string, data []byte) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".wav":
		return "audio/wav"
	case ".mp3", ".mpga":
		return "audio/mpeg"
	case ".ogg":
		return "audio/ogg"
	case ".opus":
		return "audio/opus"
	case ".flac":
		return "audio/flac"
	case ".aac":
		return "audio/aac"
	case ".m4a":
		return "audio/mp4"
	case ".webm":
		return "audio/webm"
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".webp":
		return "image/webp"
	case ".gif":
		return "image/gif"
	}
	return http.DetectContentType(data)
}

func streamTurn(ctx context.Context, model *llm.Model, history message.MessageList) (*message.Assistant, error) {
	streamResp, err := model.Stream(ctx, history)
	if err != nil {
		return nil, err
	}

	agg := message.NewAssistantAggregator()
	var textStarted bool
	for chunk, err := range streamResp {
		if err != nil {
			return nil, err
		}
		c := chunk
		agg.Add(&c)

		for _, block := range chunk.Content {
			switch b := block.(type) {
			case *message.TextBlock:
				if b.Text == "" {
					continue
				}
				if !textStarted {
					fmt.Printf("\n[%s]:\n", model.Name())
					textStarted = true
				}
				fmt.Print(b.Text)
			case *message.AudioBlock:
				if b.Transcript == "" {
					continue
				}
				if !textStarted {
					fmt.Printf("\n[%s]:\n", model.Name())
					textStarted = true
				}
				fmt.Print(b.Transcript)
			}
		}
	}
	if textStarted {
		fmt.Println()
	}

	resp, err := agg.Build()
	if err != nil {
		return nil, err
	}
	if resp.Metrics != nil {
		fmt.Printf("\033[90m[Tokens: In=%d, Out=%d, Total=%d]\033[0m\n",
			resp.Metrics.Tokens.Input, resp.Metrics.Tokens.Output, resp.Metrics.TotalTokens)
	}
	return resp, nil
}

func saveAudioBlocks(dir string, counter *int, resp *message.Assistant) {
	audios := resp.Audio()
	if len(audios) == 0 {
		return
	}
	for _, aud := range audios {
		if aud == nil {
			continue
		}
		if len(aud.Data) > 0 {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fmt.Printf("[Failed to create %s: %v]\n", dir, err)
				continue
			}
			*counter++
			payload := aud.Data
			ext := extFromAudioMIME(aud.MIMEType)
			if isRawPCMMIME(aud.MIMEType) {
				payload = wrapPCMAsWAV(aud.Data, parsePCMRate(aud.MIMEType))
				ext = ".wav"
			}
			outPath := filepath.Join(dir, fmt.Sprintf("audio_%03d%s", *counter, ext))
			if err := os.WriteFile(outPath, payload, 0o644); err != nil {
				fmt.Printf("[Failed to save %s: %v]\n", outPath, err)
				continue
			}
			fmt.Printf("[Saved audio: %s (%s, %d bytes)]\n", outPath, aud.MIMEType, len(payload))
		} else if aud.URL != "" {
			fmt.Printf("[Generated audio URL: %s (%s)]\n", aud.URL, aud.MIMEType)
		}
	}
}

func extFromAudioMIME(mimeType string) string {
	base := strings.ToLower(strings.TrimSpace(strings.Split(mimeType, ";")[0]))
	switch base {
	case "audio/mpeg", "audio/mp3":
		return ".mp3"
	case "audio/wav", "audio/x-wav":
		return ".wav"
	case "audio/ogg":
		return ".ogg"
	case "audio/opus":
		return ".opus"
	case "audio/flac":
		return ".flac"
	case "audio/aac":
		return ".aac"
	case "audio/mp4", "audio/m4a", "audio/x-m4a":
		return ".m4a"
	case "audio/webm":
		return ".webm"
	case "audio/pcm", "audio/l16":
		return ".pcm"
	default:
		return ".bin"
	}
}

func isRawPCMMIME(mimeType string) bool {
	base := strings.ToLower(strings.TrimSpace(strings.Split(mimeType, ";")[0]))
	return base == "audio/l16" || base == "audio/pcm"
}

func parsePCMRate(mimeType string) int {
	const defaultRate = 24000
	for _, param := range strings.Split(mimeType, ";")[1:] {
		k, v, ok := strings.Cut(param, "=")
		if !ok {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(k), "rate") {
			if rate, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && rate > 0 {
				return rate
			}
		}
	}
	return defaultRate
}

func wrapPCMAsWAV(pcm []byte, sampleRate int) []byte {
	const (
		numChannels   = 1
		bitsPerSample = 16
	)
	byteRate := sampleRate * numChannels * bitsPerSample / 8
	blockAlign := numChannels * bitsPerSample / 8
	dataSize := len(pcm)

	buf := make([]byte, 44+dataSize)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataSize))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16)
	binary.LittleEndian.PutUint16(buf[20:22], 1)
	binary.LittleEndian.PutUint16(buf[22:24], numChannels)
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(byteRate))
	binary.LittleEndian.PutUint16(buf[32:34], uint16(blockAlign))
	binary.LittleEndian.PutUint16(buf[34:36], bitsPerSample)
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(dataSize))
	copy(buf[44:], pcm)
	return buf
}
