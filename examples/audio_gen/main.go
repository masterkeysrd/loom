// Command audio_gen runs conversational audio and music generation across
// Google GenAI (Lyria 3 & Gemini TTS), OpenAI Chat Audio, and Antigravity.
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
	provider  string
	model     string
	prompt    string
	input     string
	outDir    string
	voice     string
	format    string
	language  string
	audioOnly bool
	tokenFile string
	prod      bool
}

func main() {
	var cfg cliConfig
	flag.StringVar(&cfg.provider, "provider", "genai", "Provider: genai, openai, antigravity")
	flag.StringVar(&cfg.model, "model", "", "Model ID (defaults: lyria-3-clip-preview for genai, gpt-4o-audio-preview for openai, gemini-3.1-flash-tts-preview for antigravity)")
	flag.StringVar(&cfg.prompt, "prompt", "", "Single-turn prompt (if omitted, starts an interactive REPL)")
	flag.StringVar(&cfg.input, "input", "", "Optional local image or audio file to attach on the first turn (e.g. inspiration image for Lyria 3)")
	flag.StringVar(&cfg.outDir, "out", "./out", "Directory to save generated audio files")
	flag.StringVar(&cfg.voice, "voice", "", "Voice name for Gemini/Antigravity TTS (e.g. Kore, Puck) or OpenAI Chat Audio (e.g. alloy, marin)")
	flag.StringVar(&cfg.format, "format", "", "OpenAI audio format (pcm16, wav, mp3, flac, opus, aac)")
	flag.StringVar(&cfg.language, "language", "", "BCP-47 / ISO 639-1 language code for Gemini/Antigravity TTS (e.g. en-US)")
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
	case ".mp3":
		return "audio/mpeg"
	case ".ogg":
		return "audio/ogg"
	case ".flac":
		return "audio/flac"
	case ".aac":
		return "audio/aac"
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
