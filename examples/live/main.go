// Command live demonstrates full-duplex bidirectional voice and multimodal
// sessions across Google Gemini Live and OpenAI Realtime without CGo audio
// hardware dependencies.
package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomgenai "github.com/masterkeysrd/loom/providers/genai"
	loomopenai "github.com/masterkeysrd/loom/providers/openai"
	"github.com/masterkeysrd/loom/tool"
)

const defaultInstructions = "You are a concise, helpful voice assistant. Use get_current_time when asked for the time."

type cliConfig struct {
	provider     string
	model        string
	voice        string
	instructions string
	prompt       string
	input        string
	outDir       string
	textOnly     bool
	web          bool
	addr         string
}

type wavAudio struct {
	pcm        []byte
	sampleRate int
	channels   int
}

func main() {
	var cfg cliConfig
	flag.StringVar(&cfg.provider, "provider", "genai", "Provider: genai or openai")
	flag.StringVar(&cfg.model, "model", "", "Model ID (defaults: gemini-3.1-flash-live-preview for genai, gpt-realtime for openai)")
	flag.StringVar(&cfg.voice, "voice", "", "Voice name (defaults: Kore for genai, alloy for openai)")
	flag.StringVar(&cfg.instructions, "instructions", defaultInstructions, "System instructions for the live session")
	flag.StringVar(&cfg.prompt, "prompt", "", "One-shot text prompt (if omitted along with -input, starts an interactive REPL)")
	flag.StringVar(&cfg.input, "input", "", "Optional path to a 16-bit PCM .wav file to stream as audio input")
	flag.StringVar(&cfg.outDir, "out", "./out", "Output directory for saving spoken .wav replies")
	flag.BoolVar(&cfg.textOnly, "text-only", false, "Request text-only assistant responses ([profile.ModalityText])")
	flag.BoolVar(&cfg.web, "web", false, "Start a local browser UI with microphone and speaker support")
	flag.StringVar(&cfg.addr, "addr", "127.0.0.1:8090", "HTTP listen address for -web mode")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if err := run(ctx, cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, cfg cliConfig) error {
	var inputAudio *wavAudio
	if !cfg.web && strings.TrimSpace(cfg.input) != "" {
		wav, err := loadPCMWAV(cfg.input)
		if err != nil {
			return err
		}
		inputAudio = wav
	}

	model, err := buildLiveModel(ctx, cfg, inputAudio)
	if err != nil {
		return err
	}

	timeTool, err := newCurrentTimeTool()
	if err != nil {
		return err
	}

	configured := model.
		BindTools(timeTool).
		WithAutoTools(true).
		WithHistory(true)

	if cfg.web {
		return runWebServer(ctx, cfg, configured)
	}

	session, err := configured.Connect(ctx, nil)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := session.Close(); closeErr != nil {
			fmt.Fprintf(os.Stderr, "close live session: %v\n", closeErr)
		}
	}()

	readyCh := make(chan struct{})
	turnDone := make(chan struct{}, 16)
	eventsDone := make(chan error, 1)

	go consumeEvents(session, cfg.outDir, readyCh, turnDone, eventsDone)

	select {
	case <-readyCh:
	case err := <-eventsDone:
		if err != nil {
			return err
		}
		return errors.New("live session ended before becoming ready")
	case <-ctx.Done():
		return ctx.Err()
	}

	if inputAudio != nil {
		if err := streamWAVInput(ctx, session, inputAudio); err != nil {
			return err
		}
	}
	if strings.TrimSpace(cfg.prompt) != "" {
		if err := session.Send(ctx, message.NewUserText(cfg.prompt)); err != nil {
			return fmt.Errorf("send prompt: %w", err)
		}
	}

	if inputAudio != nil || strings.TrimSpace(cfg.prompt) != "" {
		select {
		case <-turnDone:
		case err := <-eventsDone:
			if err != nil {
				return err
			}
		case <-ctx.Done():
			return ctx.Err()
		}
		printHistorySummary(session)
		return nil
	}

	err = runREPL(ctx, session, cfg, model.Name(), eventsDone)
	printHistorySummary(session)
	return err
}

func buildLiveModel(ctx context.Context, cfg cliConfig, inputAudio *wavAudio) (*live.Model, error) {
	providerName := strings.ToLower(strings.TrimSpace(cfg.provider))

	modalities := []profile.Modality{profile.ModalityAudio}
	if cfg.textOnly {
		modalities = []profile.Modality{profile.ModalityText}
	}

	var (
		provider live.Provider
		modelID  = strings.TrimSpace(cfg.model)
		voice    = strings.TrimSpace(cfg.voice)
		inRate   = 16000
		tdMode   = "auto"
	)

	switch providerName {
	case "genai":
		p, err := loomgenai.NewDefaultProvider(ctx)
		if err != nil {
			return nil, err
		}
		provider = p
		if modelID == "" {
			modelID = "gemini-3.1-flash-live-preview"
		}
		if voice == "" {
			voice = "Kore"
		}

	case "openai":
		p, err := loomopenai.NewDefaultProvider()
		if err != nil {
			return nil, err
		}
		provider = p
		if modelID == "" {
			modelID = "gpt-realtime"
		}
		if voice == "" {
			voice = "alloy"
		}
		inRate = 24000
		if inputAudio != nil {
			tdMode = "manual"
		}

	default:
		return nil, fmt.Errorf("unsupported provider %q (expected genai or openai)", cfg.provider)
	}

	inChannels := 1
	if inputAudio != nil {
		if inputAudio.sampleRate > 0 {
			inRate = inputAudio.sampleRate
		}
		if inputAudio.channels > 0 {
			inChannels = inputAudio.channels
		}
	}

	return live.NewModel(provider, modelID, &live.ModelConfig{
		Instructions: cfg.instructions,
		Config: live.SessionConfig{
			Modalities: modalities,
			Voice:      voice,
			InputFormat: live.AudioFormat{
				Encoding:   "pcm16",
				SampleRate: inRate,
				Channels:   inChannels,
			},
			OutputFormat: live.AudioFormat{
				Encoding:   "pcm16",
				SampleRate: 24000,
			},
			TranscribeIn:  true,
			TranscribeOut: true,
			TurnDetection: &live.TurnDetection{
				Mode:            tdMode,
				SilenceDuration: 500 * time.Millisecond,
			},
		},
	})
}

func newCurrentTimeTool() (*tool.Tool, error) {
	type currentTimeInput struct {
		Timezone string `json:"timezone,omitempty" jsonschema:"Optional IANA timezone name (e.g. America/New_York, UTC). Defaults to local time."`
	}

	return tool.New(
		"get_current_time",
		"Get Current Time",
		"Returns the current date and time in the specified IANA timezone or local time.",
		func(_ context.Context, in currentTimeInput) (string, error) {
			loc := time.Local
			if tz := strings.TrimSpace(in.Timezone); tz != "" {
				loaded, err := time.LoadLocation(tz)
				if err != nil {
					return "", fmt.Errorf("invalid timezone %q: %w", tz, err)
				}
				loc = loaded
			}
			return time.Now().In(loc).Format(time.RFC3339), nil
		},
	)
}

func consumeEvents(
	session *live.Session,
	outDir string,
	readyCh chan<- struct{},
	turnDone chan<- struct{},
	eventsDone chan<- error,
) {
	var (
		readyOnce         bool
		textStarted       bool
		turnCount         int
		turnPCM           []byte
		turnMIME          string
		pendingTranscript = make(map[message.Role]string)
	)

	flushText := func() {
		if textStarted {
			fmt.Println()
			textStarted = false
		}
	}

	flushPendingTranscripts := func() {
		for _, role := range []message.Role{message.RoleUser, message.RoleAssistant} {
			if txt := pendingTranscript[role]; txt != "" {
				fmt.Printf("[%s transcript]: %s\n", role, txt)
				delete(pendingTranscript, role)
			}
		}
	}

	for ev, err := range session.Events() {
		if err != nil {
			flushText()
			flushPendingTranscripts()
			eventsDone <- err
			return
		}

		switch e := ev.(type) {
		case *live.ReadyEvent:
			fmt.Printf("[Live session ready: %s]\n", e.SessionID)
			if !readyOnce {
				readyOnce = true
				close(readyCh)
			}

		case *live.ChunkEvent:
			for _, blk := range e.Chunk.Content {
				switch b := blk.(type) {
				case *message.TextBlock:
					if b == nil || b.Text == "" {
						continue
					}
					if !textStarted {
						fmt.Print("[Assistant]: ")
						textStarted = true
					}
					fmt.Print(b.Text)
				case *message.AudioBlock:
					if b == nil || len(b.Data) == 0 {
						continue
					}
					turnPCM = append(turnPCM, b.Data...)
					if b.MIMEType != "" {
						turnMIME = b.MIMEType
					}
				case *message.ToolCall:
					if b == nil {
						continue
					}
					flushText()
					fmt.Printf("[Tool Call: %s]\n", b.Name)
				}
			}

		case *live.TranscriptEvent:
			if e.Text == "" {
				continue
			}
			flushText()
			if e.Final {
				full := e.Text
				if prev := pendingTranscript[e.Role]; prev != "" && !strings.HasPrefix(full, prev) {
					full = prev + full
				}
				delete(pendingTranscript, e.Role)
				fmt.Printf("[%s transcript]: %s\n", e.Role, full)
			} else {
				pendingTranscript[e.Role] += e.Text
			}

		case *live.ToolResultEvent:
			flushText()
			for _, res := range e.Results {
				if res == nil {
					continue
				}
				status := "ok"
				if res.IsError {
					status = "error"
				}
				fmt.Printf("[Tool Result: %s (%s) -> %s]\n", res.Name, status, res.Content.Text())
			}

		case *live.InterruptedEvent:
			flushText()
			flushPendingTranscripts()
			turnPCM = nil
			turnMIME = ""
			if e.Reason != "" {
				fmt.Printf("[Interrupted: %s]\n", e.Reason)
			} else {
				fmt.Println("[Interrupted]")
			}

		case *live.TurnCompleteEvent:
			flushText()
			flushPendingTranscripts()
			if len(turnPCM) > 0 {
				if err := os.MkdirAll(outDir, 0o755); err != nil {
					fmt.Fprintf(os.Stderr, "create output directory %s: %v\n", outDir, err)
				} else {
					turnCount++
					sampleRate := parsePCMRate(turnMIME)
					wavBytes, wavErr := wrapPCMAsWAV(turnPCM, sampleRate)
					if wavErr != nil {
						fmt.Fprintf(os.Stderr, "encode wav: %v\n", wavErr)
					} else {
						outPath := filepath.Join(outDir, fmt.Sprintf("live_%03d.wav", turnCount))
						if writeErr := os.WriteFile(outPath, wavBytes, 0o644); writeErr != nil {
							fmt.Fprintf(os.Stderr, "write %s: %v\n", outPath, writeErr)
						} else {
							fmt.Printf("[Saved audio: %s (%d Hz, %d bytes)]\n", outPath, sampleRate, len(wavBytes))
						}
					}
				}
				turnPCM = nil
				turnMIME = ""
			}
			if e.Metrics != nil {
				fmt.Printf("[Tokens: In=%d, Out=%d, Total=%d]\n",
					e.Metrics.Tokens.Input, e.Metrics.Tokens.Output, e.Metrics.TotalTokens)
			}
			select {
			case turnDone <- struct{}{}:
			default:
			}
		}
	}

	flushText()
	flushPendingTranscripts()
	eventsDone <- nil
}

func runREPL(ctx context.Context, session *live.Session, cfg cliConfig, modelName string, eventsDone <-chan error) error {
	fmt.Printf("=== Loom Live Session (%s / %s) ===\n", cfg.provider, modelName)
	fmt.Printf("Output directory: %s\n", cfg.outDir)
	fmt.Println("Type a message, '/interrupt' to barge in, or 'exit' to quit.")

	lineCh := make(chan string)
	scanErrCh := make(chan error, 1)
	go func() {
		scanner := bufio.NewScanner(os.Stdin)
		for {
			fmt.Print("\n> ")
			if !scanner.Scan() {
				scanErrCh <- scanner.Err()
				return
			}
			select {
			case lineCh <- scanner.Text():
			case <-ctx.Done():
				return
			}
		}
	}()

	for {
		select {
		case <-ctx.Done():
			return nil
		case err := <-eventsDone:
			return err
		case err := <-scanErrCh:
			return err
		case rawLine := <-lineCh:
			line := strings.TrimSpace(rawLine)
			if line == "" {
				continue
			}
			if strings.EqualFold(line, "exit") || strings.EqualFold(line, "quit") {
				return nil
			}
			if strings.EqualFold(line, "/interrupt") {
				if err := session.Interrupt(ctx); err != nil {
					fmt.Printf("Interrupt error: %v\n", err)
				}
				continue
			}
			if err := session.Send(ctx, message.NewUserText(line)); err != nil {
				fmt.Printf("Send error: %v\n", err)
			}
		}
	}
}

func streamWAVInput(ctx context.Context, session *live.Session, wav *wavAudio) error {
	mimeType := fmt.Sprintf("audio/pcm;rate=%d", wav.sampleRate)
	frameBytes := max(wav.channels*2, 2)
	chunkSize := (wav.sampleRate / 10) * frameBytes
	if chunkSize <= 0 {
		chunkSize = 4096
	}

	for off := 0; off < len(wav.pcm); off += chunkSize {
		end := min(off+chunkSize, len(wav.pcm))
		if err := session.Send(ctx, message.NewUser(&message.AudioBlock{
			Data:     wav.pcm[off:end],
			MIMEType: mimeType,
		})); err != nil {
			return fmt.Errorf("send audio chunk: %w", err)
		}
	}

	if err := session.Commit(ctx); err != nil {
		return fmt.Errorf("commit audio input: %w", err)
	}
	fmt.Printf("[Streamed %d bytes (%d Hz, %d ch) and committed turn]\n", len(wav.pcm), wav.sampleRate, wav.channels)
	return nil
}

func printHistorySummary(session *live.Session) {
	if hist := session.History(); len(hist) > 0 {
		fmt.Printf("[Session history: %d message(s)]\n", len(hist))
	}
}

func loadPCMWAV(path string) (*wavAudio, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read wav %q: %w", path, err)
	}
	if len(data) < 44 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, fmt.Errorf("invalid wav header in %q", path)
	}

	var (
		hasFmt     bool
		sampleRate int
		channels   int
		pcm        []byte
	)

	for offset := 12; offset+8 <= len(data); {
		chunkID := string(data[offset : offset+4])
		chunkSize := int(binary.LittleEndian.Uint32(data[offset+4 : offset+8]))
		payloadStart := offset + 8
		if chunkSize < 0 || payloadStart > len(data) {
			break
		}
		payloadEnd := min(payloadStart+chunkSize, len(data))

		switch chunkID {
		case "fmt ":
			if payloadEnd-payloadStart < 16 {
				return nil, fmt.Errorf("invalid fmt chunk in %q", path)
			}
			audioFormat := binary.LittleEndian.Uint16(data[payloadStart : payloadStart+2])
			channels = int(binary.LittleEndian.Uint16(data[payloadStart+2 : payloadStart+4]))
			sampleRate = int(binary.LittleEndian.Uint32(data[payloadStart+4 : payloadStart+8]))
			bitsPerSample := int(binary.LittleEndian.Uint16(data[payloadStart+14 : payloadStart+16]))
			if audioFormat != 1 || bitsPerSample != 16 || channels < 1 || sampleRate <= 0 {
				return nil, fmt.Errorf("unsupported wav format in %q (require 16-bit PCM, got fmt=%d bits=%d ch=%d rate=%d)",
					path, audioFormat, bitsPerSample, channels, sampleRate)
			}
			hasFmt = true
		case "data":
			pcm = data[payloadStart:payloadEnd]
		}

		next := payloadStart + chunkSize
		if chunkSize%2 == 1 {
			next++
		}
		if next <= offset {
			break
		}
		offset = next
	}

	if !hasFmt || len(pcm) == 0 {
		return nil, fmt.Errorf("wav file %q missing fmt or pcm data", path)
	}
	return &wavAudio{
		pcm:        pcm,
		sampleRate: sampleRate,
		channels:   channels,
	}, nil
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

func wrapPCMAsWAV(pcm []byte, sampleRate int) ([]byte, error) {
	const (
		numChannels   = 1
		bitsPerSample = 16
	)
	if sampleRate <= 0 {
		sampleRate = 24000
	}
	dataSize := len(pcm)
	if dataSize > math.MaxUint32-36 {
		return nil, fmt.Errorf("pcm payload too large (%d bytes)", dataSize)
	}
	byteRate := sampleRate * numChannels * bitsPerSample / 8
	blockAlign := numChannels * bitsPerSample / 8
	if sampleRate > math.MaxUint32 || byteRate > math.MaxUint32 {
		return nil, fmt.Errorf("invalid sample rate %d", sampleRate)
	}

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
	return buf, nil
}
