// Command image_gen demonstrates conversational image generation and multi-turn
// editing across Gemini (genai), OpenAI (openai), Antigravity, and Codex.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	loomauth "github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomantigravity "github.com/masterkeysrd/loom/providers/antigravity"
	loomcodex "github.com/masterkeysrd/loom/providers/codex"
	loomgenai "github.com/masterkeysrd/loom/providers/genai"
	loomopenai "github.com/masterkeysrd/loom/providers/openai"
	"golang.org/x/oauth2"
)

func main() {
	var (
		providerFlag  string
		modelFlag     string
		promptFlag    string
		inputFlag     string
		outFlag       string
		aspectRatio   string
		imageSize     string
		imageOnly     bool
		sizeFlag      string
		qualityFlag   string
		partialImages int
		tokenFile     string
		prodFlag      bool
	)

	flag.StringVar(&providerFlag, "provider", "genai", "Provider to use: genai, openai, antigravity, codex")
	flag.StringVar(&modelFlag, "model", "", "Model ID (defaults per provider: gemini-2.5-flash-image, gpt-5, gemini-3.1-flash-image, or first codex model)")
	flag.StringVar(&promptFlag, "prompt", "", "One-shot prompt (if omitted, starts interactive REPL for multi-turn editing)")
	flag.StringVar(&inputFlag, "input", "", "Optional path to a local reference image file to attach on the first turn")
	flag.StringVar(&outFlag, "out", "./out", "Output directory for generated images")
	flag.StringVar(&aspectRatio, "aspect-ratio", "", "Gemini/Antigravity output aspect ratio (e.g. 1:1, 16:9)")
	flag.StringVar(&imageSize, "image-size", "", "Gemini/Antigravity output image size (e.g. 1K, 2K, 4K)")
	flag.BoolVar(&imageOnly, "image-only", false, "Gemini/Antigravity: request image-only response modality")
	flag.StringVar(&sizeFlag, "size", "", "OpenAI/Codex output image size (e.g. 1024x1024, 1536x1024)")
	flag.StringVar(&qualityFlag, "quality", "", "OpenAI/Codex output quality (low, medium, high, auto)")
	flag.IntVar(&partialImages, "partial-images", 0, "OpenAI/Codex number of partial streaming previews (0-3)")
	flag.StringVar(&tokenFile, "token-file", "", "Antigravity OAuth token cache path (defaults to ~/.config/loom/antigravity_token.json)")
	flag.BoolVar(&prodFlag, "prod", false, "Antigravity: use production endpoint instead of daily canary")
	flag.Parse()

	partialImagesSet := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "partial-images" {
			partialImagesSet = true
		}
	})

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	model, resolvedName, err := buildModel(ctx, options{
		provider:         strings.ToLower(strings.TrimSpace(providerFlag)),
		model:            modelFlag,
		aspectRatio:      aspectRatio,
		imageSize:        imageSize,
		imageOnly:        imageOnly,
		size:             sizeFlag,
		quality:          qualityFlag,
		partialImages:    partialImages,
		partialImagesSet: partialImagesSet,
		tokenFile:        tokenFile,
		prod:             prodFlag,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	var inputImg *message.ImageBlock
	if inputFlag != "" {
		img, err := loadInputImage(inputFlag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Failed to load -input image %q: %v\n", inputFlag, err)
			os.Exit(1)
		}
		inputImg = img
		fmt.Printf("[Attached reference image: %s (%s, %d bytes)]\n", inputFlag, img.MIMEType, len(img.Data))
	}

	var (
		history      message.MessageList
		imageCounter int
	)

	runTurn := func(text string) error {
		var blocks []message.Block
		if inputImg != nil {
			blocks = append(blocks, inputImg)
			inputImg = nil
		}
		blocks = append(blocks, &message.TextBlock{Text: text})

		prevLen := len(history)
		history = append(history, message.NewUser(blocks...))

		resp, err := streamTurn(ctx, model, history)
		if err != nil {
			history = history[:prevLen]
			return err
		}
		saveImages(outFlag, &imageCounter, resp)
		history = append(history, resp)
		return nil
	}

	if promptFlag != "" {
		if err := runTurn(promptFlag); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}

	fmt.Printf("=== Image Generation REPL (%s / %s, type 'exit' to quit) ===\n", providerFlag, resolvedName)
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
	if err := scanner.Err(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

type options struct {
	provider         string
	model            string
	aspectRatio      string
	imageSize        string
	imageOnly        bool
	size             string
	quality          string
	partialImages    int
	partialImagesSet bool
	tokenFile        string
	prod             bool
}

func buildModel(ctx context.Context, opts options) (*llm.Model, string, error) {
	switch opts.provider {
	case "genai":
		p, err := loomgenai.NewDefaultProvider(ctx)
		if err != nil {
			return nil, "", fmt.Errorf("init genai provider: %w", err)
		}
		modelID := opts.model
		if modelID == "" {
			modelID = "gemini-2.5-flash-image"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, "", err
		}
		if opts.aspectRatio != "" || opts.imageSize != "" || opts.imageOnly {
			cfg := loomgenai.ImageGeneration{
				AspectRatio: opts.aspectRatio,
				ImageSize:   opts.imageSize,
			}
			if opts.imageOnly {
				cfg.Modalities = []profile.Modality{profile.ModalityImage}
			}
			m = m.WithExtension(cfg)
		}
		return m, modelID, nil

	case "openai":
		p, err := loomopenai.NewDefaultProvider()
		if err != nil {
			return nil, "", fmt.Errorf("init openai provider: %w", err)
		}
		modelID := opts.model
		if modelID == "" {
			modelID = "gpt-5"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, "", err
		}
		m = m.WithExtension(loomopenai.WithImageGeneration(openAIImageConfig(opts)))
		return m, modelID, nil

	case "antigravity":
		tokenSource, err := antigravityTokenSource(ctx, opts.tokenFile)
		if err != nil {
			return nil, "", err
		}
		baseURL := loomantigravity.DailyBaseURL
		if opts.prod {
			baseURL = loomantigravity.DefaultBaseURL
		}
		p, err := loomantigravity.NewProvider(&loomantigravity.Config{
			TokenSource: tokenSource,
			BaseURL:     baseURL,
		})
		if err != nil {
			return nil, "", fmt.Errorf("init antigravity provider: %w", err)
		}
		modelID := opts.model
		if modelID == "" {
			modelID = "gemini-3.1-flash-image"
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, "", err
		}
		if opts.aspectRatio != "" || opts.imageSize != "" || opts.imageOnly {
			cfg := loomantigravity.ImageGeneration{
				AspectRatio: opts.aspectRatio,
				ImageSize:   opts.imageSize,
			}
			if opts.imageOnly {
				cfg.Modalities = []profile.Modality{profile.ModalityImage}
			}
			m = m.WithExtension(cfg)
		}
		return m, modelID, nil

	case "codex":
		p, err := codexProvider(ctx)
		if err != nil {
			return nil, "", err
		}
		modelID := opts.model
		if modelID == "" {
			models, err := p.ListModels(ctx)
			if err != nil {
				return nil, "", fmt.Errorf("list codex models: %w", err)
			}
			if len(models) == 0 {
				return nil, "", errors.New("no models are visible to the signed-in ChatGPT account")
			}
			modelID = models[0].ID
		}
		m, err := llm.NewModel(p, modelID, nil)
		if err != nil {
			return nil, "", err
		}
		m = m.WithExtension(loomopenai.WithImageGeneration(openAIImageConfig(opts)))
		return m, modelID, nil

	default:
		return nil, "", fmt.Errorf("unsupported -provider %q (expected genai, openai, antigravity, or codex)", opts.provider)
	}
}

func openAIImageConfig(opts options) loomopenai.ImageGenerationConfig {
	cfg := loomopenai.ImageGenerationConfig{
		Size:    opts.size,
		Quality: opts.quality,
	}
	if opts.partialImagesSet {
		pi := opts.partialImages
		cfg.PartialImages = &pi
	}
	return cfg
}

func antigravityTokenSource(ctx context.Context, tokenFile string) (oauth2.TokenSource, error) {
	ts := loomauth.EnvTokenSource("ANTIGRAVITY_TOKEN", "GOOGLE_ACCESS_TOKEN")
	if _, err := ts.Token(); err == nil {
		return ts, nil
	}

	if tokenFile == "" {
		home, err := os.UserHomeDir()
		if err == nil {
			tokenFile = filepath.Join(home, ".config", "loom", "antigravity_token.json")
		}
	}

	oauthCfg := loomantigravity.NewOAuthConfig(loomantigravity.OAuthOptions{})
	persistent := loomauth.NewPersistentTokenSource(ctx, oauthCfg, loomauth.PersistentConfig{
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
	if _, err := persistent.Token(); err != nil {
		return nil, errors.New("no active Antigravity credentials found; run:\n  go run ./examples/antigravity --login")
	}
	return persistent, nil
}

type codexSession struct {
	HostID      string                 `json:"host_id"`
	Credentials *loomcodex.Credentials `json:"credentials,omitempty"`
}

func codexProvider(ctx context.Context) (*loomcodex.Provider, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, "loom", "codex-example", "session.json")
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, errors.New("no active Codex credentials found; run:\n  go run ./examples/codex -login")
		}
		return nil, fmt.Errorf("read codex session: %w", err)
	}
	var session codexSession
	if err := json.Unmarshal(data, &session); err != nil {
		return nil, fmt.Errorf("parse codex session: %w", err)
	}
	if session.Credentials == nil {
		return nil, errors.New("no active Codex credentials found; run:\n  go run ./examples/codex -login")
	}
	save := func(c loomcodex.Credentials) error {
		session.Credentials = &c
		return writeCodexSession(path, session)
	}
	source, err := loomcodex.NewTokenSource(ctx, session.Credentials, save)
	if err != nil {
		return nil, err
	}
	return loomcodex.NewProvider(source, nil)
}

func writeCodexSession(path string, session codexSession) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".session-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err := json.NewEncoder(f).Encode(session); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func loadInputImage(path string) (*message.ImageBlock, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	mime := mimeFromPath(path, data)
	return &message.ImageBlock{
		Data:     data,
		MIMEType: mime,
	}, nil
}

func mimeFromPath(path string, data []byte) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".webp":
		return "image/webp"
	case ".gif":
		return "image/gif"
	case ".svg":
		return "image/svg+xml"
	default:
		if len(data) > 0 {
			return http.DetectContentType(data)
		}
		return "application/octet-stream"
	}
}

func streamTurn(ctx context.Context, model *llm.Model, history message.MessageList) (*message.Assistant, error) {
	streamResp, err := model.Stream(ctx, history)
	if err != nil {
		return nil, err
	}

	agg := message.NewAssistantAggregator()
	var thoughtStarted, textStarted bool
	for chunk, err := range streamResp {
		if err != nil {
			if thoughtStarted {
				fmt.Print("\033[0m\n")
			}
			return nil, err
		}
		c := chunk
		agg.Add(&c)

		for _, block := range chunk.Content {
			switch b := block.(type) {
			case *message.ServerToolCall:
				fmt.Printf("\n[Server Tool Call: %s (id: %s)]\n", b.Name, b.ID)
			case *message.ServerToolResult:
				if b.Partial {
					for _, sub := range b.Content {
						if img, ok := sub.(*message.ImageBlock); ok && img != nil {
							idx := extraInt(img.Extras, "openai.partial_image_index")
							fmt.Printf("\n[Image preview #%d: %s (%d bytes)]\n", idx, img.MIMEType, len(img.Data))
						}
					}
					continue
				}
				fmt.Printf("\n[Server Tool Result: %s (id: %s) is_error: %v]\n", b.Name, b.ToolCallID, b.IsError)
			case *message.ThinkingBlock:
				if !thoughtStarted {
					fmt.Print("\033[90m[Thinking] ")
					thoughtStarted = true
				}
				fmt.Print(b.Thinking)
			case *message.TextBlock:
				if thoughtStarted {
					fmt.Print("\033[0m\n\n")
					thoughtStarted = false
				}
				if !textStarted {
					fmt.Printf("\n[%s]:\n", model.Name())
					textStarted = true
				}
				fmt.Print(b.Text)
			}
		}
	}
	if thoughtStarted {
		fmt.Print("\033[0m\n")
	} else if textStarted {
		fmt.Println()
	}

	resp, err := agg.Build()
	if err != nil {
		return nil, err
	}
	if resp.Metrics != nil {
		fmt.Printf("\033[90m[Done: %s | Tokens: In=%d, Out=%d, Total=%d]\033[0m\n",
			resp.DoneReason, resp.Metrics.Tokens.Input, resp.Metrics.Tokens.Output, resp.Metrics.TotalTokens)
	}
	return resp, nil
}

func saveImages(dir string, counter *int, resp *message.Assistant) {
	if resp == nil {
		return
	}
	imgs := resp.Images()
	if len(imgs) == 0 {
		return
	}
	if dir == "" {
		dir = "./out"
	}
	for _, img := range imgs {
		if img == nil {
			continue
		}
		if thought, ok := img.Extras["thought"].(bool); ok && thought {
			mime := img.MIMEType
			if mime == "" {
				mime = "unknown"
			}
			fmt.Printf("\n[Thought image skipped: %s (%d bytes)]\n", mime, len(img.Data))
			continue
		}
		if len(img.Data) > 0 {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fmt.Printf("\n[Failed to create image directory %s: %v]\n", dir, err)
				continue
			}
			*counter++
			outPath := filepath.Join(dir, fmt.Sprintf("image_%03d%s", *counter, extFromMIME(img.MIMEType)))
			if err := os.WriteFile(outPath, img.Data, 0o644); err != nil {
				fmt.Printf("\n[Failed to save image %s: %v]\n", outPath, err)
				continue
			}
			mime := img.MIMEType
			if mime == "" {
				mime = "application/octet-stream"
			}
			fmt.Printf("\n[Saved image: %s (%s, %d bytes)]\n", outPath, mime, len(img.Data))
		} else if img.URL != "" {
			mime := img.MIMEType
			if mime == "" {
				mime = "unknown"
			}
			fmt.Printf("\n[Generated image URL: %s (%s)]\n", img.URL, mime)
		}
	}
	for _, res := range resp.ServerToolResults() {
		if res.Name != "image_generation" {
			continue
		}
		if out, ok := res.Output.(map[string]any); ok {
			if rp, ok := out["revised_prompt"].(string); ok && rp != "" {
				fmt.Printf("[Revised prompt: %s]\n", rp)
			}
		}
	}
}

func extFromMIME(mimeType string) string {
	base := strings.ToLower(strings.TrimSpace(strings.Split(mimeType, ";")[0]))
	switch base {
	case "image/png":
		return ".png"
	case "image/jpeg", "image/jpg":
		return ".jpg"
	case "image/webp":
		return ".webp"
	case "image/gif":
		return ".gif"
	case "image/svg+xml":
		return ".svg"
	default:
		return ".bin"
	}
}

func extraInt(extras map[string]any, key string) int {
	if extras == nil {
		return 0
	}
	switch v := extras[key].(type) {
	case int:
		return v
	case int32:
		return int(v)
	case int64:
		return int(v)
	case float64:
		return int(v)
	default:
		return 0
	}
}
