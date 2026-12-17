---
title: "Image generation"
---

The `image` package provides a unified `image.Model` abstraction for generating and editing images across dedicated backends (`gpt-image-*`, `imagen-*`) and image-capable LLMs. Unlike multi-turn chat in `llm` (see [Conversations and messages](./conversations.md)), it exposes a focused prompt, mask, and raw-image contract.

## Quickstart

```go
package main

import (
	"context"
	"log"
	"os"

	"github.com/masterkeysrd/loom/image"
	loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

func main() {
	ctx := context.Background()

	provider, err := loomopenai.NewDefaultProvider() // reads OPENAI_API_KEY
	if err != nil {
		log.Fatal(err)
	}

	model, err := image.NewModel(provider, "gpt-image-2", &image.ModelConfig{
		Output: image.OutputConfig{Size: "1024x1024", Quality: "high", Format: "png"},
	})
	if err != nil {
		log.Fatal(err)
	}

	resp, err := model.Invoke(ctx, image.Prompt("A sunlit ceramic studio with terracotta vessels"))
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile("out.png", resp.First().Data, 0o644); err != nil {
		log.Fatal(err)
	}
}
```

## Editing & Inpainting

Pass reference images in `Input.Images` and an optional alpha mask in `Input.Mask`. `Invoke` clones the request and merges `ModelConfig.Output` and `ModelConfig.Extensions` underneath without mutating your `*image.Request`:

```go
sourcePNG, _ := os.ReadFile("photo.png")
maskPNG, _ := os.ReadFile("sky_mask.png")

resp, err := model.Invoke(ctx, &image.Request{
	Input: image.Input{
		Prompt:         "Replace the overcast sky with aurora borealis over snow-capped peaks",
		NegativePrompt: "clouds, fog, lens flare",
		Images:         []message.ImageBlock{{Data: sourcePNG, MIMEType: "image/png"}},
		Mask:           &message.ImageBlock{Data: maskPNG, MIMEType: "image/png"},
	},
	Output: image.OutputConfig{Count: 2, Format: "png"},
})
blocks := resp.Blocks() // defensive []*message.ImageBlock copies
```

## Provider Options

Keep portable settings (`Count`, `Size`, `AspectRatio`, `Quality`, `Format`, `Background`) in `OutputConfig`, and pass provider-specific controls via `WithExtension` or `Request.Extensions`.

**OpenAI (`loomopenai.ImageOptions`)** — see [OpenAI Provider](./providers/openai.md):

```go
model = model.WithExtension(loomopenai.ImageOptions{
	Moderation:       "auto",
	InputFidelity:    "high",
	SafetyIdentifier: "user-123",
})
```

**Google Imagen (`loomgenai.ImagenOptions`)** — see [Google Gemini Provider](./providers/google.md):

```go
genaiProvider, _ := loomgenai.NewDefaultProvider(ctx) // GOOGLE_API_KEY or GEMINI_API_KEY
seed := int32(42)

imagenModel, _ := image.NewModel(genaiProvider, "imagen-4.0-generate-001", &image.ModelConfig{
	Output: image.OutputConfig{Count: 2, AspectRatio: "16:9", Format: "png"},
	Extensions: map[string]image.Extension{
		loomgenai.ImagenExtensionID: loomgenai.ImagenOptions{
			PersonGeneration: genai.PersonGenerationDontAllow,
			Seed:             &seed,
			EnhancePrompt:    true,
			IncludeRAIReason: true,
		},
	},
})
```

## Bridging Conversational Models (`image.FromLLM`)

Wrap an image-capable `*llm.Model` with `image.FromLLM` (or `image.NewLLMProvider` for a bare `image.Provider`). It preserves the model name and `profile.Profile`, forwards `llm.Extension` entries from `Request.Extensions`, skips interim thought previews, and surfaces `RevisedPrompt` and server-tool errors.

```go
// Gemini native image model
geminiLLM, _ := llm.NewModel(genaiProvider, "gemini-3.1-flash-image", nil)
geminiImg, _ := image.FromLLM(geminiLLM, &image.ModelConfig{
	Extensions: map[string]image.Extension{
		loomgenai.ImageGenerationExtensionID: loomgenai.ImageGeneration{
			Modalities:  []profile.Modality{profile.ModalityImage},
			AspectRatio: "16:9",
			ImageSize:   "2K",
		},
	},
})

// OpenAI Responses API image_generation server tool
openaiLLM, _ := llm.NewModel(openaiProvider, "gpt-5", nil)
openaiImg, _ := image.FromLLM(openaiLLM)
openaiImg = openaiImg.WithExtension(loomopenai.WithImageGeneration(loomopenai.ImageGenerationConfig{
	Model:        "gpt-image-2",
	OutputFormat: "png",
	Quality:      "high",
	Size:         "1024x1024",
}))
```

> **Note:** `FromLLM` translates `Input` into a single `*message.User` turn and does not auto-map `OutputConfig` onto LLM extensions; configure sizing and format on `loomgenai.ImageGeneration` or `loomopenai.WithImageGeneration`.

## Using as an Agent Tool (`AsTool`)

Bind an `*image.Model` onto any chat or coding `*llm.Model` with `AsTool`. It registers a schema-validated `image.ToolInput` (`prompt`, `count`, `size`, `aspect_ratio`, `quality`, `format`) and returns an `image.ToolOutput` (`tool.ContentProvider`) carrying `*message.ImageBlock`s and revised prompts (see [Tools and streaming](./tools.md)):

```go
genTool, err := imgModel.AsTool(image.ToolConfig{
	Name:        "create_illustration", // defaults to "generate_image"
	Title:       "Create Illustration",
	Description: "Generates a custom illustration from a detailed visual prompt.",
	ToolOptions: []tool.Option{tool.WithAnnotation(tool.Annotation{IsOpenWorld: true})},
})
if err != nil {
	log.Fatal(err)
}

agentModel := chatModel.BindTools(genTool)
container := tool.NewContainer(genTool)
```

## Middleware, Cost & Graph Streaming

- **Middleware (`WithMiddleware`)**: Wraps `image.Generator` in added order (first added is outermost):
  ```go
  logged := model.WithMiddleware(func(next image.Generator) image.Generator {
  	return func(ctx context.Context, req *image.Request) (*image.Response, error) {
  		log.Printf("generating %d image(s) with %s", max(1, req.Output.Count), req.Model)
  		return next(ctx, req)
  	}
  })
  ```
- **Profile Cost Estimation**: If the provider implements `profile.Provider` (including `FromLLM`), `NewModel` attaches its `profile.Profile` automatically (override via `WithProfile`). When `resp.Metrics` reports token counts, `Invoke` runs `profile.Estimate` to populate `Cost`, `TotalCost`, `CostTier`, and `Priced`.
- **OpenTelemetry (`TelemetryMiddleware`)**: Attached by default in `NewModel`. Records a client span `generate_images {model}` with GenAI/image attributes, duration and token metrics, and opt-in prompt attributes when `telemetry.WithContentRecording(ctx)` is active (see [Observability](./observability.md)).
- **Graph Streaming (`on_image`)**: When a `stream.Writer` is in `ctx`, `Invoke` emits an `on_image` `stream.Event` carrying `*image.Response` with source metadata `image:{model}`.

---

## Reference

### When to use `image` vs. conversational `llm`

| Dimension | Dedicated `image` Package | Conversational `llm` Package |
|---|---|---|
| **Primary Task** | Single-shot generation, edits, and masked inpainting | Multi-turn dialogue mixing text, tool calls, and images |
| **Target Models** | `gpt-image-*`, `dall-e-*`, `imagen-*`, or `image.FromLLM` | Native multimodal LLMs (`gemini-3.1-flash-image`, Responses `image_generation`) |
| **Input / Output** | `image.Input` → `image.Response` (`[]image.Generated`) | `[]message.Message` → `message.Assistant` (`Resp.Images()`) |
| **Streaming** | Emits `on_image` stream event on completion | Streams partial image previews and interleaved text |
| **Agent Tool Use** | Exportable directly via `(*image.Model).AsTool()` | Requires manual tool wrapper |

### Key Types

- **`Provider`**: Backend interface (`Name() string`, `GenerateImages(ctx, *Request) (*Response, error)`).
- **`Model`**: Immutable wrapper created by `image.NewModel(provider, name, config)`; configure via `WithConfig`, `WithOutput`, `WithExtension`, `WithProfile`, and `WithMiddleware`; run via `Invoke(ctx, req)`.
- **`Request`**: 4-field request (`Model`, `Input`, `Output`, `Extensions`), or `image.Prompt(s)` for text-only calls.
- **`Input` & `OutputConfig`**: `Input{Prompt, NegativePrompt, Images, Mask}` and portable `OutputConfig{Count, Size, AspectRatio, Quality, Format, Background}`.
- **`Response`**: Contains `Model`, `Images []Generated`, `Metrics`, and `Metadata`; `resp.First()` returns the first `*Generated` (or `nil`), and `resp.Blocks()` converts all images to `message.Content`.
- **`Generated`**: Single image (`Data`, `MIMEType`, `URL`, `RevisedPrompt`, `Metadata`); `g.Block()` returns a `*message.ImageBlock` with a defensive copy of `Data`.
