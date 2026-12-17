---
title: "Image generation"
---

The `image` package provides a unified **Image Generation Model** abstraction for generating and editing images across dedicated image backends and image-capable LLMs in Go.

While conversational models can return images inside multi-turn chat transcripts via the `llm` package (see [Conversations and messages](./conversations.md)), dedicated image generation pipelines—such as generating product assets, running inpainting workflows, or giving a text-only agent a drawing tool—benefit from a focused request/response contract built around prompts, masks, output dimensions, and raw image payloads.

---

## 1. Choosing `image` vs. Conversational `llm`

| Dimension | Dedicated `image` Package | Conversational `llm` Package |
|---|---|---|
| **Primary Task** | Single-shot generation, variations, and masked inpainting | Multi-turn dialogue mixing text, tool calls, and inline images |
| **Target Models** | Dedicated image models (`gpt-image-*`, `dall-e-*`, `imagen-*`) or adapted LLMs via `FromLLM` | Native multimodal LLMs (`gemini-2.5-flash-image`, OpenAI Responses `image_generation`) |
| **Input Model** | `image.Input` (prompt, negative prompt, reference images, mask) | `[]message.Message` conversation history |
| **Output Model** | `image.Response` (`[]image.Generated` with `Data`, `MIMEType`, `URL`, `RevisedPrompt`) | `message.Assistant` (`Content` blocks, `ServerToolResult`, `Resp.Images()`) |
| **Streaming** | Emits `on_image` stream event on completion | Streams partial image previews and interleaved text chunks |
| **Agent Tool Use** | Directly exportable via `(*image.Model).AsTool()` | Requires wrapping manually as a tool |

Use `image` when you want a uniform, provider-independent API for programmatic image generation or editing. Use `llm` directly when your application relies on multi-turn visual refinement with conversation history, thought signatures, or partial-image streaming previews.

---

## 2. Core Types

- **`Provider`**: The backend interface implementing `Name() string` and `GenerateImages(ctx context.Context, req *Request) (*Response, error)`.
- **`Model`**: High-level immutable wrapper around a `Provider` and model ID. Constructed with `image.NewModel(provider, name, config)` and configured via fluent cloning methods (`WithConfig`, `WithOutput`, `WithExtension`, `WithProfile`, `WithMiddleware`). Execute calls with `Invoke(ctx, req)`.
- **`Input`**: Plain Go struct carrying `Prompt string`, optional `NegativePrompt string`, reference `Images []message.ImageBlock`, and an optional inpainting `Mask *message.ImageBlock`.
- **`OutputConfig`**: Portable output controls (`Count`, `Size`, `AspectRatio`, `Quality`, `Format`, `Background`). Zero values leave provider defaults intact; non-zero fields in `req.Output` merge onto `ModelConfig.Output` during `Invoke`.
- **`Request`**: The 4-field provider-agnostic request struct (plus `image.Prompt(prompt string) *Request` for simple text-to-image calls):
  - `Model string` (defaults to `model.Name()` when empty)
  - `Input Input`
  - `Output OutputConfig`
  - `Extensions map[string]Extension` (merged on top of `ModelConfig.Extensions` during `Invoke`)
- **`Response`**: Generation output carrying `Model`, `Images []Generated`, `Metrics *message.TokenMetrics`, and `Metadata map[string]any`:
  - `resp.First() *Generated` returns the first generated image, or `nil` if none exist.
  - `resp.Blocks() message.Content` converts all generated images into `*message.ImageBlock` values.
- **`Generated`**: A single produced image containing `Data []byte`, `MIMEType string`, `URL string`, `RevisedPrompt string`, and `Metadata map[string]any`:
  - `g.Block() *message.ImageBlock` returns a `*message.ImageBlock` with a defensive copy of `Data`.

---

## 3. Quickstart: Text-to-Image & Editing / Inpainting

### OpenAI (`gpt-image-*`)

Construct an OpenAI provider (`OPENAI_API_KEY`) and wrap it in an `image.Model`. Use `image.OutputConfig` for portable settings and the `loomopenai.ImageOptions` extension (`WithExtension` or `Request.Extensions`) when you need OpenAI-specific options (see the [OpenAI Provider guide](./providers/openai.md)):

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/image"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

func main() {
    ctx := context.Background()

    // Uses OPENAI_API_KEY from environment
    provider, err := loomopenai.NewDefaultProvider()
    if err != nil {
        log.Fatal(err)
    }

    model, err := image.NewModel(provider, "gpt-image-1", &image.ModelConfig{
        Output: image.OutputConfig{
            Size:    "1024x1024",
            Quality: "high",
            Format:  "png",
        },
        Extensions: map[string]image.Extension{
            loomopenai.ImageExtensionID: loomopenai.ImageOptions{
                Moderation:    "auto",
                InputFidelity: "high",
            },
        },
    })
    if err != nil {
        log.Fatal(err)
    }

    resp, err := model.Invoke(ctx, image.Prompt("A sunlit ceramic studio with terracotta vessels"))
    if err != nil {
        log.Fatal(err)
    }

    if first := resp.First(); first != nil {
        if err := os.WriteFile("studio.png", first.Data, 0o644); err != nil {
            log.Fatal(err)
        }
        if first.RevisedPrompt != "" {
            fmt.Printf("Revised prompt: %s\n", first.RevisedPrompt)
        }
    }
}
```

### Google GenAI (`imagen-*`)

Construct a Google GenAI provider (`GOOGLE_API_KEY` or `GEMINI_API_KEY`) and target an Imagen model. Use `image.OutputConfig` for portable parameters and the `loomgenai.ImagenOptions` extension (`WithExtension` or `Request.Extensions`) for Imagen-specific controls (see the [Google Gemini Provider guide](./providers/google.md)):

```go
import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/masterkeysrd/loom/image"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
    "google.golang.org/genai"
)

ctx := context.Background()

// Uses GOOGLE_API_KEY or GEMINI_API_KEY from environment
provider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

seed := int32(42)
model, err := image.NewModel(provider, "imagen-4.0-generate-001", &image.ModelConfig{
    Output: image.OutputConfig{
        Count:       2,
        AspectRatio: "16:9",
        Format:      "png",
    },
    Extensions: map[string]image.Extension{
        loomgenai.ImagenExtensionID: loomgenai.ImagenOptions{
            PersonGeneration: genai.PersonGenerationDontAllow,
            Seed:             &seed,
            EnhancePrompt:    true,
            IncludeRAIReason: true,
        },
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := model.Invoke(ctx, &image.Request{
    Input: image.Input{
        Prompt:         "Isometric architectural cutaway of a timber greenhouse",
        NegativePrompt: "text, watermark, blurry",
    },
})
if err != nil {
    log.Fatal(err)
}

for i, img := range resp.Images {
    _ = os.WriteFile(fmt.Sprintf("greenhouse_%d.png", i), img.Data, 0o644)
    if img.RevisedPrompt != "" {
        fmt.Printf("Enhanced prompt [%d]: %s\n", i, img.RevisedPrompt)
    }
}
```

### Editing & Inpainting with Reference Images and Masks

Attach one or more reference images in `Input.Images` and an optional alpha mask in `Input.Mask`. `Invoke` clones the request and merges `ModelConfig.Output` and `ModelConfig.Extensions` underneath without mutating the caller's `*image.Request`:

```go
import (
    "os"

    "github.com/masterkeysrd/loom/image"
    "github.com/masterkeysrd/loom/message"
)

sourcePNG, _ := os.ReadFile("photo.png")
maskPNG, _ := os.ReadFile("sky_mask.png")

resp, err := model.Invoke(ctx, &image.Request{
    Input: image.Input{
        Prompt:         "Replace the overcast sky with aurora borealis over snow-capped peaks",
        NegativePrompt: "clouds, fog, lens flare",
        Images: []message.ImageBlock{{
            Data:     sourcePNG,
            MIMEType: "image/png",
        }},
        Mask: &message.ImageBlock{
            Data:     maskPNG,
            MIMEType: "image/png",
        },
    },
    Output: image.OutputConfig{
        Count:  2,
        Format: "png",
    },
})
if err != nil {
    log.Fatal(err)
}

// Convert all generated outputs to []*message.ImageBlock (defensive copies)
blocks := resp.Blocks()
```

---

## 4. Bridging Conversational Models (`image.FromLLM`)

If you want to drive an image-capable conversational LLM—such as Gemini native image models (`gemini-2.5-flash-image`), Antigravity, or OpenAI's Responses API `image_generation` tool—behind the uniform `image.Model` interface, use `image.FromLLM` (or `image.NewLLMProvider` when you only need an `image.Provider`).

`FromLLM` preserves the underlying model's name and `profile.Profile`, forwards any `llm.Extension` attached to the `image.Request`, skips interim Gemini thought preview images (`Extras["thought"] == true`), extracts `RevisedPrompt` and metadata from OpenAI `image_generation` server tool results, and surfaces server-tool errors if no images are produced.

### Wrapping Gemini Image Models

```go
import (
    "context"
    "log"

    "github.com/masterkeysrd/loom/image"
    "github.com/masterkeysrd/loom/llm"
    "github.com/masterkeysrd/loom/profile"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()
genaiProvider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

llmModel, err := llm.NewModel(genaiProvider, "gemini-2.5-flash-image", nil)
if err != nil {
    log.Fatal(err)
}

imgModel, err := image.FromLLM(llmModel, &image.ModelConfig{
    Extensions: map[string]image.Extension{
        loomgenai.ImageGenerationExtensionID: loomgenai.ImageGeneration{
            Modalities:  []profile.Modality{profile.ModalityImage},
            AspectRatio: "16:9",
            ImageSize:   "2K",
        },
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := imgModel.Invoke(ctx, image.Prompt("Isometric pixel-art mountain cabin at dusk"))
```

### Wrapping OpenAI Responses `WithImageGeneration`

```go
import (
    "github.com/masterkeysrd/loom/image"
    "github.com/masterkeysrd/loom/llm"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

openaiProvider, err := loomopenai.NewDefaultProvider()
if err != nil {
    log.Fatal(err)
}

llmModel, err := llm.NewModel(openaiProvider, "gpt-5", nil)
if err != nil {
    log.Fatal(err)
}

// Forward OpenAI's Responses image_generation server tool through the image.Model bridge
ext := loomopenai.WithImageGeneration(loomopenai.ImageGenerationConfig{
    Model:        "gpt-image-1",
    OutputFormat: "png",
    Quality:      "high",
    Size:         "1024x1024",
})

imgModel, err := image.FromLLM(llmModel)
if err != nil {
    log.Fatal(err)
}
imgModel = imgModel.WithExtension(ext)

resp, err := imgModel.Invoke(ctx, image.Prompt("Minimalist geometric owl emblem"))
```

> **Note.** Because conversational LLMs are invoked via `llm.Model.Invoke`, `FromLLM` translates `Input` (`Prompt`, `NegativePrompt`, `Images`, `Mask`) into a single multimodal `*message.User` message and forwards `llm.Extension` entries from `Request.Extensions`. Portable `OutputConfig` fields are not automatically converted into provider-specific LLM extensions—configure output sizing/formatting via `loomgenai.ImageGeneration` or `loomopenai.WithImageGeneration` as shown above.

---

## 5. Exposing as an Agent Tool (`(*image.Model).AsTool`)

Any text or coding agent—such as Claude, Codex, Ollama, or Gemini Pro—can generate images on demand by binding an `*image.Model` as a standard Loom `*tool.Tool` via `AsTool`.

`AsTool` registers a schema-validated tool (`image.ToolInput` accepting `prompt`, `count`, `size`, `aspect_ratio`, `quality`, and `format`) and returns an `image.ToolOutput` that implements `tool.ContentProvider`. Generated images are delivered back to the calling agent directly as `*message.ImageBlock` entries inside the tool response message, along with any revised prompt text:

```go
import (
    "log"

    "github.com/masterkeysrd/loom/image"
    "github.com/masterkeysrd/loom/tool"
)

// Create default tool ("generate_image" / "Image Generator")
genTool, err := imgModel.AsTool()
if err != nil {
    log.Fatal(err)
}

// Or customize name, description, and tool options
customTool, err := imgModel.AsTool(image.ToolConfig{
    Name:        "create_illustration",
    Title:       "Create Illustration",
    Description: "Generates a custom illustration from a detailed visual prompt.",
    ToolOptions: []tool.Option{
        tool.WithAnnotation(tool.Annotation{IsOpenWorld: true}),
    },
})
if err != nil {
    log.Fatal(err)
}

// Bind to any chat/coding agent model and register in a tool.Container
agentModel := chatModel.BindTools(customTool)
container := tool.NewContainer(customTool)
```

See [Tools and streaming](./tools.md) for executing `tool.Container` calls inside agent loops and graph workflows.

---

## 6. Middleware, Profile Cost Estimation & OpenTelemetry

### Middleware Chains (`WithMiddleware`)

`image.Model` supports composable `image.Middleware` (`func(image.Generator) image.Generator`) for logging, retries, moderation checks, or rate limiting. Middleware runs in the order added (the first middleware added is outermost):

```go
loggedModel := model.WithMiddleware(func(next image.Generator) image.Generator {
    return func(ctx context.Context, req *image.Request) (*image.Response, error) {
        log.Printf("generating %d image(s) with %s", max(1, req.Output.Count), req.Model)
        return next(ctx, req)
    }
})
```

`model.Invoke` executes the full middleware chain, merges `ModelConfig` defaults (`Output` and `Extensions`) underneath your `*image.Request`, and defaults an empty `req.Model` to `model.Name()` without mutating your struct.

### Profile Cost Estimation

If the underlying `Provider` implements `profile.Provider` (including adapted models via `image.FromLLM`), `image.NewModel` automatically resolves the model's `profile.Profile`. You can also attach or override a profile explicitly with `model.WithProfile(prof)`.

Whenever the provider populates `resp.Metrics` with token usage (`resp.Metrics.Tokens`), `Invoke` automatically calls `profile.Estimate(resp.Metrics.Tokens)` and fill in `resp.Metrics.Cost`, `resp.Metrics.TotalCost`, `resp.Metrics.CostTier`, and `resp.Metrics.Priced`:

```go
resp, err := model.Invoke(ctx, image.Prompt("Studio product shot of a brass compass"))
if err != nil {
    log.Fatal(err)
}

if resp.Metrics != nil && resp.Metrics.Priced {
    fmt.Printf("Tokens: %d, Estimated cost: %s\n", resp.Metrics.TotalTokens, resp.Metrics.TotalCost)
}
```

### OpenTelemetry & Stream Events

`image.NewModel` attaches `image.TelemetryMiddleware(provider)` automatically, providing out-of-the-box observability:

- **OpenTelemetry Client Spans**: Records a `SpanKindClient` span named `generate_images {model}` with:
  - Standard GenAI attributes: `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, and `gen_ai.conversation.id` (mapped from `telemetry.KeyLoomThreadID` or the active trace ID).
  - Image request/response attributes: `image.input_image_count`, `image.has_mask`, `image.output_count`, and configured `image.count`, `image.size`, `image.aspect_ratio`, `image.quality`, and `image.format`.
  - Opt-in prompt recording: `image.prompt` and `image.negative_prompt` are recorded only when `telemetry.WithContentRecording(ctx)` is enabled.
- **OpenTelemetry Metrics**: Emits GenAI operation duration histograms and input/output token usage metrics when token counts are reported.
- **Stream Writer Integration**: When a `stream.Writer` is attached to `ctx`, `Model` emits an `on_image` `stream.Event` carrying the `*image.Response` with source metadata `image:{model}`.

---

## Next Steps

- Review [Conversations and messages](./conversations.md) for multimodal `ImageBlock` construction and conversational image generation.
- Explore [OpenAI Provider](./providers/openai.md) and [Google Gemini Provider](./providers/google.md) for provider authentication, profiles, and conversational image extensions.
- Learn how to wire custom tools into agent graphs in [Tools and streaming](./tools.md) and monitor spans in [Observability](./observability.md).
