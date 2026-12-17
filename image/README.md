# image

The `image` package provides a unified **Image Generation Model** abstraction for generating and editing images across dedicated image backends and image-capable LLMs in Go.

---

## Core Abstractions

| Type | Description |
|---|---|
| `Provider` | Interface for concrete image generation backends implementing `GenerateImages(ctx, *Request)`. |
| `Model` | High-level wrapper around a `Provider` and model identifier with immutable configuration (`WithOutput`, `WithExtension`, `WithProfile`, `WithMiddleware`), cost estimation, `Invoke`, and `AsTool`. |
| `Input` | Generation or editing input struct carrying `Prompt`, optional `NegativePrompt`, reference `Images`, and optional `Mask`. |
| `OutputConfig` | Portable output controls (`Count`, `Size`, `AspectRatio`, `Quality`, `Format`, `Background`). |
| `Request` | Provider-agnostic request carrying `Model`, `Input`, `Output`, and `Extensions` (plus `image.Prompt(prompt)` helper for simple text-to-image requests). |
| `Response` | Generation result containing `[]Generated` images, `*message.TokenMetrics`, and helpers (`First()`, `Blocks()`). |
| `FromLLM` / `NewLLMProvider` | Adapts any image-capable `*llm.Model` (such as Gemini image models, Antigravity, or OpenAI Responses with `image_generation`) into an `image.Provider` / `*image.Model`. |
| `Model.AsTool` | Exposes an `*image.Model` as a callable `*tool.Tool` returning multimodal `*message.ImageBlock` content. |

---

## Code Examples

### Direct Provider Usage

```go
model, err := image.NewModel(provider, "gpt-image-1", &image.ModelConfig{
    Output: image.OutputConfig{
        Size:    "1024x1024",
        Quality: "high",
        Format:  "png",
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := model.Invoke(ctx, image.Prompt("A sunlit ceramic studio"))
if err != nil {
    log.Fatal(err)
}

if first := resp.First(); first != nil {
    _ = os.WriteFile("studio.png", first.Data, 0o644)
}
```

### Image Editing with Reference Images and Mask

```go
resp, err := model.Invoke(ctx, &image.Request{
    Input: image.Input{
        Prompt:         "Replace the sky with northern lights",
        NegativePrompt: "clouds, blur",
        Images:         []message.ImageBlock{{Data: sourcePNG, MIMEType: "image/png"}},
        Mask:           &message.ImageBlock{Data: maskPNG, MIMEType: "image/png"},
    },
    Output: image.OutputConfig{
        Count: 2,
    },
})
```

### Adapting an Image-Capable LLM

```go
llmModel, err := llm.NewModel(genaiProvider, "gemini-2.5-flash-image", nil)
if err != nil {
    log.Fatal(err)
}

imgModel, err := image.FromLLM(llmModel)
if err != nil {
    log.Fatal(err)
}

resp, err := imgModel.Invoke(ctx, image.Prompt("Isometric pixel-art cabin"))
```

### Exposing as an Agent Tool

```go
genTool, err := imgModel.AsTool()
if err != nil {
    log.Fatal(err)
}

agentModel := chatModel.BindTools(genTool)
```

---

## Observability & Stream Events

1. **OpenTelemetry**: `TelemetryMiddleware` is attached by default when calling `image.NewModel`. Every call records a client span named `generate_images {model}` with `gen_ai.operation.name = "generate_content"`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `image.*` request/output attributes, and token/duration metrics. Prompt content is recorded only when `telemetry.WithContentRecording(ctx)` is enabled.
2. **Token Cost Estimation**: If the provider implements `profile.Provider` (or a profile is attached via `WithProfile` / `FromLLM`), `Model.Invoke` populates `resp.Metrics.Cost` and `resp.Metrics.TotalCost`.
3. **Stream Events**: When a `stream.Writer` is present in `ctx`, `Model` emits an `on_image` event with source `image:{model}`.
