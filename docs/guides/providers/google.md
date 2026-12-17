---
title: "Google Gemini"
---

The Google Gemini provider (GenAI) supports Gemini 1.5 Pro, Flash, and Gemini 2.0 models.

## 1. Setup & Authentication

Set the `GOOGLE_API_KEY` environment variable.

```bash
export GOOGLE_API_KEY='your-api-key-here'
```

## 2. Basic Usage

```go
import (
    "context"
    "github.com/masterkeysrd/loom/llm"
    "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()
provider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    // handle error
}

model, err := llm.NewModel(provider, "gemini-1.5-pro", nil)
if err != nil {
    log.Fatal(err)
}
```

> **Note.** Providers created through `NewProvider`/`NewDefaultProvider` pin Gemini
> Developer API requests to `v1beta` unless `HTTPOptions.APIVersion` or the
> `GOOGLE_GENAI_API_VERSION` environment variable is set explicitly. This keeps
> `-latest` model aliases (such as `gemini-flash-lite-latest`), context caching, and
> the Decisions API working, since the Google GenAI SDK defaults API-key clients to
> `v1` from v1.78.0 onward. Vertex AI / Enterprise clients (configured explicitly or
> via `GOOGLE_GENAI_USE_VERTEXAI` / `GOOGLE_GENAI_USE_ENTERPRISE`) keep the SDK
> default (`v1beta1`) when no version is set.

## 3. Advanced Features

### Reasoning

Configure thinking levels for models that support it.

```go
model = model.WithThinking(2000)
```

### Citations

When Gemini returns direct citations or grounding support, linked web pages, image result pages, Maps places, and retrieved documents appear as `message.Citation` annotations on the answer’s `TextBlock` values. A span uses UTF-8 byte offsets within its block (`StartByte` inclusive, `EndByte` exclusive). A linked source can have a nil span when its exact range cannot be verified.

Text streams as it arrives. A later `message.TextAnnotationChunk` can annotate an earlier block without repeating its text. The assistant metadata keys `citation_metadata` and `grounding_metadata` retain distinct SDK payloads as JSON snapshots grouped by candidate index, including licenses, search queries, and sources that were not cited. Reading citations does not enable Google Search or change the generation request.

### Context Caching

Google Gemini supports long-lived context caches for large datasets or documents. Unlike Anthropic's implicit markers, Gemini caches must be explicitly created and referenced by ID.

#### 1. Creating a Cache
You can use `model.CreateCache` to upload content and get a cache ID.

```go
cacheID, _ := model.
    WithExtension(loomgenai.CacheCreation{
        DisplayName: "Project Docs",
        TTL:         1 * time.Hour,
    }).
    CreateCache(ctx, documentMessages)
```

#### 2. Using the Cache
Pass the ID back using the `ContextCache` extension.

```go
resp, _ := model.Invoke(ctx, prompt, llm.WithExtensionOption(loomgenai.ContextCache{ID: cacheID}))
```

#### 3. Deleting the Cache
It is good practice to delete the cache when finished to save on costs.

```go
model.DeleteCache(ctx, cacheID)
```

#### 4. Request-Level Cache Control
To control implicit prefix caching on a per-request basis (for example, disabling cache writes while still permitting cached reads), pass `loomgenai.CacheControl`:

```go
resp, _ := model.Invoke(ctx, prompt, llm.WithExtensionOption(loomgenai.CacheControl{
    Mode: genai.RequestCacheControlModeOff,
}))
```

### Service Tier & Response Metadata

Select a Gemini processing service tier (`flex`, `standard`, `priority`) per request using `loomgenai.ServiceTier`:

```go
resp, _ := model.Invoke(ctx, prompt, llm.WithExtensionOption(loomgenai.ServiceTier{
    Tier: genai.ServiceTierFlex,
}))
```

When reported by the API, response chunks populate `finish_message` (from `Candidate.FinishMessage`) and `service_tier` (from `UsageMetadata.ServiceTier`) in `Metadata`.

### Conversational Image Generation

Gemini native image generation models (such as `gemini-2.5-flash-image` and `gemini-3.1-flash-image`) can generate and edit images conversationally when configured with `loomgenai.ImageGeneration`:

```go
imgModel, err := llm.NewModel(provider, "gemini-2.5-flash-image", nil)
if err != nil {
    log.Fatal(err)
}

prompt := message.NewUser(&message.TextBlock{
    Text: "Create a minimalist illustration of a red lighthouse at sunset.",
})

resp, err := imgModel.Invoke(ctx, message.MessageList{prompt}, llm.WithExtensionOption(loomgenai.ImageGeneration{
    Modalities:  []profile.Modality{profile.ModalityText, profile.ModalityImage},
    AspectRatio: "16:9",
    ImageSize:   "2K",
}))
if err != nil {
    log.Fatal(err)
}

for _, img := range resp.Images() {
    // img.Data contains the raw image bytes and img.MIMEType holds e.g. "image/png"
    fmt.Printf("Generated image: %s (%d bytes)\n", img.MIMEType, len(img.Data))
}
```

When `Modalities` is left empty, `loomgenai.ImageGeneration` defaults to `[profile.ModalityText, profile.ModalityImage]`. To request image-only output, pass `Modalities: []profile.Modality{profile.ModalityImage}`. Interim thought images emitted by Gemini 3 image models are preserved as `message.ImageBlock` values with `Extras["thought"] == true`, and thought signatures are retained in `Extras["thought_signature"]`.

#### Multi-Turn Image Editing

Pass the assistant response back in subsequent turns so the model can iteratively refine its generated image while preserving thought signatures:

```go
followUp := message.NewUser(&message.TextBlock{
    Text: "Keep the lighthouse, but change the sky to a starry night.",
})

editedResp, err := imgModel.Invoke(
    ctx,
    message.MessageList{prompt, resp, followUp},
    llm.WithExtensionOption(loomgenai.ImageGeneration{
        AspectRatio: "16:9",
    }),
)
if err != nil {
    log.Fatal(err)
}
```

### Dedicated Imagen Generation & Editing

`loomgenai.Provider` also implements the [`image.Provider`](../image.md) interface for Google Imagen models (such as `imagen-4.0-generate-001` and `imagen-3.0-capability-001`) via Vertex AI (`genai.BackendVertexAI` / `genai.BackendEnterprise`). Text-only prompts route to `Models.GenerateImages`, while requests with reference `Images` (and an optional `Mask`) route to `Models.EditImage`. Use `loomgenai.ImagenOptions` to pass Imagen-specific settings such as `Seed`, `GuidanceScale`, `PersonGeneration`, `SafetyFilterLevel`, `EnhancePrompt`, `EditMode`, and `MaskMode`:

```go
import (
    "context"
    "os"

    "github.com/masterkeysrd/loom/image"
    "github.com/masterkeysrd/loom/message"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
    "google.golang.org/genai"
)

imgModel, err := image.NewModel(provider, "imagen-4.0-generate-001", &image.ModelConfig{
    Output: image.OutputConfig{
        Count:       1,
        AspectRatio: "16:9",
        Format:      "png",
    },
})
if err != nil {
    log.Fatal(err)
}

resp, err := imgModel.Invoke(ctx, &image.Request{
    Input: image.Input{
        Prompt:         "A sunlit ceramic studio",
        NegativePrompt: "blur, watermark",
    },
    Extensions: map[string]image.Extension{
        loomgenai.ImagenExtensionID: loomgenai.ImagenOptions{
            PersonGeneration: genai.PersonGenerationDontAllow,
            EnhancePrompt:    true,
        },
    },
})
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("studio.png", resp.First().Data, 0o644)

// Edit an existing image with a mask using a capability model
editModel, _ := image.NewModel(provider, "imagen-3.0-capability-001", nil)
edited, err := editModel.Invoke(ctx, &image.Request{
    Input: image.Input{
        Prompt: "Replace the sky with northern lights",
        Images: []message.ImageBlock{{Data: sourcePNG, MIMEType: "image/png"}},
        Mask:   &message.ImageBlock{Data: maskPNG, MIMEType: "image/png"},
    },
    Extensions: map[string]image.Extension{
        loomgenai.ImagenExtensionID: loomgenai.ImagenOptions{
            EditMode: genai.EditModeInpaintInsertion,
        },
    },
})
```

## 4. Model Profiles & Live Discovery

Google GenAI models are statically defined with multimodal support, context window sizes, and tiered pricing, and the provider also implements [`llm.ModelLister`](../llm/discovery.md#list-available-models) against the Gemini `models.list` and `models.get` endpoints:

```go
// 1. Search static profiles
profiles := provider.SearchProfiles("gemini-2.5")

// 2. Live API discovery (normalizes "models/..." prefixes, preserves static pricing,
// and discovers tunedModels/... or newly released models)
models, err := provider.ListModels(ctx)
prof, err := provider.GetModel(ctx, "gemini-2.5-pro")
```

## 5. Embedding Models 🧭

`loomgenai.Provider` implements the [`embedding.Provider`](../embedding.md) interface, supporting both text and multimodal embeddings (such as `gemini-embedding-001` and `gemini-embedding-2`), task-type optimization, and configurable output dimensionality:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/embedding"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()
provider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

embedModel, err := embedding.NewModel(provider, "gemini-embedding-001", nil)
if err != nil {
    log.Fatal(err)
}

vec, err := embedModel.
    WithDimensions(768).
    EmbedQuery(ctx, "What are the key capabilities of Gemini?")
if err != nil {
    log.Fatal(err)
}
fmt.Printf("Vector dimensions: %d\n", vec.Dimension())
```

## 6. Decision Models

`loomgenai.Provider` implements the [`decision.Provider`](../decision.md) interface via the Google GenAI Decisions API (`client.Decisions.Create`), supporting `Predicate`, `Choice`, and `Score` questions over text, structured JSON state, and multimodal images:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/decision"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()
provider, err := loomgenai.NewDefaultProvider(ctx)
if err != nil {
    log.Fatal(err)
}

decModel, err := decision.NewModel(provider, "gemini-2.5-flash", nil)
if err != nil {
    log.Fatal(err)
}

ans, err := decModel.Predicate(ctx, decision.Text("Can I cancel my order?"),
    decision.Predicate("is_cancellation", "Is the user asking to cancel an order?").
        WithCriteria("Explicitly requests cancellation", "Any other request"),
)
if err != nil {
    log.Fatal(err)
}
fmt.Printf("is_cancellation probability: %.2f\n", ans.Probability)
```

