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
provider, err := loomgenai.NewDefault(ctx)
if err != nil {
    // handle error
}

model, err := llm.NewModel(provider, "gemini-1.5-pro", nil)
if err != nil {
    log.Fatal(err)
}
```

> **Note.** Providers created through `New`/`NewDefault` pin Gemini
> Developer API requests to `v1beta` unless `HTTPOptions.APIVersion` or the
> `GOOGLE_GENAI_API_VERSION` environment variable is set explicitly. This keeps
> `-latest` model aliases (such as `gemini-flash-lite-latest`), context caching, and
> the Decisions API working, since the Google GenAI SDK defaults API-key clients to
> `v1` from v1.78.0 onward. Vertex AI / Enterprise clients (configured explicitly or
> via `GOOGLE_GENAI_USE_VERTEXAI` / `GOOGLE_GENAI_USE_ENTERPRISE`) keep the SDK
> default (`v1beta1`) when no version is set.

> **Custom endpoints.** A base URL that ends with an API version, such as `https://proxy.example.com/v1beta`, is split: the version moves to `HTTPOptions.APIVersion` and the base URL keeps the rest, because the SDK appends the version itself. This applies to `HTTPOptions.BaseURL`, `GOOGLE_GEMINI_BASE_URL` and `GOOGLE_VERTEX_BASE_URL`. An explicit `APIVersion` or `GOOGLE_GENAI_API_VERSION` wins over the suffix.

### Provider-wide defaults

`New(ctx, clientConfig, opts...)` takes the SDK `*genai.ClientConfig` (or `nil` for environment credentials) plus functional options that set defaults applied to every `Stream` call. Request-level extensions always win, and the input request is never mutated.

```go
provider, err := loomgenai.NewDefault(ctx,
    loomgenai.WithMediaResolution(genai.MediaResolutionLow),
    loomgenai.WithServiceTier(genai.ServiceTierFlex),
    loomgenai.WithImageDefaults(loomgenai.ImageGeneration{AspectRatio: "16:9"}),
)
```

`WithImageDefaults` and `WithAudioDefaults` only fill unset fields of an `ImageGeneration` / `AudioGeneration` extension the request already carries; they never enable media output on their own. `WithConfig(Config{...})` replaces all defaults at once.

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

Gemini native image generation models (such as `gemini-2.5-flash-image` and `gemini-3.1-flash-image`) can generate and edit images conversationally when configured with `loomgenai.ImageGeneration`. `WithMaxTokens` is ignored for these models (names containing `-image` or `nano-banana`): Google documents that Nano Banana models do not support `max_output_tokens`, that it does not cap image tokens or billing, and that sending it can fail or return incomplete responses. Use the image size and thinking level to control output tokens instead.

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

### Conversational Audio & Music Generation (Lyria 3 & Gemini TTS)

Configure Gemini TTS models (such as `gemini-3.1-flash-tts-preview`) and Lyria 3 music generation models (`lyria-3-clip-preview` and `lyria-3-pro-preview`) using `loomgenai.AudioGeneration`, and read generated audio blocks via `resp.Audio()`:

```go
// 1. Speech synthesis with Gemini TTS
ttsModel, err := llm.NewModel(provider, "gemini-3.1-flash-tts-preview", nil)
if err != nil {
    log.Fatal(err)
}

ttsResp, err := ttsModel.Invoke(ctx, message.MessageList{
    message.NewUser(&message.TextBlock{Text: "Say warmly: Welcome to Loom!"}),
}, llm.WithExtensionOption(loomgenai.AudioGeneration{
    Voice:        "Kore",
    LanguageCode: "en-US",
}))
if err != nil {
    log.Fatal(err)
}

for _, aud := range ttsResp.Audio() {
    // aud.Data contains raw audio bytes and aud.MIMEType holds e.g. "audio/L16;codec=pcm;rate=24000"
    fmt.Printf("Generated speech: %s (%d bytes)\n", aud.MIMEType, len(aud.Data))
}

// 2. Multi-speaker synthesis
multiResp, err := ttsModel.Invoke(ctx, message.MessageList{
    message.NewUser(&message.TextBlock{Text: "Joe: Ready to ship?\nJane: Always ready."}),
}, llm.WithExtensionOption(loomgenai.AudioGeneration{
    MultiSpeaker: []loomgenai.SpeakerVoice{
        {Speaker: "Joe", Voice: "Puck"},
        {Speaker: "Jane", Voice: "Zephyr"},
    },
}))

// 3. Music generation with Lyria 3 (text lyrics + MP3 audio)
lyriaModel, err := llm.NewModel(provider, "lyria-3-clip-preview", nil)
if err != nil {
    log.Fatal(err)
}

songResp, err := lyriaModel.Invoke(ctx, message.MessageList{
    message.NewUser(&message.TextBlock{Text: "Create an upbeat synthwave track with a chorus."}),
}, llm.WithExtensionOption(loomgenai.AudioGeneration{
    Modalities: []profile.Modality{profile.ModalityText, profile.ModalityAudio},
}))
if err != nil {
    log.Fatal(err)
}
fmt.Println(songResp.Content.Text())
for _, track := range songResp.Audio() {
    fmt.Printf("Generated music: %s (%d bytes)\n", track.MIMEType, len(track.Data))
}
```

When `Modalities` is omitted, `loomgenai.AudioGeneration` defaults to `[profile.ModalityAudio]`. Streaming audio chunks (`audio/pcm`, `audio/L16`, `audio/mpeg`, etc.) are automatically coalesced by `message.AssistantAggregator`, and assistant `AudioBlock` responses (along with any `thought_signature` extras) can be passed back in subsequent turns for multi-turn refinement.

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

### Video Input

Gemini models accept video as inline bytes (under 100 MB), as a file URI (`gs://` or a Files API URL), or as a public YouTube URL. Inline data and non-YouTube URLs require a `MIMEType`; a missing MIME type fails before the request is sent.

```go
resp, err := model.Generate(ctx, []message.Message{
    message.NewUser(
        &message.VideoBlock{URL: "gs://bucket/demo.mp4", MIMEType: "video/mp4"},
        &message.TextBlock{Text: "Summarize this video."},
    ),
})
```

Attach clip controls with `loomgenai.VideoMetadata` in the block's `Extras`. All fields are optional; `FPS` must be greater than 0 and at most 24, and `EndOffset` must be after `StartOffset`. `Processing` selects `genai.MediaProcessingStatic` (fixed-rate frames) or `genai.MediaProcessingAgentic` (the model navigates the video on demand), and `ContentLayers` chooses frames, audio and/or transcript:

```go
fps := 5.0
video := &message.VideoBlock{
    URL:      "gs://bucket/demo.mp4",
    MIMEType: "video/mp4",
    Extras: map[string]any{
        loomgenai.VideoMetadataKey: loomgenai.VideoMetadata{
            StartOffset: 30 * time.Second,
            EndOffset:   90 * time.Second,
            FPS:         &fps,
        },
    },
}
```

Use the `loomgenai.MediaResolution` extension to trade detail for tokens across all image and video input in a request:

```go
model = model.WithExtension(loomgenai.MediaResolution{Level: genai.MediaResolutionLow})
```

> **Note.** Video blocks are accepted in user messages and tool results only. The Go SDK exposes `static` and `agentic` processing but has no `auto` value, so leave `Processing` empty to use the model's default (`auto` on Gemini Helium).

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
provider, err := loomgenai.NewDefault(ctx)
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
provider, err := loomgenai.NewDefault(ctx)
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

## 7. Live Bidirectional Sessions (`live`)

`loomgenai.Provider` implements the [`live.Provider`](../live.md) interface over Gemini's WebSocket Live API (`client.Live.Connect`) for full-duplex audio, image/video, text, and tool-calling sessions with models such as `gemini-3.1-flash-live-preview`. Use `loomgenai.LiveOptions` to configure Gemini-specific options like session resumption (`ResumptionHandle`), affective dialog (`EnableAffectiveDialog`), proactive audio (`ProactiveAudio`), context window compression (`ContextWindowCompression`), multi-speaker voices (`MultiSpeaker`), thinking, media resolution, language code, and sampling parameters:

```go
import (
    "context"
    "log"
    "time"

    "github.com/masterkeysrd/loom/live"
    "github.com/masterkeysrd/loom/message"
    "github.com/masterkeysrd/loom/profile"
    loomgenai "github.com/masterkeysrd/loom/providers/genai"
)

ctx := context.Background()
provider, err := loomgenai.NewDefault(ctx)
if err != nil {
    log.Fatal(err)
}

liveModel, err := live.NewModel(provider, "gemini-3.1-flash-live-preview", &live.ModelConfig{
    Instructions: "You are a concise, natural voice assistant.",
    Config: live.SessionConfig{
        Modalities:    []profile.Modality{profile.ModalityAudio},
        Voice:         "Kore",
        InputFormat:   live.AudioFormat{Encoding: "pcm16", SampleRate: 16000},
        OutputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
        TranscribeIn:  true,
        TranscribeOut: true,
        TurnDetection: &live.TurnDetection{
            Mode:            "auto",
            SilenceDuration: 500 * time.Millisecond,
        },
    },
    Extensions: map[string]live.Extension{
        loomgenai.LiveExtensionID: loomgenai.LiveOptions{
            EnableAffectiveDialog:    new(true),
            ContextWindowCompression: true,
            LanguageCode:             "en-US",
        },
    },
})
if err != nil {
    log.Fatal(err)
}

session, err := liveModel.Connect(ctx, nil)
if err != nil {
    log.Fatal(err)
}
defer session.Close()

_ = session.Send(ctx, message.NewUser(&message.AudioBlock{
    Data:     pcm16Frame,
    MIMEType: "audio/pcm;rate=16000",
}))
```

See the [Live guide](../live.md) for session event handling (`*live.ChunkEvent`, `*live.TranscriptEvent`, `*live.InterruptedEvent`, `*live.TurnCompleteEvent`, `*live.ResumptionEvent`, `*live.GoAwayEvent`), automatic tool execution (`WithAutoTools`), and conversation history recording (`WithHistory`).


