---
title: "OpenAI"
---

The OpenAI provider allows you to use all standard GPT models, including reasoning models like `o1` and `o3-mini`, as well as standard models like `gpt-4o`.

## 1. Installation

Ensure you have the Loom package installed:

```bash
go get github.com/masterkeysrd/loom
```

## 2. Setup & Authentication

The OpenAI provider uses the `OPENAI_API_KEY` environment variable for authentication by default.

```bash
export OPENAI_API_KEY='your-api-key-here'
```

> **Note (`openai-go/v4`):** Authenticated OpenAI requests require HTTPS (including custom `OPENAI_BASE_URL` values). For local loopback HTTP endpoints in development or tests, construct a custom `openai.NewClient(...)` with `option.WithUnsafeAllowHTTP()` and pass it to `loomopenai.New`.

## 3. Basic Usage

```go
import (
    "github.com/masterkeysrd/loom/llm"
    "github.com/masterkeysrd/loom/providers/openai"
)

// Create the provider
provider, err := loomopenai.NewDefault()
if err != nil {
    // handle error
}

// Instantiate a model
model, err := llm.NewModel(provider, "gpt-4o", nil)
if err != nil {
    log.Fatal(err)
}
```

## 4. Advanced Features

### Reasoning Models (Thinking)

For models like `o1` or `o3-mini` that support internal reasoning, you can configure the thinking effort.

```go
model = model.WithThinkingEffort("medium") // low, medium, high
```

### Structured Output

OpenAI's native JSON Schema enforcement is supported.

```go
model = model.WithStructuredOutput(myJsonSchema)
```

Schemas are sent with `strict: true`, which OpenAI only accepts for closed objects. Loom therefore sets `additionalProperties: false` and lists every property as required on each object of your schema (including nested objects, array items, `anyOf`/`oneOf`/`allOf` branches and `$defs`) before sending it. Your schema value is not modified. An object that already sets `additionalProperties` keeps it, and is then sent as is, so OpenAI may reject it. Properties you declared optional become required, so model optional values as nullable types (for example `anyOf` with `null`).

### Prompt Caching

OpenAI automatically caches prompt prefixes longer than 1024 tokens. Loom allows you to optimize this behavior using the `PromptCache` extension:

#### 1. Cache Bucketing (Key)
Use a stable identifier to improve cache hit rates by bucketing similar requests together.

```go
model = model.WithExtension(loomopenai.PromptCache{
    Key: "user-session-123",
})
```

#### 2. Extended Retention
By default, caches are ephemeral. You can enable extended caching (up to 24 hours) for specific prefixes.

```go
model = model.WithExtension(loomopenai.PromptCache{
    Retention: "24h",
})
```

## 5. Responses API ⚡

OpenAI's **Responses API** (`/v1/responses`) provides agentic capabilities including built-in tools (web search, file search), server-side state continuation, and encrypted reasoning persistence.

### Output citations

For Responses output text, the aggregated `message.TextBlock.Annotations` contains
`*message.Citation` values for URL citations. Each carries the URL and title; when
available, `Span` is a half-open UTF-8 byte range in that text block. A missing
or unrepresentable range leaves `Span` nil. File citations, container file
citations, file paths, and other annotation kinds retain their provider type
and fields as `*message.GenericAnnotation` values. A `url_citation` without a
URL is also preserved in this generic form.

When consuming raw chunks, apply `message.TextAnnotationChunk` updates to the
indicated text block, or use `message.AssistantAggregator`. An update may arrive
after the text it annotates. No text block is created for metadata alone.

### Hybrid Routing

You can enable the Responses API either globally or per-request:

```go
// 1. Explicit opt-in at provider level:
provider, err := loomopenai.NewDefault(
    loomopenai.WithAPIMode(loomopenai.APIModeResponses),
)

// 2. Or automatic feature-triggered routing:
// Loom automatically routes to /v1/responses whenever Responses features
// (such as WebSearch, FileSearch, or conversation continuation) are used:
model = model.WithExtension(loomopenai.WithWebSearch())
```

#### Provider-Wide Defaults

Prompt caching and built-in Responses tools can also be set once when the provider is created. A request that carries its own `PromptCache` or `ResponsesOptions` extension replaces the matching default entirely.

```go
provider, err := loomopenai.NewDefault(
    loomopenai.WithPromptCache(loomopenai.PromptCache{Retention: "24h"}),
    loomopenai.WithResponsesOptions(loomopenai.WithWebSearch()),
)
```

### State Management & Message Pruning (`use_previous_response_id`)

When continuing conversational threads with `store: true` (default), Loom can automatically extract the response ID from the latest assistant message metadata (`openai.response_id`), set `previous_response_id`, and drop previous messages from the request payload to minimize token transmission:

```go
model = model.WithExtension(loomopenai.ResponsesOptions{
    Enabled:               true,
    UsePreviousResponseID: true,
})

// Turn 1
history := []message.Message{
    message.NewUserText("Hi, I'm Bob."),
}
resp1, _ := model.Generate(ctx, history)
// resp1 has metadata["openai.response_id"] = "resp_abc123"
history = append(history, resp1)

// Turn 2
history = append(history, message.NewUserText("What is my name?"))
// Loom automatically prunes Turn 1 and sets previous_response_id="resp_abc123"
resp2, _ := model.Generate(ctx, history)
```

### Dual Storage Modes & Encrypted Content (`encrypted_content`)

The Responses API supports both stateful server storage and Zero Data Retention (ZDR):

* **`Store: true` (Default)**: OpenAI retains conversation trees server-side, enabling message pruning via `previous_response_id`.
* **`Store: false` (Zero Data Retention)**: OpenAI retains no conversation history. Loom sends the complete conversation history client-side while preserving internal reasoning tokens via OpenAI's `encrypted_content` in `ThinkingBlock.Extras[openai.encrypted_content]`.

```go
storeFalse := false
model = model.WithExtension(loomopenai.ResponsesOptions{
    Store: &storeFalse, // Enforce Zero Data Retention compliance
})
```

### Native Tool Search & Deferred Tools (gpt-5.4+)

Starting with `gpt-5.4`, OpenAI's Responses API natively supports **Tool Search** and **Deferred Tools** (`defer_loading: true`). This allows you to provide extensive tool catalogs without paying upfront token costs:

```go
// 1. Define deferred tools
calcTool, _ := tool.New("calculate_mortgage", "...", "...", handler, tool.WithDeferLoading())

// 2. Enable Responses API Tool Search
model, err = llm.NewModel(provider, "gpt-5.4", nil)
if err != nil {
    log.Fatal(err)
}
model = model.
    BindTools(calcTool).
    WithExtension(loomopenai.WithToolSearch())
```

#### Client Search Output (`tool_search_output`)
When a tool search tool (like `tool.NewBM25Search`) is executed, it returns `[]message.ToolReferenceBlock`. Loom automatically maps these results into OpenAI's `tool_search_output` response input items:

```go
searchResult := &message.ServerToolResult{
    ToolCallID: "call_search_1",
    Name:       "tool_search",
    Content: message.Content{
        &message.ToolReferenceBlock{ToolName: "calculate_mortgage"},
    },
}
```

#### Mid-Conversation Dynamic Tool Addition (`additional_tools`)
You can dynamically activate or define tools mid-conversation without executing a tool search. Loom maps these directly to OpenAI's `additional_tools` input items:

1. **By Reference (`ToolReferenceBlock`)**: Activates a pre-registered deferred tool:
```go
// Injects the pre-registered tool schema into the active turn
msg := message.NewSystem(&message.ToolReferenceBlock{ToolName: "convert_currency"})
```

2. **By Value (`ToolDefinitionBlock` / `tool.ToBlock()`)**: Injects a complete tool definition inline:
```go
calcTool, _ := tool.New("calculate_mortgage", "...", "...", handler)

// Injects the complete tool definition into additional_tools
msg := message.NewUser(
    &message.TextBlock{Text: "Please calculate mortgage:"},
    calcTool.ToBlock(), // *message.ToolDefinitionBlock
)
```

> **Note.** Native tool search and mid-conversation tool additions require `gpt-5.4` or later with the Responses API. For models prior to `gpt-5.4` (e.g. `gpt-4o`, `o3-mini`) or when using standard Chat Completions, use `llm.DeferredToolsMiddleware(nil)` and `llm.InlineToolsMiddleware(nil)` to gain deferred and inline tool benefits via client-side transformation.

### Conversational Image Generation (`image_generation`)

Loom supports OpenAI's built-in `image_generation` server tool through the Responses API. Passing `loomopenai.WithImageGeneration(...)` automatically routes requests to `/v1/responses`:

```go
partials := 2
model = model.WithExtension(loomopenai.WithImageGeneration(loomopenai.ImageGenerationConfig{
    Model:         "gpt-image-2.6-sunburst",
    OutputFormat:  "png",
    Quality:       "high",
    Size:          "1024x1024",
    PartialImages: &partials, // 0..3 streaming previews
}))

resp, err := model.Generate(ctx, []message.Message{
    message.NewUserText("Design a minimalist mountain logo."),
})
if err != nil {
    log.Fatal(err)
}

for _, img := range resp.Images() {
    // img.Data holds decoded image bytes; img.MIMEType is e.g. "image/png"
    _ = os.WriteFile("logo.png", img.Data, 0o644)
}
```

#### Configuration (`ImageGenerationConfig`)
All fields in `ImageGenerationConfig` are optional overrides over OpenAI's API defaults:
* `Model`, `Action` (`"generate"`, `"edit"`, `"auto"`), `Background` (`"transparent"`, `"opaque"`, `"auto"`), `InputFidelity` (`"high"`, `"low"`), `Moderation` (`"auto"`, `"low"`), `Complexity` (`"low"`, `"medium"`, `"high"`).
* `OutputFormat` (`"png"`, `"webp"`, `"jpeg"`, `"gif"`, `"svg"`), `OutputCompression`, `Quality`, `Size`.
* `PartialImages` (`0`–`3`) to stream intermediate preview images.
* `InputImageMaskURL` / `InputImageMaskFileID` for inpainting masks.

#### Partial Image Streaming
When `PartialImages` is greater than `0`, `model.Stream(...)` emits:
1. A `*message.ServerToolCall` (`Name: "image_generation"`) when the tool call begins.
2. Intermediate `*message.ServerToolResult` chunks (`Partial: true`) containing preview `*message.ImageBlock` values tagged with `Extras[loomopenai.PartialImageIndexKey]`.
3. A final `*message.ServerToolResult` (`Partial: false`) with the completed image and metadata (`status`, `revised_prompt`, `action`, `background`, `output_format`, `quality`, `size`, and `error` on failure).

`message.AssistantAggregator` automatically coalesces all partial previews for a given tool call ID into the single final `ServerToolResult`, so `resp.Images()` returns only the final generated image(s).

#### Multi-Turn Editing & Replay
You can continue editing or referencing generated images across turns in either storage mode:
* **Stateful (`UsePreviousResponseID: true`)**: Loom extracts `openai.response_id` even from image-only assistant turns and sets `previous_response_id` automatically.
* **Stateless / Zero Data Retention (`Store: false`)**: Loom replays the assistant turn's `ServerToolResult{Name: "image_generation"}` back to OpenAI as an `image_generation_call` input item with its base64 `result` and generation metadata.

### Video Understanding (`video_read`)

`gpt-6.3-astra` can read uploaded videos through the Responses API. The model works agentically: it uses OpenAI's hosted `video_read` tool to inspect the segments it needs, and the answer arrives as normal assistant text.

OpenAI references videos by Files API file ID, so upload the video first (`purpose: "user_data"`) and set the returned ID on `VideoBlock.FileID`:

```go
file, err := client.Files.New(ctx, openai.FileNewParams{
    File:    videoReader,
    Purpose: openai.FilePurposeUserData,
})
if err != nil {
    log.Fatal(err)
}

resp, err := model.Generate(ctx, []message.Message{
    message.NewUser(
        &message.VideoBlock{MIMEType: "video/mp4", FileID: file.ID},
        &message.TextBlock{Text: "Where did each shot land? Include timestamps."},
    ),
})
```

Loom automatically routes the request to `/v1/responses`, sends the video as an `input_video_reference`, and adds the `video_read` tool. A video block without a file ID fails fast with `profile.ErrUnsupportedModality`.

### Media in Tool Results

On the Responses API, a tool result (`message.Tool`) can carry images, documents, and audio next to its text: they are sent as an ordered list of text, image, file, and audio parts in the `function_call_output`. Images and documents accept inline data, URLs, or file IDs; audio accepts inline data, a base64 `data:` URL, or a file ID (remote audio URLs fail with `profile.ErrUnsupportedModality`). Video in a tool result fails with `profile.ErrUnsupportedModality`, and the Chat Completions API only accepts text in tool messages, so any media there fails the same way.

### Uploaded File IDs

`ImageBlock`, `AudioBlock`, `VideoBlock` and `DocumentBlock` all carry an optional `FileID` for media you already uploaded with the Files API. A block that has only a `FileID` routes the request to the Responses API automatically:

```go
message.NewUser(
    &message.TextBlock{Text: "Compare these."},
    &message.ImageBlock{FileID: "file-img123"},
    &message.DocumentBlock{FileID: "file-doc456"},
)
```

File IDs are issued by OpenAI and only work with OpenAI. The Chat Completions API accepts them for documents only; image and audio file IDs fail with `profile.ErrUnsupportedModality`, and other providers reject blocks that have no inline data or URL.

> **Note.** Only hosted (`execution: "server"`) reads are supported, and `video_read` calls and results are not surfaced as blocks. Delete the uploaded file when you no longer need follow-up questions. Video input on other models, and `VideoBlock` in assistant or system messages, is still rejected.

## 6. Model Catalog & Live Discovery

The provider includes a static catalog of OpenAI models (with pricing, modalities, and context limits) accessible synchronously via `ListProfiles()` and `GetProfile()`, and also implements [`llm.ModelLister`](../llm/discovery.md#list-available-models) against OpenAI's `/v1/models` and `/v1/models/{model}` endpoints:

```go
// 1. Static in-memory catalog
profiles := provider.ListProfiles()
for _, p := range profiles {
    fmt.Printf("Model: %s, Context: %d\n", p.ID, p.Limits.Context)
}

// 2. Live API discovery (enriches known models with static pricing/limits;
// also surfaces fine-tuned ft:... or OpenAI-compatible vLLM/LiteLLM models)
liveModels, err := provider.ListModels(ctx)
ftProfile, err := provider.GetModel(ctx, "ft:gpt-4o-mini:my-org:custom:1")
```

## 7. Decision Models (System One) ⚖️

`loomopenai.Provider` natively implements the [`decision.Provider`](../decision.md) interface, communicating directly with OpenAI's `/v1/decisions` endpoint. This allows you to evaluate fast, calibrated probabilistic questions using decision models such as `gpt-6-luna`.

You can pass the OpenAI provider directly to `decision.NewModel`:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/decision"
    "github.com/masterkeysrd/loom/providers/openai"
)

// 1. Create OpenAI provider
provider, err := loomopenai.NewDefault()
if err != nil {
    log.Fatal(err)
}

// 2. Instantiate decision model (e.g., gpt-6-luna)
decisionModel, err := decision.NewModel(provider, "gpt-6-luna", nil)
if err != nil {
    log.Fatal(err)
}

// 3. Fast probabilistic predicate check
input := decision.Text("Order #1294: Expedited overnight delivery to an unverified address with a new credit card.")
ans, err := decisionModel.Check(context.Background(), input, "Is this order high-risk fraud?")
if err != nil {
    log.Fatal(err)
}

if ans.Passed(0.80) {
    fmt.Printf("Flagged for fraud review (probability: %.2f, confidence: %.2f)\n", ans.Probability, ans.Confidence)
}
```

Calls to OpenAI decisions automatically record OpenTelemetry client spans decorated with `openai.api.type = "decisions"`.

## 8. Embedding Models 🧭

`loomopenai.Provider` also implements the [`embedding.Provider`](../embedding.md) interface for generating dense text embeddings using models like `text-embedding-3-small` and `text-embedding-3-large`:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/embedding"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

provider, err := loomopenai.NewDefault()
if err != nil {
    log.Fatal(err)
}

embedModel, err := embedding.NewModel(provider, "text-embedding-3-small", nil)
if err != nil {
    log.Fatal(err)
}

// Optionally reduce vector dimensions (e.g., 512)
embedModel = embedModel.WithDimensions(512)

vec, err := embedModel.EmbedQuery(context.Background(), "How does Loom handle state persistence?")
if err != nil {
    log.Fatal(err)
}
fmt.Printf("Vector dimensions: %d\n", vec.Dimension())
```

Calls to OpenAI embeddings automatically record OpenTelemetry client spans decorated with `openai.api.type = "embeddings"`.

## 9. Image Generation & Editing 🖼️

`loomopenai.Provider` natively implements the [`image.Provider`](../image.md) interface, routing text-to-image requests to `/v1/images/generations` and image editing requests (when source `Images` or a `Mask` are provided) to `/v1/images/edits` for models such as `gpt-image-2`, `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare`, and legacy `dall-e-*` models:

```go
import (
    "context"
    "log"
    "os"

    "github.com/masterkeysrd/loom/image"
    loomopenai "github.com/masterkeysrd/loom/providers/openai"
)

provider, err := loomopenai.NewDefault()
if err != nil {
    log.Fatal(err)
}

imgModel, err := image.NewModel(provider, "gpt-image-2", &image.ModelConfig{
    Output: image.OutputConfig{
        Size:    "1024x1024",
        Quality: "high",
        Format:  "png",
    },
})
if err != nil {
    log.Fatal(err)
}

imgModel = imgModel.WithExtension(loomopenai.ImageOptions{
    Moderation: "auto",
})

resp, err := imgModel.Invoke(context.Background(), image.Prompt("A minimalist mountain emblem"))
if err != nil {
    log.Fatal(err)
}

if first := resp.First(); first != nil {
    _ = os.WriteFile("emblem.png", first.Data, 0o644)
}
```

### Provider Options (`loomopenai.ImageOptions`)

Use `loomopenai.ImageOptions` with `WithExtension` or `image.Request.Extensions` for OpenAI-specific settings:
* `Compression`, `Moderation`, `Complexity`, `InputFidelity` (edits only), `EncryptedEditState` (edits only; captured on `Generated.Metadata[loomopenai.ImageEncryptedEditStateKey]`), `SafetyIdentifier`.
* `FrameCount`, `FrameDurationMs` (animated GIF output).
* `ResponseFormat` (`"b64_json"` or `"url"`) and `Style` (`"vivid"` or `"natural"`) for legacy `dall-e-*` models.

Calls automatically record OpenTelemetry client spans decorated with `openai.api.type = "images.generate"` or `"images.edit"`.

## 10. Conversational Audio Output 🔊

For Chat Completions audio-capable models such as `gpt-audio` and `gpt-4o-audio-preview`, configure spoken audio output with `loomopenai.WithAudioOutput(voice, format...)`. Requests carrying `AudioOutput` automatically route to `/v1/chat/completions` (even if the provider defaults to `APIModeResponses`) with `modalities: ["text", "audio"]`.

```go
model, err := llm.NewModel(provider, "gpt-audio", nil)
if err != nil {
    log.Fatal(err)
}

// Streaming audio on OpenAI Chat Completions requires "pcm16" (the default when format is omitted).
model = model.WithExtension(loomopenai.WithAudioOutput("coral"))

history := []message.Message{
    message.NewUserText("Give me a brief spoken summary of Go interfaces."),
}

resp, err := model.Generate(ctx, history)
if err != nil {
    log.Fatal(err)
}

for _, aud := range resp.Audio() {
    fmt.Println("Transcript:", aud.Transcript)
    // aud.Data contains raw PCM16 bytes (aud.MIMEType == "audio/pcm;rate=24000")
    // aud.ID holds the server-side audio ID (e.g. "audio_...") for multi-turn replay
    _ = os.WriteFile("reply.pcm", aud.Data, 0o644)
}
```

### Multi-Turn Replay (`audio.id`)

When continuing a spoken conversation, append the assistant response (`resp`) back into `history`. Loom sends the assistant turn's `AudioBlock.ID` as `audio: {"id": "<audio_id>"}` on `/v1/chat/completions` so OpenAI can reference the prior spoken turn without re-uploading raw audio bytes (note that OpenAI expires server-side audio IDs at the Unix timestamp stored in `AudioBlock.Extras[loomopenai.AudioExpiresAtKey]`).

## 11. Dedicated Speech Synthesis & Audio Transcription 🎙️

`loomopenai.Provider` natively implements [`audio.SpeechProvider`](../audio.md) (`/v1/audio/speech`) and [`audio.TranscriptionProvider`](../audio.md) (`/v1/audio/transcriptions`). See the [Audio guide](../audio.md) for portable model configuration, streaming, and tool adapters.

### Speech Synthesis (`audio.NewSpeechModel`)

```go
speechModel, err := audio.NewSpeechModel(provider, "gpt-4o-mini-tts", &audio.SpeechModelConfig{
    Output: audio.SpeechOutputConfig{
        Voice:  "coral",
        Format: "mp3", // mp3, opus, aac, flac, wav, pcm (or MIME types like "audio/wav")
    },
})
if err != nil {
    log.Fatal(err)
}

// Optional OpenAI-specific speech settings
speechModel = speechModel.WithExtension(loomopenai.SpeechOptions{
    StreamFormat: "sse", // "audio" (default) or "sse" (emits token usage metrics)
    // VoiceID: "voice_1234", // custom voice ID instead of built-in Voice
})

resp, err := speechModel.Invoke(ctx, &audio.SpeechRequest{
    Input: audio.SpeechInput{
        Text:         "Welcome to Loom.",
        Instructions: "Speak clearly at a steady pace.",
    },
})
if err != nil {
    log.Fatal(err)
}
_ = os.WriteFile("speech.mp3", resp.Data, 0o644)
```

### Audio Transcription (`audio.NewTranscriptionModel`)

```go
txModel, err := audio.NewTranscriptionModel(provider, "gpt-transcribe", nil)
if err != nil {
    log.Fatal(err)
}

txModel = txModel.WithExtension(loomopenai.TranscriptionOptions{
    ChunkingStrategy: "auto",
    Languages:        []string{"en"},
    Keywords:         []string{"Loom"},
    Include:          []string{"logprobs"},
})

audioBytes, _ := os.ReadFile("recording.wav")
txResp, err := txModel.Invoke(ctx, audio.Clip(audioBytes, "audio/wav"))
if err != nil {
    log.Fatal(err)
}
fmt.Println(txResp.Text)
```

* Streaming transcription (`transcript.text.delta`, `transcript.text.segment`, `transcript.text.done`) is used by default for `gpt-transcribe`, `gpt-4o-transcribe`, and `gpt-4o-mini-transcribe`.
* Non-streaming transcription is automatically selected for `whisper-1`, timestamped requests (`Timestamps` -> `verbose_json`), speaker diarization (`Diarize: true` -> `diarized_json`, optionally with `KnownSpeakerNames` / `KnownSpeakerReferences`), and explicit `ResponseFormat` values (`"verbose_json"`, `"diarized_json"`, `"text"`, `"srt"`, `"vtt"`).
* Direct `/v1/audio/translations` (`Config.Translate = true`) is not supported because the endpoint is deprecated; use `audio.TranscriptionFromLLM` for audio translation.
* Calls automatically record OpenTelemetry client spans decorated with `openai.api.type` (`"audio.speech"`, `"audio.transcriptions.stream"`, or `"audio.transcriptions"`).

## 12. Realtime Live Sessions (`live`)

`loomopenai.Provider` implements [`live.Provider`](../live.md) over the OpenAI Realtime WebSocket API (`/v1/realtime`). See the [Live guide](../live.md) for portable session lifecycle, audio streaming, automatic tool execution, and history recording.

```go
liveModel, err := live.NewModel(provider, "gpt-realtime", &live.ModelConfig{
    Instructions: "You are a concise voice assistant.",
    Config: live.SessionConfig{
        Modalities:   []profile.Modality{profile.ModalityAudio},
        Voice:        "marin",
        InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
        OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
        TranscribeIn: true,
        TurnDetection: &live.TurnDetection{
            Mode:            "auto",
            SilenceDuration: 500 * time.Millisecond,
        },
    },
})
if err != nil {
    log.Fatal(err)
}

// Optional OpenAI Realtime-specific settings
liveModel = liveModel.WithExtension(loomopenai.RealtimeOptions{
    NoiseReduction:     "near_field", // "near_field" or "far_field"
    SemanticVAD:        true,         // use semantic_vad instead of server_vad
    Eagerness:          "medium",     // "low", "medium", "high", "auto"
    MaxOutputTokens:    1024,
    TranscriptionModel: "gpt-transcribe",
    // Speed:   &speed,              // output playback speed multiplier
    // VoiceID: "voice_1234",        // custom voice ID
})

session, err := liveModel.Connect(ctx, nil)
if err != nil {
    log.Fatal(err)
}
defer session.Close()
```

* Audio frames sent as `*message.AudioBlock` stream via `input_audio_buffer.append`; text/multimodal turns and batched `*message.Tool` results are sent as `conversation.item.create` followed by `response.create`.
* Calls automatically record OpenTelemetry client spans decorated with `openai.api.type = "realtime"`.

