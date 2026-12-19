---
title: "TypeSafe AI"
---

The TypeSafe AI provider (`loomtypesafe`) offers native, high-performance integration with TypeSafe AI's dedicated **System One / Decision Model** API. 

Unlike general-purpose generative LLM providers, TypeSafe AI is purpose-built specifically for ultra-fast, calibrated probabilistic decisions, binary predicates, categorical classification, and ordinal scoring.

---

## 1. Overview

TypeSafe AI provides dedicated System One endpoints:
- **Evaluation**: `POST https://api.typesafe.ai/v1/systemone`
- **Model Discovery**: `GET https://api.typesafe.ai/v1/models`

`loomtypesafe.Provider` natively implements both [`decision.Provider`](../decision.md) and `profile.Provider`, allowing it to be plugged directly into `decision.NewModel` without any adapter.

### Key Capabilities
- **Ultra-low latency & cost**: Purpose-built decision inference at **$0.042 per 1M input tokens** ($0 output tokens).
- **Automatic payload compression**: Payloads ≥ 1 KiB are automatically gzip-compressed by default.
- **Resilient retries**: Same policy as the TypeSafe SDKs: 2 retries on connection failures and HTTP `408`, `429` and `5xx` (including `529 Overloaded`), with exponential backoff from 500 ms to 5 s (25% jitter), `Retry-After` / `retry-after-ms` honored up to 60 s, and a 30 s total retry budget.
- **Dynamic model catalog**: Models and profiles are queryable via `provider.ListModels(ctx)`.
- **Extended context extension**: Context limits can be scaled from 64k up to 262k tokens via `loomtypesafe.LongContext`.

---

## 2. Setup & Authentication

The TypeSafe AI provider uses the `TYPESAFE_API_KEY` environment variable for authentication:

```bash
export TYPESAFE_API_KEY='your-typesafe-api-key'
# Optional: override default API endpoint (https://api.typesafe.ai)
export TYPESAFE_BASE_URL='https://api.typesafe.ai'
```

---

## 3. Initialization & Configuration

### Default Provider
Reads `TYPESAFE_API_KEY` and optional `TYPESAFE_BASE_URL` from the environment:

```go
import (
    "github.com/masterkeysrd/loom/decision"
    loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

provider, err := loomtypesafe.NewDefault()
if err != nil {
    log.Fatal(err)
}
```

### Custom Provider Options
Use functional options to configure the client:

```go
provider, err := loomtypesafe.New("ts-custom-key",
    loomtypesafe.WithBaseURL(loomtypesafe.USBaseURL), // US-only processing (1.1x price)
    loomtypesafe.WithHTTPClient(&http.Client{Timeout: 30 * time.Second}),
    loomtypesafe.WithCompression(true), // Enabled by default for payloads >= 1 KiB
    loomtypesafe.WithMaxRetries(5),     // Retries on connection errors, 408, 429 and 5xx (default: 2, 0 disables)
    loomtypesafe.WithLongContext(true), // Default for every request without its own LongContext extension
)
if err != nil {
    // handle error
}
```

The API key is the first argument of `New`. The other settings are options, and `WithConfig(loomtypesafe.Config{...})` sets the whole configuration at once:
- `WithBaseURL(string)`: Overrides the base URL (defaults to `https://api.typesafe.ai`; `USBaseURL` selects US-only processing). An invalid URL is an error from `New`.
- `WithHTTPClient(*http.Client)`: Injects a custom HTTP client.
- `WithCompression(bool)`: Controls automatic gzip compression for requests ≥ 1 KiB (enabled by default).
- `WithMaxRetries(int)`: Sets the maximum number of retries on connection failures and `408`, `429` or `5xx` responses (default: 2; zero or a negative value disables retries).
- `WithLongContext(bool)`: Sends the long-context header on every request by default. A request-level `LongContext` extension overrides it, so `LongContext{Enabled: false}` switches it off for one call.

---

## 4. Models & Pricing

TypeSafe AI models specialize in deterministic probability calibration:

| Model Constant | Model ID | Description | Context Limit | Input Price / 1M |
|---|---|---|---|---|
| `loomtypesafe.ModelJevLatest` | `"jev-latest"` | Latest stable alias (points to `jev-1.14.0`) | 64k (262k with extension) | $0.042 |
| `loomtypesafe.ModelJevPreview` | `"jev-preview"` | Preview alias (points to `jev-1.16.0`) | 64k (262k with extension) | $0.042 |
| `loomtypesafe.ModelJev1_16_0` | `"jev-1.16.0"` | Pin to version 1.16.0 (LTSafe, 24-month support) | 64k (262k with extension) | $0.042 (introductory $0.021 through 2026-12-31 UTC) |
| `loomtypesafe.ModelJev1_14_0` | `"jev-1.14.0"` | Pin to version 1.14.0 | 64k (262k with extension) | $0.042 |
| `loomtypesafe.ModelJev1_13_0` | `"jev-1.13.0"` | Pin to version 1.13.0 | 64k (262k with extension) | $0.042 |

Aliases move when TypeSafe publishes a new release, so pin a versioned ID in production if you have tuned probability or confidence thresholds. Model profiles list text and image input; see [Images and Box questions](#images-and-box-questions).

### Keeping Profiles Current

`profiles.gen.go` is generated from the canonical TypeSafe entries in [models.dev](https://models.dev) (`models.json`, which carries no prices), and `profiles.go` sets the standard input price and the `jev-preview` alias. To refresh it:

```bash
go generate ./providers/typesafe/
```

`loomgen llm-profiles` reads one of the three models.dev endpoints with `-source`: `api` (per provider, with prices, the default), `models` (canonical models per lab, used with `-lab`) or `catalog` (both, used with either `-provider` or `-lab`).

`go generate` also runs `loomgen openapi-types`, which writes `wire.gen.go` (the request and response types) from TypeSafe's published OpenAPI document at `https://api.typesafe.ai/openapi.json`. Only the generated file is committed, so a `git diff` after regenerating shows API drift. The generator fails on schema constructs it does not support instead of guessing. The scheduled `update-profiles` workflow already runs `go generate ./...`, so it picks both files up.

To check whether the models your account can use all have a profile, call `MissingProfiles`:

```go
missing, err := provider.MissingProfiles(ctx)
if err != nil {
    log.Fatal(err)
}
fmt.Println("models without a profile:", missing)
```

The opt-in test `TestLiveModelsHaveProfiles` runs the same check when `TYPESAFE_API_KEY` is set.

### Dynamic Model Discovery
You can query the TypeSafe AI catalog at runtime via `ListModels`:

```go
models, err := provider.ListModels(ctx)
if err != nil {
    log.Fatal(err)
}

for _, m := range models {
    fmt.Printf("Model: %-15s Released: %s (%s)\n", m.Name, m.ReleaseDate, m.Description)
}
```

---

## 5. Supported Question Types

TypeSafe AI natively supports four decision question types:

1. **Binary Predicate (`decision.Predicate`)**:
   - Maps to TypeSafe AI's `"noul"` question type.
   - Supports explicit criteria via `.WithCriteria(trueDesc, falseDesc)`.
2. **Categorical Choice (`decision.Choice`)**:
   - Maps to TypeSafe AI's `"choice"` question type.
   - Supports up to **255 discrete options**.
3. **Ordinal Score (`decision.Score`)**:
   - Maps to TypeSafe AI's `"score"` question type.
   - Evaluates across **2 to 10 rubric levels**.
4. **Bounding Box (`decision.Box`)**:
   - Maps to TypeSafe AI's `"box"` question type and answers with a `decision.BoundingBox`.
   - Needs an image and Jev 1.14 or later. See below.

### Images and Box questions

TypeSafe calls images and Box questions "Dreamer-ready": the request format, answers and limits can change between releases, so treat them as prototype features.

The input and each question's instructions are a `message.Content` of text, structured data and image blocks. The provider turns them into the request `state` and `instructions` like this:

| Blocks | Sent as |
|---|---|
| One unnamed text block | a string |
| One unnamed structured block | its JSON value, as a native object or array |
| One unnamed image block | the asset reference, so the image is the whole state |
| Several unnamed blocks | an array in order: text as strings, structured data as values, images as references. Questions address them by position, such as `` `state[1]` `` |
| Any named block | an object. Named blocks become keys, and unnamed blocks are collected under `content` |

Name a block with `message.ExtraNameKey` in its `Extras`. Duplicate names, and the reserved name `content`, are rejected before any request is sent.

```go
photo, _ := os.ReadFile("kitchen.jpg") // PNG or JPEG, 280-1568 px per side

resp, err := model.Evaluate(ctx,
    decision.Of(
        &message.TextBlock{Text: "Kitchen photo"},
        &message.ImageBlock{Data: photo, MIMEType: "image/jpeg"},
    ),
    decision.Predicate("mug_visible", "Is there a coffee mug in `state[1]`?"),
    decision.Box("mug", "the coffee mug in `state[1]`"),
)
if err != nil {
    log.Fatal(err)
}

visible, _ := resp.Predicate("mug_visible")
mug, _ := resp.Box("mug")
if visible.Passed(0.7) && mug.Confidence > 0.6 {
    left, top, right, bottom := mug.Box.Rect(imgWidth, imgHeight) // fractions to pixels
    fmt.Println(left, top, right, bottom)
}
```

Names make the questions read better. This compares two photos by name:

```go
before := &message.ImageBlock{Data: beforePNG, Extras: map[string]any{message.ExtraNameKey: "before"}}
after := &message.ImageBlock{Data: afterPNG, Extras: map[string]any{message.ExtraNameKey: "after"}}

resp, err := model.Evaluate(ctx,
    decision.Of(before, after),
    decision.Predicate("changed", "Did `after` change from `before`?"),
)
```

- Images can also go in a question's instructions, using `Question.WithInstructions(...)`. A named image becomes a key of the instructions object, and unnamed text is kept under `content`.
- Each image must carry inline PNG or JPEG bytes in `Data`. URL and file ID images, audio and video are rejected before any request is sent. If `MIMEType` is empty the content type is sniffed from the bytes. An image used in several places is uploaded once.
- A Box answer is always a box. There is no "not found" result, so ask a predicate next to it, as above. A Box question needs an image in the input, and Jev 1.14 or later.
- `decision.State(v)` turns any other value into a structured block, which is sent as native JSON. It is plain data, so media nested inside a map or struct is not detected. Pass images as blocks.
- Passing a `message.Message` or a message list to `State` uses the content of each message without its reasoning blocks. Documents and tool calls are rejected.
- Addressing by position or name is a convention of this provider. It is not part of `decision.Box`.

**Upload format.** A single image is embedded as base64 in the JSON body. With two or more images the provider sends a `multipart/form-data` request instead: the JSON is the first part (`request`) and each image is its own file part. Multipart avoids the roughly 33% base64 overhead against the 32 MiB body limit. Multipart bodies are not gzip-compressed, since the images are already compressed.

**Limits are enforced by the API, not by Loom.** The provider does not decode images, so it cannot check these before sending, and a violation comes back as an API error (HTTP 400 or 413):

| Limit | Value |
|---|---|
| Format | PNG or JPEG, still images only (animated PNG is rejected) |
| File size | 16 MiB per image |
| Width and height | 280 to 1568 px each |
| Total pixels | 78,400 to 2,458,624 |
| Request body | 32 MiB, shared by all images |
| Expanded request | 32 MiB after every reference is replaced by its image |

Prepare images before sending: resize so the longest side is at most 1568 px, rotate the pixels upright (EXIF orientation is not applied), and use baseline JPEG. TypeSafe lists the full rules on its Images page.

---

## 6. Danger Zone: Long Context Extension

By default, TypeSafe AI enforces a **64k token limit** per request (with up to 32k tokens per question). 

To evaluate large documents, legal contracts, or extensive conversation transcripts, enable the `LongContext` extension. This sends the `TypeSafe-Danger-Zone-Long-Context: true` header to elevate context capacity to **262k tokens**:

### Model-Level Configuration
```go
// Enable long context for all calls made by this model
model = model.WithExtension(loomtypesafe.LongContext{Enabled: true})
```

### Call-Level Configuration
```go
// Enable long context for a single evaluation request
resp, err := model.EvaluateWithOptions(
    ctx,
    decision.Text(hugeDocument),
    questions,
    decision.WithExtensionOption(loomtypesafe.LongContext{Enabled: true}),
)
```

---

## 7. Basic Usage Example

Here is a complete example demonstrating single-question checks and batch evaluations:

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/decision"
    loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

func main() {
    ctx := context.Background()

    // 1. Initialize the TypeSafe AI provider
    provider, err := loomtypesafe.NewDefault()
    if err != nil {
        log.Fatalf("Failed to initialize TypeSafe provider: %v", err)
    }

    // 2. Instantiate a decision model using jev-latest
    model, err := decision.NewModel(provider, loomtypesafe.ModelJevLatest, nil)
    if err != nil {
        log.Fatalf("Failed to create decision model: %v", err)
    }

    // 3. Single-question shortcut: Check (Predicate)
    input := decision.Text("Customer states: 'I never authorized this $450 transaction on my card.'")
    ans, err := model.Check(ctx, input, "Is this a fraud or unauthorized transaction dispute?")
    if err != nil {
        log.Fatal(err)
    }

    if ans.Passed(0.80) {
        fmt.Printf("Dispute flagged (probability: %.2f, confidence: %.2f)\n", 
            ans.Probability, ans.Confidence)
    }

    // 4. Batch evaluation with Predicate, Choice, and Score
    orderState := struct {
        Amount   float64 `json:"amount"`
        Shipping string  `json:"shipping"`
        NewUser  bool    `json:"new_user"`
    }{
        Amount:   1299.99,
        Shipping: "International Courier",
        NewUser:  true,
    }

    resp, err := model.Evaluate(ctx, decision.State(orderState),
        decision.Predicate("high_value", "Is this an unusually high-value order?").
            WithCriteria("Amount exceeds $1,000", "Amount is under $1,000"),
        decision.Choice("action", "Select the recommended review action",
            decision.Opt("approve", "Auto-approve order"),
            decision.Opt("hold", "Hold for verification"),
            decision.Opt("reject", "Reject transaction"),
        ),
        decision.Score("risk", "Rate transaction risk level",
            decision.Lvl("low", "Normal risk pattern"),
            decision.Lvl("medium", "Elevated risk pattern"),
            decision.Lvl("high", "Critical risk pattern"),
        ),
    )
    if err != nil {
        log.Fatal(err)
    }

    if a, ok := resp.Choice("action"); ok {
        fmt.Printf("Selected Action: %s (confidence: %.2f)\n", a.Choice, a.Confidence)
    }
    if s, ok := resp.Score("risk"); ok {
        fmt.Printf("Risk Score: %.2f (normalized: %.2f)\n", s.Score, s.NormalizedScore())
    }
}
```

---

## Next Steps

- Learn more about [Decision Models ⚖️](../decision.md) and graph routing integration.
- Check out other providers like [OpenAI](./openai.md) and [Ollama](./ollama.md).
