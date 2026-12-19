---
title: "Ollama"
---

The Ollama provider allows you to run open-source models (like Llama 3, Mistral, Qwen) locally on your machine.

## 1. Setup

Ollama must be installed and running on your system. You can download it from [ollama.com](https://ollama.com).

By default, Loom connects to the standard Ollama API at `http://localhost:11434`.

## 2. Basic Usage

```go
import (
    "github.com/masterkeysrd/loom/llm"
    "github.com/masterkeysrd/loom/providers/ollama"
)

provider, err := loomollama.NewDefault()
if err != nil {
    // handle error
}

// Make sure you have pulled the model locally: ollama pull llama3.1
model, err := llm.NewModel(provider, "llama3.1", nil)
if err != nil {
    log.Fatal(err)
}
```

To target an explicit server or custom transport, use `New`:

```go
provider, err := loomollama.New("http://gpu-box:11434", loomollama.WithHTTPClient(myClient))
```

`NewDefault` reads `OLLAMA_HOST` with the same rules as the Ollama CLI (scheme and port optional, for example `localhost` or `0.0.0.0:8080`) and falls back to `http://127.0.0.1:11434`.

Chat requests accept inline image data (not URLs) in user messages and in tool results (`message.Tool`); whether a model uses an image in a tool result depends on its template. Audio, video and documents are rejected with `profile.ErrUnsupportedModality`.

## 3. Local Model Discovery & Overrides

Unlike cloud providers, Ollama's available models depend on what you have installed locally. `loomollama.Provider` implements [`llm.ModelLister`](../llm/discovery.md#list-available-models) using `/api/tags` (`ListModels`) and `/api/show` (`GetModel`), and also supports custom profile overrides:

```go
// 1. List installed local models via /api/tags
models, err := provider.ListModels(ctx)

// 2. Inspect full model details (context window, dimensions, thinking options) via /api/show
qwen, err := provider.GetModel(ctx, "qwen3:32b")

// 3. Or register explicit runtime overrides (always takes precedence)
provider.OverrideProfile("my-local-llama", profile.Profile{
    ID:   "my-local-llama",
    Name: "Local Llama 3",
    Limits: profile.Limits{
        Context: 8192,
    },
})
```

When discovering a model via `/api/show`, Loom resolves its context window in order: `ServingContextLength` (the explicitly configured local serving limit when reported by Ollama), then `ModelInfo` (`*.context_length`), then Modelfile `Parameters` (`num_ctx`), falling back to `4096`.

## 4. Decision Models (System One) ⚖️

`loomollama.Provider` natively implements the [`decision.Provider`](../decision.md) interface, communicating directly with Ollama's `/v1/systemone` endpoint. This enables fast, fully local probabilistic evaluation using System One decision models such as `nimble`, `clef`, or `clef-flash`.

You can pass the Ollama provider directly to `decision.NewModel`:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/decision"
    "github.com/masterkeysrd/loom/providers/ollama"
)

// 1. Create Ollama provider (connects to http://localhost:11434 by default)
provider, err := loomollama.NewDefault()
if err != nil {
    log.Fatal(err)
}

// 2. Instantiate decision model (e.g., nimble, clef, or clef-flash)
decisionModel, err := decision.NewModel(provider, "nimble", nil)
if err != nil {
    log.Fatal(err)
}

// 3. Fast local decision check
input := decision.Text("Customer says: 'Can you provide the API documentation for webhook signatures?'")
ans, err := decisionModel.Check(context.Background(), input, "Is this request asking for technical documentation?")
if err != nil {
    log.Fatal(err)
}

if ans.Passed(0.75) {
    fmt.Printf("Technical inquiry confirmed (probability: %.2f, confidence: %.2f)\n", ans.Probability, ans.Confidence)
}
```

Calls to Ollama SystemOne endpoints automatically record OpenTelemetry client spans decorated with `ollama.api.type = "systemone"`.

## 5. Embedding Models 🧭

`loomollama.Provider` natively implements the [`embedding.Provider`](../embedding.md) interface via Ollama's `/api/embed` endpoint, allowing you to generate embeddings locally with models like `nomic-embed-text`, `mxbai-embed-large`, or `bge-m3`:

```go
import (
    "context"
    "fmt"
    "log"

    "github.com/masterkeysrd/loom/embedding"
    loomollama "github.com/masterkeysrd/loom/providers/ollama"
)

provider, err := loomollama.NewDefault()
if err != nil {
    log.Fatal(err)
}

// Make sure you have pulled the embedding model locally: ollama pull nomic-embed-text
embedModel, err := embedding.NewModel(provider, "nomic-embed-text", nil)
if err != nil {
    log.Fatal(err)
}

vecs, err := embedModel.EmbedDocuments(context.Background(), []string{
    "First local document chunk",
    "Second local document chunk",
})
if err != nil {
    log.Fatal(err)
}
fmt.Printf("Embedded %d documents (dim=%d)\n", len(vecs), vecs[0].Dimension())
```

Calls to Ollama embedding endpoints automatically record OpenTelemetry client spans decorated with `ollama.api.type = "embed"`.
