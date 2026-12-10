# llm

The `llm` package provides a provider-agnostic abstraction for interacting with Large Language Models (LLMs). It allows you to write code once and swap between different model backends (OpenAI, Anthropic, Ollama, etc.) with minimal changes.

## Core Abstractions

| Type | Description |
|---|---|
| `Provider` | Interface for concrete backends (OpenAI, Ollama, etc.). Handles API communication. |
| `Model` | A high-level wrapper around a `Provider` and a specific model ID (e.g., `gpt-4o`). |
| `Request` | The common format for LLM instructions, including messages and tools. |
| `Registry` | A thread-safe map for resolving providers by name at runtime. |
| `ModelLister` | Optional interface for live model discovery (`ListModels`) and single-model lookup (`GetModel`). |
| `QuotaProvider` | Optional interface for inspecting model remaining capacity and rate-limit replenishment windows. |
| `CacheManager` | Optional interface for managing long-lived context caches (e.g., Google Gemini). |
| `IdleMessageNotifier` | Optional interface for stateful providers to push unsolicited idle `message.Message` events (`OnIdleMessage`). |
| `OutOfSyncError` | Typed error returned when a stateful provider's session drifts from `Request.Messages` (`Messages` carries reconciled history). |
| `ContextOverflowError` | Typed error (matches `llm.ErrContextOverflow`) returned when a request does not fit the model's context window. |

## Supported Providers & Configuration

Loom ships with support for major LLM providers. Each can be configured with default environment variables or by passing a custom client.

### OpenAI
- **Package**: `github.com/masterkeysrd/loom/providers/openai`
- **Auth**: `OPENAI_API_KEY` environment variable.

```go
import "github.com/masterkeysrd/loom/providers/openai"

// Use defaults (reads OPENAI_API_KEY)
p, _ := loomopenai.NewDefaultProvider()

// Or provide a custom client
client := openai.NewClient(option.WithAPIKey("custom-key"))
p := loomopenai.NewProvider(client)
```

### Anthropic
- **Package**: `github.com/masterkeysrd/loom/providers/anthropic`
- **Auth**: `ANTHROPIC_API_KEY` environment variable.

```go
import "github.com/masterkeysrd/loom/providers/anthropic"

p, _ := loomanthropic.NewDefaultProvider()
```

### Google Gemini
- **Package**: `github.com/masterkeysrd/loom/providers/genai`
- **Auth**: `GOOGLE_API_KEY` environment variable.

```go
import "github.com/masterkeysrd/loom/providers/genai"

p, _ := loomgenai.NewDefaultProvider(ctx)
```

### Google Antigravity (Cloud Code)
- **Package**: `github.com/masterkeysrd/loom/providers/antigravity`
- **Auth**: [oauth2.TokenSource] integration supporting `auth.PersistentTokenSource`, `auth.LoginLoopback`, or environment variables (`ANTIGRAVITY_TOKEN` / `GOOGLE_ACCESS_TOKEN`).
- **Features**: Live model discovery, thinking effort (`low`/`medium`/`high`), dynamic alias resolution, and quota tracking (`QuotaProvider`).

```go
import (
    "github.com/masterkeysrd/loom/auth"
    loomantigravity "github.com/masterkeysrd/loom/providers/antigravity"
)

// Environment variable token source or persistent OAuth2 loopback login
tokenSource := auth.EnvTokenSource("ANTIGRAVITY_TOKEN", "GOOGLE_ACCESS_TOKEN")
p, _ := loomantigravity.NewProvider(&loomantigravity.Config{
    TokenSource: tokenSource,
})
```

### Ollama (Local)
- **Package**: `github.com/masterkeysrd/loom/providers/ollama`
- **Config**: `OLLAMA_HOST` (defaults to `http://localhost:11434`).

```go
import "github.com/masterkeysrd/loom/providers/ollama"

p, _ := loomollama.NewDefaultProvider()
```

### Claude Code
- **Package**: `github.com/masterkeysrd/loom/providers/claudecode`
- **Auth**: Uses the local `claude` CLI (`claude auth login`, `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY`, or custom `ANTHROPIC_BASE_URL` endpoints).
- **Features**: In-process subprocess proxy for `Agent -> Tools -> Agent` loops, `.jsonl` snapshot/fork recovery, native compaction (`Session.Compact`), `IdleMessageNotifier`, and `OutOfSyncError`.

```go
import loomclaudecode "github.com/masterkeysrd/loom/providers/claudecode"

p, _ := loomclaudecode.NewDefaultProvider()
defer p.Close()
```

### GitHub Copilot
- **Package**: `github.com/masterkeysrd/loom/providers/copilot`
- **Auth**: Uses the official GitHub Copilot Go SDK (`copilot login`, `COPILOT_GITHUB_TOKEN`, fine-grained PATs, or BYOK endpoints via `WithBYOKProvider`).
- **Features**: Warm session reuse and parked external tool calls for `Agent -> Tools -> Agent` loops, dynamic `ModelLister`, `QuotaProvider`, native compaction (`Session.Compact`), `IdleMessageNotifier`, and `OutOfSyncError`.

```go
import loomcopilot "github.com/masterkeysrd/loom/providers/copilot"

p, _ := loomcopilot.NewDefaultProvider()
defer p.Close()
```

## Configuring the Model

The `Model` type supports a fluent API for fine-tuning LLM parameters. Each configuration method returns a cloned model with the new settings, making it safe to reuse base models with different parameters.

```go
model := llm.NewModel(provider, "gpt-4o").
    WithTemperature(0.7).
    WithMaxTokens(1000).
    WithStop("###", "Observation:").
    WithThinking(2048).
    WithThinkingEffort("high").
    WithJSON() // Force JSON mode

// Or use Structured Output with a schema
schema, _ := jsonschema.For[MyStruct](nil)
model = model.WithStructuredOutput(schema)

// Invoke with these specific settings
resp, err := model.Invoke(ctx, messages)
```

Available configuration methods:
- `WithTemperature(float32)`: Controls randomness (0.0 to 2.0).
- `WithTopP(float32)`: Nucleus sampling diversity.
- `WithTopK(int)`: Limits vocabulary to top K tokens.
- `WithMaxTokens(int)`: Sets a limit on output length.
- `WithStop(...string)`: Custom stop sequences.
- `WithJSON()`: Enables JSON response format (provider-specific).
- `WithStructuredOutput(*jsonschema.Schema)`: Enforces a specific JSON schema for the response.
- `WithThinking(budget int)`: Enables thinking/reasoning with a specific token budget.
- `WithThinkingEffort(effort string)`: Sets reasoning intensity (e.g., "low", "medium", "high").
- `WithAdaptiveThinking()`: Enables adaptive reasoning mode (Anthropic).
- `WithConfig(llm.ModelConfig)`: Bulk configuration using a struct.

## Using the Model Wrapper

The `Model` type provides the primary entry point for invoking LLMs.

```go
model := llm.NewModel(provider, "gpt-4o")

// 1. Blocking Invoke
resp, err := model.Invoke(ctx, messages)

// 2. Streaming Invoke
// Chunks are automatically forwarded to any stream.Writer in the context.
stream, err := model.Stream(ctx, messages)
for chunk, err := range stream {
    fmt.Print(chunk.Content.Text())
}
```

## The Provider Registry

Use the `Registry` to dynamically select providers based on configuration.

```go
registry := llm.NewRegistry()
registry.Register("openai", func() (llm.Provider, error) {
    return openai.NewProvider(config), nil
})
registry.Register("ollama", func() (llm.Provider, error) {
    return ollama.NewProvider(config), nil
})

// Later in your application...
p, _ := registry.Get("openai")
```

## Live Model Discovery (`llm.ModelLister`)

Providers that expose model-listing endpoints (OpenAI, Anthropic, Google GenAI, Ollama, and Google Antigravity) implement [`llm.ModelLister`](file:///Users/masterkeysrd/Projects/loom/llm/provider.go). Live responses are automatically enriched with static catalog metadata (such as pricing and tiered limits) when available:

```go
if ml, ok := provider.(llm.ModelLister); ok {
    // 1. List all models available to the authenticated account or local server
    models, err := ml.ListModels(ctx)

    // 2. Fetch live metadata for a single model by ID
    prof, err := ml.GetModel(ctx, "gpt-5.4-pro")
    _ = models
    _ = prof
    _ = err
}
```

## Token Counting

The `llm` package includes an interface for token counting, which is essential for memory management (summarization and trimming). Providers often implement their own logic or use common libraries like `tiktoken`.

```go
counter := provider.(llm.TokenCounter)
count, _ := counter.CountTokens(ctx, messages)
```

## Context Overflow (`llm.ErrContextOverflow`)

When a conversation does not fit the model's context window, providers return a `*llm.ContextOverflowError`. Match it with `errors.Is` or `llm.IsContextOverflow`, and inspect details with `errors.As`. The error wraps the original provider error. Overflow is deterministic, so retrying the same request cannot succeed: trim, summarize, or drop tools instead.

```go
resp, err := model.Invoke(ctx, history)
if llm.IsContextOverflow(err) {
    var overflow *llm.ContextOverflowError
    _ = errors.As(err, &overflow) // Provider, Model, InputTokens/MaxTokens (0 if unknown), Estimated
    // Compact history and resubmit
}
```

Providers only classify an error as overflow when the upstream API gives a **structured** signal. Free-form error text is never matched, because vendors change wording without notice.

| Provider | Detected from |
|---|---|
| OpenAI (Chat & Responses), Codex | Error code `context_length_exceeded` (HTTP error, `response.failed`, or stream `error` event) |
| Anthropic | Stop reason `model_context_window_exceeded` (output hit the window; partial output is delivered first) |
| GitHub Copilot | Session error category `context_limit` |
| Gemini, Ollama, Antigravity, Claude Code, typesafe | No documented signal; the raw provider error is returned |

Anthropic reports input that is already too long as a generic `400 invalid_request_error` with no dedicated code, and Ollama silently truncates, so neither raises overflow on its own. For these providers, and any other, opt in to a local pre-flight check:

```go
model = model.WithMiddleware(llm.ContextOverflowMiddleware(nil)) // nil uses ApproximateTokenCounter
```

The middleware rejects a request before sending when the estimated message tokens exceed `ModelConfig.ContextWindow` (`Estimated` is set on the error). It is skipped when no context window is configured, and tool definitions are not counted, so treat it as a guard rather than a guarantee.

## Quota & Rate Limit Inspection

Providers that support quota tracking (such as Google Antigravity and GitHub Copilot) implement the [`llm.QuotaProvider`](file:///Users/masterkeysrd/Projects/loom/llm/provider.go) interface. This allows consumers to inspect multi-window or account-pooled `QuotaBucket` entries and reset timestamps without hardcoding provider dependencies:

```go
// Check if the provider supports quota inspection
if qp, ok := provider.(llm.QuotaProvider); ok {
    // 1. Inspect constraining buckets for a specific model (resolving aliases)
    if buckets, found, err := qp.GetQuota(ctx, "gemini-3.8-flash"); found && err == nil {
        if bottleneck, ok := buckets.Bottleneck(); ok {
            fmt.Printf("Model capacity: %.1f%%\n", bottleneck.Percentage())
            if bottleneck.ResetAt != nil {
                fmt.Printf("Replenishes at: %s\n", bottleneck.ResetAt.Format(time.RFC1123))
            }
        }
    }

    // 2. Inspect the full snapshot of shared buckets and model bindings
    snap, _ := qp.GetQuotaSnapshot(ctx)
    for model := range snap.Models {
        if buckets, ok := snap.ForModel(model); ok {
            if b, ok := buckets.Bottleneck(); ok {
                fmt.Printf("• %-28s: %5.1f%%\n", model, b.Percentage())
            }
        }
    }
}
```

## Idle Notifications (`llm.IdleMessageNotifier`) & Sync-on-Write (`llm.OutOfSyncError`)

Stateful providers (such as Claude Code) can emit unsolicited `message.Message` notifications while idle between turns (e.g., background compaction or unexpected exits) and optionally reject stale writes with `*llm.OutOfSyncError`:

```go
if notifier, ok := provider.(llm.IdleMessageNotifier); ok {
    unsub := notifier.OnIdleMessage(func(msg message.Message) {
        // Handle idle message (offload blocking I/O to a goroutine/channel)
    })
    defer unsub()
}

resp, err := model.Invoke(ctx, history)
var syncErr *llm.OutOfSyncError
if errors.As(err, &syncErr) && len(syncErr.Messages) > 0 {
    // Rearrange history from syncErr.Messages and resubmit
}
```
