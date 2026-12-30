---
title: "GitHub Copilot"
---

The GitHub Copilot provider (`providers/copilot`) implements [`llm.Provider`](https://pkg.go.dev/github.com/masterkeysrd/loom/llm#Provider) on top of the official GitHub Copilot Go SDK (`github.com/microsoft/copilot-sdk/go/v2`), adding dynamic model discovery (`llm.ModelLister`), quota inspection (`llm.QuotaProvider`), and idle notifications / sync-on-write (`llm.IdleMessageNotifier`, `*llm.OutOfSyncError`).

It lets you run standard Loom graphs (`Agent -> Tools -> Agent` loops, `model.BindTools`, checkpoints, structured output, thinking effort, and compaction) backed by your GitHub Copilot subscription or a BYOK endpoint (OpenAI, Azure, Anthropic, or Ollama).

> **Note.** See [limitations](#7-limitations) for details about parameter support and the differences between Copilot and Claude Code.

## 1. Prerequisites & Authentication

Ensure the `copilot` CLI is installed (on `PATH`, via `COPILOT_CLI_PATH`, or passed with `WithCLIPath`) and authenticated:

```bash
copilot login
# or set a fine-grained PAT / OAuth token:
export COPILOT_GITHUB_TOKEN='...'
```

> **Caution.** GitHub Copilot **does not support classic Personal Access Tokens (`ghp_...`)**. If `GITHUB_TOKEN` contains a classic `ghp_` token, either unset it before running `copilot login` / `go run ./examples/copilot` or pass a fine-grained PAT (`github_pat_...` with *Copilot Requests* permission) or `COPILOT_GITHUB_TOKEN`.

When `WithBaseDirectory` is unset, `providers/copilot` leaves `BaseDirectory` empty so the Copilot SDK uses its standard `~/.copilot` directory. Pass `WithBaseDirectory(...)` explicitly if you want isolated session/config storage.

## 2. Basic Usage

```go
import (
    "github.com/masterkeysrd/loom/llm"
    loomcopilot "github.com/masterkeysrd/loom/providers/copilot"
)

provider, err := loomcopilot.New()
if err != nil {
    // handle error
}
defer provider.Close()

model, err := llm.NewModel(provider, "auto", nil)
if err != nil {
    // handle error
}
```

Model profiles are populated dynamically via `provider.ListModels(ctx)` (`models.list` or custom `WithOnListModels`) with `OverrideProfile` support. Discovered model IDs that match generated `models.dev` metadata (`providers/copilot/profiles.gen.go`, refreshed via `go generate ./providers/copilot`) are automatically enriched with family, release dates, descriptions, wire-supported input modalities (`Image`/`PDF`; `Audio`/`Video` claims are filtered out because the SDK has no attachment path for them), attachment support, USD reference pricing/tiers, and fallback context/reasoning metadata—while keeping live `models.list` limits/efforts authoritative, enforcing `Capabilities.Temperature = false` and `Capabilities.Decision = false` on chat models, and never exposing unadvertised static catalog entries in `ListProfiles()` or `GetProfile()`. Inline user-message images must be PNG, JPEG, WebP, or GIF (the only formats the Copilot runtime forwards to models); document attachments must be inline `application/pdf` bytes (sent as blob attachments, which Anthropic-backed sessions receive as citable `document` blocks). URL-only media is rejected. Always call `defer provider.Close()` so active/parked sessions and the SDK runtime stop cleanly.

## 3. How Loops, Retries & History Work

`providers/copilot` tags `Assistant` responses with `copilot.session_id`, `copilot.turn_token`, `copilot.prefix_digest`, and `copilot.event_id`, and routes each `Stream()` call down one of two paths:

1. **Path A (Live Tip Match):**
   - In Loom `Agent -> Tools -> Agent` loops, `llm.Request.Tools` are registered as custom `copilot.Tool` definitions (`SkipPermission: true`, with built-in CLI tools disabled by default).
   - When the model invokes a Loom tool, the SDK tool handler parks in-flight while `Stream()` yields `*message.ToolCall` to Loom. Once Loom's `Tools` node executes your Go tool and sends `*message.Tool` back, Path A unblocks the parked handler with `copilot.ToolResult` without recreating the session.
   - Sequential user turns reuse the same warm `*copilot.Session`.
2. **Path C (Fresh Session Fallback):**
   - On first turns, Loom-side history edits or compaction (`prefix_digest` mismatch), `RetryMiddleware` retries / parallel graph branches, or cold checkpoint restores across restarts, a fresh `*copilot.Session` is created from `request.Messages`. *(The Copilot SDK does not currently expose a non-mutating session fork primitive.)*

## 4. Permissions

- **Loom-bound tools (`model.BindTools(...)`, default):** Built-in Copilot CLI tools (`builtin:*`) and built-in subagents are disabled by default so Loom owns tool execution and permissions in its `Tools` node.
- **Runtime permission requests:** `providers/copilot` always installs an `OnPermissionRequest` callback:
  - Custom `WithPermissionHandler(fn)` if provided — handlers can inspect `PermissionInvocation` policy helpers (`HostAutoApprovalAllowed()`, `CanAcceptAssistedApproval()`, `RequiresHumanApproval()`) or return `copilot.AcceptAssistedApproval()`;
  - `copilot.PermissionHandler.ApproveAll` if `WithAllowAllPermissions(true)` is set;
  - Otherwise an explicit rejection (`*rpc.PermissionDecisionReject`) with a descriptive feedback message (Copilot SDK v2.0.16 also denies unhandled requests with `user-not-available`).
- **Native Copilot tools (`WithAllowedNativeTools` / `Session.NativeTools`):** Enable specific built-in tools such as `"view"` or `"grep"` alongside a `WithPermissionHandler` or `WithAllowAllPermissions(true)`. Native tools execute inside the Copilot runtime turn rather than yielding `*message.ToolCall` to Loom.

## 5. Configuration, Compaction, Quotas & BYOK

### Provider Options

```go
provider, err := loomcopilot.New(
    loomcopilot.WithCLIPath("/opt/homebrew/bin/copilot"),
    loomcopilot.WithBaseDirectory("/path/to/copilot-home"),
    loomcopilot.WithWorkingDir("/path/to/repo"),
    loomcopilot.WithSystemMessageMode("replace"), // or "append"
    loomcopilot.WithIdleTTL(10 * time.Minute),
    loomcopilot.WithMaxToolTurns(8),
    loomcopilot.WithEnableHostHooks(false),
    loomcopilot.WithProgrammaticToolCalling(false),
    loomcopilot.WithSessionLifecycleMode(copilot.SessionLifecycleModePerTurn),
    loomcopilot.WithTraceWriter(os.Stderr), // structured SDK session trace lines
)
```

Additional provider options include `WithGitHubOAuth(clientID, clientSecret)` for custom GitHub OAuth apps, `WithServiceTier(...)` to configure a default service tier preference (such as `flex`), `WithReasoningSummary(...)`, `WithSkipLargeOutputProcessing(...)`, `WithClientInfo(...)`, `WithBYOKModels(...)` and `WithBYOKProviders(...)`. `WithConfig(loomcopilot.Config{...})` sets the whole configuration at once. A request-level `Session` extension always overrides the provider defaults.

### Per-Request Extension (`copilot.Session`) & Compaction

```go
model = model.WithExtension(loomcopilot.Session{
    WorkingDir:                "/path/to/workspace",
    NativeTools:               []string{"view", "grep"},
    ForceFresh:                false,
    SkipLargeOutputProcessing: new(true), // keep large Loom tool results inline instead of spilling to disk
    MaxToolTurns:              new(uint32(4)),
    EnableHostHooks:           new(false),
    ServiceTier:               &copilot.ServiceTierOptions{Tier: "flex"},
    LifecycleMode:             copilot.SessionLifecycleModePerTurn,
})

// Trigger Copilot's native `session.history.compact` RPC for a single turn:
resp, err := model.Invoke(ctx, msgs, llm.WithExtensionOption(loomcopilot.Session{
    Compact:             true,
    CompactInstructions: "Preserve architecture decisions and open TODOs",
}))
```

Manual or background compaction emits `on_llm_compacting` and `on_llm_compacted` events to `stream.WriterFromContext(ctx)` and tags `Assistant.Metadata` with `copilot.compacted`, `copilot.compact_trigger`, `copilot.compact_tokens_removed`, and `copilot.compact_messages_removed`.

### Native citations

Pass `loomcopilot.WithEnableCitations(true)` when creating the provider, or set `loomcopilot.Session{EnableCitations: new(true)}` on a request. A nil request setting inherits `Config.EnableCitations`; if both are nil, Loom omits the option. Changing the effective setting prevents warm or parked session reuse. A cold restore rebuilds a fresh session from Loom history with the current setting; it does not call the SDK's `ResumeSession`. The pinned SDK documents support for selected Anthropic and OpenAI models. The feature is experimental and off by default; opting in does not guarantee sources.

Copilot reports references on the final `assistant.message`, even when its text has already streamed. Consume `message.TextAnnotationChunk` updates or read the aggregated text block's annotations. Web references carry the reported URL and title; non-URL sources use `copilot.citation` annotations, not generated file URLs. Spans use UTF-8 byte offsets within a text block. If the final text differs from the stream, or a range cannot be placed within one block, the reference is retained without a span.

### Idle Notifications (`llm.IdleMessageNotifier`) & Sync-on-Write (`*llm.OutOfSyncError`)

```go
provider, err := loomcopilot.New(
    loomcopilot.WithSyncOnWrite(true),
    loomcopilot.WithIdleMessageHandler(func(msg message.Message) {
        // Offload blocking I/O (e.g. webhooks) to your own goroutine/channel.
    }),
)
```

When `WithSyncOnWrite(true)` is enabled, idle background compaction/truncation or session shutdown causes the next stale write to fail with `*llm.OutOfSyncError` (carrying reconciled `syncErr.Messages`), matching `providers/claudecode`.

### Quota Inspection & Credit Consumption (`llm.QuotaProvider`, `TokenMetrics.Credits`)

```go
snap, err := provider.GetQuotaSnapshot(ctx) // "premium_interactions", "chat", "completions"
```

When Copilot reports `AssistantUsageData`, `chunk.Metrics.Credits` (`message.CreditMetrics`) is populated with server-reported `ai_credits` (`TotalNanoAiu / 1e9`) or `premium_requests` fallback, along with `Multiplier` (`Cost`) and `Status` (`AiCreditsStatus`).

### BYOK / Local Endpoints (e.g. Ollama)

```go
provider, err := loomcopilot.New(
    loomcopilot.WithBYOKProvider(&copilot.ProviderConfig{
        Type:    "openai",
        BaseURL: "http://localhost:11434/v1",
    }),
)
```

## 6. Decision Models (`decision`)

`providers/copilot` also implements [`decision.Provider`](../decision.md) via the Copilot SDK's sessionless `decisions.ask` RPC (`Client.Decisions().Ask`) and discovers available decision models via `provider.ListDecisionModels(ctx)` (`Completion: false, Decision: true`):

```go
decModels, err := provider.ListDecisionModels(ctx)
if err != nil {
    // handle error
}

dm, err := decision.NewModel(provider, decModels[0].ID, nil)
resp, err := dm.EvaluateWithOptions(ctx, decision.Text("Please refund invoice #42"), []decision.Question{
    decision.Predicate("is_refund", "Is this a refund request?").
        WithCriteria("Customer asks for money back", "General inquiry"),
    decision.Choice("dept", "Route to department",
        decision.Option{Value: "billing", Description: "Invoices and refunds"},
        decision.Option{Value: "support", Description: "Technical support"},
    ),
}, decision.WithExtensionOption(loomcopilot.DecisionOptions{
    Purpose: "myapp.route",
}))
```

- Supports `PredicateQuestion`, `ChoiceQuestion` (`Option.Value` must match `[A-Za-z0-9._:/@-]{1,64}`), and `ScoreQuestion` over text or JSON object/array-of-objects context; `BoxQuestion` and media blocks fail fast.
- Runtime rejections preserve `*copilot.DecisionError` (`Kind`, `Data.RetryAfterMs`, `Data.Violations`) via `errors.As`.

## 7. Running the Example

See [`examples/copilot`](https://github.com/masterkeysrd/loom/blob/main/examples/copilot/main.go) for a streaming interactive REPL + `Agent -> Tools -> Agent` demo:

```bash
# Using your local `copilot login` session (`auto` model):
go run ./examples/copilot

# Using a specific Copilot model:
go run ./examples/copilot --model gpt-5.4

# Inspect account quota buckets:
go run ./examples/copilot --quota

# Using a local OpenAI-compatible BYOK endpoint (e.g. Ollama) with trace logs:
go run ./examples/copilot --debug --endpoint http://localhost:11434/v1 --model qwen3-coder
```

## 8. Limitations

- Sampling and context parameters not exposed by the Copilot SDK (`Temperature`, `TopP`, `TopK`, `PresencePenalty`, `FrequencyPenalty`, `Stop`, `MaxTokens`, `ContextWindow`) are ignored (except BYOK `ProviderConfig.MaxPromptTokens` / `MaxOutputTokens`).
- Inline `ImageBlock` data (`len(Data) > 0`, PNG/JPEG/WebP/GIF) is supported on the active `User` prompt (via `AttachmentBlob`) and `Tool` results (via `ToolBinaryResult`), and inline `application/pdf` `DocumentBlock` data is supported on the active `User` prompt (via `AttachmentBlob`); URL-only/empty media, non-PDF documents, historical transcript media, and `AudioBlock`/`VideoBlock` inputs fail fast with `profile.ErrUnsupportedModality`.
- `ResponseSchema` and `ThinkingConfig` (`ReasoningEffort`) are forwarded when supported.
- Dynamic `Model` entries report billing multipliers and AI-credit prices rather than USD token pricing; `Profile.Pricing` and long-context tiers are filled from generated `models.dev` reference data (`profiles.gen.go`) when the model ID matches, and remain zero for custom/BYOK or uncatalogued IDs unless overridden via `OverrideProfile`.
