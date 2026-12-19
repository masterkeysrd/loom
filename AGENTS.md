# Agent Guidelines 🤖

This document provides instructions and guidelines for AI coding agents working on the `loom` repository.

---

## General Development Standards

* **Testing & Linting**: Always verify changes before committing:
  - `go test ./...` (or targeted package tests during iteration, then full suite).
  - `go vet ./...`
  - `golangci-lint run ./...` — must report **0 issues**.
  - Do not introduce references to deprecated SDK symbols or endpoints (check `SA1019` and upstream SDK deprecation notices before wiring provider APIs).
* **Conventional Commits**: Format commit messages according to Conventional Commits and group commits cleanly by scope:
  - `feat(image): ...`, `feat(audio): ...`, `feat(graph): ...`, `fix(openai): ...`, `chore(providers): ...`, `docs: ...`
  - Always include a detailed multi-line description listing specific additions, removals, or capability changes.
* **Documentation & Docs Site**: When adding new packages, features, or extensions:
  - Update the corresponding markdown guide under `docs/guides/` and package `README.md`.
  - When adding a new top-level guide, register it in `site/astro.config.mjs`, update `docs/providers.md`, `docs/comparison.md`, and `README.md`, and verify the docs build (`npm run build` in `site/`).

## Architecture & API Design Standards

* **Capability Packages**: Model capabilities live in focused top-level packages (`llm/`, `embedding/`, `decision/`, `image/`, `audio/`).
  - Use **domain-specific method names** on `Provider` interfaces (`Stream`, `Embed`, `Evaluate`, `GenerateImages`, `SynthesizeSpeech`, `TranscribeAudio`) so a single concrete `*Provider` struct can implement multiple capability interfaces without Go method-name collisions.
  - Keep `Request` structs lean at the root (`Model`, `Input`, `Output`/`Config`, `Extensions`). Avoid flat root-field sprawl, untyped `Options map[string]any` abuse, and `CallOption` proliferation; place provider-specific knobs in typed `Extension` structs.
  - Prefer `Model.Invoke(ctx, *Request)` (and `Model.Stream(ctx, *Request)` for stream-first capabilities such as `llm` and `audio`) with concise request helpers (`image.Prompt(...)`, `audio.Text(...)`, `audio.Clip(...)`) over chained input builders.
  - Where appropriate, provide `FromLLM` adapters (bridging multimodal `*llm.Model` instances) and `AsTool` helpers (returning typed `message.Block`s via `tool.ContentProvider`).
* **Profile Discovery & Modality Validation**:
  - Use `profile.Profile` (`Capabilities`, `Modalities.Inputs`, `Modalities.Outputs`, `HasOutputModalities`, `SupportsOutputModality`) for capability discovery across packages rather than adding duplicate capability interfaces on `llm.Provider`.
  - **Validate inputs strictly (zero silent drops), never block outputs client-side**: fail fast with `profile.ErrUnsupportedModality` on unsupported input modalities, delivery modes (URL vs. inline bytes), or message roles, and let upstream provider APIs govern output modalities and preview capabilities.
* **Streaming & Citations**:
  - Whenever `message.AssistantAggregator` coalesces a block type in place (such as `ToolCallChunk`, `ServerToolResult` by `ToolCallID`, or streamed `AudioBlock` chunks), keep `providers/internal/citations/layout.go` in exact lockstep so `TextAnnotationChunk.BlockIndex` stays aligned.

## Provider-Specific Guidelines

### OpenAI Provider Rules

#### New Model Profile & Responses API Checklist
Whenever you add or update models in [`providers/openai/profiles.gen.go`](file:///Users/masterkeysrd/Projects/loom/providers/openai/profiles.gen.go) or configure model behaviors in [`providers/openai/`](file:///Users/masterkeysrd/Projects/loom/providers/openai/):

> [!IMPORTANT]
> **Before committing any new model or profile change in `providers/openai/`**, you **MUST** check whether the model should be added to the preferred Responses API routing.

##### Criteria for Responses API Preferred Routing:
Check whether the model:
1. **Requires or prefers the Responses API (`/v1/responses`)**:
   - Belongs to the GPT-5/GPT-6 Pro family (e.g., `gpt-5-pro`, `gpt-5.2-pro`, `gpt-5.4-pro`, `gpt-5.5-pro`, `gpt-5.6-sol`).
   - Is a coding/agentic model (contains `codex`, e.g., `gpt-5-codex`, `gpt-5.1-codex-max`, `gpt-5.3-codex`).
   - Is a deep research model (contains `deep-research`, e.g., `o3-deep-research`, `o4-mini-deep-research`).
   - Is a computer use model (starts with `computer-use`, e.g., `computer-use-preview`).
   - Is a specialized domain model (e.g., `gpt-5.6-cyber`, `gpt-rosalind-research`).
   - Relies on server-side conversation state, built-in tools (`web_search`, `file_search`, `code_interpreter`, `tool_search`, `image_generation`), or encrypted reasoning tokens (`encrypted_content`).
   - Note: Requests with `AudioOutput` (`WithAudioOutput`) route to `/v1/chat/completions` unless Responses API is explicitly forced (`ResponsesOptions{Enabled: true}`).
2. **Action Required**:
   - If the model matches any of the above, ensure [`modelPrefersResponsesAPI`](file:///Users/masterkeysrd/Projects/loom/providers/openai/provider.go) / `shouldUseResponsesAPI` in `providers/openai/provider.go` routes it correctly.
   - Add/update unit test cases in [`providers/openai/responses_test.go`](file:///Users/masterkeysrd/Projects/loom/providers/openai/responses_test.go) (`TestShouldUseResponsesAPI`).
   - Verify that `go test -v ./providers/openai/ -run TestShouldUseResponsesAPI` passes.
3. **Avoid Deprecated OpenAI APIs**:
   - Do not wire deprecated endpoints/fields such as `Audio.Translations.New`, `whisper-1` special-cases, or `Image*Params.User` (use `SafetyIdentifier`, `gpt-transcribe`, and `audio.TranscriptionFromLLM` where applicable).
   - Surface `*openai.Error` details (`code`/`type`, `param`, `message`) through `classifyError` while keeping `*openai.Error` reachable via `errors.As`.

### Google GenAI & Antigravity Provider Rules

* Keep `providers/genai` and `providers/antigravity` aligned for Gemini multimodal extensions (`ImageGeneration`, `AudioGeneration`), `InlineData`/`FileData` decoding (preserving `ThoughtSignatureKey` and `ThoughtKey`), and Gemini assistant media replay.
* In `providers/antigravity`, continue rejecting Claude assistant image/audio blocks with `profile.ErrUnsupportedModality`.
* Update live model profile inference (`providers/genai/models.go`, `providers/antigravity/provider.go`) whenever adding new output-modality model families (e.g., `-image`, `-tts`, `lyria-*`).

### TypeSafe Provider Rules

* Whenever a new TypeSafe model is released, check the official models page (https://docs.typesafe.ai/models) and update the profile overrides in `providers/typesafe/` if the generated profiles (`profiles.gen.go`, from models.dev) are missing or differ from it (modalities, limits, capabilities such as Box support, new model constants).
* Re-check `MissingProfiles` after the update, then run `go test ./providers/typesafe/`.

---
