---
title: Compare Loom
description: How Loom compares to Google ADK (Go), CloudWeGo Eino, LangChainGo, Genkit Go, and LangGraph.
---

Loom is a Go library for stateful agent workflows, unified embedded/SQL storage, and built-in local observability.

> *Last reviewed: December 2026. These projects evolve quickly—check each project's documentation for the latest details.*

## At a glance

| Library | Language | Orchestration | Checkpoints & HITL | RAG & GraphRAG | Multimodal & Media | Local UI |
| --- | --- | --- | --- | --- | --- | --- |
| **Loom** | Go | Typed `Graph[State]` | Built-in (SQLite, PG) | Built-in + GraphRAG | Built-in `image`, streaming `audio`, `live` voice, + chat media | `loom studio` |
| **Google ADK** | Go, Py, TS, Java | Agent hierarchy + A2A | Sessions + approvals | Vertex / custom | Multimodal chat + Gemini Live | ADK Web |
| **CloudWeGo Eino** | Go | `Graph` & `Chain` | Built-in hooks | `eino-ext` plugins | Multimodal chat (plugins for media) | OTel / Coze Loop |
| **LangChainGo** | Go | Chains & agents | Memory only | Vector connectors | Multimodal inputs + tool wrappers | None |
| **Genkit (Go)** | Go, JS/TS, Py | Typed `Flow` actions | Caller-managed | Plugin stores | Unified `Generate` media parts | Genkit Dev UI |
| **LangGraph** | Python, TS | Cyclic `StateGraph` | Built-in + `interrupt()` | External packages | Via LangChain tools / chat models | LangGraph Studio |

## Key Loom differentiators

- **One zero-bloat storage stack:** [Checkpoints](./guides/persistence.md), [persistent store](./guides/persistent-store.md), [vector search](./guides/rag.md), and [knowledge graphs](./guides/graph-rag.md) all share `memory`, pure-Go `sqlite` (`CGO_ENABLED=0`), and `pg` backends—no Neo4j or separate vector DB required.
- **Generic typed graphs:** `Graph[State]` enforces state types at compile time, runs parallel branches on isolated `state.Copy()` snapshots with deterministic merges, and nests sub-graphs cleanly ([graphs guide](./guides/graphs.md)).
- **First-class multimodal media:** Dedicated [`image`](./guides/image.md) (generation & editing), stream-first [`audio`](./guides/audio.md) (TTS & STT) with `FromLLM` adapters and `AsTool` agent bridges, and full-duplex [`live`](./guides/live.md) bidirectional voice/multimodal sessions, alongside conversational image, speech, and music output in [`llm`](./guides/conversations.md).
- **Zero-LLM routing & reranking:** Built-in [`decision`](./guides/decision.md) package for sub-millisecond probabilistic classification, branching, and RAG reranking without LLM token overhead.
- **API + coding-agent providers:** Use one `llm.Model` interface across OpenAI, Anthropic, Gemini, Ollama, [Claude Code](./guides/providers/claudecode.md), [Codex](./guides/providers/codex.md), and [GitHub Copilot](./guides/providers/copilot.md), alongside native [MCP](./guides/mcp.md).
- **Local OTel studio:** Run [`loom studio`](./guides/observability.md) for a local trace waterfall and metrics dashboard with opt-in content recording.

## Head-to-head

### Loom vs. Google ADK (Go)
- **Choose Loom** for typed state-graph workflows, embedded SQLite/PostgreSQL checkpointing + GraphRAG, and broad provider/CLI support without tying into Google Cloud.
- **Choose Google ADK** for Vertex AI alignment, Agent-to-Agent (A2A) protocol support, or cross-language parity across Go, Python, Java, and TypeScript.

### Loom vs. CloudWeGo Eino
- **Choose Loom** for a single cohesive module with built-in SQLite/PG storage backends, hybrid GraphRAG, `decision` models, and an embedded local Studio UI.
- **Choose Eino** if you already use the CloudWeGo ecosystem or want its `eino-ext` component catalog (Milvus, Ark, VikingDB, Coze Loop).

### Loom vs. LangChainGo
- **Choose Loom** for durable graph orchestration, human-in-the-loop interrupts, built-in observability, and native MCP/GraphRAG.
- **Choose LangChainGo** if you primarily need ready-made connectors to many hosted vector databases (Pinecone, Qdrant, Weaviate, Chroma) with familiar LangChain patterns.

### Loom vs. Firebase Genkit (Go)
- **Choose Loom** for cyclic, resumable multi-step agent graphs with durable checkpoints and built-in GraphRAG.
- **Choose Genkit** if you are building on Firebase / Google Cloud or want shared flow abstractions across JS/TS and Go teams.

### Loom vs. LangGraph (Python / TypeScript)
- **Choose Loom** if you are deploying in Go and want a single compiled binary, compile-time type safety, and LangGraph-style checkpoints/interrupts/sub-graphs without a Python runtime.
- **Choose LangGraph** if your team writes Python or TypeScript and relies on the LangChain ecosystem and LangSmith.

## Next steps

- New to Loom? Follow [Install Loom](./installation.md) or [run your first graph](https://masterkeysrd.github.io/loom/guides/quickstart/).
- Coming from LangGraph? Read [Graphs and workflows](./guides/graphs.md) and [Persistence](./guides/persistence.md) to see how `Graph[State]`, `InterruptUpdate`, and sub-graphs work in Go.
