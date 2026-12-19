package loomanthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/trace"
)

var (
	_ llm.Provider             = (*Provider)(nil)
	_ profile.Provider         = (*Provider)(nil)
	_ llm.ModelLister          = (*Provider)(nil)
	_ llm.DeferredToolsSupport = (*Provider)(nil)
)

const (
	// MetadataCache is the ID for the prompt caching message extension.
	MetadataCache = "anthropic.message_cache"
)

func init() {
	message.RegisterExtension(func() message.Extension {
		return &MessageCache{}
	})
}

// MessageCache is a message-level extension that signals the provider to
// apply a cache breakpoint at this specific message.
type MessageCache struct {
	// Enabled signals that this message should be a cache breakpoint.
	Enabled bool `json:"enabled"`
}

func (m MessageCache) ExtensionID() string {
	return MetadataCache
}

// PromptCaching is an extension that configures Anthropic's prompt caching behavior.
type PromptCaching struct {
	// CacheHeader signals the provider to cache the "header" of the request
	// (system prompt and tool definitions).
	CacheHeader bool

	// Auto signals the provider to set top-level CacheControl, which automatically
	// applies a cache_control marker to the last cacheable block in the request.
	Auto bool
}

func (p PromptCaching) ExtensionID() string {
	return "anthropic.prompt_caching"
}

// ToolSearchStrategy defines the algorithm used by Anthropic's server-side tool search.
type ToolSearchStrategy string

const (
	ToolSearchRegex ToolSearchStrategy = "regex"
	ToolSearchBM25  ToolSearchStrategy = "bm25"
)

// ToolSearch is a request extension that enables Anthropic's built-in server-side tool search.
type ToolSearch struct {
	Strategy ToolSearchStrategy
}

func (t ToolSearch) ExtensionID() string {
	return "anthropic.tool_search"
}

// Provider represents the Anthropic backend client for
// handling chat requests for the Loom application.
//
//go:generate loomgen llm-profiles -provider=anthropic -out=profiles.gen.go -pkg=loomanthropic
type Provider struct {
	client    *anthropic.Client
	config    Config
	overrides sync.Map
}

// NewDefault creates a [Provider] using the Anthropic client configured
// from the ANTHROPIC_API_KEY environment variable.
func NewDefault(opts ...Option) (*Provider, error) {
	httpClient := &http.Client{
		Transport: otelhttp.NewTransport(http.DefaultTransport),
	}
	client := anthropic.NewClient(option.WithHTTPClient(httpClient))
	return &Provider{
		client: &client,
		config: newConfig(opts),
	}, nil
}

// New creates a [Provider] using the provided Anthropic client. This can be used to
// share a client across multiple providers, or to use a client with custom configuration.
// Options set provider-wide defaults such as prompt caching and tool search.
func New(client *anthropic.Client, opts ...Option) *Provider {
	return &Provider{
		client: client,
		config: newConfig(opts),
	}
}

// Name returns "anthropic", uniquely identifying this provider in a [llm.Registry].
func (p *Provider) Name() string {
	return "anthropic"
}

// SupportsDeferredTools reports whether the Anthropic provider supports deferred tools for the model.
func (p *Provider) SupportsDeferredTools(model string) bool {
	return modelSupportsToolSearch(model)
}

// SupportsInlineTools reports whether the Anthropic provider natively supports mid-conversation inline tool definitions for the model.
func (p *Provider) SupportsInlineTools(model string) bool {
	return modelSupportsInlineTools(model)
}

// Stream converts request into an Anthropic chat request, initiates the streaming
// call, and returns an iterator that yields [message.AssistantChunk] values as
// tokens arrive from the Anthropic server.
func (p *Provider) Stream(ctx context.Context, request *llm.Request) (llm.StreamResponse, error) {
	if request == nil {
		return nil, fmt.Errorf("failed to convert chat request: request is nil")
	}

	request = p.config.applyDefaults(request)

	if prof, ok := p.GetProfile(request.Model); ok {
		if err := prof.ValidateMessagesModalities(p.Name(), request.Model, request.Messages); err != nil {
			return nil, err
		}
		if err := prof.ValidateToolCallCapability(p.Name(), request.Model, len(request.Tools) > 0); err != nil {
			return nil, err
		}
	}

	body, err := toMessageNewParams(request)
	if err != nil {
		return nil, fmt.Errorf("failed to convert chat request: %w", err)
	}

	reqOpts := requestOptions(request)

	if sw, ok := stream.WriterFromContext(ctx); ok {
		_ = sw.Write(ctx, stream.Event{
			Name: "on_llm_request",
			Data: map[string]any{
				"provider": "anthropic",
				"payload":  body,
			},
		})
	}

	// Retrieve active span (can be used for provider-specific decoration)
	_ = trace.SpanFromContext(ctx)

	return func(yield func(message.AssistantChunk, error) bool) {
		var state streamState

		// Create the streaming request
		stream := p.client.Messages.NewStreaming(ctx, body, reqOpts...)

		for stream.Next() {
			event := stream.Current()
			chunk, shouldYield, err := state.handleStreamEvent(event)
			if err != nil {
				yield(message.AssistantChunk{}, err)
				return
			}
			if shouldYield {
				if !yield(chunk, nil) {
					return
				}
			}
			if isContextWindowStop(event) {
				yield(message.AssistantChunk{}, &llm.ContextOverflowError{
					Provider: p.Name(),
					Model:    request.Model,
					Err:      errContextWindowStop,
				})
				return
			}
		}

		if stream.Err() != nil {
			yield(message.AssistantChunk{}, fmt.Errorf("failed to start chat stream: %w", stream.Err()))
			return
		}

	}, nil
}

type streamState struct {
	blockCount  int
	lastKind    message.BlockKind
	signatures  map[int]string
	tools       map[int]message.BlockKind
	textIndices map[int]int
	pending     map[int]message.Annotations
}

func (s *streamState) accumulateSignature(index int, block *message.ThinkingBlock) bool {
	if s.signatures == nil {
		s.signatures = make(map[int]string)
	}
	signature, seen := s.signatures[index]
	if fragment, ok := block.Extras[thinkingSignatureKey].(string); ok {
		signature += fragment
		block.Extras[thinkingSignatureKey] = signature
	}
	s.signatures[index] = signature
	return !seen
}

func (s *streamState) emit(index int, block message.Block) (message.AssistantChunk, bool, error) {
	appendBlock := true
	switch b := block.(type) {
	case *message.TextBlock:
		if b.Text == "" {
			return message.AssistantChunk{}, false, nil
		}
		appendBlock = s.lastKind != b.Kind()
		b.Annotations = append(b.Annotations, s.pending[index]...)
		delete(s.pending, index)
		if s.textIndices == nil {
			s.textIndices = make(map[int]int)
		}
		target := s.blockCount
		if !appendBlock {
			target--
		}
		s.textIndices[index] = target
	case *message.ThinkingBlock:
		appendBlock = s.accumulateSignature(index, b)
	case *message.ToolCallChunk, *message.ServerToolCallChunk:
		if s.tools == nil {
			s.tools = make(map[int]message.BlockKind)
		}
		appendBlock = s.tools[index] != block.Kind()
		s.tools[index] = block.Kind()
	case *message.TextAnnotationChunk:
		appendBlock = false
	}
	if appendBlock {
		s.lastKind = block.Kind()
		s.blockCount++
	}
	return message.AssistantChunk{Content: message.Content{block}}, true, nil
}

func (s *streamState) citation(index int, citation anthropic.CitationsDeltaCitationUnion) (message.AssistantChunk, bool, error) {
	var annotation message.Annotation
	if citation.Type == "web_search_result_location" && citation.URL != "" {
		annotation = &message.Citation{URL: citation.URL, Title: citation.Title}
	} else {
		var generic message.GenericAnnotation
		if err := json.Unmarshal([]byte(citation.RawJSON()), &generic); err != nil {
			return message.AssistantChunk{}, false, fmt.Errorf("invalid Anthropic citation: %w", err)
		}
		annotation = &generic
	}
	if target, ok := s.textIndices[index]; ok {
		return s.emit(index, &message.TextAnnotationChunk{BlockIndex: target, Annotations: message.Annotations{annotation}})
	}
	if s.pending == nil {
		s.pending = make(map[int]message.Annotations)
	}
	s.pending[index] = append(s.pending[index], annotation)
	return message.AssistantChunk{}, false, nil
}

func (s *streamState) handleStreamEvent(event anthropic.MessageStreamEventUnion) (message.AssistantChunk, bool, error) {
	index := int(event.Index)
	switch e := event.AsAny().(type) {
	case anthropic.ContentBlockStartEvent:
		switch cb := e.ContentBlock.AsAny().(type) {
		case anthropic.ToolUseBlock:
			tool := &message.ToolCallChunk{
				Index: index,
				ID:    cb.ID,
				Name:  cb.Name,
			}
			return s.emit(index, tool)
		case anthropic.ServerToolUseBlock:
			tool := &message.ServerToolCallChunk{
				Index: index,
				ID:    cb.ID,
				Name:  string(cb.Name),
			}
			return s.emit(index, tool)
		case anthropic.ToolSearchToolResultBlock:
			return s.emit(index, fromToolSearchToolResultBlock(cb))
		case anthropic.ThinkingBlock:
			return s.emit(index, thinkingBlock(e.Index, cb.Thinking, cb.Signature))
		case anthropic.TextBlock:
			return s.emit(index, &message.TextBlock{Text: cb.Text})
		default:
			return message.AssistantChunk{}, false, nil
		}
	case anthropic.ContentBlockDeltaEvent:
		switch delta := e.Delta.AsAny().(type) {
		case anthropic.CitationsDelta:
			return s.citation(index, delta.Citation)
		case anthropic.InputJSONDelta:
			if s.tools[index] == message.BlockKindServerToolCallChunk {
				return s.emit(index, &message.ServerToolCallChunk{Index: index, ArgsChunk: delta.PartialJSON})
			}
			return s.emit(index, &message.ToolCallChunk{Index: index, ArgsChunk: delta.PartialJSON})
		}
	case anthropic.ContentBlockStopEvent:
		delete(s.signatures, index)
		delete(s.pending, index)
	}
	chunk, err := toAssistantChunk(event)
	if err != nil {
		return message.AssistantChunk{}, false, fmt.Errorf("failed to convert event to chunk: %w", err)
	}
	if len(chunk.Content) == 1 {
		return s.emit(index, chunk.Content[0])
	}
	return chunk, true, nil
}

// ListProfiles returns all known Anthropic model profiles, with runtime
// overrides merged on top of the generated static catalog.
func (p *Provider) ListProfiles() []profile.Profile {
	merged := make(map[string]profile.Profile, len(staticProfiles))
	for k, v := range staticProfiles {
		if override, ok := staticProfileOverrides[k]; ok {
			merged[k] = override(v)
		} else {
			merged[k] = v
		}
	}
	p.overrides.Range(func(k, v any) bool {
		merged[k.(string)] = v.(profile.Profile)
		return true
	})
	result := make([]profile.Profile, 0, len(merged))
	for _, m := range merged {
		result = append(result, m)
	}
	return result
}

// GetProfile returns the profile for the given model ID, checking overrides
// before falling back to the generated static catalog.
func (p *Provider) GetProfile(id string) (profile.Profile, bool) {
	if v, ok := p.overrides.Load(id); ok {
		return v.(profile.Profile), true
	}
	m, ok := staticProfiles[id]
	if ok {
		if override, hasOverride := staticProfileOverrides[id]; hasOverride {
			m = override(m)
		}
	}
	return m, ok
}

// SearchProfiles returns profiles whose ID or DisplayName contains query
// (case-insensitive).
func (p *Provider) SearchProfiles(query string) []profile.Profile {
	return profile.Search(p.ListProfiles(), query)
}

// OverrideProfile stores a custom profile for id, shadowing any static entry
// with the same ID. Useful for adding unreleased or private model variants at
// runtime without regenerating the static catalog.
func (p *Provider) OverrideProfile(id string, prof profile.Profile) {
	p.overrides.Store(id, prof)
}
