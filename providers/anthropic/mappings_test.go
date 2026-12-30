package loomanthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
)

func TestToMessageNewParamsAssistantToolCallsHaveToolUseBlocks(t *testing.T) {
	req := &llm.Request{
		Model: "claude-3-5-sonnet-latest",
		Messages: []message.Message{
			&message.Assistant{
				Content: message.Content{
					&message.TextBlock{Text: "I will call a tool."},
					&message.ToolCall{
						ID:   "toolu_123",
						Name: "lookup",
						Args: map[string]any{"query": "loom"},
					},
				},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	data, err := json.Marshal(params.Messages[0])
	if err != nil {
		t.Fatalf("marshal message: %v", err)
	}

	var got struct {
		Content []map[string]any `json:"content"`
		Role    string           `json:"role"`
	}
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal message: %v", err)
	}

	if got.Role != "assistant" {
		t.Fatalf("expected assistant role, got %q", got.Role)
	}
	if len(got.Content) != 2 {
		t.Fatalf("expected text and tool_use blocks, got %d: %s", len(got.Content), string(data))
	}
	if got.Content[0]["type"] != "text" {
		t.Fatalf("expected first block to be text, got %#v", got.Content[0])
	}
	if got.Content[1]["type"] != "tool_use" {
		t.Fatalf("expected second block to be tool_use, got %#v", got.Content[1])
	}
	if got.Content[1]["id"] != "toolu_123" {
		t.Fatalf("expected tool_use id, got %#v", got.Content[1]["id"])
	}
}

func TestToMessageNewParams_Caching(t *testing.T) {
	req := &llm.Request{
		Model: "claude-3-5-sonnet-latest",
		Extensions: map[string]llm.Extension{
			PromptCaching{}.ExtensionID(): PromptCaching{CacheHeader: true},
		},
		Messages: []message.Message{
			&message.System{
				Content: message.Content{
					&message.TextBlock{Text: "System prompt"},
				},
			},
			message.NewUserText("User message").WithExtension(&MessageCache{Enabled: true}),
		},
		Tools: []tool.Definition{
			{
				Name:        "get_weather",
				Description: "Get weather",
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	// Check system prompt caching
	if len(params.System) == 0 {
		t.Fatal("expected system prompt")
	}
	if params.System[0].CacheControl.Type != "ephemeral" {
		t.Errorf("expected system prompt to have ephemeral cache control, got %v", params.System[0].CacheControl.Type)
	}

	// Check user message caching
	if len(params.Messages) == 0 {
		t.Fatal("expected messages")
	}
	userMsg := params.Messages[0]
	if len(userMsg.Content) == 0 {
		t.Fatal("expected user message content")
	}
	if userMsg.Content[0].GetCacheControl().Type != "ephemeral" {
		t.Errorf("expected user message to have ephemeral cache control, got %v", userMsg.Content[0].GetCacheControl().Type)
	}

	// Check tool caching
	if len(params.Tools) == 0 {
		t.Fatal("expected tools")
	}
	if params.Tools[0].OfTool.CacheControl.Type != "ephemeral" {
		t.Errorf("expected tool to have ephemeral cache control, got %v", params.Tools[0].OfTool.CacheControl.Type)
	}
}

func TestToMessageNewParams_Caching_Auto(t *testing.T) {
	req := &llm.Request{
		Model: "claude-3-5-sonnet-latest",
		Extensions: map[string]llm.Extension{
			PromptCaching{}.ExtensionID(): PromptCaching{Auto: true},
		},
		Messages: []message.Message{
			message.NewUserText("Hello Claude"),
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if params.CacheControl.Type != "ephemeral" {
		t.Errorf("expected top-level cache control to be ephemeral, got %v", params.CacheControl.Type)
	}
}

func TestToContentBlocksParamsMultimodal(t *testing.T) {
	content := message.Content{
		&message.TextBlock{Text: "Analyze this image."},
		&message.ImageBlock{
			Data:     []byte("fake-image-data"),
			MIMEType: "image/png",
		},
		&message.DocumentBlock{
			Data:     []byte("fake-pdf-data"),
			MIMEType: "application/pdf",
		},
	}

	blocks, err := toContentBlocksParams("claude-sonnet-4-6", &message.User{Content: content}, false)
	if err != nil {
		t.Fatalf("toContentBlocksParams failed: %v", err)
	}
	if len(blocks) != 3 {
		t.Fatalf("expected 3 blocks, got %d", len(blocks))
	}

	// Marshal to check JSON structure
	data, err := json.Marshal(blocks)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	var got []map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("json.Unmarshal failed: %v", err)
	}

	if got[0]["type"] != "text" {
		t.Errorf("expected block 0 to be text, got %v", got[0]["type"])
	}
	if got[1]["type"] != "image" {
		t.Errorf("expected block 1 to be image, got %v", got[1]["type"])
	}
	if got[2]["type"] != "document" {
		t.Errorf("expected block 2 to be document, got %v", got[2]["type"])
	}
}

func TestToMessageNewParams_PendingToolCallsFlushedInOrder(t *testing.T) {
	req := &llm.Request{
		Model: "claude-3-5-sonnet",
		Messages: message.MessageList{
			&message.Assistant{
				Content: message.Content{
					&message.ToolCall{ID: "call_alpha", Name: "tool_alpha"},
					&message.ToolCall{ID: "call_beta", Name: "tool_beta"},
					&message.ToolCall{ID: "call_gamma", Name: "tool_gamma"},
				},
			},
			// Only call_beta was answered
			&message.Tool{
				ToolCallID: "call_beta",
				Name:       "tool_beta",
				Content:    message.Content{&message.TextBlock{Text: "beta result"}},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	// Messages should be:
	// 0: Assistant with 3 tool calls
	// 1: User with tool result for call_beta
	// 2: User with synthetic tool result for call_alpha (first pending)
	// 3: User with synthetic tool result for call_gamma (second pending)
	if len(params.Messages) != 4 {
		t.Fatalf("expected 4 messages, got %d", len(params.Messages))
	}

	// Verify order of flushed messages
	msg2 := params.Messages[2]
	if len(msg2.Content) == 0 || msg2.Content[0].OfToolResult == nil || msg2.Content[0].OfToolResult.ToolUseID != "call_alpha" {
		t.Errorf("expected message 2 to be flushed result for call_alpha, got %+v", msg2)
	}

	msg3 := params.Messages[3]
	if len(msg3.Content) == 0 || msg3.Content[0].OfToolResult == nil || msg3.Content[0].OfToolResult.ToolUseID != "call_gamma" {
		t.Errorf("expected message 3 to be flushed result for call_gamma, got %+v", msg3)
	}
}

func TestToMessageNewParams_MidConversationSystemMessage(t *testing.T) {
	req := &llm.Request{
		Model: "claude-3-5-sonnet",
		Messages: message.MessageList{
			&message.System{
				Content: message.Content{&message.TextBlock{Text: "Initial root instructions"}},
			},
			&message.User{
				Content: message.Content{&message.TextBlock{Text: "Hello"}},
			},
			&message.Assistant{
				Content: message.Content{&message.TextBlock{Text: "Hi there"}},
			},
			&message.System{
				Content: message.Content{&message.TextBlock{Text: "Updated mid-conversation instructions"}},
			},
			&message.User{
				Content: message.Content{&message.TextBlock{Text: "Proceed"}},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	// Root system should contain the initial instruction
	if len(params.System) != 1 || params.System[0].Text != "Initial root instructions" {
		t.Errorf("expected initial system in params.System, got %+v", params.System)
	}

	// Messages should be: User, Assistant, System (mid-conversation), User
	if len(params.Messages) != 4 {
		t.Fatalf("expected 4 messages, got %d", len(params.Messages))
	}

	midSys := params.Messages[2]
	if midSys.Role != anthropic.MessageParamRoleSystem {
		t.Errorf("expected message 2 to have role 'system', got %q", midSys.Role)
	}
	if len(midSys.Content) != 1 || midSys.Content[0].OfText == nil || midSys.Content[0].OfText.Text != "Updated mid-conversation instructions" {
		t.Errorf("expected mid-conversation system content, got %+v", midSys.Content)
	}
}

func TestToMessageNewParams_DeferredTools(t *testing.T) {
	req := &llm.Request{
		Model: "claude-sonnet-4-6",
		Tools: []tool.Definition{
			{
				Name:         "deferred_calc",
				Description:  "Calculator",
				DeferLoading: true,
			},
			{
				Name:         "normal_search",
				Description:  "Search",
				DeferLoading: false,
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if len(params.Tools) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(params.Tools))
	}

	data0, err := json.Marshal(params.Tools[0])
	if err != nil {
		t.Fatalf("marshal tool 0: %v", err)
	}
	var raw0 map[string]any
	if err := json.Unmarshal(data0, &raw0); err != nil {
		t.Fatalf("unmarshal tool 0: %v", err)
	}
	if defLoading, ok := raw0["defer_loading"].(bool); !ok || !defLoading {
		t.Errorf("expected tool 0 to have defer_loading=true, got %v", raw0["defer_loading"])
	}

	data1, err := json.Marshal(params.Tools[1])
	if err != nil {
		t.Fatalf("marshal tool 1: %v", err)
	}
	var raw1 map[string]any
	if err := json.Unmarshal(data1, &raw1); err != nil {
		t.Fatalf("unmarshal tool 1: %v", err)
	}
	if defLoading, ok := raw1["defer_loading"]; ok && defLoading == true {
		t.Errorf("expected tool 1 not to have defer_loading=true, got %v", defLoading)
	}
}

func TestToMessageNewParams_Caching_DeferredAndToolSearch(t *testing.T) {
	t.Run("last non-deferred tool gets cache control", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Extensions: map[string]llm.Extension{
				PromptCaching{}.ExtensionID(): PromptCaching{CacheHeader: true},
			},
			Tools: []tool.Definition{
				{Name: "tool_1", DeferLoading: false},
				{Name: "tool_2", DeferLoading: false},
				{Name: "tool_3", DeferLoading: true},
			},
		}

		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}

		// tool_1 (idx 0) should not have cache_control
		if params.Tools[0].OfTool.CacheControl.Type != "" {
			t.Errorf("expected tool 0 to not have cache control, got %v", params.Tools[0].OfTool.CacheControl.Type)
		}
		// tool_2 (idx 1, last non-deferred) should have cache_control
		if params.Tools[1].OfTool.CacheControl.Type != "ephemeral" {
			t.Errorf("expected tool 1 to have ephemeral cache control, got %v", params.Tools[1].OfTool.CacheControl.Type)
		}
		// tool_3 (idx 2, deferred) must NOT have cache_control
		if params.Tools[2].OfTool.CacheControl.Type != "" {
			t.Errorf("expected deferred tool 2 to not have cache control, got %v", params.Tools[2].OfTool.CacheControl.Type)
		}
	})

	t.Run("all deferred tools get no cache control", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Extensions: map[string]llm.Extension{
				PromptCaching{}.ExtensionID(): PromptCaching{CacheHeader: true},
			},
			Tools: []tool.Definition{
				{Name: "tool_1", DeferLoading: true},
				{Name: "tool_2", DeferLoading: true},
			},
		}

		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}

		for i, tool := range params.Tools {
			if tool.OfTool.CacheControl.Type != "" {
				t.Errorf("tool %d: expected no cache control on deferred tool, got %v", i, tool.OfTool.CacheControl.Type)
			}
		}
	})

	t.Run("tool search gets cache control when enabled", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Extensions: map[string]llm.Extension{
				PromptCaching{}.ExtensionID(): PromptCaching{CacheHeader: true},
				ToolSearch{}.ExtensionID():    ToolSearch{Strategy: ToolSearchBM25},
			},
			Tools: []tool.Definition{
				{Name: "tool_1", DeferLoading: false},
				{Name: "tool_2", DeferLoading: true},
			},
		}

		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}

		if len(params.Tools) != 3 {
			t.Fatalf("expected 3 tools, got %d", len(params.Tools))
		}
		// Neither regular tool should have cache control
		if params.Tools[0].OfTool.CacheControl.Type != "" {
			t.Errorf("expected tool 0 not to have cache control, got %v", params.Tools[0].OfTool.CacheControl.Type)
		}
		if params.Tools[1].OfTool.CacheControl.Type != "" {
			t.Errorf("expected tool 1 not to have cache control, got %v", params.Tools[1].OfTool.CacheControl.Type)
		}
		// The appended ToolSearch tool should have cache control
		if params.Tools[2].OfToolSearchToolBm25_20251119 == nil {
			t.Fatalf("expected tool 2 to be bm25 tool search")
		}
		if params.Tools[2].OfToolSearchToolBm25_20251119.CacheControl.Type != "ephemeral" {
			t.Errorf("expected bm25 tool search to have ephemeral cache control, got %v", params.Tools[2].OfToolSearchToolBm25_20251119.CacheControl.Type)
		}
	})
}

func TestToMessageNewParams_ToolSearch(t *testing.T) {
	t.Run("BM25", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Extensions: map[string]llm.Extension{
				ToolSearch{}.ExtensionID(): ToolSearch{Strategy: ToolSearchBM25},
			},
		}
		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}
		if len(params.Tools) != 1 {
			t.Fatalf("expected 1 tool, got %d", len(params.Tools))
		}
		data, err := json.Marshal(params.Tools[0])
		if err != nil {
			t.Fatalf("marshal tool: %v", err)
		}
		var raw map[string]any
		if err := json.Unmarshal(data, &raw); err != nil {
			t.Fatalf("unmarshal tool: %v", err)
		}
		if raw["type"] != "tool_search_tool_bm25_20251119" {
			t.Errorf("expected type tool_search_tool_bm25_20251119, got %v", raw["type"])
		}
	})

	t.Run("Regex", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Extensions: map[string]llm.Extension{
				ToolSearch{}.ExtensionID(): ToolSearch{Strategy: ToolSearchRegex},
			},
		}
		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}
		if len(params.Tools) != 1 {
			t.Fatalf("expected 1 tool, got %d", len(params.Tools))
		}
		data, err := json.Marshal(params.Tools[0])
		if err != nil {
			t.Fatalf("marshal tool: %v", err)
		}
		var raw map[string]any
		if err := json.Unmarshal(data, &raw); err != nil {
			t.Fatalf("unmarshal tool: %v", err)
		}
		if raw["type"] != "tool_search_tool_regex_20251119" {
			t.Errorf("expected type tool_search_tool_regex_20251119, got %v", raw["type"])
		}
	})
}

func TestToMessageNewParams_ToolReferenceInToolResult(t *testing.T) {
	req := &llm.Request{
		Model: "claude-sonnet-4-6",
		Messages: []message.Message{
			&message.Assistant{
				Content: message.Content{
					&message.ToolCall{ID: "call_search", Name: "search_tools"},
				},
			},
			&message.Tool{
				ToolCallID: "call_search",
				Content: message.Content{
					&message.ToolReferenceBlock{ToolName: "calculator"},
				},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if len(params.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(params.Messages))
	}

	toolMsg := params.Messages[1]
	data, err := json.Marshal(toolMsg)
	if err != nil {
		t.Fatalf("marshal tool message: %v", err)
	}

	var raw struct {
		Role    string `json:"role"`
		Content []struct {
			Type      string `json:"type"`
			ToolUseID string `json:"tool_use_id"`
			Content   []struct {
				Type     string `json:"type"`
				ToolName string `json:"tool_name"`
			} `json:"content"`
		} `json:"content"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal tool message: %v", err)
	}

	if raw.Role != "user" {
		t.Fatalf("expected role user, got %q", raw.Role)
	}
	if len(raw.Content) != 1 || raw.Content[0].Type != "tool_result" {
		t.Fatalf("expected 1 tool_result block, got %+v", raw.Content)
	}
	if len(raw.Content[0].Content) != 1 {
		t.Fatalf("expected 1 nested content block, got %d", len(raw.Content[0].Content))
	}
	ref := raw.Content[0].Content[0]
	if ref.Type != "tool_reference" || ref.ToolName != "calculator" {
		t.Errorf("expected tool_reference with calculator, got %+v", ref)
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestToMessageNewParams_MidConversationToolAddition(t *testing.T) {
	req := &llm.Request{
		Model: "claude-opus-4-8",
		Messages: []message.Message{
			&message.User{
				Content: message.Content{&message.TextBlock{Text: "Please calculate 2+2"}},
			},
			&message.System{
				Content: message.Content{
					&message.ToolReferenceBlock{ToolName: "calculator"},
				},
			},
		},
	}

	if !hasMidConversationToolAddition(req) {
		t.Fatal("expected hasMidConversationToolAddition to return true")
	}

	opts := requestOptions(req)
	if len(opts) == 0 {
		t.Fatal("expected request options to contain beta header")
	}

	// Verify header addition via dummy client round trip
	var capturedBetaHeader string
	httpClient := &http.Client{
		Transport: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			capturedBetaHeader = r.Header.Get("anthropic-beta")
			return &http.Response{
				StatusCode: 200,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")),
			}, nil
		}),
	}
	client := anthropic.NewClient(
		option.WithAPIKey("test-key"),
		option.WithHTTPClient(httpClient),
	)
	p := New(&client)
	streamRes, err := p.Stream(context.Background(), req)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	for _, err := range streamRes {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
	}
	if !strings.Contains(capturedBetaHeader, string(anthropic.AnthropicBetaInlineTools2026_09_15)) {
		t.Errorf("expected anthropic-beta header %q, got %q", anthropic.AnthropicBetaInlineTools2026_09_15, capturedBetaHeader)
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if len(params.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(params.Messages))
	}

	sysMsg := params.Messages[1]
	data, err := json.Marshal(sysMsg)
	if err != nil {
		t.Fatalf("marshal system message: %v", err)
	}

	var raw struct {
		Role    string `json:"role"`
		Content []struct {
			Type string `json:"type"`
			Tool struct {
				Type string `json:"type"`
				Name string `json:"name"`
			} `json:"tool"`
		} `json:"content"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal system message: %v", err)
	}

	if raw.Role != "system" {
		t.Fatalf("expected role system, got %q", raw.Role)
	}
	if len(raw.Content) != 1 {
		t.Fatalf("expected 1 content block, got %d", len(raw.Content))
	}
	block := raw.Content[0]
	if block.Type != "tool_addition" {
		t.Errorf("expected block type tool_addition, got %q", block.Type)
	}
	if block.Tool.Type != "tool_reference" || block.Tool.Name != "calculator" {
		t.Errorf("expected tool {type: tool_reference, name: calculator}, got %+v", block.Tool)
	}
}

func TestToMessageNewParams_ServerToolCallAndResultInAssistant(t *testing.T) {
	req := &llm.Request{
		Model: "claude-sonnet-4-6",
		Messages: []message.Message{
			&message.Assistant{
				Content: message.Content{
					&message.ServerToolCall{
						ID:   "srv_1",
						Name: "tool_search_tool_bm25",
						Args: map[string]any{"query": "calc"},
					},
					&message.ServerToolResult{
						ToolCallID: "srv_1",
						Name:       "tool_search_tool",
						Content: message.Content{
							&message.ToolReferenceBlock{ToolName: "calc"},
						},
					},
					&message.ServerToolResult{
						ToolCallID: "srv_2",
						Name:       "tool_search_tool",
						IsError:    true,
						Content: message.Content{
							&message.TextBlock{Text: "failed to search"},
						},
						Extras: map[string]any{"error_code": "unavailable"},
					},
				},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if len(params.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(params.Messages))
	}

	data, err := json.Marshal(params.Messages[0])
	if err != nil {
		t.Fatalf("marshal message: %v", err)
	}

	var raw struct {
		Role    string           `json:"role"`
		Content []map[string]any `json:"content"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal message: %v", err)
	}

	if len(raw.Content) != 3 {
		t.Fatalf("expected 3 content blocks, got %d", len(raw.Content))
	}

	// 1. Server tool use block
	b0 := raw.Content[0]
	if b0["type"] != "server_tool_use" {
		t.Errorf("block 0: expected type server_tool_use, got %v", b0["type"])
	}
	if b0["id"] != "srv_1" {
		t.Errorf("block 0: expected id srv_1, got %v", b0["id"])
	}
	if b0["name"] != "tool_search_tool_bm25" {
		t.Errorf("block 0: expected name tool_search_tool_bm25, got %v", b0["name"])
	}

	// 2. Server tool search result block
	b1 := raw.Content[1]
	if b1["type"] != "tool_search_tool_result" {
		t.Errorf("block 1: expected type tool_search_tool_result, got %v", b1["type"])
	}
	if b1["tool_use_id"] != "srv_1" {
		t.Errorf("block 1: expected tool_use_id srv_1, got %v", b1["tool_use_id"])
	}
	c1, ok := b1["content"].(map[string]any)
	if !ok {
		t.Fatalf("block 1: expected content object, got %T", b1["content"])
	}
	if c1["type"] != "tool_search_tool_search_result" {
		t.Errorf("block 1: expected content type tool_search_tool_search_result, got %v", c1["type"])
	}
	refs, ok := c1["tool_references"].([]any)
	if !ok || len(refs) != 1 {
		t.Fatalf("block 1: expected 1 tool reference, got %+v", c1["tool_references"])
	}
	ref0 := refs[0].(map[string]any)
	if ref0["tool_name"] != "calc" {
		t.Errorf("block 1: expected tool_name calc, got %v", ref0["tool_name"])
	}

	// 3. Server tool search error block
	b2 := raw.Content[2]
	if b2["type"] != "tool_search_tool_result" {
		t.Errorf("block 2: expected type tool_search_tool_result, got %v", b2["type"])
	}
	if b2["tool_use_id"] != "srv_2" {
		t.Errorf("block 2: expected tool_use_id srv_2, got %v", b2["tool_use_id"])
	}
	c2, ok := b2["content"].(map[string]any)
	if !ok {
		t.Fatalf("block 2: expected content object, got %T", b2["content"])
	}
	if c2["type"] != "tool_search_tool_result_error" {
		t.Errorf("block 2: expected content type tool_search_tool_result_error, got %v", c2["type"])
	}
	if c2["error_code"] != "unavailable" {
		t.Errorf("block 2: expected error_code unavailable, got %v", c2["error_code"])
	}
	if c2["error_message"] != "failed to search" {
		t.Errorf("block 2: expected error_message 'failed to search', got %v", c2["error_message"])
	}
}

func blockStart(index int, block string) string {
	return fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":%s}`, index, block)
}

func blockDelta(index int, delta string) string {
	return fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":%s}`, index, delta)
}

func blockStop(index int) string {
	return fmt.Sprintf(`{"type":"content_block_stop","index":%d}`, index)
}

func decodeStreamEvent(t *testing.T, raw string) anthropic.MessageStreamEventUnion {
	t.Helper()
	var event anthropic.MessageStreamEventUnion
	if err := json.Unmarshal([]byte(raw), &event); err != nil {
		t.Fatalf("decode event %s: %v", raw, err)
	}
	return event
}

func TestStreamUnsupportedDeltaErrorOmitsPayload(t *testing.T) {
	const delta = `{
		"type": "future_delta",
		"private_field": "private-payload-marker"
	}`
	event := decodeStreamEvent(t, blockDelta(0, delta))
	var state streamState

	_, yield, err := state.handleStreamEvent(event)

	if err == nil || !strings.Contains(err.Error(), "future_delta") {
		t.Fatalf("want an error naming future_delta, got %v", err)
	}
	for _, private := range []string{"private_field", "private-payload-marker"} {
		if strings.Contains(err.Error(), private) {
			t.Errorf("unsupported delta error exposed %q", private)
		}
	}
	if yield {
		t.Error("unsupported delta yielded a chunk")
	}
}

func aggregateStream(t *testing.T, events ...string) *message.Assistant {
	t.Helper()
	var state streamState
	agg := message.NewAssistantAggregator()

	for _, raw := range events {
		event := decodeStreamEvent(t, raw)
		chunk, yield, err := state.handleStreamEvent(event)
		if err != nil {
			t.Fatalf("handle event %s: %v", raw, err)
		}
		if yield {
			agg.Add(&chunk)
		}
	}
	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("build streamed assistant: %v", err)
	}
	return msg
}

func TestStreamSignedThinkingRoundTrip(t *testing.T) {
	const thinking = `{"type":"thinking","thinking":"","signature":""}`
	const secondThinking = `{
		"type": "thinking",
		"thinking": "second ",
		"signature": "sig-"
	}`

	msg := aggregateStream(t,
		blockStart(0, thinking),
		blockDelta(0, `{"type":"thinking_delta","thinking":"first "}`),
		blockDelta(0, `{"type":"thinking_delta","thinking":"thought"}`),
		blockDelta(0, `{"type":"signature_delta","signature":"sig-"}`),

		blockStart(1, secondThinking),
		blockDelta(1, `{"type":"thinking_delta","thinking":"thought"}`),
		blockDelta(0, `{"type":"signature_delta","signature":"one"}`),
		blockStop(0),
		blockDelta(1, `{"type":"signature_delta","signature":"two"}`),
		blockStop(1),
		blockStart(2, `{"type":"text","text":""}`),
		blockDelta(2, `{"type":"text_delta","text":"answer"}`),
		blockStop(2),
	)

	if len(msg.Content) != 3 {
		t.Fatalf("want two thinking blocks and one answer; got %d blocks", len(msg.Content))
	}

	params, err := toMessageNewParams(&llm.Request{Messages: message.MessageList{msg}})
	if err != nil {
		t.Fatalf("replay assistant: %v", err)
	}

	if len(params.Messages) != 1 {
		t.Fatalf("want one replayed assistant, got %d messages", len(params.Messages))
	}
	replayed := params.Messages[0].Content
	if len(replayed) != 3 {
		t.Fatalf("want three replayed blocks, got %d", len(replayed))
	}

	wantThinking := []struct {
		text      string
		signature string
	}{
		{text: "first thought", signature: "sig-one"},
		{text: "second thought", signature: "sig-two"},
	}
	for i, want := range wantThinking {
		block, ok := msg.Content[i].(*message.ThinkingBlock)
		if !ok {
			t.Fatalf("aggregate block %d: want thinking, got %T", i, msg.Content[i])
		}
		if block.Thinking != want.text {
			t.Errorf("aggregate block %d: got thinking %q, want %q", i, block.Thinking, want.text)
		}
		if sig := block.Extras["anthropic.signature"]; sig != want.signature {
			t.Errorf("aggregate block %d: got signature %v, want %q", i, sig, want.signature)
		}

		wire := replayed[i].OfThinking
		if wire == nil {
			t.Fatalf("replay block %d: want thinking, got %+v", i, replayed[i])
		}
		if wire.Thinking != want.text {
			t.Errorf("replay block %d: got thinking %q, want %q", i, wire.Thinking, want.text)
		}
		if wire.Signature != want.signature {
			t.Errorf("replay block %d: got signature %q, want %q", i, wire.Signature, want.signature)
		}
	}
	if text := replayed[2].OfText; text == nil || text.Text != "answer" {
		t.Errorf("want answer text after signed thinking, got %+v", replayed[2])
	}
}

func TestReplaySkipsNonAnthropicThinkingAndUserThinking(t *testing.T) {
	user := &message.User{Content: message.Content{
		&message.ThinkingBlock{
			Thinking: "user thought",
			Extras:   map[string]any{"anthropic.signature": "sig"},
		},
		&message.TextBlock{Text: "question"},
	}}
	assistant := &message.Assistant{Content: message.Content{
		&message.ThinkingBlock{Thinking: "unsigned"},
		&message.ThinkingBlock{
			Thinking: "foreign",
			Extras:   map[string]any{"other.signature": "sig"},
		},
		&message.TextBlock{Text: "answer"},
	}}

	params, err := toMessageNewParams(&llm.Request{Messages: message.MessageList{user, assistant}})
	if err != nil {
		t.Fatalf("replay conversation: %v", err)
	}

	if len(params.Messages) != 2 {
		t.Fatalf("want user and assistant messages, got %d", len(params.Messages))
	}
	for i, want := range []string{"question", "answer"} {
		blocks := params.Messages[i].Content
		if len(blocks) != 1 {
			t.Fatalf("message %d: want one visible text block, got %d blocks", i, len(blocks))
		}
		if text := blocks[0].OfText; text == nil || text.Text != want {
			t.Errorf("message %d: want text %q, got %+v", i, want, blocks[0])
		}
	}
}

const webCitationDelta = `{
	"type": "citations_delta",
	"citation": {
		"type": "web_search_result_location",
		"url": "https://example.test/source",
		"title": "Source",
		"cited_text": "excerpt",
		"encrypted_index": "opaque"
	}
}`

const textBlockStart = `{"type":"text","text":""}`

func TestStreamWebCitationTargetsAnswerText(t *testing.T) {
	text := blockDelta(4, `{"type":"text_delta","text":"answer"}`)
	citation := blockDelta(4, webCitationDelta)
	cases := []struct {
		name   string
		first  string
		second string
	}{
		{name: "citation before text", first: citation, second: text},
		{name: "citation after text", first: text, second: citation},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msg := aggregateStream(t,
				blockStart(0, textBlockStart),
				blockDelta(0, `{"type":"text_delta","text":"intro"}`),
				blockStop(0),
				blockStart(1, `{"type":"thinking","thinking":""}`),
				blockDelta(1, `{"type":"thinking_delta","thinking":"checking"}`),
				blockStop(1),
				blockStart(2, `{"type":"redacted_thinking","data":"opaque"}`),
				blockStop(2),
				blockStart(3, textBlockStart),
				blockDelta(3, `{"type":"text_delta","text":"The "}`),
				blockStop(3),
				blockStart(4, textBlockStart),
				tc.first,
				tc.second,
				blockStop(4),
			)

			if len(msg.Content) != 3 {
				t.Fatalf("want intro, thinking, and merged answer text; got %+v", msg.Content)
			}
			intro, ok := msg.Content[0].(*message.TextBlock)
			if !ok || intro.Text != "intro" || len(intro.Annotations) != 0 {
				t.Errorf("want unannotated intro, got %+v", msg.Content[0])
			}

			answer, ok := msg.Content[2].(*message.TextBlock)
			if !ok || answer.Text != "The answer" || len(answer.Annotations) != 1 {
				t.Fatalf("want merged answer with one citation, got %+v", msg.Content[2])
			}
			web, ok := answer.Annotations[0].(*message.Citation)
			if !ok {
				t.Fatalf("want a web citation on answer, got %T", answer.Annotations[0])
			}
			if web.URL != "https://example.test/source" || web.Title != "Source" {
				t.Errorf("unexpected web citation URL %q or title %q", web.URL, web.Title)
			}
			if web.Span != nil {
				t.Errorf("source excerpt must not become an answer span, got %+v", web.Span)
			}
		})
	}
}

func TestStreamDocumentCitationPreservesSourceLocation(t *testing.T) {
	const documentDelta = `{
		"type": "citations_delta",
		"citation": {
			"type": "page_location",
			"document_index": 2,
			"document_title": "Guide",
			"start_page_number": 3,
			"end_page_number": 4,
			"cited_text": "excerpt"
		}
	}`

	msg := aggregateStream(t,
		blockStart(0, textBlockStart),
		blockDelta(0, `{"type":"text_delta","text":"summary"}`),
		blockDelta(0, documentDelta),
		blockStop(0),
	)

	if len(msg.Content) != 1 {
		t.Fatalf("want one text block with document citation, got %+v", msg.Content)
	}
	text, ok := msg.Content[0].(*message.TextBlock)
	if !ok || text.Text != "summary" || len(text.Annotations) != 1 {
		t.Fatalf("want one citation on summary text, got %+v", msg.Content[0])
	}
	doc, ok := text.Annotations[0].(*message.GenericAnnotation)
	if !ok || doc.Kind() != "page_location" {
		t.Fatalf("want a generic page_location annotation, got %+v", text.Annotations[0])
	}
	for field, want := range map[string]any{
		"document_index":    json.Number("2"),
		"document_title":    "Guide",
		"cited_text":        "excerpt",
		"start_page_number": json.Number("3"),
		"end_page_number":   json.Number("4"),
	} {
		if got := doc.Fields[field]; got != want {
			t.Errorf("page_location field %s: got %#v (%T), want %#v (%T)", field, got, got, want, want)
		}
	}
}

func TestStreamCitationWithoutTextDoesNotCreateContent(t *testing.T) {
	citationOnly := []string{
		blockStart(0, textBlockStart),
		blockDelta(0, webCitationDelta),
		blockStop(0),
	}

	empty := aggregateStream(t, citationOnly...)
	if len(empty.Content) != 0 {
		t.Fatalf("citation-only block produced content: %+v", empty.Content)
	}

	withLaterText := append(citationOnly,
		blockStart(1, textBlockStart),
		blockDelta(1, `{"type":"text_delta","text":"unrelated"}`),
		blockStop(1),
	)
	msg := aggregateStream(t, withLaterText...)

	if len(msg.Content) != 1 {
		t.Fatalf("want only the later text block, got %+v", msg.Content)
	}
	text, ok := msg.Content[0].(*message.TextBlock)
	if !ok || text.Text != "unrelated" || len(text.Annotations) != 0 {
		t.Errorf("citation-only block affected later text: %+v", msg.Content[0])
	}
}

func TestHandleStreamEvent_ServerToolAggregation(t *testing.T) {
	var state streamState
	agg := message.NewAssistantAggregator()

	// 1. ContentBlockStart: ServerToolUseBlock
	rawStart := `{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srv_call_1","name":"tool_search_tool_bm25","input":{}}}`
	var startEvent anthropic.MessageStreamEventUnion
	if err := json.Unmarshal([]byte(rawStart), &startEvent); err != nil {
		t.Fatalf("unmarshal startEvent: %v", err)
	}
	chunk1, shouldYield1, err := state.handleStreamEvent(startEvent)
	if err != nil {
		t.Fatalf("handleStreamEvent start: %v", err)
	}
	if !shouldYield1 {
		t.Fatal("expected shouldYield1 to be true")
	}
	agg.Add(&chunk1)

	// 2. ContentBlockDelta: InputJSONDelta
	rawDelta := `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"calculator\"}"}}`
	var deltaEvent anthropic.MessageStreamEventUnion
	if err := json.Unmarshal([]byte(rawDelta), &deltaEvent); err != nil {
		t.Fatalf("unmarshal deltaEvent: %v", err)
	}
	chunk2, shouldYield2, err := state.handleStreamEvent(deltaEvent)
	if err != nil {
		t.Fatalf("handleStreamEvent delta: %v", err)
	}
	if !shouldYield2 {
		t.Fatal("expected shouldYield2 to be true")
	}
	agg.Add(&chunk2)

	// 3. ContentBlockStart: ToolSearchToolResultBlock
	rawResult := `{"type":"content_block_start","index":1,"content_block":{"type":"tool_search_tool_result","tool_use_id":"srv_call_1","content":{"type":"tool_search_tool_search_result","tool_references":[{"type":"tool_reference","tool_name":"calculator"}]}}}`
	var resultEvent anthropic.MessageStreamEventUnion
	if err := json.Unmarshal([]byte(rawResult), &resultEvent); err != nil {
		t.Fatalf("unmarshal resultEvent: %v", err)
	}
	chunk3, shouldYield3, err := state.handleStreamEvent(resultEvent)
	if err != nil {
		t.Fatalf("handleStreamEvent result: %v", err)
	}
	if !shouldYield3 {
		t.Fatal("expected shouldYield3 to be true")
	}
	agg.Add(&chunk3)

	// Build the aggregated assistant message
	msg, err := agg.Build()
	if err != nil {
		t.Fatalf("agg.Build: %v", err)
	}

	serverCalls := msg.ServerToolCalls()
	if len(serverCalls) != 1 {
		t.Fatalf("expected 1 ServerToolCall, got %d", len(serverCalls))
	}
	stc := serverCalls[0]
	if stc.ID != "srv_call_1" || stc.Name != "tool_search_tool_bm25" {
		t.Errorf("unexpected ServerToolCall: %+v", stc)
	}
	if query, ok := stc.Args["query"].(string); !ok || query != "calculator" {
		t.Errorf("expected arg query=calculator, got %v", stc.Args["query"])
	}

	serverResults := msg.ServerToolResults()
	if len(serverResults) != 1 {
		t.Fatalf("expected 1 ServerToolResult, got %d", len(serverResults))
	}
	str := serverResults[0]
	if str.ToolCallID != "srv_call_1" || str.Name != "tool_search_tool" {
		t.Errorf("unexpected ServerToolResult: %+v", str)
	}
	if len(str.Content) != 1 {
		t.Fatalf("expected 1 content block in result, got %d", len(str.Content))
	}
	ref, ok := str.Content[0].(*message.ToolReferenceBlock)
	if !ok || ref.ToolName != "calculator" {
		t.Errorf("expected *message.ToolReferenceBlock with calculator, got %+v", str.Content[0])
	}
}

func TestFromToolSearchToolResultBlock_Error(t *testing.T) {
	raw := `{"type":"tool_search_tool_result","tool_use_id":"call_err_1","content":{"type":"tool_search_tool_result_error","error_code":"execution_time_exceeded","error_message":"search timed out"}}`
	var block anthropic.ToolSearchToolResultBlock
	if err := json.Unmarshal([]byte(raw), &block); err != nil {
		t.Fatalf("unmarshal error block: %v", err)
	}
	res := fromToolSearchToolResultBlock(block)
	if res.ToolCallID != "call_err_1" {
		t.Errorf("expected tool_use_id call_err_1, got %v", res.ToolCallID)
	}
	if !res.IsError {
		t.Errorf("expected IsError=true")
	}
	if res.Extras["error_code"] != "execution_time_exceeded" {
		t.Errorf("expected error_code execution_time_exceeded, got %v", res.Extras["error_code"])
	}
	if len(res.Content) != 1 || res.Content.Text() != "search timed out" {
		t.Errorf("expected text 'search timed out', got %v", res.Content.Text())
	}
}

func TestModelSupportsToolSearch(t *testing.T) {
	supported := []string{
		"claude-fable-5",
		"claude-fable-5-20261101",
		"claude-mythos-5",
		"claude-mythos-5-1",
		"claude-opus-5",
		"claude-opus-5-5",
		"claude-sonnet-5",
		"claude-haiku-5",
		"claude-opus-4-5",
		"claude-opus-4.5",
		"claude-opus-4-6",
		"claude-opus-4.6",
		"claude-opus-4-7",
		"claude-opus-4.7",
		"claude-opus-4-8",
		"claude-opus-4.8",
		"claude-sonnet-4-5",
		"claude-sonnet-4.5",
		"claude-sonnet-4-6",
		"claude-sonnet-4.6",
		"claude-haiku-4-5",
		"claude-haiku-4.5",
		" Claude-Sonnet-4-6 ",
		"CLAUDE-OPUS-5",
	}

	for _, model := range supported {
		if !modelSupportsToolSearch(model) {
			t.Errorf("expected model %q to support tool search", model)
		}
	}

	unsupported := []string{
		"claude-opus-4-1",
		"claude-opus-4-0",
		"claude-sonnet-4-0",
		"claude-3-5-sonnet-latest",
		"claude-3-opus-20240229",
		"glm-4.5",
		"gpt-4o",
		"",
	}

	for _, model := range unsupported {
		if modelSupportsToolSearch(model) {
			t.Errorf("expected model %q to NOT support tool search", model)
		}
	}
}

func TestToMessageNewParams_UnsupportedModelValidation(t *testing.T) {
	unsupportedModels := []string{"claude-opus-4-1", "claude-3-5-sonnet-latest"}

	for _, model := range unsupportedModels {
		t.Run("ToolSearch with "+model, func(t *testing.T) {
			req := &llm.Request{
				Model: model,
				Extensions: map[string]llm.Extension{
					ToolSearch{}.ExtensionID(): ToolSearch{Strategy: ToolSearchBM25},
				},
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error for unsupported model %q with ToolSearch", model)
			}
			expectedMsg := fmt.Sprintf("model %q does not support server-side tool search", model)
			if err.Error() != expectedMsg {
				t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
			}
		})

		t.Run("DeferLoading with "+model, func(t *testing.T) {
			req := &llm.Request{
				Model: model,
				Tools: []tool.Definition{
					{Name: "search_tool", DeferLoading: true},
				},
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error for unsupported model %q with DeferLoading", model)
			}
			expectedMsg := fmt.Sprintf("model %q does not support deferred tool loading (tool %q)", model, "search_tool")
			if err.Error() != expectedMsg {
				t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
			}
		})

		t.Run("ToolReferenceBlock direct with "+model, func(t *testing.T) {
			req := &llm.Request{
				Model: model,
				Messages: []message.Message{
					&message.User{
						Content: message.Content{
							&message.ToolReferenceBlock{ToolName: "calc"},
						},
					},
				},
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error for unsupported model %q with direct ToolReferenceBlock", model)
			}
			expectedMsg := fmt.Sprintf("model %q does not support tool reference blocks", model)
			if err.Error() != expectedMsg {
				t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
			}
		})

		t.Run("ToolReferenceBlock nested in ServerToolResult with "+model, func(t *testing.T) {
			req := &llm.Request{
				Model: model,
				Messages: []message.Message{
					&message.Assistant{
						Content: message.Content{
							&message.ServerToolResult{
								ToolCallID: "srv_1",
								Name:       "tool_search_tool",
								Content: message.Content{
									&message.ToolReferenceBlock{ToolName: "calc"},
								},
							},
						},
					},
				},
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error for unsupported model %q with nested ToolReferenceBlock", model)
			}
			expectedMsg := fmt.Sprintf("model %q does not support tool reference blocks", model)
			if err.Error() != expectedMsg {
				t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
			}
		})
	}
}

func TestModelSupportsInlineTools(t *testing.T) {
	supported := []string{
		"claude-fable-5",
		"claude-mythos-5",
		"claude-opus-5",
		"claude-opus-5-6",
		"claude-opus-4-8",
		"claude-opus-4.8",
		"claude-sonnet-5-5",
		"claude-sonnet-5.5",
		"claude-sonnet-5-6",
		"claude-sonnet-5.6",
		"claude-haiku-5-5",
		"claude-haiku-5.5",
		" CLAUDE-OPUS-4.8 ",
	}

	for _, m := range supported {
		if !modelSupportsInlineTools(m) {
			t.Errorf("expected %q to support inline tools", m)
		}
	}

	unsupported := []string{
		"claude-sonnet-4-6",
		"claude-opus-4-6",
		"claude-3-5-sonnet-latest",
		"claude-haiku-4-5",
		"gpt-5.4",
	}

	for _, m := range unsupported {
		if modelSupportsInlineTools(m) {
			t.Errorf("expected %q to NOT support inline tools", m)
		}
	}
}

func TestToMessageNewParams_InlineTools_UnsupportedModel(t *testing.T) {
	unsupportedModels := []string{"claude-sonnet-4-6", "claude-3-5-sonnet-latest"}

	for _, model := range unsupportedModels {
		t.Run("ToolDefinitionBlock with "+model, func(t *testing.T) {
			req := &llm.Request{
				Model: model,
				Messages: []message.Message{
					message.NewUser(&message.ToolDefinitionBlock{Name: "my_tool"}),
				},
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error for unsupported model %q", model)
			}
			expectedMsg := fmt.Sprintf("model %q does not support mid-conversation inline tool additions", model)
			if err.Error() != expectedMsg {
				t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
			}
		})
	}
}

func TestToMessageNewParams_InlineTools_Success(t *testing.T) {
	req := &llm.Request{
		Model: "claude-opus-4-8",
		Tools: []tool.Definition{
			{Name: "static_tool", Description: "Static tool"},
			{Name: "inline_tool", Description: "Top-level definition that will be overridden"},
		},
		Messages: []message.Message{
			message.NewUser(
				&message.TextBlock{Text: "Please use this tool:"},
				&message.ToolDefinitionBlock{
					Name:        "inline_tool",
					Description: "Dynamically added inline",
					InputSchema: &jsonschema.Schema{
						Type: "object",
						Properties: map[string]*jsonschema.Schema{
							"query": {Type: "string"},
						},
					},
				},
			),
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	// 1. Top-level tools should omit "inline_tool" because it is injected inline
	if len(params.Tools) != 1 {
		t.Fatalf("expected 1 top-level tool, got %d", len(params.Tools))
	}
	if params.Tools[0].OfTool.Name != "static_tool" {
		t.Errorf("expected remaining tool to be 'static_tool', got %q", params.Tools[0].OfTool.Name)
	}

	// 2. Message should contain tool addition block
	if len(params.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(params.Messages))
	}
	content := params.Messages[0].Content
	if len(content) != 2 {
		t.Fatalf("expected 2 content blocks, got %d", len(content))
	}

	// 3. requestOptions should add inline-tools-2026-09-15 beta header
	opts := requestOptions(req)
	if len(opts) != 1 {
		t.Fatalf("expected 1 request option, got %d", len(opts))
	}
}

func TestToMessageNewParams_ToolMessage_WithToolDefinitionBlock(t *testing.T) {
	t.Run("success with supported model", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-opus-4-8",
			Tools: []tool.Definition{
				{Name: "static_tool", Description: "Static tool"},
				{Name: "mcp_tool", Description: "Top-level version to be omitted"},
			},
			Messages: []message.Message{
				&message.User{
					Content: message.Content{&message.TextBlock{Text: "Execute MCP"}},
				},
				&message.Assistant{
					Content: message.Content{
						&message.ToolCall{ID: "call_mcp_1", Name: "init_mcp"},
					},
				},
				&message.Tool{
					ToolCallID: "call_mcp_1",
					Name:       "init_mcp",
					Content: message.Content{
						&message.TextBlock{Text: "MCP server connected"},
						&message.ToolDefinitionBlock{
							Name:        "mcp_tool",
							Description: "Dynamic MCP tool",
							InputSchema: &jsonschema.Schema{
								Type: "object",
								Properties: map[string]*jsonschema.Schema{
									"param": {Type: "string"},
								},
							},
						},
					},
				},
			},
		}

		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}

		// 1. Top-level tools should omit "mcp_tool" because it is defined inline in *message.Tool
		if len(params.Tools) != 1 {
			t.Fatalf("expected 1 top-level tool, got %d", len(params.Tools))
		}
		if params.Tools[0].OfTool.Name != "static_tool" {
			t.Errorf("expected remaining tool to be 'static_tool', got %q", params.Tools[0].OfTool.Name)
		}

		// 2. Message 2 (the Tool result message) should have role: user, with OfToolResult followed by sibling tool_addition block
		if len(params.Messages) != 3 {
			t.Fatalf("expected 3 messages, got %d", len(params.Messages))
		}
		toolMsg := params.Messages[2]
		if toolMsg.Role != anthropic.MessageParamRoleUser {
			t.Errorf("expected role 'user', got %q", toolMsg.Role)
		}
		if len(toolMsg.Content) != 2 {
			t.Fatalf("expected 2 content blocks in tool message, got %d", len(toolMsg.Content))
		}

		// First block: OfToolResult
		if toolMsg.Content[0].OfToolResult == nil {
			t.Fatalf("expected block 0 to be OfToolResult, got %+v", toolMsg.Content[0])
		}
		if toolMsg.Content[0].OfToolResult.ToolUseID != "call_mcp_1" {
			t.Errorf("expected ToolUseID 'call_mcp_1', got %q", toolMsg.Content[0].OfToolResult.ToolUseID)
		}
		if len(toolMsg.Content[0].OfToolResult.Content) != 1 || toolMsg.Content[0].OfToolResult.Content[0].OfText == nil || toolMsg.Content[0].OfToolResult.Content[0].OfText.Text != "MCP server connected" {
			t.Errorf("unexpected tool_result content: %+v", toolMsg.Content[0].OfToolResult.Content)
		}

		// Second block: tool_addition (OfToolDefinition)
		data, err := json.Marshal(toolMsg.Content[1])
		if err != nil {
			t.Fatalf("failed to marshal addition block: %v", err)
		}
		jsonStr := string(data)
		if !strings.Contains(jsonStr, `"type":"tool_addition"`) || !strings.Contains(jsonStr, `"name":"mcp_tool"`) || !strings.Contains(jsonStr, `"tool_definition"`) {
			t.Errorf("expected tool_addition with tool_definition in block 1, got JSON: %s", jsonStr)
		}

		// 3. requestOptions should include inline-tools-2026-09-15 beta header
		opts := requestOptions(req)
		if len(opts) != 1 {
			t.Fatalf("expected 1 request option, got %d", len(opts))
		}
	})

	t.Run("caching placed on last sibling block", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-opus-4-8",
			Messages: []message.Message{
				&message.User{
					Content: message.Content{&message.TextBlock{Text: "Execute MCP"}},
				},
				&message.Assistant{
					Content: message.Content{
						&message.ToolCall{ID: "call_1", Name: "init"},
					},
				},
				(&message.Tool{
					ToolCallID: "call_1",
					Name:       "init",
					Content: message.Content{
						&message.TextBlock{Text: "done"},
						&message.ToolDefinitionBlock{
							Name: "dyn_tool",
						},
					},
				}).WithExtension(&MessageCache{Enabled: true}),
			},
		}

		params, err := toMessageNewParams(req)
		if err != nil {
			t.Fatalf("toMessageNewParams failed: %v", err)
		}

		toolMsg := params.Messages[2]
		if len(toolMsg.Content) != 2 {
			t.Fatalf("expected 2 content blocks, got %d", len(toolMsg.Content))
		}

		// First block (OfToolResult) should NOT have cache control
		if toolMsg.Content[0].OfToolResult.CacheControl.Type != "" {
			t.Errorf("expected no cache control on tool_result block, got %v", toolMsg.Content[0].OfToolResult.CacheControl)
		}

		// Second block (tool_addition) should have cache control
		data, err := json.Marshal(toolMsg.Content[1])
		if err != nil {
			t.Fatalf("failed to marshal addition block: %v", err)
		}
		if !strings.Contains(string(data), `"cache_control":{"type":"ephemeral"}`) {
			t.Errorf("expected cache_control on tool_addition block, got %s", string(data))
		}
	})

	t.Run("fails fast on unsupported model", func(t *testing.T) {
		req := &llm.Request{
			Model: "claude-sonnet-4-6",
			Messages: []message.Message{
				&message.User{
					Content: message.Content{&message.TextBlock{Text: "Execute MCP"}},
				},
				&message.Assistant{
					Content: message.Content{
						&message.ToolCall{ID: "call_1", Name: "init"},
					},
				},
				&message.Tool{
					ToolCallID: "call_1",
					Name:       "init",
					Content: message.Content{
						&message.TextBlock{Text: "done"},
						&message.ToolDefinitionBlock{Name: "dyn_tool"},
					},
				},
			},
		}

		_, err := toMessageNewParams(req)
		if err == nil {
			t.Fatalf("expected error for unsupported model claude-sonnet-4-6 with ToolDefinitionBlock in *message.Tool")
		}
		expectedMsg := `model "claude-sonnet-4-6" does not support mid-conversation inline tool additions`
		if err.Error() != expectedMsg {
			t.Errorf("got error %q, want %q", err.Error(), expectedMsg)
		}
	})
}

func TestToMessageNewParams_WireModalityValidation(t *testing.T) {
	tests := []struct {
		name         string
		messages     []message.Message
		wantModality profile.Modality
	}{
		{
			name: "audio in user message",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}}},
			},
			wantModality: profile.ModalityAudio,
		},
		{
			name: "video in user message",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.VideoBlock{Data: []byte("mp4"), MIMEType: "video/mp4"}}},
			},
			wantModality: profile.ModalityVideo,
		},
		{
			name: "audio in assistant message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.AudioBlock{URL: "https://example.com/a.mp3"}}},
			},
			wantModality: profile.ModalityAudio,
		},
		{
			name: "video in assistant message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.VideoBlock{URL: "https://example.com/v.mp4"}}},
			},
			wantModality: profile.ModalityVideo,
		},
		{
			name: "audio in tool message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.ToolCall{ID: "c1", Name: "t"}}},
				&message.Tool{ToolCallID: "c1", Content: message.Content{&message.AudioBlock{Data: []byte("a")}}},
			},
			wantModality: profile.ModalityAudio,
		},
		{
			name: "video in tool message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.ToolCall{ID: "c1", Name: "t"}}},
				&message.Tool{ToolCallID: "c1", Content: message.Content{&message.VideoBlock{Data: []byte("v")}}},
			},
			wantModality: profile.ModalityVideo,
		},
		{
			name: "image in leading system message",
			messages: []message.Message{
				&message.System{Content: message.Content{&message.ImageBlock{Data: []byte("img"), MIMEType: "image/png"}}},
			},
			wantModality: profile.ModalityImage,
		},
		{
			name: "audio in leading system message",
			messages: []message.Message{
				&message.System{Content: message.Content{&message.AudioBlock{Data: []byte("aud")}}},
			},
			wantModality: profile.ModalityAudio,
		},
		{
			name: "video in leading system message",
			messages: []message.Message{
				&message.System{Content: message.Content{&message.VideoBlock{Data: []byte("vid")}}},
			},
			wantModality: profile.ModalityVideo,
		},
		{
			name: "document in leading system message",
			messages: []message.Message{
				&message.System{Content: message.Content{&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"}}},
			},
			wantModality: profile.ModalityPDF,
		},
		{
			name: "image in mid-conversation system message",
			messages: []message.Message{
				message.NewUserText("hi"),
				&message.System{Content: message.Content{&message.ImageBlock{URL: "https://example.com/img.png"}}},
			},
			wantModality: profile.ModalityImage,
		},
		{
			name: "document in mid-conversation system message",
			messages: []message.Message{
				message.NewUserText("hi"),
				&message.System{Content: message.Content{&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"}}},
			},
			wantModality: profile.ModalityPDF,
		},
		{
			name: "empty image block in user message",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.ImageBlock{MIMEType: "image/png"}}},
			},
			wantModality: profile.ModalityImage,
		},
		{
			name: "empty image block in tool message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.ToolCall{ID: "c1", Name: "t"}}},
				&message.Tool{ToolCallID: "c1", Content: message.Content{&message.ImageBlock{}}},
			},
			wantModality: profile.ModalityImage,
		},
		{
			name: "empty document block in user message",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.DocumentBlock{MIMEType: "application/pdf"}}},
			},
			wantModality: profile.ModalityPDF,
		},
		{
			name: "empty document block in tool message",
			messages: []message.Message{
				&message.Assistant{Content: message.Content{&message.ToolCall{ID: "c1", Name: "t"}}},
				&message.Tool{ToolCallID: "c1", Content: message.Content{&message.DocumentBlock{}}},
			},
			wantModality: profile.ModalityPDF,
		},
		{
			name: "unsupported document mime type with data",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.DocumentBlock{Data: []byte("zip"), MIMEType: "application/zip"}}},
			},
			wantModality: profile.ModalityPDF,
		},
		{
			name: "url document with non-pdf mime type",
			messages: []message.Message{
				&message.User{Content: message.Content{&message.DocumentBlock{URL: "https://example.com/notes.txt", MIMEType: "text/plain"}}},
			},
			wantModality: profile.ModalityPDF,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &llm.Request{
				Model:    "custom-claude-model",
				Messages: tc.messages,
			}
			_, err := toMessageNewParams(req)
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected errors.Is(err, profile.ErrUnsupportedModality), got %v", err)
			}
			var modErr *profile.UnsupportedModalityError
			if !errors.As(err, &modErr) {
				t.Fatalf("expected *profile.UnsupportedModalityError, got %T", err)
			}
			if modErr.Modality != tc.wantModality {
				t.Errorf("Modality = %q, want %q", modErr.Modality, tc.wantModality)
			}
		})
	}
}

func TestToMessageNewParams_MediaURLAndPlainTextAndThinking(t *testing.T) {
	req := &llm.Request{
		Model: "custom-claude-model",
		Messages: []message.Message{
			&message.User{
				Content: message.Content{
					&message.ImageBlock{URL: "https://example.com/photo.png"},
					&message.DocumentBlock{URL: "https://example.com/spec.pdf", MIMEType: "application/pdf"},
					&message.DocumentBlock{Data: []byte("hello plain text"), MIMEType: "text/plain; charset=utf-8"},
				},
			},
			&message.Assistant{
				Content: message.Content{
					&message.ThinkingBlock{Thinking: "internal reasoning"},
					&message.TextBlock{Text: "Here is the answer."},
					&message.ToolCall{ID: "call_1", Name: "inspect"},
				},
			},
			&message.Tool{
				ToolCallID: "call_1",
				Name:       "inspect",
				Content: message.Content{
					&message.ImageBlock{URL: "https://example.com/tool-img.jpg"},
					&message.DocumentBlock{URL: "https://example.com/tool-doc.pdf"},
					&message.DocumentBlock{Data: []byte("tool text doc"), MIMEType: "text/plain"},
				},
			},
		},
	}

	params, err := toMessageNewParams(req)
	if err != nil {
		t.Fatalf("toMessageNewParams failed: %v", err)
	}

	if len(params.Messages) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(params.Messages))
	}

	// Verify user message media serialization
	userData, err := json.Marshal(params.Messages[0])
	if err != nil {
		t.Fatalf("marshal user msg: %v", err)
	}
	var userRaw struct {
		Content []struct {
			Type   string `json:"type"`
			Source struct {
				Type      string `json:"type"`
				URL       string `json:"url"`
				Data      string `json:"data"`
				MediaType string `json:"media_type"`
			} `json:"source"`
		} `json:"content"`
	}
	if err := json.Unmarshal(userData, &userRaw); err != nil {
		t.Fatalf("unmarshal user msg: %v", err)
	}
	if len(userRaw.Content) != 3 {
		t.Fatalf("expected 3 user blocks, got %d", len(userRaw.Content))
	}
	if userRaw.Content[0].Type != "image" || userRaw.Content[0].Source.Type != "url" || userRaw.Content[0].Source.URL != "https://example.com/photo.png" {
		t.Errorf("unexpected image URL block: %+v", userRaw.Content[0])
	}
	if userRaw.Content[1].Type != "document" || userRaw.Content[1].Source.Type != "url" || userRaw.Content[1].Source.URL != "https://example.com/spec.pdf" {
		t.Errorf("unexpected document URL block: %+v", userRaw.Content[1])
	}
	if userRaw.Content[2].Type != "document" || userRaw.Content[2].Source.Type != "text" || userRaw.Content[2].Source.MediaType != "text/plain" || userRaw.Content[2].Source.Data != "hello plain text" {
		t.Errorf("unexpected plain text document block: %+v", userRaw.Content[2])
	}

	// Verify assistant message leniently skipped ThinkingBlock and preserved text + tool_use
	if len(params.Messages[1].Content) != 2 {
		t.Fatalf("expected 2 assistant blocks (ThinkingBlock skipped leniently), got %d", len(params.Messages[1].Content))
	}

	// Verify tool result message media serialization
	toolData, err := json.Marshal(params.Messages[2])
	if err != nil {
		t.Fatalf("marshal tool msg: %v", err)
	}
	var toolRaw struct {
		Content []struct {
			Type    string `json:"type"`
			Content []struct {
				Type   string `json:"type"`
				Source struct {
					Type      string `json:"type"`
					URL       string `json:"url"`
					Data      string `json:"data"`
					MediaType string `json:"media_type"`
				} `json:"source"`
			} `json:"content"`
		} `json:"content"`
	}
	if err := json.Unmarshal(toolData, &toolRaw); err != nil {
		t.Fatalf("unmarshal tool msg: %v", err)
	}
	trBlocks := toolRaw.Content[0].Content
	if len(trBlocks) != 3 {
		t.Fatalf("expected 3 tool result blocks, got %d", len(trBlocks))
	}
	if trBlocks[0].Type != "image" || trBlocks[0].Source.Type != "url" || trBlocks[0].Source.URL != "https://example.com/tool-img.jpg" {
		t.Errorf("unexpected tool image URL block: %+v", trBlocks[0])
	}
	if trBlocks[1].Type != "document" || trBlocks[1].Source.Type != "url" || trBlocks[1].Source.URL != "https://example.com/tool-doc.pdf" {
		t.Errorf("unexpected tool document URL block: %+v", trBlocks[1])
	}
	if trBlocks[2].Type != "document" || trBlocks[2].Source.Type != "text" || trBlocks[2].Source.MediaType != "text/plain" || trBlocks[2].Source.Data != "tool text doc" {
		t.Errorf("unexpected tool plain text document block: %+v", trBlocks[2])
	}
}

func TestStream_ProfileAndWireValidation(t *testing.T) {
	newMockProvider := func(t *testing.T, called *bool) *Provider {
		t.Helper()
		httpClient := &http.Client{
			Transport: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				*called = true
				return &http.Response{
					StatusCode: 200,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       io.NopCloser(strings.NewReader("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")),
				}, nil
			}),
		}
		client := anthropic.NewClient(
			option.WithAPIKey("test-key"),
			option.WithHTTPClient(httpClient),
			option.WithMaxRetries(0),
		)
		return New(&client)
	}

	t.Run("known profile rejects unsupported audio modality before HTTP call", func(t *testing.T) {
		called := false
		p := newMockProvider(t, &called)

		_, err := p.Stream(context.Background(), &llm.Request{
			Model: "claude-sonnet-4-6",
			Messages: []message.Message{
				&message.User{Content: message.Content{&message.AudioBlock{Data: []byte("audio"), MIMEType: "audio/mp3"}}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
		if called {
			t.Fatal("expected HTTP transport not to be called on validation error")
		}
	})

	t.Run("overridden profile rejects image modality when not supported", func(t *testing.T) {
		called := false
		p := newMockProvider(t, &called)
		p.OverrideProfile("claude-text-only", profile.Profile{
			ID: "claude-text-only",
			Capabilities: profile.Capabilities{
				Completion: true,
				ToolCall:   true,
			},
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})

		_, err := p.Stream(context.Background(), &llm.Request{
			Model: "claude-text-only",
			Messages: []message.Message{
				&message.User{Content: message.Content{&message.ImageBlock{Data: []byte("png"), MIMEType: "image/png"}}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality, got %v", err)
		}
		if called {
			t.Fatal("expected HTTP transport not to be called")
		}
	})

	t.Run("overridden profile rejects tool_call when ToolCall=false", func(t *testing.T) {
		called := false
		p := newMockProvider(t, &called)
		p.OverrideProfile("claude-no-tools", profile.Profile{
			ID: "claude-no-tools",
			Capabilities: profile.Capabilities{
				Completion: true,
				ToolCall:   false,
			},
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})

		_, err := p.Stream(context.Background(), &llm.Request{
			Model: "claude-no-tools",
			Messages: []message.Message{
				message.NewUserText("hello"),
			},
			Tools: []tool.Definition{{Name: "calc", Description: "Calculator"}},
		})
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability, got %v", err)
		}
		if called {
			t.Fatal("expected HTTP transport not to be called")
		}

		// Without tools, the same profile succeeds
		streamRes, err := p.Stream(context.Background(), &llm.Request{
			Model:    "claude-no-tools",
			Messages: []message.Message{message.NewUserText("hello")},
		})
		if err != nil {
			t.Fatalf("expected success without tools, got %v", err)
		}
		for _, err := range streamRes {
			if err != nil {
				t.Fatalf("stream error: %v", err)
			}
		}
		if !called {
			t.Fatal("expected HTTP transport to be called")
		}
	})

	t.Run("unknown model skips profile check and passes supported wire modalities", func(t *testing.T) {
		called := false
		p := newMockProvider(t, &called)

		streamRes, err := p.Stream(context.Background(), &llm.Request{
			Model: "custom-unlisted-claude",
			Messages: []message.Message{
				&message.System{Content: message.Content{&message.TextBlock{Text: "system"}}},
				&message.User{Content: message.Content{
					&message.TextBlock{Text: "describe"},
					&message.ImageBlock{URL: "https://example.com/a.png"},
					&message.DocumentBlock{Data: []byte("pdf"), MIMEType: "application/pdf"},
				}},
				&message.Assistant{Content: message.Content{
					&message.ThinkingBlock{Thinking: "hmm"},
					&message.TextBlock{Text: "ok"},
				}},
			},
			Tools: []tool.Definition{{Name: "lookup", Description: "Lookup"}},
		})
		if err != nil {
			t.Fatalf("expected unknown model pass-through to succeed, got %v", err)
		}
		for _, err := range streamRes {
			if err != nil {
				t.Fatalf("stream error: %v", err)
			}
		}
		if !called {
			t.Fatal("expected HTTP transport to be called")
		}
	})

	t.Run("unknown model still enforces wire-level modality checks", func(t *testing.T) {
		called := false
		p := newMockProvider(t, &called)

		_, err := p.Stream(context.Background(), &llm.Request{
			Model: "custom-unlisted-claude",
			Messages: []message.Message{
				&message.User{Content: message.Content{&message.VideoBlock{Data: []byte("mp4"), MIMEType: "video/mp4"}}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality from wire validation, got %v", err)
		}
		if called {
			t.Fatal("expected HTTP transport not to be called")
		}
	})
}
