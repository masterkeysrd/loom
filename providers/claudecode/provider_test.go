package loomclaudecode

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/masterkeysrd/loom/graph"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/tool"
)

const mockCLIEnv = "LOOM_CLAUDECODE_MOCK_CLI"

func TestMain(m *testing.M) {
	if os.Getenv(mockCLIEnv) == "1" {
		runMockClaudeCLI()
		return
	}
	os.Exit(m.Run())
}

// runMockClaudeCLI simulates the `claude` CLI `stream-json` + `control` protocol
// for tests using this test binary re-executed via os.Executable().
func runMockClaudeCLI() {
	var (
		model      = "claude-sonnet-4-6"
		effort     = ""
		permMode   = ""
		resumeID   string
		sysPrompt  string
		configDir  = os.Getenv("CLAUDE_CONFIG_DIR")
		logFile    = os.Getenv("MOCK_CLAUDE_LOG")
		scenario   = os.Getenv("MOCK_CLAUDE_SCENARIO")
		sessionID  = uuid.NewString()
		isResumed  bool
		historyCnt int
	)

	args := os.Args[1:]
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--model":
			if i+1 < len(args) {
				model = args[i+1]
				i++
			}
		case "--effort":
			if i+1 < len(args) {
				effort = args[i+1]
				i++
			}
		case "--permission-mode":
			if i+1 < len(args) {
				permMode = args[i+1]
				i++
			}
		case "--resume":
			if i+1 < len(args) {
				resumeID = args[i+1]
				isResumed = true
				i++
			}
		case "--system-prompt":
			if i+1 < len(args) {
				sysPrompt = args[i+1]
				i++
			}
		}
	}

	if resumeID != "" {
		sessionID = resumeID
	}

	transcriptDir := filepath.Join(configDir, "projects", "test-proj")
	_ = os.MkdirAll(transcriptDir, 0o700)
	transcriptPath := filepath.Join(transcriptDir, sessionID+".jsonl")

	if isResumed {
		if data, err := os.ReadFile(transcriptPath); err == nil {
			for line := range strings.SplitSeq(strings.TrimSpace(string(data)), "\n") {
				if strings.TrimSpace(line) != "" {
					historyCnt++
				}
			}
		}
	}

	appendLog := func(line string) {
		if logFile == "" {
			return
		}
		f, err := os.OpenFile(logFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err == nil {
			_, _ = fmt.Fprintln(f, line)
			_ = f.Close()
		}
	}

	appendTranscript := func(entry any) {
		b, _ := json.Marshal(entry)
		f, err := os.OpenFile(transcriptPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err == nil {
			_, _ = f.Write(append(b, '\n'))
			_ = f.Close()
		}
	}

	var writeMu sync.Mutex
	emit := func(v any) {
		b, _ := json.Marshal(v)
		writeMu.Lock()
		_, _ = fmt.Println(string(b))
		writeMu.Unlock()
	}
	emitMessageStart := func(parentToolUseID string, input, cacheRead, cacheWrite int) {
		emit(map[string]any{
			"type":               "stream_event",
			"session_id":         sessionID,
			"parent_tool_use_id": parentToolUseID,
			"event": map[string]any{
				"type": "message_start",
				"message": map[string]any{
					"usage": map[string]any{
						"input_tokens":                input,
						"output_tokens":               1,
						"cache_read_input_tokens":     cacheRead,
						"cache_creation_input_tokens": cacheWrite,
					},
				},
			},
		})
	}

	appendLog(fmt.Sprintf("SPAWN session=%s resumed=%v history=%d sys=%q effort=%q mode=%q", sessionID, isResumed, historyCnt, sysPrompt, effort, permMode))
	if envDump := os.Getenv("MOCK_CLAUDE_ENV_DUMP"); envDump != "" {
		_ = os.WriteFile(envDump, []byte(strings.Join(os.Environ(), "\n")+"\n"), 0o600)
	}

	if scenario == "fail_exit" {
		_, _ = fmt.Fprintln(os.Stderr, "mock stderr: authentication expired")
		os.Exit(2)
	}

	if slices.Contains(args, "/usage") {
		emit(map[string]any{
			"type":       "system",
			"subtype":    "init",
			"session_id": sessionID,
			"model":      model,
		})
		switch scenario {
		case "usage_limits":
			emit(map[string]any{
				"type":       "assistant",
				"session_id": sessionID,
				"message": map[string]any{
					"role":    "assistant",
					"model":   "<synthetic>",
					"content": []map[string]any{{"type": "text", "text": "usage ok"}},
				},
				"usage_report": map[string]any{
					"session": map[string]any{
						"total_cost_usd": 0,
					},
					"rate_limits": map[string]any{
						"limits": []map[string]any{
							{
								"kind":      "seven_day",
								"percent":   40.0,
								"resets_at": "2026-11-22T06:00:00Z",
								"is_active": true,
							},
							{
								"kind":      "five_hour",
								"percent":   25.0,
								"resets_at": "2026-11-17T18:00:00Z",
								"is_active": true,
							},
							{
								"kind":      "seven_day_opus",
								"percent":   70.0,
								"resets_at": "2026-11-22T06:00:00Z",
								"scope": map[string]any{
									"model": map[string]any{"display_name": "Opus"},
								},
								"is_active": true,
							},
						},
						"extra_usage": map[string]any{
							"is_enabled":    true,
							"monthly_limit": 60000,
							"used_credits":  18520,
							"utilization":   30.866666666666664,
							"currency":      "USD",
						},
					},
				},
			})
		case "usage_extra_only":
			emit(map[string]any{
				"type":       "assistant",
				"session_id": sessionID,
				"message": map[string]any{
					"role":    "assistant",
					"model":   "<synthetic>",
					"content": []map[string]any{{"type": "text", "text": "usage ok"}},
				},
				"usage_report": map[string]any{
					"rate_limits": map[string]any{
						"limits": []any{},
						"extra_usage": map[string]any{
							"is_enabled":    true,
							"monthly_limit": 60000,
							"used_credits":  18520,
							"utilization":   30.866666666666664,
							"currency":      "USD",
						},
					},
				},
			})
		default:
			emit(map[string]any{
				"type":       "assistant",
				"session_id": sessionID,
				"message": map[string]any{
					"role":    "assistant",
					"model":   "<synthetic>",
					"content": []map[string]any{{"type": "text", "text": "Total cost: $0.0000"}},
				},
			})
		}
		emit(map[string]any{
			"type":       "result",
			"subtype":    "success",
			"is_error":   false,
			"session_id": sessionID,
			"num_turns":  0,
		})
		return
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var advertisedTools []string
	var pendingToolIDs = make(map[string]string) // control_request_id -> toolName
	var deferredCall func()
	var slowCancelCh chan struct{}
	var slowCancelOnce sync.Once

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			continue
		}

		switch raw["type"] {
		case "control_request":
			reqID, _ := raw["request_id"].(string)
			reqObj, _ := raw["request"].(map[string]any)
			subtype, _ := reqObj["subtype"].(string)
			switch subtype {
			case "initialize":
				// Emit system init + control_response.
				emit(map[string]any{
					"type":       "system",
					"subtype":    "init",
					"session_id": sessionID,
					"model":      model,
				})
				respPayload := map[string]any{}
				if scenario == "live_models" {
					respPayload["models"] = []map[string]any{
						{
							"value":                 "fable",
							"resolvedModel":         "claude-fable-next",
							"displayName":           "Fable Next",
							"description":           "Experimental live model",
							"supportsEffort":        true,
							"supportedEffortLevels": []string{"low", "medium", "high", "xhigh", "max"},
						},
						{
							"value":                 "opus",
							"resolvedModel":         "claude-opus-5-5",
							"displayName":           "Opus Live",
							"description":           "Opus live override",
							"supportsEffort":        true,
							"supportedEffortLevels": []string{"low", "medium", "high", "max"},
						},
					}
				}
				emit(map[string]any{
					"type": "control_response",
					"response": map[string]any{
						"subtype":    "success",
						"request_id": reqID,
						"response":   respPayload,
					},
				})

				// If sdkMcpServers were registered, query tools/list just like real Claude CLI.
				if servers, ok := reqObj["sdkMcpServers"].([]any); ok && len(servers) > 0 {
					emit(map[string]any{
						"type":       "control_request",
						"request_id": "mcp_init_list",
						"request": map[string]any{
							"subtype":     "mcp_message",
							"server_name": servers[0],
							"message": map[string]any{
								"jsonrpc": "2.0",
								"id":      "list_1",
								"method":  "tools/list",
							},
						},
					})
				}

			case "set_model":
				nextModel, _ := reqObj["model"].(string)
				model = nextModel
				appendLog(fmt.Sprintf("CONTROL subtype=set_model model=%s", model))
				emit(map[string]any{
					"type": "control_response",
					"response": map[string]any{
						"subtype":    "success",
						"request_id": reqID,
						"response":   map[string]any{"model": model},
					},
				})

			case "set_permission_mode":
				nextMode, _ := reqObj["mode"].(string)
				permMode = nextMode
				appendLog(fmt.Sprintf("CONTROL subtype=set_permission_mode mode=%s", permMode))
				emit(map[string]any{
					"type": "control_response",
					"response": map[string]any{
						"subtype":    "success",
						"request_id": reqID,
						"response":   map[string]any{"mode": permMode},
					},
				})

			case "interrupt":
				appendLog("CONTROL subtype=interrupt")
				if slowCancelCh != nil {
					slowCancelOnce.Do(func() { close(slowCancelCh) })
				}
				emit(map[string]any{
					"type": "control_response",
					"response": map[string]any{
						"subtype":    "success",
						"request_id": reqID,
						"response":   map[string]any{"still_queued": []any{}},
					},
				})
			}

		case "control_response":
			respObj, _ := raw["response"].(map[string]any)
			reqID, _ := respObj["request_id"].(string)
			respBody, _ := respObj["response"].(map[string]any)
			mcpResp, _ := respBody["mcp_response"].(map[string]any)
			resultObj, _ := mcpResp["result"].(map[string]any)

			if reqID == "mcp_init_list" {
				if toolsList, ok := resultObj["tools"].([]any); ok {
					for _, t := range toolsList {
						if tm, ok := t.(map[string]any); ok {
							if n, ok := tm["name"].(string); ok {
								advertisedTools = append(advertisedTools, n)
							}
						}
					}
				}
				continue
			}

			if toolName, ok := pendingToolIDs[reqID]; ok {
				delete(pendingToolIDs, reqID)
				if deferredCall != nil {
					next := deferredCall
					deferredCall = nil
					next()
				}
				var toolText string
				if contentArr, ok := resultObj["content"].([]any); ok && len(contentArr) > 0 {
					if first, ok := contentArr[0].(map[string]any); ok {
						toolText, _ = first["text"].(string)
					}
				}
				appendLog(fmt.Sprintf("MCP_RESP session=%s tool=%s text=%q", sessionID, toolName, toolText))
				appendTranscript(map[string]any{"type": "tool_result", "tool": toolName, "text": toolText})

				if len(pendingToolIDs) == 0 {
					reply := fmt.Sprintf("Done after tool (%s): %s", toolName, toolText)
					emitMessageStart("", 6, 1100, 30)
					emitMessageStart("toolu_subagent", 900, 500000, 0)
					emit(map[string]any{
						"type":       "stream_event",
						"session_id": sessionID,
						"event": map[string]any{
							"type":  "content_block_delta",
							"index": 0,
							"delta": map[string]any{"type": "text_delta", "text": reply},
						},
					})
					appendTranscript(map[string]any{"type": "assistant", "text": reply})
					emit(map[string]any{
						"type":        "result",
						"subtype":     "success",
						"is_error":    false,
						"session_id":  sessionID,
						"duration_ms": 42,
						"usage": map[string]any{
							"input_tokens":                10,
							"output_tokens":               20,
							"cache_read_input_tokens":     2100,
							"cache_creation_input_tokens": 50,
						},
					})
				}
			}

		case "user":
			msgObj, _ := raw["message"].(map[string]any)
			prompt, _ := msgObj["content"].(string)
			appendLog(fmt.Sprintf("USER session=%s prompt=%q tools=%v", sessionID, prompt, advertisedTools))
			appendTranscript(map[string]any{"type": "user", "text": prompt})

			if scenario == "error_result" {
				emit(map[string]any{
					"type":       "result",
					"subtype":    "error_during_execution",
					"is_error":   true,
					"session_id": sessionID,
					"errors":     []string{"simulated execution failure"},
				})
				continue
			}

			if strings.Contains(prompt, "SLOW_TURN") {
				slowCancelCh = make(chan struct{})
				slowCancelOnce = sync.Once{}
				cancelCh := slowCancelCh
				go func() {
					emit(map[string]any{
						"type":       "stream_event",
						"session_id": sessionID,
						"event": map[string]any{
							"type":  "content_block_delta",
							"index": 0,
							"delta": map[string]any{"type": "text_delta", "text": "slow_start "},
						},
					})
					select {
					case <-cancelCh:
						return
					case <-time.After(3 * time.Second):
						emit(map[string]any{
							"type":       "result",
							"subtype":    "success",
							"is_error":   false,
							"session_id": sessionID,
							"result":     "slow_done",
						})
					}
				}()
				continue
			}

			if strings.Contains(prompt, "USE_PARALLEL_TOOLS") || strings.Contains(prompt, "USE_SEQUENTIAL_TOOLS") ||
				strings.Contains(prompt, "USE_LATE_PARALLEL_TOOLS") {
				sequential := strings.Contains(prompt, "USE_SEQUENTIAL_TOOLS")
				late := strings.Contains(prompt, "USE_LATE_PARALLEL_TOOLS")
				// Real claude links tools/call to its tool_use via _meta; the
				// plain parallel scenario omits it to cover name matching.
				callParams := func(id string, args map[string]any) map[string]any {
					params := map[string]any{"name": "add", "arguments": args}
					if sequential || late {
						params["_meta"] = map[string]any{"claudecode/toolUseId": id}
					}
					return params
				}
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 0,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_p1",
							"name": "mcp__loom__add",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"a":2,"b":3}`},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 1,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_p2",
							"name": "mcp__loom__add",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 1,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"a":10,"b":5}`},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "message_delta",
						"delta": map[string]any{"stop_reason": "tool_use"},
					},
				})
				pendingToolIDs["mcp_call_1"] = "add"
				pendingToolIDs["mcp_call_2"] = "add"
				emit(map[string]any{
					"type":       "control_request",
					"request_id": "mcp_call_1",
					"request": map[string]any{
						"subtype":     "mcp_message",
						"server_name": "loom",
						"message": map[string]any{
							"jsonrpc": "2.0",
							"id":      1,
							"method":  "tools/call",
							"params":  callParams("toolu_p1", map[string]any{"a": 2, "b": 3}),
						},
					},
				})
				emitSecond := func() {
					emit(map[string]any{
						"type":       "control_request",
						"request_id": "mcp_call_2",
						"request": map[string]any{
							"subtype":     "mcp_message",
							"server_name": "loom",
							"message": map[string]any{
								"jsonrpc": "2.0",
								"id":      2,
								"method":  "tools/call",
								"params":  callParams("toolu_p2", map[string]any{"a": 10, "b": 5}),
							},
						},
					})
				}
				switch {
				case sequential:
					deferredCall = emitSecond
				case late:
					// A concurrent call that arrives well after the turn parked.
					go func() {
						time.Sleep(500 * time.Millisecond)
						emitSecond()
					}()
				default:
					emitSecond()
				}
				continue
			}

			if strings.Contains(prompt, "RESTART_ABORTED_TOOL_SHIFTED_INDEX") {
				// Attempt 1: streams text, a completed tool call at index 1, and a
				// truncated tool call at index 6, then aborts before message_delta.
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":    "message_start",
						"message": map[string]any{"id": "msg_aborted_1"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "text_delta", "text": "aborted draft "},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 1,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_old_1",
							"name": "mcp__loom__echo_tool",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 1,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"msg":"stale"}`},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_stop",
						"index": 1,
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 6,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_old_6",
							"name": "mcp__loom__echo_tool",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 6,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"msg":"half written`},
					},
				})
				// Attempt 2: restarts with fewer blocks (never touches index 6).
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":    "message_start",
						"message": map[string]any{"id": "msg_retried_1"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "text_delta", "text": "clean retry"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 2,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_new_2",
							"name": "mcp__loom__echo_tool",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 2,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"msg":"ok"}`},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_stop",
						"index": 2,
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "message_delta",
						"delta": map[string]any{"stop_reason": "tool_use"},
					},
				})
				continue
			}

			if strings.Contains(prompt, "RESTART_ABORTED_TO_TEXT_ONLY") {
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":    "message_start",
						"message": map[string]any{"id": "msg_aborted_2"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "text_delta", "text": "stale text "},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 2,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_orphan_2",
							"name": "mcp__loom__echo_tool",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 2,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"msg":"truncated`},
					},
				})
				// Attempt 2 finishes cleanly with text only.
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":    "message_start",
						"message": map[string]any{"id": "msg_final_text"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "text_delta", "text": "recovered answer"},
					},
				})
				emit(map[string]any{
					"type":       "result",
					"subtype":    "success",
					"is_error":   false,
					"session_id": sessionID,
				})
				continue
			}

			if strings.Contains(prompt, "TRUNCATED_TOOL_AT_RESULT") {
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":    "message_start",
						"message": map[string]any{"id": "msg_trunc"},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 2,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_trunc_2",
							"name": "mcp__loom__bash",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 2,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"command":"git status --short","description":"List changed files`},
					},
				})
				emit(map[string]any{
					"type":       "result",
					"subtype":    "success",
					"is_error":   false,
					"session_id": sessionID,
				})
				continue
			}

			if strings.Contains(prompt, "USE_TOOL") {
				emitMessageStart("", 4, 1000, 20)
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_start",
						"index": 0,
						"content_block": map[string]any{
							"type": "tool_use",
							"id":   "toolu_1",
							"name": "mcp__loom__echo_tool",
						},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": `{"msg":"ping"}`},
					},
				})
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "message_delta",
						"delta": map[string]any{"stop_reason": "tool_use"},
					},
				})
				pendingToolIDs["mcp_call_1"] = "echo_tool"
				emit(map[string]any{
					"type":       "control_request",
					"request_id": "mcp_call_1",
					"request": map[string]any{
						"subtype":     "mcp_message",
						"server_name": "loom",
						"message": map[string]any{
							"jsonrpc": "2.0",
							"id":      1,
							"method":  "tools/call",
							"params":  map[string]any{"name": "echo_tool", "arguments": map[string]any{"msg": "ping"}},
						},
					},
				})
				continue
			}

			if strings.HasPrefix(prompt, "/compact") {
				emit(map[string]any{
					"type":       "system",
					"subtype":    "status",
					"status":     "compacting",
					"session_id": sessionID,
				})
				emit(map[string]any{
					"type":       "system",
					"subtype":    "compact_boundary",
					"session_id": sessionID,
					"compactMetadata": map[string]any{
						"trigger":   "manual",
						"preTokens": 42000,
					},
				})
				summary := "compacted_summary(" + prompt + ")"
				emit(map[string]any{
					"type":       "stream_event",
					"session_id": sessionID,
					"event": map[string]any{
						"type":  "content_block_delta",
						"index": 0,
						"delta": map[string]any{"type": "text_delta", "text": summary},
					},
				})
				appendTranscript(map[string]any{"type": "compact_summary", "text": summary})
				emit(map[string]any{
					"type":       "result",
					"subtype":    "success",
					"is_error":   false,
					"session_id": sessionID,
					"usage": map[string]any{
						"input_tokens":                15,
						"output_tokens":               10,
						"cache_read_input_tokens":     0,
						"cache_creation_input_tokens": 300,
					},
				})
				continue
			}

			if strings.Contains(prompt, "AUTO_COMPACT") {
				emit(map[string]any{
					"type":       "system",
					"subtype":    "status",
					"status":     "compacting",
					"session_id": sessionID,
				})
				emit(map[string]any{
					"type":       "system",
					"subtype":    "compact_boundary",
					"session_id": sessionID,
					"compact_metadata": map[string]any{
						"trigger":    "auto",
						"pre_tokens": 155000,
					},
				})
			}

			// Normal text + thinking turn.
			emit(map[string]any{
				"type":       "stream_event",
				"session_id": sessionID,
				"event": map[string]any{
					"type":  "content_block_delta",
					"index": 0,
					"delta": map[string]any{"type": "thinking_delta", "thinking": "pondering..."},
				},
			})
			reply := fmt.Sprintf("reply(history=%d,resumed=%v): %s", historyCnt, isResumed, prompt)
			emit(map[string]any{
				"type":       "stream_event",
				"session_id": sessionID,
				"event": map[string]any{
					"type":  "content_block_delta",
					"index": 1,
					"delta": map[string]any{"type": "text_delta", "text": reply},
				},
			})
			appendTranscript(map[string]any{"type": "assistant", "text": reply})
			historyCnt += 2

			emit(map[string]any{
				"type":        "result",
				"subtype":     "success",
				"is_error":    false,
				"session_id":  sessionID,
				"duration_ms": 25,
				"usage": map[string]any{
					"input_tokens":                50,
					"output_tokens":               15,
					"cache_read_input_tokens":     100,
					"cache_creation_input_tokens": 25,
				},
			})

			if strings.Contains(prompt, "IDLE_COMPACT_AFTER") {
				go func(sid string) {
					time.Sleep(25 * time.Millisecond)
					emit(map[string]any{
						"type":       "system",
						"subtype":    "status",
						"status":     "compacting",
						"session_id": sid,
					})
					emit(map[string]any{
						"type":       "assistant",
						"session_id": sid,
						"message": map[string]any{
							"role": "assistant",
							"content": []map[string]any{
								{"type": "text", "text": "Summary of turn 1"},
							},
						},
					})
					emit(map[string]any{
						"type":       "system",
						"subtype":    "compact_boundary",
						"session_id": sid,
						"compactMetadata": map[string]any{
							"trigger":   "auto",
							"preTokens": 160000,
						},
					})
				}(sessionID)
			}
		}
	}
}

func newMockProvider(t *testing.T, extraEnv ...string) (*Provider, string) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	logFile := filepath.Join(t.TempDir(), "mock_cli.log")
	env := append(os.Environ(),
		mockCLIEnv+"=1",
		"MOCK_CLAUDE_LOG="+logFile,
	)
	env = append(env, extraEnv...)

	p, err := NewDefaultProvider(
		WithRuntime(SpawnedStdio{
			Path: exe,
			Env:  env,
		}),
		WithProxy(ProxyOptions{
			IdleTTL:         30 * time.Second,
			ShutdownTimeout: time.Second,
		}),
	)
	if err != nil {
		t.Fatalf("NewDefaultProvider: %v", err)
	}
	t.Cleanup(func() { _ = p.Close() })
	return p, logFile
}

func readLogLines(t *testing.T, logFile string) []string {
	t.Helper()
	data, err := os.ReadFile(logFile)
	if err != nil {
		return nil
	}
	raw := strings.Split(strings.TrimSpace(string(data)), "\n")
	var out []string
	for _, l := range raw {
		if strings.TrimSpace(l) != "" {
			out = append(out, l)
		}
	}
	return out
}

func countPrefix(lines []string, prefix string) int {
	n := 0
	for _, l := range lines {
		if strings.HasPrefix(l, prefix) {
			n++
		}
	}
	return n
}

type testStreamWriter struct {
	mu     sync.Mutex
	routes []string
	events []stream.Event
}

func (w *testStreamWriter) Write(_ context.Context, data any) error {
	if ev, ok := data.(stream.Event); ok {
		w.mu.Lock()
		w.events = append(w.events, ev)
		if ev.Name == "on_llm_request" {
			if m, ok := ev.Data.(map[string]any); ok {
				if r, ok := m["route"].(string); ok {
					w.routes = append(w.routes, r)
				}
			}
		}
		w.mu.Unlock()
	}
	return nil
}

func TestProviderStreamingThinkingAndMetrics(t *testing.T) {
	p, logFile := newMockProvider(t)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	msgs := message.MessageList{
		&message.System{Content: message.Content{&message.TextBlock{Text: "Sys"}}},
		&message.User{Content: message.Content{&message.TextBlock{Text: "Hello"}}},
	}
	resp1, err := model.Invoke(ctx, msgs)
	if err != nil {
		t.Fatalf("Invoke 1: %v", err)
	}
	if resp1.Content.Thought() != "pondering..." {
		t.Fatalf("thinking = %q, want pondering...", resp1.Content.Thought())
	}
	if !strings.Contains(resp1.Content.Text(), "reply(history=0,resumed=false): Hello") {
		t.Fatalf("unexpected text: %q", resp1.Content.Text())
	}
	if resp1.Metrics == nil || resp1.Metrics.Tokens.Input != 175 || resp1.Metrics.Tokens.CacheRead != 100 {
		t.Fatalf("unexpected metrics: %+v", resp1.Metrics)
	}

	// Second turn should reuse warm subprocess (Path A: warm_user) without spawning again.
	msgs = append(msgs, resp1, &message.User{Content: message.Content{&message.TextBlock{Text: "Followup"}}})
	resp2, err := model.Invoke(ctx, msgs)
	if err != nil {
		t.Fatalf("Invoke 2: %v", err)
	}
	if !strings.Contains(resp2.Content.Text(), "Followup") {
		t.Fatalf("unexpected resp2 text: %q", resp2.Content.Text())
	}

	if len(sw.routes) != 2 || sw.routes[0] != "fresh" || sw.routes[1] != "warm_user" {
		t.Fatalf("routes = %v, want [fresh warm_user]", sw.routes)
	}
	lines := readLogLines(t, logFile)
	if spawns := countPrefix(lines, "SPAWN "); spawns != 1 {
		t.Fatalf("expected 1 SPAWN across warm multi-turn, got %d (%v)", spawns, lines)
	}
}

type testAgentState struct {
	Messages message.MessageList
}

func (s testAgentState) Copy() testAgentState {
	return testAgentState{Messages: slices.Clone(s.Messages)}
}

func TestProviderGraphAgentToolLoopAndParallelTools(t *testing.T) {
	p, logFile := newMockProvider(t)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	echoTool, err := tool.New(
		"echo_tool",
		"Echo",
		"Echoes a message",
		func(_ context.Context, in struct {
			Msg string `json:"msg"`
		}) (string, error) {
			return "echo:" + in.Msg, nil
		},
	)
	if err != nil {
		t.Fatalf("tool.New: %v", err)
	}
	addTool, err := tool.New(
		"add",
		"Add",
		"Adds two integers",
		func(_ context.Context, in struct {
			A int `json:"a"`
			B int `json:"b"`
		}) (string, error) {
			return fmt.Sprintf("%d", in.A+in.B), nil
		},
	)
	if err != nil {
		t.Fatalf("tool.New add: %v", err)
	}

	container := tool.NewContainer(echoTool, addTool)
	model = model.BindTools(echoTool, addTool)

	runGraph := func(prompt string) testAgentState {
		b := graph.New[testAgentState]()
		b.AddNode("Agent", graph.NodeFunc(func(ctx context.Context, st testAgentState) (graph.Command[testAgentState], error) {
			resp, err := model.Invoke(ctx, st.Messages)
			if err != nil {
				return nil, err
			}
			return graph.Update[testAgentState](func(s testAgentState) testAgentState {
				s.Messages = append(s.Messages, resp)
				return s
			}), nil
		}))
		b.AddNode("Tools", graph.NodeFunc(func(ctx context.Context, st testAgentState) (graph.Command[testAgentState], error) {
			last := st.Messages[len(st.Messages)-1]
			var results []message.Message
			for _, tc := range last.(*message.Assistant).ToolCalls() {
				res, err := container.Call(ctx, tc)
				if err != nil {
					t.Fatalf("container.Call(%s): %v", tc.Name, err)
				}
				results = append(results, res)
			}
			if strings.Contains(st.Messages[0].GetContent().Text(), "USE_LATE_PARALLEL_TOOLS") {
				// Results out of call order must still route by tool_use ID.
				slices.Reverse(results)
			}
			return graph.Update[testAgentState](func(s testAgentState) testAgentState {
				s.Messages = append(s.Messages, results...)
				return s
			}), nil
		}))
		b.AddEdge(graph.START, "Agent")
		b.AddRouteEdge("Agent", func(s testAgentState) (string, error) {
			last := s.Messages[len(s.Messages)-1]
			if len(last.(*message.Assistant).ToolCalls()) > 0 {
				return "Tools", nil
			}
			return graph.END, nil
		}, map[string]string{"Tools": "Tools", graph.END: graph.END})
		b.AddEdge("Tools", "Agent")

		g, err := b.Build()
		if err != nil {
			t.Fatalf("Build graph: %v", err)
		}
		snap, err := g.Execute(context.Background(), graph.Update[testAgentState](func(s testAgentState) testAgentState {
			s.Messages = append(s.Messages, &message.User{Content: message.Content{&message.TextBlock{Text: prompt}}})
			return s
		}), nil)
		if err != nil {
			t.Fatalf("g.Execute: %v", err)
		}
		return snap.State
	}

	// Single tool call loop.
	st1 := runGraph("please USE_TOOL")
	final1 := st1.Messages[len(st1.Messages)-1].GetContent().Text()
	if !strings.Contains(final1, "echo:ping") {
		t.Fatalf("expected tool result in final answer, got %q", final1)
	}

	// Result usage sums every request of the CLI query; prompt counters must
	// come from the final main-thread request so context is not overstated.
	m1 := st1.Messages[len(st1.Messages)-1].(*message.Assistant).Metrics
	if m1 == nil ||
		m1.Tokens.Input != 6+1100+30 ||
		m1.Tokens.CacheRead != 1100 ||
		m1.Tokens.CacheWrite != 30 ||
		m1.Tokens.Output != 20 ||
		m1.TotalTokens != 6+1100+30+20 {
		t.Fatalf("tool loop metrics = %+v, want latest prompt with cumulative output", m1)
	}

	// Parallel tool calls in a single turn.
	st2 := runGraph("please USE_PARALLEL_TOOLS")
	final2 := st2.Messages[len(st2.Messages)-1].GetContent().Text()
	if !strings.Contains(final2, "Done after tool") {
		t.Fatalf("expected parallel tool completion, got %q", final2)
	}

	// Sequential tool calls: claude only sends tools/call #2 after it
	// receives the response to #1.
	st3 := runGraph("please USE_SEQUENTIAL_TOOLS")
	final3 := st3.Messages[len(st3.Messages)-1].GetContent().Text()
	if !strings.Contains(final3, "Done after tool") {
		t.Fatalf("expected sequential tool completion, got %q", final3)
	}

	// Late concurrent tool call: tools/call #2 arrives long after the turn
	// parked and must still be answered with its own result.
	st4 := runGraph("please USE_LATE_PARALLEL_TOOLS")
	final4 := st4.Messages[len(st4.Messages)-1].GetContent().Text()
	if !strings.Contains(final4, "Done after tool") {
		t.Fatalf("expected late parallel tool completion, got %q", final4)
	}

	lines := readLogLines(t, logFile)
	// Exactly 4 SPAWNs total (1 per independent graph run), proving parked tool turns did not respawn.
	if spawns := countPrefix(lines, "SPAWN "); spawns != 4 {
		t.Fatalf("expected 4 SPAWNs total across all tool loops, got %d (%v)", spawns, lines)
	}
	var addResults []string
	for _, l := range lines {
		if strings.HasPrefix(l, "MCP_RESP ") && strings.Contains(l, "tool=add") {
			addResults = append(addResults, l[strings.Index(l, "text="):])
		}
	}
	// Each add call must receive its own result: 2+3 then 10+5, per run.
	want := []string{`text="\"5\""`, `text="\"15\""`, `text="\"5\""`, `text="\"15\""`, `text="\"5\""`, `text="\"15\""`}
	if !slices.Equal(addResults, want) {
		t.Fatalf("add results routed wrong: got %v want %v (%v)", addResults, want, lines)
	}
	if mcpCount := countPrefix(lines, "MCP_RESP "); mcpCount != 7 {
		t.Fatalf("expected 7 MCP_RESP entries (1 single + 2 parallel + 2 sequential + 2 late), got %d (%v)", mcpCount, lines)
	}
}

func TestProviderSnapshotForkOnBranchAndCompactionFallback(t *testing.T) {
	p, logFile := newMockProvider(t)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	// Turn 1 (fresh).
	baseMsgs := message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "Turn1"}}},
	}
	a1, err := model.Invoke(ctx, baseMsgs)
	if err != nil {
		t.Fatalf("Turn 1: %v", err)
	}

	// Branch A consumes live tip (warm_user).
	branchA := append(slices.Clone(baseMsgs), a1, &message.User{Content: message.Content{&message.TextBlock{Text: "BranchA"}}})
	a2A, err := model.Invoke(ctx, branchA)
	if err != nil {
		t.Fatalf("Branch A: %v", err)
	}
	if !strings.Contains(a2A.Content.Text(), "BranchA") {
		t.Fatalf("unexpected BranchA reply: %q", a2A.Content.Text())
	}

	// Branch B forks from a1 (Path B: snapshot_fork) because Branch A already advanced the live session.
	branchB := append(slices.Clone(baseMsgs), a1, &message.User{Content: message.Content{&message.TextBlock{Text: "BranchB"}}})
	a2B, err := model.Invoke(ctx, branchB)
	if err != nil {
		t.Fatalf("Branch B: %v", err)
	}
	// Verify snapshot_fork loaded the 2-line pre-BranchA transcript and used --resume!
	if !strings.Contains(a2B.Content.Text(), "history=2,resumed=true") {
		t.Fatalf("expected resumed snapshot history=2 on BranchB, got %q", a2B.Content.Text())
	}

	// Compaction: mutate earlier message before a2B -> prefixDigest misses -> Path C fresh session.
	compacted := message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "COMPACTED_SUMMARY"}}},
		a2B,
		&message.User{Content: message.Content{&message.TextBlock{Text: "AfterCompact"}}},
	}
	a3, err := model.Invoke(ctx, compacted)
	if err != nil {
		t.Fatalf("AfterCompact: %v", err)
	}
	if !strings.Contains(a3.Content.Text(), "resumed=false") || !strings.Contains(a3.Content.Text(), "COMPACTED_SUMMARY") {
		t.Fatalf("expected fresh session with compacted history, got %q", a3.Content.Text())
	}

	wantRoutes := []string{"fresh", "warm_user", "snapshot_fork", "fresh"}
	if fmt.Sprint(sw.routes) != fmt.Sprint(wantRoutes) {
		t.Fatalf("routes = %v, want %v (logs=%v)", sw.routes, wantRoutes, readLogLines(t, logFile))
	}
}

func TestProviderIsolatedConfigDirAuthSyncAndClose(t *testing.T) {
	srcAuth := t.TempDir()
	if err := os.WriteFile(filepath.Join(srcAuth, ".credentials.json"), []byte(`{"token":"test"}`), 0o600); err != nil {
		t.Fatalf("write creds: %v", err)
	}

	// Temporarily clear env auth vars so syncAuthCredentials runs.
	t.Setenv("CLAUDE_CODE_OAUTH_TOKEN", "")
	t.Setenv("ANTHROPIC_API_KEY", "")

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}

	p, err := NewDefaultProvider(
		WithRuntime(SpawnedStdio{
			Path:          exe,
			SourceAuthDir: srcAuth,
			Env:           append(os.Environ(), mockCLIEnv+"=1"),
		}),
	)
	if err != nil {
		t.Fatalf("NewDefaultProvider: %v", err)
	}

	isolatedDir := p.proxy.configDir
	if _, err := os.Stat(filepath.Join(isolatedDir, ".credentials.json")); err != nil {
		t.Fatalf("expected synced .credentials.json in isolated dir: %v", err)
	}

	model, _ := llm.NewModel(p, "sonnet", nil)
	if _, err := model.Invoke(context.Background(), message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "hi"}}},
	}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	// SourceAuthDir must NOT have any project transcripts written into it.
	if _, err := os.Stat(filepath.Join(srcAuth, "projects")); !os.IsNotExist(err) {
		t.Fatalf("expected no projects dir in SourceAuthDir, err=%v", err)
	}

	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := os.Stat(isolatedDir); !os.IsNotExist(err) {
		t.Fatalf("expected owned isolated ConfigDir to be removed on Close, err=%v", err)
	}
}

func TestProviderErrorsAndProfiles(t *testing.T) {
	// Error result from CLI.
	pErr, _ := newMockProvider(t, "MOCK_CLAUDE_SCENARIO=error_result")
	mErr, _ := llm.NewModel(pErr, "sonnet", nil)
	if _, err := mErr.Invoke(context.Background(), message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "boom"}}},
	}); err == nil || !strings.Contains(err.Error(), "simulated execution failure") {
		t.Fatalf("expected simulated execution failure error, got %v", err)
	}

	// Non-zero exit with stderr surfaced.
	pExit, _ := newMockProvider(t, "MOCK_CLAUDE_SCENARIO=fail_exit")
	mExit, _ := llm.NewModel(pExit, "sonnet", nil)
	if _, err := mExit.Invoke(context.Background(), message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "boom"}}},
	}); err == nil || !strings.Contains(err.Error(), "authentication expired") {
		t.Fatalf("expected stderr in error, got %v", err)
	}

	// Dynamic-only discovery: fail_exit CLI has no discovered profiles unless explicitly overridden.
	if profs := pExit.ListProfiles(); len(profs) != 0 {
		t.Fatalf("expected empty ListProfiles when CLI unavailable, got %+v", profs)
	}
	if _, ok := pExit.GetProfile("sonnet"); ok {
		t.Fatal("expected GetProfile('sonnet') to return false before CLI discovery")
	}
	if _, err := pExit.ListModels(context.Background()); err == nil {
		t.Fatal("expected ListModels to fail when CLI exits non-zero")
	}
	pExit.OverrideProfile("custom-claude", profile.Profile{
		ID:   "custom-claude",
		Name: "Custom Claude",
	})
	if got, err := pExit.GetModel(context.Background(), "custom-claude"); err != nil || got.Name != "Custom Claude" {
		t.Fatalf("GetModel override = (%+v, %v)", got, err)
	}
	if profs := pExit.SearchProfiles("custom"); len(profs) != 1 || profs[0].ID != "custom-claude" {
		t.Fatalf("SearchProfiles('custom') = %+v", profs)
	}
}

func TestProviderNativeCompactionAndStreamEvents(t *testing.T) {
	p, logFile := newMockProvider(t)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	// 1. Mid-turn auto compaction emits stream events and metadata.
	msgs := message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "Please AUTO_COMPACT"}}},
	}
	a1, err := model.Invoke(ctx, msgs)
	if err != nil {
		t.Fatalf("Turn 1 (auto compact): %v", err)
	}
	if got, _ := a1.Metadata[CompactedKey].(bool); !got {
		t.Fatalf("expected %s=true in metadata, got %v", CompactedKey, a1.Metadata)
	}
	if got, _ := a1.Metadata[CompactTriggerKey].(string); got != "auto" {
		t.Fatalf("expected %s='auto', got %q", CompactTriggerKey, got)
	}
	if got, _ := a1.Metadata[CompactPreTokensKey].(int); got != 155000 {
		t.Fatalf("expected %s=155000, got %v", CompactPreTokensKey, a1.Metadata[CompactPreTokensKey])
	}

	// 2. Manual compact-before-prompt via Session extension on the warm session.
	msgs = append(msgs, a1, &message.User{Content: message.Content{&message.TextBlock{Text: "AfterManualCompact"}}})
	a2, err := model.Invoke(ctx, msgs, llm.WithExtensionOption(Session{
		Compact:             true,
		CompactInstructions: "keep architecture decisions",
	}))
	if err != nil {
		t.Fatalf("Turn 2 (manual compact + prompt): %v", err)
	}
	if !strings.Contains(a2.Content.Text(), "AfterManualCompact") {
		t.Fatalf("expected user prompt answer after compact, got %q", a2.Content.Text())
	}
	if got, _ := a2.Metadata[CompactedKey].(bool); !got {
		t.Fatalf("expected %s=true on Turn 2, got %v", CompactedKey, a2.Metadata)
	}
	if got, _ := a2.Metadata[CompactTriggerKey].(string); got != "manual" {
		t.Fatalf("expected %s='manual', got %q", CompactTriggerKey, got)
	}

	// 3. Compact-only step (no new user delta) keeps TurnToken continuity on next turn.
	msgs = append(msgs, a2)
	a3, err := model.Invoke(ctx, msgs, llm.WithExtensionOption(Session{
		Compact: true,
	}))
	if err != nil {
		t.Fatalf("Turn 3 (compact only): %v", err)
	}
	if !strings.Contains(a3.Content.Text(), "compacted_summary(/compact)") {
		t.Fatalf("expected compact summary response, got %q", a3.Content.Text())
	}

	// 4. Subsequent normal turn still reuses the same warm session!
	msgs = append(msgs, a3, &message.User{Content: message.Content{&message.TextBlock{Text: "StillWarm"}}})
	a4, err := model.Invoke(ctx, msgs)
	if err != nil {
		t.Fatalf("Turn 4: %v", err)
	}
	if !strings.Contains(a4.Content.Text(), "StillWarm") {
		t.Fatalf("unexpected Turn 4 text: %q", a4.Content.Text())
	}

	wantRoutes := []string{"fresh", "warm_user", "warm_user", "warm_user"}
	if fmt.Sprint(sw.routes) != fmt.Sprint(wantRoutes) {
		t.Fatalf("routes = %v, want %v", sw.routes, wantRoutes)
	}

	lines := readLogLines(t, logFile)
	if spawns := countPrefix(lines, "SPAWN "); spawns != 1 {
		t.Fatalf("expected 1 SPAWN across all 4 turns + compactions, got %d (%v)", spawns, lines)
	}

	var compactingCount, compactedCount int
	for _, ev := range sw.events {
		switch ev.Name {
		case "on_llm_compacting":
			compactingCount++
		case "on_llm_compacted":
			compactedCount++
		}
	}
	if compactingCount != 3 || compactedCount != 3 {
		t.Fatalf("expected 3 on_llm_compacting and 3 on_llm_compacted events, got %d / %d", compactingCount, compactedCount)
	}
}

func newMockProviderWithConfig(t *testing.T, customize func(*Config, *SpawnedStdio)) (*Provider, string) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	logFile := filepath.Join(t.TempDir(), "mock_cli.log")
	rt := SpawnedStdio{
		Path: exe,
		Env: append(os.Environ(),
			mockCLIEnv+"=1",
			"MOCK_CLAUDE_LOG="+logFile,
		),
	}
	cfg := Config{
		Proxy: ProxyOptions{
			IdleTTL:         30 * time.Second,
			ShutdownTimeout: time.Second,
		},
	}
	if customize != nil {
		customize(&cfg, &rt)
	}
	cfg.Runtime = rt
	p, err := NewProvider(&cfg)
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	t.Cleanup(func() { _ = p.Close() })
	return p, logFile
}

func TestProviderIdleNotificationsAndOutOfSyncReconcile(t *testing.T) {
	idleCh := make(chan message.Message, 8)
	p, logFile := newMockProviderWithConfig(t, func(cfg *Config, _ *SpawnedStdio) {
		cfg.Session.SyncOnWrite = true
	})
	unsub := p.OnIdleMessage(func(msg message.Message) {
		idleCh <- msg
	})
	defer unsub()

	sw := &testStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	// Turn 1 runs and schedules idle background compaction 25ms later.
	msgs := message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "IDLE_COMPACT_AFTER"}}},
	}
	a1, err := model.Invoke(ctx, msgs)
	if err != nil {
		t.Fatalf("Turn 1: %v", err)
	}

	// Receive the two unsolicited idle messages (compacting + compacted).
	var gotIdle []message.Message
	deadline := time.After(2 * time.Second)
	for len(gotIdle) < 2 {
		select {
		case m := <-idleCh:
			gotIdle = append(gotIdle, m)
		case <-deadline:
			t.Fatalf("timed out waiting for idle messages; got %d", len(gotIdle))
		}
	}
	if gotIdle[0].Role() != message.RoleSystem {
		t.Fatalf("expected first idle message RoleSystem, got %s", gotIdle[0].Role())
	}
	ext0, ok := gotIdle[0].GetExtensions()[IdleEventExtensionID].(*IdleEventExtension)
	if !ok || ext0.Kind != "compacting" {
		t.Fatalf("expected compacting IdleEventExtension, got %+v", gotIdle[0].GetExtensions())
	}
	if gotIdle[1].Role() != message.RoleAssistant || gotIdle[1].GetContent().Text() != "Summary of turn 1" {
		t.Fatalf("unexpected second idle message: role=%s text=%q", gotIdle[1].Role(), gotIdle[1].GetContent().Text())
	}
	ext1, ok := gotIdle[1].GetExtensions()[IdleEventExtensionID].(*IdleEventExtension)
	if !ok || ext1.Kind != "compacted" || ext1.Trigger != "auto" || ext1.PreTokens != 160000 {
		t.Fatalf("unexpected compacted IdleEventExtension: %+v", gotIdle[1].GetExtensions())
	}

	// Turn 2 with stale uncompacted history -> must return *llm.OutOfSyncError before writing!
	u2 := &message.User{Content: message.Content{&message.TextBlock{Text: "NextAfterIdleCompact"}}}
	staleMsgs := append(slices.Clone(msgs), a1, u2)
	_, err = model.Invoke(ctx, staleMsgs)
	var syncErr *llm.OutOfSyncError
	if !errors.As(err, &syncErr) {
		t.Fatalf("expected *llm.OutOfSyncError, got %v", err)
	}
	if syncErr.Reason != "compacted" || len(syncErr.Messages) != 1 {
		t.Fatalf("unexpected OutOfSyncError: %+v", syncErr)
	}
	if syncErr.Messages[0].GetContent().Text() != "Summary of turn 1" {
		t.Fatalf("unexpected sync replacement text: %q", syncErr.Messages[0].GetContent().Text())
	}

	// Rearrange history using syncErr.Messages and resubmit -> succeeds on same warm CLI process!
	reconciled := append(slices.Clone(syncErr.Messages), u2)
	a2, err := model.Invoke(ctx, reconciled)
	if err != nil {
		t.Fatalf("Resubmit after reconcile: %v", err)
	}
	if !strings.Contains(a2.Content.Text(), "NextAfterIdleCompact") {
		t.Fatalf("unexpected a2 text: %q", a2.Content.Text())
	}
	if got, _ := a2.Metadata[CompactedKey].(bool); !got {
		t.Fatalf("expected %s=true on reconciled turn, got %v", CompactedKey, a2.Metadata)
	}

	// Turn 3 continues seamlessly on the same warm session.
	msgs3 := append(slices.Clone(reconciled), a2, &message.User{Content: message.Content{&message.TextBlock{Text: "Turn3"}}})
	a3, err := model.Invoke(ctx, msgs3)
	if err != nil {
		t.Fatalf("Turn 3: %v", err)
	}
	if !strings.Contains(a3.Content.Text(), "Turn3") {
		t.Fatalf("unexpected a3 text: %q", a3.Content.Text())
	}

	wantRoutes := []string{"fresh", "warm_user", "warm_user"}
	if fmt.Sprint(sw.routes) != fmt.Sprint(wantRoutes) {
		t.Fatalf("routes = %v, want %v", sw.routes, wantRoutes)
	}
	if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 1 {
		t.Fatalf("expected 1 SPAWN across idle reconcile + Turn 3, got %d", spawns)
	}
}

func TestProviderIdlePreAppliedBeforeWrite(t *testing.T) {
	idleCh := make(chan message.Message, 8)
	p, logFile := newMockProviderWithConfig(t, func(cfg *Config, _ *SpawnedStdio) {
		cfg.Session.SyncOnWrite = true
		cfg.Observability.OnIdleMessage = func(msg message.Message) {
			idleCh <- msg
		}
	})
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	if _, err := model.Invoke(context.Background(), message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "IDLE_COMPACT_AFTER"}}},
	}); err != nil {
		t.Fatalf("Turn 1: %v", err)
	}

	var compactedMsg message.Message
	deadline := time.After(2 * time.Second)
	for compactedMsg == nil {
		select {
		case m := <-idleCh:
			if m.Role() == message.RoleAssistant {
				compactedMsg = m
			}
		case <-deadline:
			t.Fatal("timed out waiting for idle compacted message")
		}
	}

	// Apply compactedMsg proactively before writing -> first invoke succeeds without OutOfSyncError!
	resp, err := model.Invoke(context.Background(), message.MessageList{
		compactedMsg,
		&message.User{Content: message.Content{&message.TextBlock{Text: "ProactiveWrite"}}},
	})
	if err != nil {
		t.Fatalf("Proactive write failed: %v", err)
	}
	if !strings.Contains(resp.Content.Text(), "ProactiveWrite") {
		t.Fatalf("unexpected response: %q", resp.Content.Text())
	}
	if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 1 {
		t.Fatalf("expected 1 SPAWN, got %d", spawns)
	}
}

func TestProviderSyncOnWritePrefixMismatch(t *testing.T) {
	p, _ := newMockProviderWithConfig(t, func(cfg *Config, _ *SpawnedStdio) {
		cfg.Session.SyncOnWrite = true
	})
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	a1, err := model.Invoke(context.Background(), message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "Original"}}},
	})
	if err != nil {
		t.Fatalf("Turn 1: %v", err)
	}

	// Mutate earlier user message without ForceFresh -> OutOfSyncError(prefix_mismatch).
	edited := message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "EditedOutOfBand"}}},
		a1,
		&message.User{Content: message.Content{&message.TextBlock{Text: "Next"}}},
	}
	_, err = model.Invoke(context.Background(), edited)
	var syncErr *llm.OutOfSyncError
	if !errors.As(err, &syncErr) || syncErr.Reason != "prefix_mismatch" {
		t.Fatalf("expected OutOfSyncError(prefix_mismatch), got %v", err)
	}

	// Explicit ForceFresh bypasses SyncOnWrite and opens Path C cleanly.
	a2, err := model.Invoke(context.Background(), edited, llm.WithExtensionOption(Session{ForceFresh: true}))
	if err != nil {
		t.Fatalf("ForceFresh invoke failed: %v", err)
	}
	if !strings.Contains(a2.Content.Text(), "EditedOutOfBand") {
		t.Fatalf("unexpected ForceFresh reply: %q", a2.Content.Text())
	}
}

func TestProviderQuotaProvider(t *testing.T) {
	ctx := context.Background()

	t.Run("limits and extra_usage", func(t *testing.T) {
		p, logFile := newMockProviderWithConfig(t, func(cfg *Config, rt *SpawnedStdio) {
			rt.Env = append(rt.Env, "MOCK_CLAUDE_SCENARIO=usage_limits")
			cfg.Proxy.QuotaCacheTTL = time.Minute
		})

		snap, err := p.GetQuotaSnapshot(ctx)
		if err != nil {
			t.Fatalf("GetQuotaSnapshot failed: %v", err)
		}
		if len(snap.Buckets) != 4 {
			t.Fatalf("expected 4 quota buckets, got %d (%+v)", len(snap.Buckets), snap.Buckets)
		}

		// Verify percent inversion (used -> remainingFraction), Windows, and ExtraUsage.
		if b := snap.Buckets["five_hour"]; b.Window != 5*time.Hour || b.RemainingFraction != 0.75 || b.ResetAt == nil {
			t.Fatalf("unexpected five_hour bucket: %+v", b)
		}
		if b := snap.Buckets["seven_day"]; b.Window != 7*24*time.Hour || b.RemainingFraction != 0.60 {
			t.Fatalf("unexpected seven_day bucket: %+v", b)
		}
		if b := snap.Buckets["extra_usage"]; b.Unit != llm.QuotaUnitCredits || b.Limit != 60000 || b.Used != 18520 || b.RemainingFraction < 0.69 || b.RemainingFraction > 0.70 {
			t.Fatalf("unexpected extra_usage bucket: %+v", b)
		}

		// Sonnet sees [five_hour, seven_day] (not seven_day_opus); bottleneck is seven_day (0.60).
		sonnetBuckets, ok, err := p.GetQuota(ctx, "sonnet")
		if err != nil || !ok || len(sonnetBuckets) != 2 {
			t.Fatalf("GetQuota(sonnet) = %+v, ok=%v, err=%v", sonnetBuckets, ok, err)
		}
		if sonnetBuckets[0].ID != "five_hour" || sonnetBuckets[1].ID != "seven_day" {
			t.Fatalf("expected [five_hour, seven_day] order, got %+v", sonnetBuckets)
		}
		if b, ok := sonnetBuckets.Bottleneck(); !ok || b.ID != "seven_day" {
			t.Fatalf("unexpected sonnet bottleneck: %+v", b)
		}

		// Opus sees five_hour + seven_day + seven_day_opus (0.30 remaining bottleneck).
		opusBuckets, ok, err := p.GetQuota(ctx, "opus")
		if err != nil || !ok || len(opusBuckets) != 3 {
			t.Fatalf("GetQuota(opus) = %+v, ok=%v, err=%v", opusBuckets, ok, err)
		}
		if b, ok := opusBuckets.Bottleneck(); !ok || b.ID != "seven_day_opus" || b.RemainingFraction < 0.29 || b.RemainingFraction > 0.31 {
			t.Fatalf("unexpected opus bottleneck: %+v", b)
		}

		// Cached second call should not respawn CLI.
		if _, err := p.GetQuotaSnapshot(ctx); err != nil {
			t.Fatalf("cached GetQuotaSnapshot failed: %v", err)
		}
		if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 1 {
			t.Fatalf("expected 1 cached SPAWN, got %d", spawns)
		}
	})

	t.Run("extra_usage only binds to models", func(t *testing.T) {
		p, logFile := newMockProviderWithConfig(t, func(cfg *Config, rt *SpawnedStdio) {
			rt.Env = append(rt.Env, "MOCK_CLAUDE_SCENARIO=usage_extra_only")
			cfg.Proxy.QuotaCacheTTL = -1
		})

		buckets, ok, err := p.GetQuota(ctx, "sonnet")
		if err != nil || !ok || len(buckets) != 1 || buckets[0].ID != "extra_usage" {
			t.Fatalf("GetQuota(sonnet) = %+v, ok=%v, err=%v", buckets, ok, err)
		}
		if _, err := p.GetQuotaSnapshot(ctx); err != nil {
			t.Fatalf("second uncached call failed: %v", err)
		}
		if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 2 {
			t.Fatalf("expected 2 uncached SPAWNs, got %d", spawns)
		}
	})

	t.Run("api key or unauthenticated empty report", func(t *testing.T) {
		p, _ := newMockProviderWithConfig(t, nil)
		snap, err := p.GetQuotaSnapshot(ctx)
		if err != nil {
			t.Fatalf("expected no error when usage_report is absent, got %v", err)
		}
		if len(snap.Buckets) != 0 {
			t.Fatalf("expected 0 buckets, got %+v", snap.Buckets)
		}
		if _, ok, err := p.GetQuota(ctx, "sonnet"); err != nil || ok {
			t.Fatalf("expected GetQuota ok=false, err=nil; got ok=%v err=%v", ok, err)
		}
	})
}

func TestProviderThinkingEffortAndLiveModels(t *testing.T) {
	p, logFile := newMockProviderWithConfig(t, func(_ *Config, rt *SpawnedStdio) {
		rt.Env = append(rt.Env, "MOCK_CLAUDE_SCENARIO=live_models")
	})
	ctx := context.Background()

	models, err := p.ListModels(ctx)
	if err != nil {
		t.Fatalf("ListModels failed: %v", err)
	}
	// live_models fixture returns ONLY fable->claude-fable-next and opus->claude-opus-5-5 (4 IDs).
	if len(models) != 4 {
		t.Fatalf("expected strictly 4 dynamically discovered models, got %d (%+v)", len(models), models)
	}

	// Non-advertised Anthropic catalog models must NOT leak into ListModels/GetProfile.
	if _, ok := p.GetProfile("claude-haiku-4-5"); ok {
		t.Fatal("unexpected unadvertised static catalog model claude-haiku-4-5")
	}
	if _, err := p.GetModel(ctx, "claude-haiku-4-5"); err == nil {
		t.Fatal("expected GetModel('claude-haiku-4-5') error when not advertised by CLI")
	}

	fable, err := p.GetModel(ctx, "claude-fable-next")
	if err != nil {
		t.Fatalf("GetModel(claude-fable-next) failed: %v", err)
	}
	if !fable.Capabilities.Reasoning || len(fable.Capabilities.ReasoningOptions) == 0 {
		t.Fatalf("expected effort ReasoningOptions on live fable model: %+v", fable.Capabilities)
	}
	if !slices.Contains(fable.Capabilities.ReasoningOptions[0].Values, "xhigh") {
		t.Fatalf("expected xhigh in live effort levels: %+v", fable.Capabilities.ReasoningOptions)
	}

	// Enriched from providers/anthropic catalog for resolvedModel=claude-opus-5-5.
	opus, err := p.GetModel(ctx, "opus")
	if err != nil || opus.Name != "Opus Live" {
		t.Fatalf("expected live alias update Opus Live, got %+v err=%v", opus, err)
	}
	if opus.Limits.Context == 0 || opus.Pricing.Input == 0 || opus.Capabilities.Temperature {
		t.Fatalf("expected Anthropic catalog limits/pricing enrichment & Temperature=false, got Limits=%+v Pricing=%+v Caps=%+v",
			opus.Limits, opus.Pricing, opus.Capabilities)
	}

	m, _ := llm.NewModel(p, "sonnet", nil)
	m = m.WithThinkingEffort("xhigh")
	if _, err := m.Invoke(ctx, message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "Think hard"}}},
	}); err != nil {
		t.Fatalf("Invoke with effort: %v", err)
	}

	logs := strings.Join(readLogLines(t, logFile), "\n")
	if !strings.Contains(logs, `effort="xhigh"`) {
		t.Fatalf("expected effort=\"xhigh\" in SPAWN logs:\n%s", logs)
	}
}

func TestProviderWarmModelAndPermissionSwitch(t *testing.T) {
	p, logFile := newMockProviderWithConfig(t, func(cfg *Config, _ *SpawnedStdio) {
		cfg.Session.SyncOnWrite = true
	})
	ctx := context.Background()

	mSonnet, _ := llm.NewModel(p, "sonnet", nil)
	a1, err := mSonnet.Invoke(ctx, message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "TurnOne"}}},
	})
	if err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}

	// Switch model AND permission mode on the exact same warm session cleanly.
	mOpus, _ := llm.NewModel(p, "opus", nil)
	a2, err := mOpus.Invoke(ctx, message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "TurnOne"}}},
		a1,
		&message.User{Content: message.Content{&message.TextBlock{Text: "TurnTwo"}}},
	}, llm.WithExtensionOption(Session{PermissionMode: "acceptEdits"}))
	if err != nil {
		t.Fatalf("Turn 2 warm switch failed: %v", err)
	}

	if a1.Metadata[SessionIDKey] != a2.Metadata[SessionIDKey] {
		t.Fatalf("expected same warm session_id across model/permission switch: %v vs %v",
			a1.Metadata[SessionIDKey], a2.Metadata[SessionIDKey])
	}

	lines := readLogLines(t, logFile)
	if spawns := countPrefix(lines, "SPAWN "); spawns != 1 {
		t.Fatalf("expected 1 SPAWN across warm switch, got %d:\n%v", spawns, lines)
	}
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "CONTROL subtype=set_model model=opus") {
		t.Fatalf("expected set_model control request in log:\n%s", joined)
	}
	if !strings.Contains(joined, "CONTROL subtype=set_permission_mode mode=acceptEdits") {
		t.Fatalf("expected set_permission_mode control request in log:\n%s", joined)
	}
}

func TestProviderGracefulInterruptOnCancel(t *testing.T) {
	p, logFile := newMockProvider(t)
	model, _ := llm.NewModel(p, "sonnet", nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	streamResp, err := p.Stream(ctx, &llm.Request{
		Model:    model.Name(),
		Messages: []message.Message{&message.User{Content: message.Content{&message.TextBlock{Text: "SLOW_TURN"}}}},
	})
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}

	var gotErr error
	for chunk, err := range streamResp {
		if err != nil {
			gotErr = err
			break
		}
		if len(chunk.Content) > 0 {
			cancel()
		}
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", gotErr)
	}

	joined := strings.Join(readLogLines(t, logFile), "\n")
	if !strings.Contains(joined, "CONTROL subtype=interrupt") {
		t.Fatalf("expected graceful CONTROL subtype=interrupt in log:\n%s", joined)
	}
}

func TestProviderModalityAndCapabilityValidation(t *testing.T) {
	t.Run("profile modality and capability rejections without spawning CLI", func(t *testing.T) {
		p, logFile := newMockProvider(t)
		p.OverrideProfile("text-only-no-tools", profile.Profile{
			ID: "text-only-no-tools",
			Capabilities: profile.Capabilities{
				Completion: true,
				ToolCall:   false,
			},
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})
		p.OverrideProfile("embed-only", profile.Profile{
			ID: "embed-only",
			Capabilities: profile.Capabilities{
				Completion: false,
				Embedding:  true,
			},
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText},
				Outputs: []profile.Modality{profile.ModalityEmbedding},
			},
		})

		ctx := context.Background()

		// ToolCall=false must fail with ErrUnsupportedCapability.
		_, err := p.Stream(ctx, &llm.Request{
			Model:    "text-only-no-tools",
			Messages: []message.Message{&message.User{Content: message.Content{&message.TextBlock{Text: "hi"}}}},
			Tools:    []tool.Definition{{Name: "echo"}},
		})
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability for ToolCall=false, got %v", err)
		}

		// Image on text-only profile must fail with ErrUnsupportedModality.
		_, err = p.Stream(ctx, &llm.Request{
			Model: "text-only-no-tools",
			Messages: []message.Message{
				&message.User{Content: message.Content{
					&message.TextBlock{Text: "describe"},
					&message.ImageBlock{Data: []byte{1, 2, 3}, MIMEType: "image/png"},
				}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for image on text-only profile, got %v", err)
		}

		// Embedding-only profile must fail completion check with ErrUnsupportedCapability.
		_, err = p.Stream(ctx, &llm.Request{
			Model:    "embed-only",
			Messages: []message.Message{&message.User{Content: message.Content{&message.TextBlock{Text: "hi"}}}},
		})
		if !errors.Is(err, profile.ErrUnsupportedCapability) {
			t.Fatalf("expected ErrUnsupportedCapability for Completion=false, got %v", err)
		}

		if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 0 {
			t.Fatalf("expected 0 CLI spawns when rejected by profile validation, got %d", spawns)
		}
	})

	t.Run("wire-level rejection even when profile allows image/pdf or model is unknown", func(t *testing.T) {
		p, logFile := newMockProvider(t)
		p.OverrideProfile("rich-profile", profile.Profile{
			ID: "rich-profile",
			Capabilities: profile.Capabilities{
				Completion: true,
				ToolCall:   true,
			},
			Modalities: profile.Modalities{
				Inputs:  []profile.Modality{profile.ModalityText, profile.ModalityImage, profile.ModalityPDF},
				Outputs: []profile.Modality{profile.ModalityText},
			},
		})

		ctx := context.Background()
		cases := []struct {
			name  string
			model string
			msgs  []message.Message
			want  profile.Modality
		}{
			{
				name:  "system image on unknown model",
				model: "unlisted-model",
				msgs: []message.Message{
					&message.System{Content: message.Content{&message.ImageBlock{URL: "https://example.com/a.png"}}},
					&message.User{Content: message.Content{&message.TextBlock{Text: "hi"}}},
				},
				want: profile.ModalityImage,
			},
			{
				name:  "user image on rich profile",
				model: "rich-profile",
				msgs: []message.Message{
					&message.User{Content: message.Content{&message.ImageBlock{URL: "https://example.com/a.png"}}},
				},
				want: profile.ModalityImage,
			},
			{
				name:  "user document on rich profile",
				model: "rich-profile",
				msgs: []message.Message{
					&message.User{Content: message.Content{&message.DocumentBlock{Data: []byte("hello"), MIMEType: "text/plain"}}},
				},
				want: profile.ModalityPDF,
			},
			{
				name:  "user audio on unknown model",
				model: "unlisted-model",
				msgs: []message.Message{
					&message.User{Content: message.Content{&message.AudioBlock{Data: []byte("mp3"), MIMEType: "audio/mp3"}}},
				},
				want: profile.ModalityAudio,
			},
			{
				name:  "assistant video on unknown model",
				model: "unlisted-model",
				msgs: []message.Message{
					&message.User{Content: message.Content{&message.TextBlock{Text: "hi"}}},
					&message.Assistant{Content: message.Content{&message.VideoBlock{URL: "https://example.com/v.mp4"}}},
					&message.User{Content: message.Content{&message.TextBlock{Text: "next"}}},
				},
				want: profile.ModalityVideo,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := p.Stream(ctx, &llm.Request{
					Model:    tc.model,
					Messages: tc.msgs,
				})
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality, got %v", err)
				}
				var modErr *profile.UnsupportedModalityError
				if !errors.As(err, &modErr) || modErr.Modality != tc.want {
					t.Fatalf("expected modality %s, got %+v (err=%v)", tc.want, modErr, err)
				}
			})
		}

		if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 0 {
			t.Fatalf("expected 0 CLI spawns on wire-level modality rejections, got %d", spawns)
		}
	})

	t.Run("parked tool result with media block fails cleanly without killing session", func(t *testing.T) {
		p, logFile := newMockProvider(t)
		m, err := llm.NewModel(p, "unlisted-model", nil)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		echoTool, err := tool.New(
			"echo_tool",
			"Echo",
			"Echoes a message",
			func(_ context.Context, in struct {
				Msg string `json:"msg"`
			}) (string, error) {
				return "echo:" + in.Msg, nil
			},
		)
		if err != nil {
			t.Fatalf("tool.New: %v", err)
		}
		m = m.BindTools(echoTool)

		ctx := context.Background()
		u1 := &message.User{Content: message.Content{&message.TextBlock{Text: "please USE_TOOL"}}}
		a1, err := m.Invoke(ctx, message.MessageList{u1})
		if err != nil {
			t.Fatalf("Invoke tool call: %v", err)
		}
		tc := a1.ToolCalls()[0]

		// Submitting a Tool message with an ImageBlock must error with ErrUnsupportedModality
		// without corrupting the parked session.
		_, err = m.Invoke(ctx, message.MessageList{
			u1,
			a1,
			&message.Tool{
				ToolCallID: tc.ID,
				Name:       tc.Name,
				Content: message.Content{
					&message.TextBlock{Text: "partial"},
					&message.ImageBlock{Data: []byte{1, 2}, MIMEType: "image/png"},
				},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality on Tool message image, got %v", err)
		}

		// Subsequent valid text tool result still completes on the same parked session (1 SPAWN total).
		a2, err := m.Invoke(ctx, message.MessageList{
			u1,
			a1,
			&message.Tool{
				ToolCallID: tc.ID,
				Name:       tc.Name,
				Content:    message.Content{&message.TextBlock{Text: "echo:ping"}},
			},
		})
		if err != nil {
			t.Fatalf("valid Tool follow-up failed: %v", err)
		}
		if !strings.Contains(a2.Content.Text(), "echo:ping") {
			t.Fatalf("unexpected tool follow-up answer: %q", a2.Content.Text())
		}
		if spawns := countPrefix(readLogLines(t, logFile), "SPAWN "); spawns != 1 {
			t.Fatalf("expected 1 SPAWN total (parked session preserved), got %d", spawns)
		}
	})

	t.Run("unknown model passes through text and historical ThinkingBlock", func(t *testing.T) {
		p, _ := newMockProvider(t)
		if _, ok := p.GetProfile("custom-unknown-claude"); ok {
			t.Fatal("expected custom-unknown-claude to not be in cold profile cache")
		}
		m, err := llm.NewModel(p, "custom-unknown-claude", nil)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}

		resp, err := m.Invoke(context.Background(), message.MessageList{
			&message.User{Content: message.Content{&message.TextBlock{Text: "first"}}},
			&message.Assistant{Content: message.Content{
				&message.ThinkingBlock{Thinking: "prior reasoning"},
				&message.TextBlock{Text: "prior answer"},
			}},
			&message.User{Content: message.Content{&message.TextBlock{Text: "second"}}},
		})
		if err != nil {
			t.Fatalf("Invoke unknown model with ThinkingBlock failed: %v", err)
		}
		if !strings.Contains(resp.Content.Text(), "second") {
			t.Fatalf("unexpected response text: %q", resp.Content.Text())
		}
	})
}

func TestSpawnedStdioEnvIsolationAndNormalization(t *testing.T) {
	t.Run("nil Env inherits host env and strips managed vars", func(t *testing.T) {
		t.Setenv("LOOM_TEST_HOST_VAR", "from-host")
		t.Setenv("CLAUDE_CONFIG_DIR", "/host/claude-dir")
		t.Setenv("CLAUDE_CODE_ENTRYPOINT", "host-entry")
		t.Setenv("CLAUDE_CODE_CLI_PATH", "/custom/host/claude")

		p, err := NewDefaultProvider()
		if err != nil {
			t.Fatalf("NewDefaultProvider: %v", err)
		}
		defer func() { _ = p.Close() }()

		if p.proxy.runtime.Path != "/custom/host/claude" {
			t.Fatalf("runtime.Path = %q, want /custom/host/claude", p.proxy.runtime.Path)
		}
		if p.proxy.runtime.Env != nil {
			t.Fatalf("expected runtime.Env == nil when inherited, got %v", p.proxy.runtime.Env)
		}
		if p.proxy.runtime.SourceAuthDir == "" {
			t.Fatal("expected SourceAuthDir to default when Env == nil")
		}

		env := p.proxy.buildEnv()
		if val, ok := envLookup(env, "LOOM_TEST_HOST_VAR"); !ok || val != "from-host" {
			t.Fatalf("expected inherited LOOM_TEST_HOST_VAR=from-host, got %q (ok=%v)", val, ok)
		}
		if val, ok := envLookup(env, "CLAUDE_CONFIG_DIR"); !ok || val != p.proxy.configDir || val == "/host/claude-dir" {
			t.Fatalf("expected isolated CLAUDE_CONFIG_DIR=%q, got %q (ok=%v)", p.proxy.configDir, val, ok)
		}
		if val, ok := envLookup(env, "CLAUDE_CODE_ENTRYPOINT"); !ok || val != "loom-claudecode" {
			t.Fatalf("expected CLAUDE_CODE_ENTRYPOINT=loom-claudecode, got %q (ok=%v)", val, ok)
		}
	})

	t.Run("non-nil empty Env scrubs all host vars and preserves non-nil slice", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "host-secret")
		t.Setenv("GH_TOKEN", "host-gh-token")
		t.Setenv("CLAUDE_CODE_CLI_PATH", "/host/should-not-use")

		p, err := NewProvider(&Config{
			Runtime: SpawnedStdio{
				Env: []string{},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider: %v", err)
		}
		defer func() { _ = p.Close() }()

		if p.proxy.runtime.Env == nil {
			t.Fatal("expected empty non-nil Env to remain non-nil after normalizeConfig")
		}
		if p.proxy.runtime.Path != DefaultCLIPath {
			t.Fatalf("runtime.Path = %q, want %q (must ignore host CLAUDE_CODE_CLI_PATH)", p.proxy.runtime.Path, DefaultCLIPath)
		}
		if p.proxy.runtime.SourceAuthDir != "" {
			t.Fatalf("expected empty SourceAuthDir when Env != nil, got %q", p.proxy.runtime.SourceAuthDir)
		}

		env := p.proxy.buildEnv()
		if len(env) != 2 {
			t.Fatalf("expected exactly 2 managed env entries, got %v", env)
		}
		for _, forbidden := range []string{"ANTHROPIC_API_KEY", "GH_TOKEN", "HOME"} {
			if _, ok := envLookup(env, forbidden); ok {
				t.Fatalf("expected %s to be scrubbed from env: %v", forbidden, env)
			}
		}
		if val, _ := envLookup(env, "CLAUDE_CONFIG_DIR"); val != p.proxy.configDir {
			t.Fatalf("CLAUDE_CONFIG_DIR = %q, want %q", val, p.proxy.configDir)
		}
		if val, _ := envLookup(env, "CLAUDE_CODE_ENTRYPOINT"); val != "loom-claudecode" {
			t.Fatalf("CLAUDE_CODE_ENTRYPOINT = %q, want loom-claudecode", val)
		}
	})

	t.Run("explicit Env adopts CLAUDE_CONFIG_DIR and respects ConfigDir precedence and custom entrypoint", func(t *testing.T) {
		envCfgDir := filepath.Join(t.TempDir(), "from-env")
		p1, err := NewProvider(&Config{
			Runtime: &SpawnedStdio{
				Env: []string{
					"CLAUDE_CONFIG_DIR=" + envCfgDir,
					"CLAUDE_CODE_ENTRYPOINT=custom-entry",
					"CLAUDE_CODE_CLI_PATH=/from/child/env/claude",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider p1: %v", err)
		}
		if p1.proxy.configDir != envCfgDir || p1.proxy.ownsConfigDir {
			t.Fatalf("expected adopted configDir=%q owns=false, got %q owns=%v", envCfgDir, p1.proxy.configDir, p1.proxy.ownsConfigDir)
		}
		if p1.proxy.runtime.Path != "/from/child/env/claude" {
			t.Fatalf("runtime.Path = %q, want /from/child/env/claude", p1.proxy.runtime.Path)
		}
		env1 := p1.proxy.buildEnv()
		if val, _ := envLookup(env1, "CLAUDE_CODE_ENTRYPOINT"); val != "custom-entry" {
			t.Fatalf("CLAUDE_CODE_ENTRYPOINT = %q, want custom-entry", val)
		}
		_ = p1.Close()
		if _, err := os.Stat(envCfgDir); err != nil {
			t.Fatalf("expected non-owned envCfgDir to remain after Close: %v", err)
		}

		explicitCfgDir := filepath.Join(t.TempDir(), "explicit")
		p2, err := NewProvider(&Config{
			Runtime: SpawnedStdio{
				ConfigDir: explicitCfgDir,
				Env: []string{
					"CLAUDE_CONFIG_DIR=" + envCfgDir,
					"FOO=bar",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider p2: %v", err)
		}
		defer func() { _ = p2.Close() }()

		env2 := p2.proxy.buildEnv()
		cfgDirCount := 0
		for _, e := range env2 {
			if strings.HasPrefix(e, "CLAUDE_CONFIG_DIR=") {
				cfgDirCount++
			}
		}
		if cfgDirCount != 1 {
			t.Fatalf("expected exactly 1 CLAUDE_CONFIG_DIR entry, got %d in %v", cfgDirCount, env2)
		}
		if val, _ := envLookup(env2, "CLAUDE_CONFIG_DIR"); val != explicitCfgDir {
			t.Fatalf("CLAUDE_CONFIG_DIR = %q, want %q", val, explicitCfgDir)
		}
	})

	t.Run("typed nil *SpawnedStdio defaults safely", func(t *testing.T) {
		var nilRT *SpawnedStdio
		p, err := NewProvider(&Config{Runtime: nilRT})
		if err != nil {
			t.Fatalf("NewProvider: %v", err)
		}
		defer func() { _ = p.Close() }()
		if p.proxy.runtime.Path == "" {
			t.Fatal("expected default runtime path for typed nil *SpawnedStdio")
		}
	})
}

func TestSpawnedStdioAuthSyncDecoupling(t *testing.T) {
	t.Run("non-nil Env does not auto-sync host HOME ~/.claude credentials", func(t *testing.T) {
		fakeHome := t.TempDir()
		hostClaudeDir := filepath.Join(fakeHome, ".claude")
		if err := os.MkdirAll(hostClaudeDir, 0o700); err != nil {
			t.Fatalf("mkdir host .claude: %v", err)
		}
		if err := os.WriteFile(filepath.Join(hostClaudeDir, ".credentials.json"), []byte(`{"token":"host-secret"}`), 0o600); err != nil {
			t.Fatalf("write host creds: %v", err)
		}
		t.Setenv("HOME", fakeHome)
		t.Setenv("CLAUDE_CODE_OAUTH_TOKEN", "")
		t.Setenv("ANTHROPIC_API_KEY", "")

		p, err := NewProvider(&Config{
			Runtime: SpawnedStdio{
				Env: []string{"HOME=/sandbox"},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider: %v", err)
		}
		defer func() { _ = p.Close() }()

		if _, err := os.Stat(filepath.Join(p.proxy.configDir, ".credentials.json")); !os.IsNotExist(err) {
			t.Fatalf("expected host ~/.claude/.credentials.json NOT to be synced when Env != nil, err=%v", err)
		}
	})

	t.Run("syncAuthCredentials checks effective Env rather than host os.Getenv", func(t *testing.T) {
		srcAuth := t.TempDir()
		if err := os.WriteFile(filepath.Join(srcAuth, ".credentials.json"), []byte(`{"token":"explicit"}`), 0o600); err != nil {
			t.Fatalf("write creds: %v", err)
		}

		// Host has ANTHROPIC_API_KEY set, but child Env scrubs it -> explicit SourceAuthDir MUST still sync.
		t.Setenv("ANTHROPIC_API_KEY", "host-api-key")
		t.Setenv("CLAUDE_CODE_OAUTH_TOKEN", "host-oauth-token")

		p1, err := NewProvider(&Config{
			Runtime: SpawnedStdio{
				SourceAuthDir: srcAuth,
				Env:           []string{"HOME=/sandbox"},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider p1: %v", err)
		}
		defer func() { _ = p1.Close() }()

		if _, err := os.Stat(filepath.Join(p1.proxy.configDir, ".credentials.json")); err != nil {
			t.Fatalf("expected .credentials.json to sync despite host env tokens: %v", err)
		}

		// Host has no tokens, but child Env provides ANTHROPIC_API_KEY -> SourceAuthDir MUST NOT sync.
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("CLAUDE_CODE_OAUTH_TOKEN", "")

		p2, err := NewProvider(&Config{
			Runtime: SpawnedStdio{
				SourceAuthDir: srcAuth,
				Env:           []string{"ANTHROPIC_API_KEY=child-key"},
			},
		})
		if err != nil {
			t.Fatalf("NewProvider p2: %v", err)
		}
		defer func() { _ = p2.Close() }()

		if _, err := os.Stat(filepath.Join(p2.proxy.configDir, ".credentials.json")); !os.IsNotExist(err) {
			t.Fatalf("expected .credentials.json NOT to sync when child Env sets ANTHROPIC_API_KEY, err=%v", err)
		}
	})
}

func TestProviderScrubbedEnvEndToEnd(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "host-anthropic-secret")
	t.Setenv("GH_TOKEN", "host-gh-secret")
	t.Setenv("LOOM_HOST_SENTINEL", "must-not-leak")

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	tmp := t.TempDir()
	logFile := filepath.Join(tmp, "mock.log")
	envDump := filepath.Join(tmp, "child.env")

	p, err := NewDefaultProvider(
		WithRuntime(SpawnedStdio{
			Path: exe,
			Env: []string{
				mockCLIEnv + "=1",
				"MOCK_CLAUDE_LOG=" + logFile,
				"MOCK_CLAUDE_ENV_DUMP=" + envDump,
				"MOCK_CLAUDE_SCENARIO=usage_limits",
				"ALLOWED_VAR=ok",
			},
		}),
		WithProxy(ProxyOptions{
			IdleTTL:         30 * time.Second,
			ShutdownTimeout: time.Second,
		}),
	)
	if err != nil {
		t.Fatalf("NewDefaultProvider: %v", err)
	}
	defer func() { _ = p.Close() }()

	assertScrubbedChildEnv := func(t *testing.T, phase string) {
		t.Helper()
		raw, err := os.ReadFile(envDump)
		if err != nil {
			t.Fatalf("%s: read env dump: %v", phase, err)
		}
		lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
		for _, forbidden := range []string{"ANTHROPIC_API_KEY", "GH_TOKEN", "LOOM_HOST_SENTINEL"} {
			if val, ok := envLookup(lines, forbidden); ok {
				t.Fatalf("%s: leaked host env %s=%q into child process", phase, forbidden, val)
			}
		}
		if val, _ := envLookup(lines, "ALLOWED_VAR"); val != "ok" {
			t.Fatalf("%s: ALLOWED_VAR = %q, want ok", phase, val)
		}
		if val, _ := envLookup(lines, "CLAUDE_CONFIG_DIR"); val != p.proxy.configDir {
			t.Fatalf("%s: CLAUDE_CONFIG_DIR = %q, want %q", phase, val, p.proxy.configDir)
		}
		if val, _ := envLookup(lines, "CLAUDE_CODE_ENTRYPOINT"); val != "loom-claudecode" {
			t.Fatalf("%s: CLAUDE_CODE_ENTRYPOINT = %q, want loom-claudecode", phase, val)
		}
	}

	ctx := context.Background()

	// 1. Invoke (Path C session spawn)
	model, err := llm.NewModel(p, "sonnet", nil)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	if _, err := model.Invoke(ctx, message.MessageList{
		&message.User{Content: message.Content{&message.TextBlock{Text: "hello"}}},
	}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	assertScrubbedChildEnv(t, "Invoke")

	// 2. GetQuotaSnapshot (/usage spawn)
	_ = os.Remove(envDump)
	snap, err := p.GetQuotaSnapshot(ctx)
	if err != nil {
		t.Fatalf("GetQuotaSnapshot: %v", err)
	}
	if len(snap.Buckets) == 0 {
		t.Fatalf("expected usage_limits buckets, got empty snapshot")
	}
	assertScrubbedChildEnv(t, "GetQuotaSnapshot")

	// 3. ListModels (live model discovery spawn)
	_ = os.Remove(envDump)
	if _, err := p.ListModels(ctx); err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	assertScrubbedChildEnv(t, "ListModels")
}

func TestProviderAbortedStreamRestartDiscardsOrphanedBlocks(t *testing.T) {
	t.Run("restarted message with shifted tool index discards stale blocks", func(t *testing.T) {
		p, _ := newMockProvider(t)
		model, err := llm.NewModel(p, "sonnet", nil)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}

		resp, err := model.Invoke(context.Background(), message.MessageList{
			&message.User{Content: message.Content{&message.TextBlock{Text: "RESTART_ABORTED_TOOL_SHIFTED_INDEX"}}},
		})
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}
		if resp.ID != "msg_retried_1" {
			t.Fatalf("resp.ID = %q, want msg_retried_1", resp.ID)
		}
		if got := resp.GetContent().Text(); got != "clean retry" {
			t.Fatalf("text = %q, want %q", got, "clean retry")
		}
		calls := resp.ToolCalls()
		if len(calls) != 1 {
			t.Fatalf("expected 1 tool call, got %d (%#v)", len(calls), calls)
		}
		if calls[0].ID != "toolu_new_2" || calls[0].Index != 2 || calls[0].Args["msg"] != "ok" {
			t.Fatalf("unexpected tool call: %#v", calls[0])
		}
	})

	t.Run("restarted message finishing as text-only discards orphaned partial tool", func(t *testing.T) {
		p, _ := newMockProvider(t)
		model, err := llm.NewModel(p, "sonnet", nil)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}

		resp, err := model.Invoke(context.Background(), message.MessageList{
			&message.User{Content: message.Content{&message.TextBlock{Text: "RESTART_ABORTED_TO_TEXT_ONLY"}}},
		})
		if err != nil {
			t.Fatalf("Invoke failed: %v", err)
		}
		if got := resp.GetContent().Text(); got != "recovered answer" {
			t.Fatalf("text = %q, want %q", got, "recovered answer")
		}
		if len(resp.ToolCalls()) != 0 {
			t.Fatalf("expected 0 tool calls, got %#v", resp.ToolCalls())
		}
	})

	t.Run("unclosed tool call at result returns ToolCallArgsError", func(t *testing.T) {
		p, _ := newMockProvider(t)
		model, err := llm.NewModel(p, "sonnet", nil)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}

		_, err = model.Invoke(context.Background(), message.MessageList{
			&message.User{Content: message.Content{&message.TextBlock{Text: "TRUNCATED_TOOL_AT_RESULT"}}},
		})
		if err == nil {
			t.Fatal("expected error for truncated open tool call, got nil")
		}

		var argsErr *message.ToolCallArgsError
		if !errors.As(err, &argsErr) {
			t.Fatalf("expected *message.ToolCallArgsError, got %v", err)
		}
		wantRaw := `{"command":"git status --short","description":"List changed files`
		if argsErr.Name != "bash" || argsErr.Index != 2 || argsErr.RawArgs != wantRaw {
			t.Fatalf("unexpected ToolCallArgsError: %+v", argsErr)
		}
		if argsErr.Offset() != len(wantRaw) {
			t.Fatalf("Offset() = %d, want %d", argsErr.Offset(), len(wantRaw))
		}
	})
}
