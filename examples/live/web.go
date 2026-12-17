package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
)

//go:embed web.html
var webHTML []byte

var wsUpgrader = websocket.Upgrader{}

type wsConn struct {
	conn *websocket.Conn
	mu   sync.Mutex
}

func (c *wsConn) writeJSON(v any) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.conn.WriteJSON(v)
}

func (c *wsConn) writeBinary(data []byte) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.conn.WriteMessage(websocket.BinaryMessage, data)
}

type browserCommand struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

type toolResultSummary struct {
	ToolCallID string `json:"tool_call_id,omitempty"`
	Name       string `json:"name"`
	IsError    bool   `json:"is_error,omitempty"`
	Output     string `json:"output,omitempty"`
}

func runWebServer(ctx context.Context, cfg cliConfig, model *live.Model) error {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(webHTML)
	})
	mux.HandleFunc("GET /ws", func(w http.ResponseWriter, r *http.Request) {
		handleLiveWebSocket(ctx, w, r, cfg, model)
	})

	ln, err := net.Listen("tcp", cfg.addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", cfg.addr, err)
	}

	srv := &http.Server{
		Addr:              cfg.addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	fmt.Printf("Live Voice Console listening at http://%s (provider: %s, model: %s)\n",
		ln.Addr().String(), cfg.provider, model.Name())

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Serve(ln)
	}()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil && !errors.Is(err, http.ErrServerClosed) {
			return fmt.Errorf("shutdown web server: %w", err)
		}
		if err := <-errCh; err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	}
}

func handleLiveWebSocket(
	parentCtx context.Context,
	w http.ResponseWriter,
	r *http.Request,
	cfg cliConfig,
	model *live.Model,
) {
	ws, err := wsUpgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer func() { _ = ws.Close() }()

	wc := &wsConn{conn: ws}
	wsCtx, wsCancel := context.WithCancel(parentCtx)
	defer wsCancel()

	go func() {
		<-wsCtx.Done()
		_ = ws.Close()
	}()

	inputRate := 16000
	if strings.EqualFold(strings.TrimSpace(cfg.provider), "openai") {
		inputRate = 24000
	}
	outputRate := 24000

	session, err := model.Connect(wsCtx, nil)
	if err != nil {
		_ = wc.writeJSON(map[string]any{
			"type":    "error",
			"message": fmt.Sprintf("connect live session: %v", err),
		})
		return
	}

	voice := cfg.voice
	if voice == "" && model.Config() != nil {
		voice = model.Config().Config.Voice
	}

	if err := wc.writeJSON(map[string]any{
		"type":        "config",
		"provider":    cfg.provider,
		"model":       model.Name(),
		"voice":       voice,
		"input_rate":  inputRate,
		"output_rate": outputRate,
	}); err != nil {
		_ = session.Close()
		return
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		forwardLiveEvents(wsCtx, wsCancel, session, wc, outputRate)
	}()

	readBrowserMessages(wsCtx, ws, session, wc, inputRate)
	wsCancel()
	_ = session.Close()
	wg.Wait()
}

func forwardLiveEvents(
	wsCtx context.Context,
	wsCancel context.CancelFunc,
	session *live.Session,
	wc *wsConn,
	outputRate int,
) {
	for ev, err := range session.Events() {
		if err != nil {
			if wsCtx.Err() == nil {
				_ = wc.writeJSON(map[string]any{
					"type":    "error",
					"message": err.Error(),
				})
			}
			wsCancel()
			return
		}

		switch e := ev.(type) {
		case *live.ReadyEvent:
			if err := wc.writeJSON(map[string]any{
				"type":       "ready",
				"session_id": e.SessionID,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.ChunkEvent:
			for _, blk := range e.Chunk.Content {
				switch b := blk.(type) {
				case *message.AudioBlock:
					if b == nil || len(b.Data) == 0 {
						continue
					}
					if b.MIMEType != "" {
						if rate := parsePCMRate(b.MIMEType); rate != outputRate {
							outputRate = rate
							if err := wc.writeJSON(map[string]any{
								"type": "audio_format",
								"rate": outputRate,
							}); err != nil {
								wsCancel()
								return
							}
						}
					}
					if err := wc.writeBinary(b.Data); err != nil {
						wsCancel()
						return
					}

				case *message.TextBlock:
					if b == nil || b.Text == "" {
						continue
					}
					if err := wc.writeJSON(map[string]any{
						"type": "text",
						"text": b.Text,
					}); err != nil {
						wsCancel()
						return
					}

				case *message.ToolCall:
					if b == nil {
						continue
					}
					if err := wc.writeJSON(map[string]any{
						"type": "tool_call",
						"id":   b.ID,
						"name": b.Name,
						"args": b.Args,
					}); err != nil {
						wsCancel()
						return
					}
				}
			}

		case *live.TranscriptEvent:
			if e.Text == "" && !e.Final {
				continue
			}
			if err := wc.writeJSON(map[string]any{
				"type":  "transcript",
				"role":  string(e.Role),
				"text":  e.Text,
				"final": e.Final,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.VADEvent:
			if err := wc.writeJSON(map[string]any{
				"type":     "vad",
				"speaking": e.Speaking,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.InterruptedEvent:
			if err := wc.writeJSON(map[string]any{
				"type":   "interrupted",
				"reason": e.Reason,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.ToolResultEvent:
			summaries := make([]toolResultSummary, 0, len(e.Results))
			for _, res := range e.Results {
				if res == nil {
					continue
				}
				summaries = append(summaries, toolResultSummary{
					ToolCallID: res.ToolCallID,
					Name:       res.Name,
					IsError:    res.IsError,
					Output:     res.Content.Text(),
				})
			}
			if err := wc.writeJSON(map[string]any{
				"type":    "tool_result",
				"count":   len(e.Results),
				"results": summaries,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.TurnCompleteEvent:
			if err := wc.writeJSON(map[string]any{
				"type":    "turn_complete",
				"metrics": e.Metrics,
			}); err != nil {
				wsCancel()
				return
			}

		case *live.GoAwayEvent:
			if err := wc.writeJSON(map[string]any{
				"type":      "go_away",
				"time_left": e.TimeLeft.String(),
			}); err != nil {
				wsCancel()
				return
			}
		}
	}

	wsCancel()
}

func readBrowserMessages(
	wsCtx context.Context,
	ws *websocket.Conn,
	session *live.Session,
	wc *wsConn,
	inputRate int,
) {
	mimeType := fmt.Sprintf("audio/pcm;rate=%d", inputRate)

	for {
		msgType, data, err := ws.ReadMessage()
		if err != nil {
			return
		}

		switch msgType {
		case websocket.BinaryMessage:
			if len(data) == 0 {
				continue
			}
			if err := session.Send(wsCtx, message.NewUser(&message.AudioBlock{
				Data:     data,
				MIMEType: mimeType,
			})); err != nil {
				if wsCtx.Err() == nil {
					_ = wc.writeJSON(map[string]any{
						"type":    "error",
						"message": err.Error(),
					})
				}
				return
			}

		case websocket.TextMessage:
			var cmd browserCommand
			if err := json.Unmarshal(data, &cmd); err != nil {
				if wsCtx.Err() == nil {
					_ = wc.writeJSON(map[string]any{
						"type":    "error",
						"message": fmt.Sprintf("invalid command: %v", err),
					})
				}
				continue
			}

			var opErr error
			switch cmd.Type {
			case "text":
				if strings.TrimSpace(cmd.Text) == "" {
					continue
				}
				opErr = session.Send(wsCtx, message.NewUserText(cmd.Text))
			case "commit":
				opErr = session.Commit(wsCtx)
			case "interrupt":
				opErr = session.Interrupt(wsCtx)
			}

			if opErr != nil {
				if wsCtx.Err() == nil {
					_ = wc.writeJSON(map[string]any{
						"type":    "error",
						"message": opErr.Error(),
					})
				}
				return
			}
		}
	}
}
