package loomclaudecode

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/claudecode/internal/protocol"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/tool"
)

type boundedBuffer struct {
	mu  sync.Mutex
	max int
	buf []byte
}

func newBoundedBuffer(maxBytes int) *boundedBuffer {
	return &boundedBuffer{max: maxBytes}
}

func (b *boundedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf = append(b.buf, p...)
	if len(b.buf) > b.max {
		b.buf = append([]byte(nil), b.buf[len(b.buf)-b.max:]...)
	}
	return len(p), nil
}

func (b *boundedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return strings.TrimSpace(string(b.buf))
}

type readEvent struct {
	frame protocol.Frame
	err   error
}

type idleNotifyFn func(s *cliSession, newToken string, msg message.Message)

type cliSession struct {
	id                 string
	configDir          string
	allowedNativeTools []string
	tools              []tool.Definition
	shutdownTimeout    time.Duration
	onIdle             idleNotifyFn

	cmd     *exec.Cmd
	stdin   io.WriteCloser
	writeMu sync.Mutex
	stderr  *boundedBuffer
	trace   io.Writer
	traceMu sync.Mutex

	turnMu   sync.Mutex
	activeCh chan readEvent
	doneCh   chan struct{}

	mu                  sync.Mutex
	model               string
	permissionMode      string
	liveModels          []protocol.InitModelInfo
	expectedToken       string
	prefixDigest        string
	parkedCalls         []pendingMCPCall
	awaitingResults     bool
	stashedResults      []*message.Tool
	resultWindow        bool
	needsSync           bool
	idleExited          bool
	syncReason          string
	pendingSyncToken    string
	pendingSyncMessages message.MessageList
	pendingCompact      compactState
	idleSummaryText     string
	lastUsed            time.Time
	closed              bool
	reqSeq              atomic.Int64
}

func startCLISession(
	ctx context.Context,
	cliPath string,
	args []string,
	workingDir string,
	env []string,
	configDir string,
	initialModel string,
	initialPermissionMode string,
	tools []tool.Definition,
	allowedNativeTools []string,
	shutdownTimeout time.Duration,
	onIdle idleNotifyFn,
	traceWriter io.Writer,
) (*cliSession, error) {
	cmd := exec.Command(cliPath, args...)
	if workingDir != "" {
		cmd.Dir = workingDir
	}
	cmd.Env = env

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("claudecode: stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("claudecode: stdout pipe: %w", err)
	}

	stderrBuf := newBoundedBuffer(16 * 1024)
	if traceWriter != nil {
		cmd.Stderr = io.MultiWriter(stderrBuf, &lineTraceWriter{w: traceWriter, prefix: "[stderr] "})
	} else {
		cmd.Stderr = stderrBuf
	}

	if traceWriter != nil {
		_, _ = fmt.Fprintf(traceWriter, "[spawn] %s %s\n", cliPath, strings.Join(args, " "))
	}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("claudecode: start %q: %w", cliPath, err)
	}

	s := &cliSession{
		configDir:          configDir,
		model:              initialModel,
		permissionMode:     initialPermissionMode,
		allowedNativeTools: append([]string(nil), allowedNativeTools...),
		tools:              append([]tool.Definition(nil), tools...),
		shutdownTimeout:    shutdownTimeout,
		onIdle:             onIdle,
		cmd:                cmd,
		stdin:              stdin,
		stderr:             stderrBuf,
		trace:              traceWriter,
		doneCh:             make(chan struct{}),
		lastUsed:           time.Now(),
	}

	go s.readLoop(stdout)

	if err := s.initialize(ctx, len(tools) > 0); err != nil {
		_ = s.close()
		return nil, err
	}

	return s, nil
}

func (s *cliSession) beginTurn() chan readEvent {
	ch := make(chan readEvent, 256)
	s.turnMu.Lock()
	s.activeCh = ch
	s.turnMu.Unlock()
	return ch
}

func (s *cliSession) endTurn(ch chan readEvent) {
	s.turnMu.Lock()
	if s.activeCh != ch {
		s.turnMu.Unlock()
		return
	}
	s.activeCh = nil
	s.turnMu.Unlock()
	s.drainTurnCh(ch)
}

// drainTurnCh routes frames left in an ended turn's channel to the idle
// handler. A tools/call arriving while a turn parks must not be dropped: the
// CLI blocks until every control_request is answered.
func (s *cliSession) drainTurnCh(ch chan readEvent) {
	for {
		select {
		case ev := <-ch:
			s.handleIdleEvent(ev)
		default:
			return
		}
	}
}

func (s *cliSession) currentActiveCh() chan readEvent {
	s.turnMu.Lock()
	ch := s.activeCh
	s.turnMu.Unlock()
	return ch
}

type lineTraceWriter struct {
	mu     sync.Mutex
	w      io.Writer
	prefix string
}

func (l *lineTraceWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	_, _ = fmt.Fprintf(l.w, "%s%s", l.prefix, string(p))
	return len(p), nil
}

func (s *cliSession) traceLine(prefix string, line []byte) {
	if s.trace == nil {
		return
	}
	s.traceMu.Lock()
	defer s.traceMu.Unlock()
	_, _ = fmt.Fprintf(s.trace, "%s %s\n", prefix, strings.TrimSpace(string(line)))
}

func (s *cliSession) readLoop(stdout io.Reader) {
	defer close(s.doneCh)

	dispatch := func(ev readEvent) {
		if ch := s.currentActiveCh(); ch != nil {
			select {
			case ch <- ev:
			case <-s.doneCh:
				return
			}
			// endTurn may have drained ch between our lookup and send; if the
			// turn is gone, drain again so this frame is not stranded.
			if s.currentActiveCh() != ch {
				s.drainTurnCh(ch)
			}
			return
		}
		s.handleIdleEvent(ev)
	}

	reader := bufio.NewReaderSize(stdout, 256*1024)
	for {
		line, err := reader.ReadBytes('\n')
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) > 0 {
			s.traceLine("[stdout]", trimmed)
			var frame protocol.Frame
			if uerr := json.Unmarshal(trimmed, &frame); uerr != nil {
				dispatch(readEvent{
					err: fmt.Errorf("claudecode: decode cli frame: %w (line=%q)", uerr, truncateForErr(string(trimmed), 200)),
				})
				return
			}
			dispatch(readEvent{frame: frame})
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				dispatch(readEvent{err: fmt.Errorf("claudecode: read stdout: %w", err)})
			} else if s.currentActiveCh() == nil {
				s.handleIdleExit()
			}
			return
		}
	}
}

func (s *cliSession) handleIdleExit() {
	if s.isClosed() {
		return
	}
	s.mu.Lock()
	s.needsSync = true
	s.idleExited = true
	s.syncReason = "session_exited"
	s.pendingSyncMessages = nil
	sid := s.id
	s.mu.Unlock()

	if s.onIdle != nil {
		msg := message.NewSystemText("Claude Code session exited while idle").
			WithExtension(&IdleEventExtension{
				Kind:      "exited",
				SessionID: sid,
			})
		s.onIdle(s, "", msg)
	}
}

func (s *cliSession) handleIdleEvent(ev readEvent) {
	if ev.err != nil {
		s.mu.Lock()
		s.needsSync = true
		s.idleExited = true
		s.syncReason = "session_error"
		sid := s.id
		s.mu.Unlock()
		if s.onIdle != nil && !s.isClosed() {
			msg := message.NewSystemText(ev.err.Error()).
				WithExtension(&IdleEventExtension{
					Kind:      "exited",
					SessionID: sid,
				})
			s.onIdle(s, "", msg)
		}
		return
	}

	f := ev.frame
	if f.SessionID != "" {
		s.mu.Lock()
		if s.id == "" {
			s.id = f.SessionID
		}
		s.mu.Unlock()
	}

	switch f.Type {
	case "control_request", "sdk_control_request":
		resp, parked, cerr := handleIncomingControlRequest(f, s.tools, s.allowedNativeTools)
		if cerr == nil && resp != nil {
			_ = s.writeJSONLine(resp)
		}
		if cerr == nil && parked != nil {
			s.handleIdleToolCall(parked)
		}

	case "assistant":
		if f.Message != nil {
			var parts []string
			for _, cb := range f.Message.Content {
				if cb.Type == "text" && cb.Text != "" {
					parts = append(parts, cb.Text)
				}
			}
			if txt := strings.Join(parts, "\n"); txt != "" {
				s.mu.Lock()
				s.idleSummaryText = txt
				s.mu.Unlock()
			}
		}

	case "system":
		if f.Subtype == "status" && f.Status == "compacting" {
			if s.onIdle != nil {
				msg := message.NewSystemText("Claude Code is compacting conversation context").
					WithExtension(&IdleEventExtension{
						Kind:      "compacting",
						SessionID: s.id,
					})
				s.onIdle(s, "", msg)
			}
			return
		}

		if trigger, preTokens, ok := f.CompactInfo(); ok {
			s.mu.Lock()
			sid := s.id
			summary := strings.TrimSpace(s.idleSummaryText)
			s.idleSummaryText = ""
			if summary == "" {
				if strings.TrimSpace(f.Result) != "" {
					summary = strings.TrimSpace(f.Result)
				} else {
					summary = "Conversation compacted by Claude Code"
				}
			}
			syncToken := uuid.NewString()
			turnNonce := fmt.Sprintf("idle_%d", s.reqSeq.Add(1))
			newTurnToken := computeTurnToken(sid, turnNonce, "rebased:"+syncToken)

			meta := map[string]any{
				SessionIDKey:      sid,
				TurnTokenKey:      newTurnToken,
				CompactedKey:      true,
				CompactTriggerKey: trigger,
			}
			if preTokens > 0 {
				meta[CompactPreTokensKey] = preTokens
			}

			compactMsg := &message.Assistant{
				Base: message.Base{
					Metadata: meta,
				},
				Content: message.Content{
					&message.TextBlock{Text: summary},
				},
			}
			compactMsg.AddExtension(&SyncCheckpointExtension{
				SessionID: sid,
				TurnToken: newTurnToken,
				SyncToken: syncToken,
			})
			compactMsg.AddExtension(&IdleEventExtension{
				Kind:      "compacted",
				SessionID: sid,
				Trigger:   trigger,
				PreTokens: preTokens,
			})

			s.needsSync = true
			s.syncReason = "compacted"
			s.pendingSyncToken = syncToken
			s.pendingSyncMessages = message.MessageList{compactMsg}
			s.pendingCompact = compactState{
				compacted: true,
				trigger:   trigger,
				preTokens: preTokens,
			}
			s.expectedToken = newTurnToken
			s.mu.Unlock()

			if s.onIdle != nil {
				s.onIdle(s, newTurnToken, compactMsg)
			}
		}
	}
}

// handleIdleToolCall handles a tools/call that arrives outside an active turn.
// While the session is parked awaiting results (claude sends tools/call only
// as it executes each tool, often after the turn parked) it joins the parked
// calls so the next sendToolResults answers it; otherwise it is failed
// immediately so the CLI never blocks on an unanswered control_request.
func (s *cliSession) handleIdleToolCall(p *pendingMCPCall) {
	s.mu.Lock()
	if s.awaitingResults {
		s.parkedCalls = append(s.parkedCalls, *p)
		s.mu.Unlock()
		return
	}
	model := s.model
	s.mu.Unlock()

	resp, err := buildMCPToolResultControlResponse(model, *p, &message.Tool{
		ToolCallID: p.ToolCallID,
		Name:       p.ToolName,
		IsError:    true,
		Content:    message.Content{&message.TextBlock{Text: "tool call arrived outside an active turn"}},
	})
	if err == nil {
		_ = s.writeJSONLine(resp)
	}
}

func (s *cliSession) writeJSONLine(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("claudecode: marshal frame: %w", err)
	}
	b = append(b, '\n')

	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	if s.isClosed() {
		return errors.New("claudecode: session closed")
	}
	s.traceLine("[stdin]", b)
	if _, err := s.stdin.Write(b); err != nil {
		return fmt.Errorf("claudecode: write stdin: %w", err)
	}
	return nil
}

func (s *cliSession) recvEvent(ctx context.Context, ch chan readEvent) (readEvent, bool, error) {
	select {
	case <-ctx.Done():
		return readEvent{}, false, ctx.Err()
	case ev := <-ch:
		return ev, true, nil
	case <-s.doneCh:
		select {
		case ev := <-ch:
			return ev, true, nil
		default:
			return readEvent{}, false, nil
		}
	}
}

func (s *cliSession) currentModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.model
}

func (s *cliSession) currentPermissionMode() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.permissionMode
}

func (s *cliSession) sendControlRequest(ctx context.Context, ch chan readEvent, label string, payload any) (any, error) {
	reqID := fmt.Sprintf("%s_%d", label, s.reqSeq.Add(1))
	frame, err := protocol.BuildControlRequest(reqID, payload)
	if err != nil {
		return nil, err
	}
	if err := s.writeJSONLine(frame); err != nil {
		return nil, err
	}

	for {
		ev, ok, rerr := s.recvEvent(ctx, ch)
		if rerr != nil {
			return nil, rerr
		}
		if !ok {
			return nil, s.waitExitError("claudecode: cli exited during " + label)
		}
		if ev.err != nil {
			return nil, ev.err
		}
		f := ev.frame
		if f.SessionID != "" && s.id == "" {
			s.id = f.SessionID
		}
		switch f.Type {
		case "control_response":
			if f.Response != nil && f.Response.RequestID == reqID {
				if f.Response.Subtype == "error" {
					return nil, fmt.Errorf("claudecode: %s failed: %s", label, f.Response.Error)
				}
				return f.Response.Response, nil
			}
		case "control_request", "sdk_control_request":
			resp, _, cerr := handleIncomingControlRequest(f, s.tools, s.allowedNativeTools)
			if cerr != nil {
				return nil, cerr
			}
			if resp != nil {
				if werr := s.writeJSONLine(resp); werr != nil {
					return nil, werr
				}
			}
		case "system":
			// System init frames can arrive before or alongside control_response.
			if f.SessionID != "" {
				s.id = f.SessionID
			}
		}
	}
}

func (s *cliSession) initialize(ctx context.Context, hasTools bool) error {
	ch := s.beginTurn()
	defer s.endTurn(ch)

	var servers []string
	if hasTools {
		servers = []string{DefaultMCPServerName}
	}
	respBody, err := s.sendControlRequest(ctx, ch, "initialize", protocol.InitializeRequest{
		Subtype:       "initialize",
		Hooks:         map[string]any{},
		SDKMCPServers: servers,
	})
	if err != nil {
		return err
	}
	if respBody != nil {
		if raw, err := json.Marshal(respBody); err == nil {
			var initRes protocol.InitializeResult
			if err := json.Unmarshal(raw, &initRes); err == nil && len(initRes.Models) > 0 {
				s.mu.Lock()
				s.liveModels = initRes.Models
				s.mu.Unlock()
			}
		}
	}
	return nil
}

func (s *cliSession) setModel(ctx context.Context, ch chan readEvent, model string) error {
	if _, err := s.sendControlRequest(ctx, ch, "set_model", protocol.SetModelRequest{
		Subtype: "set_model",
		Model:   model,
	}); err != nil {
		return err
	}
	s.mu.Lock()
	s.model = model
	s.mu.Unlock()
	return nil
}

func (s *cliSession) setPermissionMode(ctx context.Context, ch chan readEvent, mode string) error {
	if _, err := s.sendControlRequest(ctx, ch, "set_permission_mode", protocol.SetPermissionModeRequest{
		Subtype: "set_permission_mode",
		Mode:    mode,
	}); err != nil {
		return err
	}
	s.mu.Lock()
	s.permissionMode = mode
	s.mu.Unlock()
	return nil
}

// abortTurn sends an `interrupt` control request when ctx is cancelled and waits
// briefly for the CLI's control acknowledgment so active inference/tools stop cleanly.
func (s *cliSession) abortTurn(ch chan readEvent) {
	if s.isClosed() {
		return
	}
	abortCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_, _ = s.sendControlRequest(abortCtx, ch, "interrupt", protocol.InterruptRequest{
		Subtype: "interrupt",
	})
}

func (s *cliSession) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

func (s *cliSession) close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	s.mu.Unlock()

	_ = s.stdin.Close()

	select {
	case <-s.doneCh:
	case <-time.After(s.shutdownTimeout):
		if s.cmd.Process != nil {
			_ = s.cmd.Process.Signal(syscall.SIGTERM)
		}
		select {
		case <-s.doneCh:
		case <-time.After(500 * time.Millisecond):
			if s.cmd.Process != nil {
				_ = s.cmd.Process.Kill()
			}
			<-s.doneCh
		}
	}

	_ = s.cmd.Wait()
	return nil
}

func (s *cliSession) waitExitError(prefix string) error {
	err := s.cmd.Wait()
	stderr := s.stderr.String()
	if stderr != "" {
		if err != nil {
			return fmt.Errorf("%s: %w (stderr: %s)", prefix, err, stderr)
		}
		return fmt.Errorf("%s (stderr: %s)", prefix, stderr)
	}
	if err != nil {
		return fmt.Errorf("%s: %w", prefix, err)
	}
	return errors.New(prefix)
}

func (s *cliSession) sendUserTurn(prompt string, attachments []message.Block) error {
	return s.writeJSONLine(protocol.UserInput{
		Type:      "user",
		SessionID: s.id,
		Message: protocol.UserMessage{
			Role:    "user",
			Content: userTurnContent(prompt, attachments),
		},
	})
}

// userTurnContent returns the prompt verbatim when there are no attachments,
// and otherwise a content array holding the attached images and PDF documents
// followed by the prompt text.
func userTurnContent(prompt string, attachments []message.Block) any {
	if len(attachments) == 0 {
		return prompt
	}

	parts := make([]protocol.ContentPart, 0, len(attachments)+1)
	for _, attachment := range attachments {
		switch b := attachment.(type) {
		case *message.ImageBlock:
			parts = append(parts, protocol.ContentPart{
				Type: "image",
				Source: &protocol.MediaSource{
					Type:      "base64",
					MediaType: b.MIMEType,
					Data:      base64.StdEncoding.EncodeToString(b.Data),
				},
			})
		case *message.DocumentBlock:
			parts = append(parts, protocol.ContentPart{
				Type: "document",
				Source: &protocol.MediaSource{
					Type:      "base64",
					MediaType: b.MIMEType,
					Data:      base64.StdEncoding.EncodeToString(b.Data),
				},
			})
		}
	}

	if prompt != "" {
		parts = append(parts, protocol.ContentPart{Type: "text", Text: prompt})
	}

	return parts
}

func (s *cliSession) sendToolResults(model string, toolMsgs []*message.Tool) error {
	for _, tm := range toolMsgs {
		if tm == nil {
			continue
		}
		if err := validateWireContent(model, string(message.RoleTool), tm.Content); err != nil {
			return err
		}
	}

	s.mu.Lock()
	if !s.awaitingResults {
		s.mu.Unlock()
		return errors.New("claudecode: no parked turn awaiting tool results")
	}
	pending := slicesCopy(s.parkedCalls)
	s.parkedCalls = nil
	s.awaitingResults = false
	// Every result is stashed; parked calls are answered from it now and the
	// calls claude has not requested yet (it runs non-read-only tools one at
	// a time) are answered from it as they arrive during the resumed turn.
	s.stashedResults = nil
	for _, tm := range toolMsgs {
		if tm != nil {
			s.stashedResults = append(s.stashedResults, tm)
		}
	}
	s.resultWindow = true
	s.mu.Unlock()

	for _, p := range pending {
		tm := s.takeStashedResult(&p)
		if tm == nil {
			// Never leave a tools/call unanswered: the CLI would block forever.
			tm = missingToolResult(p)
		}
		resp, err := buildMCPToolResultControlResponse(model, p, tm)
		if err != nil {
			return err
		}
		if err := s.writeJSONLine(resp); err != nil {
			return err
		}
	}
	return nil
}

func missingToolResult(p pendingMCPCall) *message.Tool {
	return &message.Tool{
		ToolCallID: p.ToolCallID,
		Name:       p.ToolName,
		IsError:    true,
		Content:    message.Content{&message.TextBlock{Text: "missing tool result from caller"}},
	}
}

// takeStashedResult removes and returns the stashed tool result for p, matched
// by tool call ID or, when no ID matches, by tool name in stash order.
func (s *cliSession) takeStashedResult(p *pendingMCPCall) *message.Tool {
	s.mu.Lock()
	defer s.mu.Unlock()
	pick := -1
	if p.ToolCallID != "" {
		pick = slices.IndexFunc(s.stashedResults, func(tm *message.Tool) bool {
			return tm.ToolCallID == p.ToolCallID
		})
	}
	if pick == -1 {
		pick = slices.IndexFunc(s.stashedResults, func(tm *message.Tool) bool {
			return normalizeToolName(tm.Name) == p.ToolName
		})
	}
	if pick == -1 {
		return nil
	}
	tm := s.stashedResults[pick]
	s.stashedResults = slices.Delete(s.stashedResults, pick, pick+1)
	return tm
}

// inResultWindow reports whether the resumed turn is still answering the
// tool calls of the parked assistant message.
func (s *cliSession) inResultWindow() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.resultWindow
}

// closeResultWindow discards unused stashed results once claude moves past
// the parked assistant message (a new message or the turn result).
func (s *cliSession) closeResultWindow() {
	s.mu.Lock()
	s.stashedResults = nil
	s.resultWindow = false
	s.mu.Unlock()
}

type turnResult struct {
	sessionID    string
	turnToken    string
	prefixDigest string
	parked       bool
	errored      bool
}

type compactState struct {
	compacted bool
	trigger   string
	preTokens int
}

func formatCompactPrompt(instructions string) string {
	trimmed := strings.TrimSpace(instructions)
	if trimmed == "" {
		return "/compact"
	}
	return "/compact " + trimmed
}

func handleSystemCompactionFrame(ctx context.Context, sessionID string, f protocol.Frame, cs *compactState) {
	if f.Subtype == "status" && f.Status == "compacting" {
		if sw, ok := stream.WriterFromContext(ctx); ok {
			_ = sw.Write(ctx, stream.Event{
				Name: "on_llm_compacting",
				Data: map[string]any{
					"provider":   "claudecode",
					"session_id": sessionID,
				},
			})
		}
		return
	}
	if trigger, preTokens, ok := f.CompactInfo(); ok {
		cs.compacted = true
		if trigger != "" {
			cs.trigger = trigger
		}
		if preTokens > 0 {
			cs.preTokens = preTokens
		}
		if sw, ok := stream.WriterFromContext(ctx); ok {
			_ = sw.Write(ctx, stream.Event{
				Name: "on_llm_compacted",
				Data: map[string]any{
					"provider":   "claudecode",
					"session_id": sessionID,
					"trigger":    trigger,
					"pre_tokens": preTokens,
				},
			})
		}
	}
}

// runCompactTurn sends `/compact` to the active CLI session and drains stdout
// until the compaction turn completes, emitting stream compaction events.
func (s *cliSession) runCompactTurn(ctx context.Context, ch chan readEvent, instructions string) (compactState, error) {
	var cs compactState
	if err := s.sendUserTurn(formatCompactPrompt(instructions), nil); err != nil {
		return cs, err
	}

	for {
		ev, ok, rerr := s.recvEvent(ctx, ch)
		if rerr != nil {
			s.abortTurn(ch)
			return cs, rerr
		}
		if !ok {
			return cs, s.waitExitError("claudecode: cli stream ended during /compact")
		}
		if ev.err != nil {
			return cs, ev.err
		}
		f := ev.frame
		if f.SessionID != "" {
			s.id = f.SessionID
		}
		switch f.Type {
		case "system":
			handleSystemCompactionFrame(ctx, s.id, f, &cs)
		case "control_request", "sdk_control_request":
			resp, _, cerr := handleIncomingControlRequest(f, s.tools, s.allowedNativeTools)
			if cerr != nil {
				return cs, cerr
			}
			if resp != nil {
				if werr := s.writeJSONLine(resp); werr != nil {
					return cs, werr
				}
			}
		case "result":
			if f.IsError {
				msg := f.Result
				if msg == "" && len(f.Errors) > 0 {
					msg = strings.Join(f.Errors, "; ")
				}
				if msg == "" {
					msg = fmt.Sprintf("claudecode: /compact failed (%s)", f.Subtype)
				}
				return cs, errors.New(msg)
			}
			cs.compacted = true
			if cs.trigger == "" {
				cs.trigger = "manual"
			}
			s.mu.Lock()
			s.lastUsed = time.Now()
			s.mu.Unlock()
			return cs, nil
		}
	}
}

// streamTurn reads CLI stdout frames for the current turn and yields Loom
// AssistantChunks until either the turn completes (`result`) or pauses for
// Loom-side tool execution (`mcp_message` `tools/call`).
func (s *cliSession) streamTurn(
	ctx context.Context,
	ch chan readEvent,
	req *llm.Request,
	systemPrompt string,
	priorConvMessages []message.Message,
	ext Session,
	initialCompact compactState,
	onDone func(turnResult),
	yield func(message.AssistantChunk, error) bool,
) {
	defer s.endTurn(ch)
	type streamedTool struct {
		index int
		id    string
		name  string
	}

	type pendingToolBlock struct {
		index int
		id    string
		name  string
		args  strings.Builder
	}

	var (
		msgID             string
		resolvedModel     = req.Model
		stopReason        string
		streamedViaEvents bool
		emittedAnyText    bool
		emittedAnyChunk   bool
		sawMessageStart   bool
		expectedToolCalls int
		sawToolStop       bool
		streamedTools     []streamedTool
		openTools         = make(map[int]*pendingToolBlock)
		parkedCalls       []pendingMCPCall
		turnNonce         = fmt.Sprintf("t%d", s.reqSeq.Add(1))
		agg               = message.NewAssistantAggregator()
		cs                = initialCompact
		promptUsage       *protocol.Usage
	)

	observePrompt := func(parentToolUseID string, u *protocol.Usage) {
		if parentToolUseID != "" || u == nil {
			return
		}
		if u.InputTokens+u.CacheReadInputTokens+u.CacheCreationInputTokens > 0 {
			promptUsage = u
		}
	}

	emitChunk := func(chunk message.AssistantChunk) bool {
		aggCopy := chunk
		agg.Add(&aggCopy)
		if chunk.Reset && len(chunk.Content) == 0 {
			emittedAnyChunk = false
		} else {
			emittedAnyChunk = true
		}
		return yield(chunk, nil)
	}

	emitPendingTool := func(pt *pendingToolBlock) bool {
		expectedToolCalls++
		streamedTools = append(streamedTools, streamedTool{
			index: pt.index,
			id:    pt.id,
			name:  pt.name,
		})
		return emitChunk(message.AssistantChunk{
			BaseChunk: message.BaseChunk{ID: msgID},
			Model:     resolvedModel,
			Content: []message.Block{
				&message.ToolCallChunk{
					Index:     pt.index,
					ID:        pt.id,
					Name:      pt.name,
					ArgsChunk: pt.args.String(),
				},
			},
		})
	}

	flushOpenTools := func() bool {
		if len(openTools) == 0 {
			return true
		}
		indices := make([]int, 0, len(openTools))
		for idx := range openTools {
			indices = append(indices, idx)
		}
		slices.Sort(indices)
		for _, idx := range indices {
			pt := openTools[idx]
			delete(openTools, idx)
			if !emitPendingTool(pt) {
				return false
			}
		}
		return true
	}

	truncatedOpenToolErr := func() error {
		indices := make([]int, 0, len(openTools))
		for idx := range openTools {
			indices = append(indices, idx)
		}
		slices.Sort(indices)
		pt := openTools[indices[0]]
		raw := pt.args.String()
		var parseErr error
		if raw != "" {
			var parsed map[string]any
			parseErr = json.Unmarshal([]byte(raw), &parsed)
		}
		if parseErr == nil {
			parseErr = io.ErrUnexpectedEOF
		}
		return fmt.Errorf(
			"claudecode: tool call truncated before completion (stop_reason=%q): %w",
			stopReason,
			&message.ToolCallArgsError{
				Index:   pt.index,
				ID:      pt.id,
				Name:    pt.name,
				RawArgs: raw,
				Err:     parseErr,
			},
		)
	}

	buildTurnMeta := func(sid string) (string, string, map[string]any) {
		if sid == "" {
			sid = s.id
		}
		prefixMsgs := slicesCopy(priorConvMessages)
		if built, err := agg.Build(); err == nil && built != nil {
			prefixMsgs = append(prefixMsgs, built)
		}
		digest := computePrefixDigest(req, systemPrompt, prefixMsgs, ext, s.allowedNativeTools)
		tok := computeTurnToken(sid, turnNonce, digest)
		meta := map[string]any{
			SessionIDKey:    sid,
			TurnTokenKey:    tok,
			PrefixDigestKey: digest,
		}
		if cs.compacted {
			meta[CompactedKey] = true
			if cs.trigger != "" {
				meta[CompactTriggerKey] = cs.trigger
			}
			if cs.preTokens > 0 {
				meta[CompactPreTokensKey] = cs.preTokens
			}
		}
		return tok, digest, meta
	}

	attachToolID := func(p *pendingMCPCall) {
		if p.ToolCallID != "" {
			return // claude supplied the originating tool_use ID
		}
		for _, st := range streamedTools {
			if st.name == p.ToolName {
				// Match first unused tool call ID with same name.
				alreadyUsed := false
				for _, prev := range parkedCalls {
					if prev.ToolCallID == st.id {
						alreadyUsed = true
						break
					}
				}
				if !alreadyUsed {
					p.ToolCallID = st.id
					return
				}
			}
		}
		if p.ToolCallID == "" {
			p.ToolCallID = fmt.Sprintf("call_%s_%d", turnNonce, len(parkedCalls)+1)
		}
	}

	park := func() bool {
		tok, digest, meta := buildTurnMeta(s.id)
		s.mu.Lock()
		s.parkedCalls = parkedCalls
		s.awaitingResults = true
		s.expectedToken = tok
		s.prefixDigest = digest
		s.lastUsed = time.Now()
		s.mu.Unlock()

		if !yield(message.AssistantChunk{
			BaseChunk:  message.BaseChunk{ID: msgID},
			Model:      resolvedModel,
			Metadata:   meta,
			Done:       true,
			DoneReason: "tool_calls",
		}, nil) {
			onDone(turnResult{errored: true})
			return false
		}

		onDone(turnResult{
			sessionID:    s.id,
			turnToken:    tok,
			prefixDigest: digest,
			parked:       true,
		})
		return true
	}

	for {
		ev, ok, rerr := s.recvEvent(ctx, ch)
		if rerr != nil {
			s.abortTurn(ch)
			onDone(turnResult{errored: true})
			yield(message.AssistantChunk{}, rerr)
			return
		}
		if !ok {
			err := s.waitExitError("claudecode: cli stream ended unexpectedly")
			onDone(turnResult{errored: true})
			yield(message.AssistantChunk{}, err)
			return
		}
		if ev.err != nil {
			onDone(turnResult{errored: true})
			yield(message.AssistantChunk{}, ev.err)
			return
		}

		f := ev.frame
		if f.SessionID != "" {
			s.id = f.SessionID
		}

		switch f.Type {
		case "system":
			if f.Model != "" && resolvedModel == "" {
				resolvedModel = f.Model
			}
			handleSystemCompactionFrame(ctx, s.id, f, &cs)

		case "stream_event":
			// Nested (sub-agent) frames reuse block indexes of the main
			// message; merging them would corrupt its tool-call arguments.
			if f.Event == nil || f.ParentToolUseID != "" {
				continue
			}
			se := f.Event
			switch se.Type {
			case "message_start":
				// A new assistant message means claude finished every tool
				// call of the previous one; leftover stashed results are dead.
				s.closeResultWindow()

				// A message that restarts before any tool_use stop was
				// aborted and re-streamed; discard its partial state and
				// tell downstream aggregators to reset.
				restarted := (sawMessageStart || emittedAnyChunk || len(openTools) > 0) && !sawToolStop
				sawMessageStart = true
				if restarted {
					clear(openTools)
					streamedTools = nil
					expectedToolCalls = 0
					emittedAnyText = false
					streamedViaEvents = false
					stopReason = ""
					msgID = ""
				}
				if se.Message != nil {
					observePrompt(f.ParentToolUseID, se.Message.Usage)
					if se.Message.ID != "" {
						msgID = se.Message.ID
					}
					if se.Message.Model != "" {
						resolvedModel = se.Message.Model
					}
				}
				if restarted && emittedAnyChunk {
					if !emitChunk(message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: msgID},
						Model:     resolvedModel,
						Reset:     true,
					}) {
						onDone(turnResult{errored: true})
						return
					}
				}

			case "content_block_start":
				if se.ContentBlock != nil && se.ContentBlock.Type == "tool_use" {
					streamedViaEvents = true
					normName := normalizeToolName(se.ContentBlock.Name)
					callID := se.ContentBlock.ID
					if callID == "" {
						callID = fmt.Sprintf("call_%s_%d", turnNonce, expectedToolCalls+len(openTools)+1)
					}
					openTools[se.Index] = &pendingToolBlock{
						index: se.Index,
						id:    callID,
						name:  normName,
					}
				}

			case "content_block_delta":
				if se.Delta == nil {
					continue
				}
				switch se.Delta.Type {
				case "text_delta":
					if se.Delta.Text != "" {
						streamedViaEvents = true
						emittedAnyText = true
						if !emitChunk(message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: msgID},
							Model:     resolvedModel,
							Content:   []message.Block{&message.TextBlock{Text: se.Delta.Text}},
						}) {
							onDone(turnResult{errored: true})
							return
						}
					}
				case "thinking_delta":
					if se.Delta.Thinking != "" {
						streamedViaEvents = true
						if !emitChunk(message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: msgID},
							Model:     resolvedModel,
							Content:   []message.Block{&message.ThinkingBlock{Thinking: se.Delta.Thinking}},
						}) {
							onDone(turnResult{errored: true})
							return
						}
					}
				case "input_json_delta":
					if se.Delta.PartialJSON != "" {
						streamedViaEvents = true
						if pt, ok := openTools[se.Index]; ok {
							pt.args.WriteString(se.Delta.PartialJSON)
							continue
						}
						if !emitChunk(message.AssistantChunk{
							BaseChunk: message.BaseChunk{ID: msgID},
							Model:     resolvedModel,
							Content: []message.Block{
								&message.ToolCallChunk{
									Index:     se.Index,
									ArgsChunk: se.Delta.PartialJSON,
								},
							},
						}) {
							onDone(turnResult{errored: true})
							return
						}
					}
				}

			case "content_block_stop":
				if pt, ok := openTools[se.Index]; ok {
					delete(openTools, se.Index)
					if !emitPendingTool(pt) {
						onDone(turnResult{errored: true})
						return
					}
				}

			case "message_delta":
				if se.Delta != nil && se.Delta.StopReason != "" {
					stopReason = se.Delta.StopReason
					if stopReason == "tool_use" {
						if !flushOpenTools() {
							onDone(turnResult{errored: true})
							return
						}
						sawToolStop = true
					}
				}
			}

		case "assistant":
			if f.Message == nil || f.ParentToolUseID != "" {
				continue
			}
			observePrompt(f.ParentToolUseID, f.Message.Usage)
			if f.Message.ID != "" {
				msgID = f.Message.ID
			}
			if f.Message.Model != "" {
				resolvedModel = f.Message.Model
			}
			if f.Message.StopReason != "" {
				stopReason = f.Message.StopReason
				if stopReason == "tool_use" {
					if !flushOpenTools() {
						onDone(turnResult{errored: true})
						return
					}
					sawToolStop = true
				}
			}

			if !streamedViaEvents {
				var blocks []message.Block
				for idx, cb := range f.Message.Content {
					switch cb.Type {
					case "text":
						if cb.Text != "" {
							emittedAnyText = true
							blocks = append(blocks, &message.TextBlock{Text: cb.Text})
						}
					case "thinking":
						if cb.Thinking != "" {
							blocks = append(blocks, &message.ThinkingBlock{Thinking: cb.Thinking})
						}
					case "tool_use":
						expectedToolCalls++
						normName := normalizeToolName(cb.Name)
						callID := cb.ID
						if callID == "" {
							callID = fmt.Sprintf("call_%s_%d", turnNonce, expectedToolCalls)
						}
						streamedTools = append(streamedTools, streamedTool{
							index: idx,
							id:    callID,
							name:  normName,
						})
						argsChunk := "{}"
						if len(cb.Input) > 0 {
							argsChunk = string(cb.Input)
						}
						blocks = append(blocks, &message.ToolCallChunk{
							Index:     idx,
							ID:        callID,
							Name:      normName,
							ArgsChunk: argsChunk,
						})
					}
				}
				if len(blocks) > 0 {
					if !emitChunk(message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: msgID},
						Model:     resolvedModel,
						Content:   blocks,
					}) {
						onDone(turnResult{errored: true})
						return
					}
				}
			}

		case "control_request", "sdk_control_request":
			resp, parked, cerr := handleIncomingControlRequest(f, s.tools, s.allowedNativeTools)
			if cerr != nil {
				onDone(turnResult{errored: true})
				yield(message.AssistantChunk{}, cerr)
				return
			}
			if resp != nil {
				if werr := s.writeJSONLine(resp); werr != nil {
					onDone(turnResult{errored: true})
					yield(message.AssistantChunk{}, werr)
					return
				}
			}
			if parked != nil {
				attachToolID(parked)
				if s.inResultWindow() {
					// A call from the already-parked assistant message: answer
					// it from the caller's results instead of parking again.
					tm := s.takeStashedResult(parked)
					if tm == nil {
						tm = missingToolResult(*parked)
					}
					r, berr := buildMCPToolResultControlResponse(req.Model, *parked, tm)
					if berr == nil {
						berr = s.writeJSONLine(r)
					}
					if berr != nil {
						onDone(turnResult{errored: true})
						yield(message.AssistantChunk{}, berr)
						return
					}
					continue
				}
				// If no stream_event/assistant announced this tool call, emit it now.
				if len(streamedTools) == 0 {
					argsBytes, _ := json.Marshal(parked.Args)
					if !emitChunk(message.AssistantChunk{
						BaseChunk: message.BaseChunk{ID: msgID},
						Model:     resolvedModel,
						Content: []message.Block{
							&message.ToolCallChunk{
								Index:     len(parkedCalls),
								ID:        parked.ToolCallID,
								Name:      parked.ToolName,
								ArgsChunk: string(argsBytes),
							},
						},
					}) {
						onDone(turnResult{errored: true})
						return
					}
					expectedToolCalls++
					sawToolStop = true
				}
				parkedCalls = append(parkedCalls, *parked)
			}

		case "result":
			if f.IsError {
				msg := f.Result
				if msg == "" && len(f.Errors) > 0 {
					msg = strings.Join(f.Errors, "; ")
				}
				if msg == "" {
					msg = fmt.Sprintf("claudecode: cli returned error result (%s)", f.Subtype)
				}
				onDone(turnResult{errored: true})
				yield(message.AssistantChunk{}, errors.New(msg))
				return
			}
			if len(openTools) > 0 {
				err := truncatedOpenToolErr()
				onDone(turnResult{errored: true})
				yield(message.AssistantChunk{}, err)
				return
			}

			if !emittedAnyText && f.Result != "" && len(parkedCalls) == 0 {
				if !emitChunk(message.AssistantChunk{
					BaseChunk: message.BaseChunk{ID: msgID},
					Model:     resolvedModel,
					Content:   []message.Block{&message.TextBlock{Text: f.Result}},
				}) {
					onDone(turnResult{errored: true})
					return
				}
			}

			s.closeResultWindow()

			reason := stopReason
			if reason == "" {
				reason = "end_turn"
			}
			tok, digest, meta := buildTurnMeta(f.SessionID)
			metrics := toTokenMetrics(withLatestPrompt(f.Usage, promptUsage), f.DurationMS, f.TotalCostUSD)
			s.mu.Lock()
			s.expectedToken = tok
			s.prefixDigest = digest
			s.lastUsed = time.Now()
			s.mu.Unlock()

			if !yield(message.AssistantChunk{
				BaseChunk:  message.BaseChunk{ID: msgID},
				Model:      resolvedModel,
				Metadata:   meta,
				Metrics:    metrics,
				Done:       true,
				DoneReason: reason,
			}, nil) {
				onDone(turnResult{errored: true})
				return
			}

			onDone(turnResult{
				sessionID:    s.id,
				turnToken:    tok,
				prefixDigest: digest,
				parked:       false,
			})
			return
		}

		// Park as soon as the model stops for tool calls: every tool_use block
		// is complete by message_delta, so the caller has all calls. claude
		// sends tools/call requests only as it executes each tool (one at a
		// time for non-read-only tools), so they are not awaited here; later
		// ones join the parked calls or are answered from stashed results.
		if sawToolStop && expectedToolCalls > 0 {
			park()
			return
		}
	}
}

func truncateForErr(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}

func slicesCopy[T any](in []T) []T {
	if len(in) == 0 {
		return nil
	}
	out := make([]T, len(in))
	copy(out, in)
	return out
}
