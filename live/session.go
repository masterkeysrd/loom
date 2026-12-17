package live

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/tool"
)

// ErrSessionClosed is returned when operations are attempted on a closed [Session].
var ErrSessionClosed = errors.New("live: session is closed")

type sessionOptions struct {
	ctx           context.Context
	transport     Transport
	sourceName    string
	profile       *profile.Profile
	tools         []*tool.Tool
	autoTools     bool
	recordHistory bool
	initialHist   message.MessageList
}

type inFlightCall struct {
	cancel    context.CancelFunc
	cancelled atomic.Bool
}

type boundToolCall struct {
	call    *message.ToolCall
	key     string
	entry   *inFlightCall
	callCtx context.Context
}

type transportEventItem struct {
	event Event
	err   error
}

// Session represents an active full-duplex bidirectional live session over a
// [Transport]. It serializes concurrent outbound writes, forwards inbound
// events to any [stream.Writer] in the session context, estimates token costs
// via [profile.Profile], optionally captures conversation history, and
// optionally executes bound [*tool.Tool] calls automatically with support for
// cancellation via [*ToolCancelEvent] and [*InterruptedEvent].
type Session struct {
	ctx           context.Context
	cancel        context.CancelFunc
	transport     Transport
	sourceName    string
	profile       *profile.Profile
	toolContainer *tool.Container
	boundTools    map[string]struct{}
	autoTools     bool
	recordHistory bool

	sendMu sync.Mutex

	histMu       sync.Mutex
	history      message.MessageList
	lastUserText string

	inFlightMu sync.Mutex
	inFlight   map[string]*inFlightCall
	anonSeq    atomic.Uint64

	wg        sync.WaitGroup
	closed    atomic.Bool
	closeOnce sync.Once
	closeErr  error
}

func newSession(opts sessionOptions) *Session {
	baseCtx := opts.ctx
	if baseCtx == nil {
		baseCtx = context.Background()
	}
	ctx, cancel := context.WithCancel(baseCtx)

	var container *tool.Container
	var bound map[string]struct{}
	if len(opts.tools) > 0 {
		container = tool.NewContainer(opts.tools...)
		bound = make(map[string]struct{}, len(opts.tools))
		for _, t := range opts.tools {
			if t != nil {
				bound[t.Definition.Name] = struct{}{}
			}
		}
	}

	var hist message.MessageList
	if opts.recordHistory && len(opts.initialHist) > 0 {
		hist = make(message.MessageList, len(opts.initialHist))
		for i, msg := range opts.initialHist {
			hist[i] = message.CloneMessage(msg)
		}
	}

	return &Session{
		ctx:           ctx,
		cancel:        cancel,
		transport:     opts.transport,
		sourceName:    opts.sourceName,
		profile:       opts.profile,
		toolContainer: container,
		boundTools:    bound,
		autoTools:     opts.autoTools,
		recordHistory: opts.recordHistory,
		history:       hist,
		inFlight:      make(map[string]*inFlightCall),
	}
}

// Send transmits one or more [message.Message] values to the remote session.
// Concurrent calls to Send (for example, microphone audio chunks alongside
// automatic tool responses) are serialized safely on the underlying transport.
func (s *Session) Send(ctx context.Context, msgs ...message.Message) error {
	if s == nil {
		return errors.New("live: session is nil")
	}
	if s.closed.Load() {
		return ErrSessionClosed
	}
	if len(msgs) == 0 {
		return nil
	}

	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.closed.Load() {
		return ErrSessionClosed
	}

	if err := s.transport.Send(ctx, msgs...); err != nil {
		return err
	}

	if s.recordHistory {
		s.recordSentMessages(msgs)
	}
	return nil
}

// Commit signals the end of the current user input turn to the remote session
// when manual turn detection is used.
func (s *Session) Commit(ctx context.Context) error {
	if s == nil {
		return errors.New("live: session is nil")
	}
	if s.closed.Load() {
		return ErrSessionClosed
	}

	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.closed.Load() {
		return ErrSessionClosed
	}
	return s.transport.Commit(ctx)
}

// Interrupt cancels any in-flight automatic tool executions and sends an
// explicit interruption signal to the remote session.
func (s *Session) Interrupt(ctx context.Context) error {
	if s == nil {
		return errors.New("live: session is nil")
	}
	if s.closed.Load() {
		return ErrSessionClosed
	}

	s.cancelAllTools()

	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.closed.Load() {
		return ErrSessionClosed
	}
	return s.transport.Interrupt(ctx)
}

// Events returns an iterator over inbound [Event] values from the session
// transport (and synthesized [*ToolResultEvent] values when auto-tools are
// enabled). Events are enriched with cost estimates, forwarded to any
// [stream.Writer] in the session context, and optionally recorded into history.
func (s *Session) Events() iter.Seq2[Event, error] {
	if s == nil {
		return func(func(Event, error) bool) {}
	}

	return func(yield func(Event, error) bool) {
		sw, hasWriter := stream.WriterFromContext(s.ctx)
		writeCtx := s.ctx
		if hasWriter {
			writeCtx = stream.WithMetadata(s.ctx, stream.Metadata{Source: "live:" + s.sourceName})
		}

		var agg *message.AssistantAggregator
		if s.recordHistory {
			agg = message.NewAssistantAggregator()
		}

		if !s.autoTools || s.toolContainer == nil {
			for ev, err := range s.transport.Events() {
				if err != nil {
					if !yield(ev, err) {
						return
					}
					continue
				}
				s.processEvent(ev, agg, sw, hasWriter, writeCtx)
				if !yield(ev, nil) {
					return
				}
			}
			return
		}

		loopCtx, loopCancel := context.WithCancel(s.ctx)
		defer loopCancel()

		transportCh := make(chan transportEventItem, 16)
		toolEventCh := make(chan Event, 16)

		go func() {
			defer close(transportCh)
			for ev, err := range s.transport.Events() {
				select {
				case transportCh <- transportEventItem{event: ev, err: err}:
				case <-loopCtx.Done():
					return
				}
			}
		}()

		var lastTransportErr error
		var doneTools chan struct{}

		for {
			select {
			case item, ok := <-transportCh:
				if !ok {
					transportCh = nil
					if s.ctx.Err() != nil || lastTransportErr != nil {
						drainToolEvents(toolEventCh, agg, sw, hasWriter, writeCtx, s, yield)
						return
					}
					doneTools = make(chan struct{})
					go func() {
						s.wg.Wait()
						close(doneTools)
					}()
					continue
				}
				if item.err != nil {
					lastTransportErr = item.err
					if !yield(item.event, item.err) {
						return
					}
					continue
				}
				lastTransportErr = nil
				s.processEvent(item.event, agg, sw, hasWriter, writeCtx)
				if !yield(item.event, nil) {
					return
				}
				if chunkEv, ok := item.event.(*ChunkEvent); ok {
					s.dispatchAutoTools(chunkEv, loopCtx, toolEventCh)
				}

			case ev := <-toolEventCh:
				s.processEvent(ev, agg, sw, hasWriter, writeCtx)
				if !yield(ev, nil) {
					return
				}

			case <-doneTools:
				drainToolEvents(toolEventCh, agg, sw, hasWriter, writeCtx, s, yield)
				return
			}
		}
	}
}

// History returns a deep clone of the conversation messages captured during the
// session when [Model.WithHistory] is enabled.
func (s *Session) History() message.MessageList {
	if s == nil {
		return nil
	}
	s.histMu.Lock()
	defer s.histMu.Unlock()

	if len(s.history) == 0 {
		return nil
	}
	out := make(message.MessageList, len(s.history))
	for i, msg := range s.history {
		out[i] = message.CloneMessage(msg)
	}
	return out
}

// Close cancels the session context and any in-flight automatic tool calls,
// waits for background tool execution goroutines to exit, and closes the
// underlying [Transport]. Close is idempotent.
func (s *Session) Close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		s.cancelAllTools()
		if s.cancel != nil {
			s.cancel()
		}
		s.wg.Wait()

		s.sendMu.Lock()
		s.closeErr = s.transport.Close()
		s.sendMu.Unlock()
	})
	return s.closeErr
}

func drainToolEvents(
	toolEventCh <-chan Event,
	agg *message.AssistantAggregator,
	sw stream.Writer,
	hasWriter bool,
	writeCtx context.Context,
	s *Session,
	yield func(Event, error) bool,
) bool {
	for {
		select {
		case ev := <-toolEventCh:
			s.processEvent(ev, agg, sw, hasWriter, writeCtx)
			if !yield(ev, nil) {
				return false
			}
		default:
			return true
		}
	}
}

func (s *Session) processEvent(
	ev Event,
	agg *message.AssistantAggregator,
	sw stream.Writer,
	hasWriter bool,
	writeCtx context.Context,
) {
	if ev == nil {
		return
	}

	switch e := ev.(type) {
	case *ChunkEvent:
		s.estimateCost(e.Chunk.Metrics)
		if hasWriter {
			_ = sw.Write(writeCtx, message.CloneAssistantChunk(e.Chunk))
		}
		if agg != nil {
			agg.Add(&e.Chunk)
		}
	case *TurnCompleteEvent:
		s.estimateCost(e.Metrics)
		if hasWriter {
			_ = sw.Write(writeCtx, stream.Event{Name: "on_live_event", Data: ev})
		}
		if agg != nil {
			s.flushAssistantHistory(agg, e.Metrics, true)
		}
	case *InterruptedEvent:
		s.cancelAllTools()
		if hasWriter {
			_ = sw.Write(writeCtx, stream.Event{Name: "on_live_event", Data: ev})
		}
		if agg != nil {
			s.flushAssistantHistory(agg, nil, false)
		}
	case *ToolCancelEvent:
		s.cancelTools(e.IDs)
		if hasWriter {
			_ = sw.Write(writeCtx, stream.Event{Name: "on_live_event", Data: ev})
		}
	case *TranscriptEvent:
		if hasWriter {
			_ = sw.Write(writeCtx, stream.Event{Name: "on_live_event", Data: ev})
		}
		if s.recordHistory && e.Role == message.RoleUser && e.Final && e.Text != "" {
			s.recordUserTranscript(e.Text)
		}
	default:
		if hasWriter {
			_ = sw.Write(writeCtx, stream.Event{Name: "on_live_event", Data: ev})
		}
	}
}

func (s *Session) estimateCost(metrics *message.TokenMetrics) {
	if metrics == nil || s.profile == nil {
		return
	}
	est := s.profile.Estimate(metrics.Tokens)
	metrics.Cost = est.Details
	metrics.TotalCost = est.Total
	metrics.CostTier = est.Tier
	metrics.Priced = est.Priced
}

func (s *Session) flushAssistantHistory(agg *message.AssistantAggregator, turnMetrics *message.TokenMetrics, done bool) {
	msg, err := agg.Build()
	agg.Reset()
	if err != nil || msg == nil || len(msg.Content) == 0 {
		return
	}
	if msg.Metrics == nil && turnMetrics != nil {
		mc := *turnMetrics
		msg.Metrics = &mc
	}
	if done {
		msg.Done = true
	}

	s.histMu.Lock()
	s.history = append(s.history, msg)
	s.lastUserText = ""
	s.histMu.Unlock()
}

func (s *Session) recordUserTranscript(text string) {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return
	}

	s.histMu.Lock()
	defer s.histMu.Unlock()

	if s.lastUserText != "" && s.lastUserText == trimmed {
		s.lastUserText = ""
		return
	}
	s.lastUserText = ""
	s.history = append(s.history, message.NewUserText(text))
}

func (s *Session) recordSentMessages(msgs []message.Message) {
	s.histMu.Lock()
	defer s.histMu.Unlock()

	for _, msg := range msgs {
		if msg == nil {
			continue
		}
		switch m := msg.(type) {
		case *message.User:
			if isRealtimeAudioOnly(m) {
				continue
			}
			s.history = append(s.history, message.CloneMessage(m))
			if txt := strings.TrimSpace(m.Content.Text()); txt != "" {
				s.lastUserText = txt
			}
		case *message.Tool:
			s.history = append(s.history, message.CloneMessage(m))
		}
	}
}

func isRealtimeAudioOnly(u *message.User) bool {
	if u == nil || len(u.Content) == 0 {
		return true
	}
	for _, blk := range u.Content {
		aud, ok := blk.(*message.AudioBlock)
		if !ok {
			return false
		}
		if aud.Transcript != "" || aud.URL != "" {
			return false
		}
	}
	return true
}

func (s *Session) dispatchAutoTools(chunkEv *ChunkEvent, loopCtx context.Context, toolEventCh chan<- Event) {
	if chunkEv == nil || s.closed.Load() {
		return
	}

	var batch []boundToolCall
	for _, blk := range chunkEv.Chunk.Content {
		tc, ok := blk.(*message.ToolCall)
		if !ok || tc == nil {
			continue
		}
		if _, bound := s.boundTools[tc.Name]; !bound {
			continue
		}

		cloned, ok := message.CloneBlock(tc).(*message.ToolCall)
		if !ok {
			continue
		}

		key := tc.ID
		if key == "" {
			key = fmt.Sprintf("__live_anon_%d", s.anonSeq.Add(1))
		}
		callCtx, cancel := context.WithCancel(s.ctx)
		entry := &inFlightCall{cancel: cancel}

		batch = append(batch, boundToolCall{
			call:    cloned,
			key:     key,
			entry:   entry,
			callCtx: callCtx,
		})
	}

	if len(batch) == 0 {
		return
	}

	s.inFlightMu.Lock()
	if s.closed.Load() {
		s.inFlightMu.Unlock()
		for _, item := range batch {
			item.entry.cancel()
		}
		return
	}
	for _, item := range batch {
		s.inFlight[item.key] = item.entry
	}
	s.inFlightMu.Unlock()

	s.wg.Add(1)
	go func() {
		defer s.wg.Done()

		slotResults := make([]*message.Tool, len(batch))
		var batchWG sync.WaitGroup
		for i, item := range batch {
			batchWG.Add(1)
			go func(idx int, b boundToolCall) {
				defer batchWG.Done()
				defer b.entry.cancel()

				if b.entry.cancelled.Load() || b.callCtx.Err() != nil || s.closed.Load() {
					s.removeInFlight(b.key, b.entry)
					return
				}

				res, err := s.toolContainer.Call(b.callCtx, b.call)
				s.removeInFlight(b.key, b.entry)

				if b.entry.cancelled.Load() || b.callCtx.Err() != nil || s.closed.Load() {
					return
				}
				if err != nil {
					res = &message.Tool{
						ToolCallID: b.call.ID,
						Name:       b.call.Name,
						IsError:    true,
						Content:    message.Content{&message.TextBlock{Text: err.Error()}},
					}
				}
				slotResults[idx] = res
			}(i, item)
		}
		batchWG.Wait()

		var results []*message.Tool
		for _, r := range slotResults {
			if r != nil {
				results = append(results, r)
			}
		}
		if len(results) == 0 || s.closed.Load() || s.ctx.Err() != nil {
			return
		}

		msgs := make([]message.Message, len(results))
		for i, r := range results {
			msgs[i] = r
		}
		if err := s.Send(s.ctx, msgs...); err != nil {
			return
		}
		if s.closed.Load() || s.ctx.Err() != nil {
			return
		}

		ev := &ToolResultEvent{Results: results}
		select {
		case toolEventCh <- ev:
		case <-loopCtx.Done():
		case <-s.ctx.Done():
		}
	}()
}

func (s *Session) removeInFlight(key string, entry *inFlightCall) {
	s.inFlightMu.Lock()
	if cur, ok := s.inFlight[key]; ok && cur == entry {
		delete(s.inFlight, key)
	}
	s.inFlightMu.Unlock()
}

func (s *Session) cancelTools(ids []string) {
	if len(ids) == 0 {
		return
	}
	s.inFlightMu.Lock()
	toCancel := make([]*inFlightCall, 0, len(ids))
	for _, id := range ids {
		if entry, ok := s.inFlight[id]; ok {
			entry.cancelled.Store(true)
			toCancel = append(toCancel, entry)
			delete(s.inFlight, id)
		}
	}
	s.inFlightMu.Unlock()

	for _, entry := range toCancel {
		entry.cancel()
	}
}

func (s *Session) cancelAllTools() {
	s.inFlightMu.Lock()
	toCancel := make([]*inFlightCall, 0, len(s.inFlight))
	for id, entry := range s.inFlight {
		entry.cancelled.Store(true)
		toCancel = append(toCancel, entry)
		delete(s.inFlight, id)
	}
	s.inFlightMu.Unlock()

	for _, entry := range toCancel {
		entry.cancel()
	}
}
