package live_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/telemetry"
	"github.com/masterkeysrd/loom/tool"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

type testExt struct {
	id  string
	val string
}

func (e testExt) ExtensionID() string { return e.id }

type mockProvider struct {
	name     string
	profiles map[string]profile.Profile
	connect  func(ctx context.Context, req *live.ConnectRequest) (live.Transport, error)
}

func (p *mockProvider) Name() string { return p.name }

func (p *mockProvider) ConnectLive(ctx context.Context, req *live.ConnectRequest) (live.Transport, error) {
	return p.connect(ctx, req)
}

func (p *mockProvider) GetProfile(id string) (profile.Profile, bool) {
	if p.profiles == nil {
		return profile.Profile{}, false
	}
	prof, ok := p.profiles[id]
	return prof, ok
}

type mockTransport struct {
	mu          sync.Mutex
	sent        [][]message.Message
	commits     int
	interrupts  int
	closedCount int
	closeErr    error
	sendErr     error
	sendHook    func(ctx context.Context, msgs ...message.Message) error
	eventsFunc  func() iter.Seq2[live.Event, error]
	closeCh     chan struct{}
	closeOnce   sync.Once
}

func newMockTransport() *mockTransport {
	return &mockTransport{
		closeCh: make(chan struct{}),
	}
}

func (t *mockTransport) Send(ctx context.Context, msgs ...message.Message) error {
	if t.sendHook != nil {
		if err := t.sendHook(ctx, msgs...); err != nil {
			return err
		}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.sendErr != nil {
		return t.sendErr
	}
	cp := make([]message.Message, len(msgs))
	for i, m := range msgs {
		cp[i] = message.CloneMessage(m)
	}
	t.sent = append(t.sent, cp)
	return nil
}

func (t *mockTransport) Commit(context.Context) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.commits++
	return nil
}

func (t *mockTransport) Interrupt(context.Context) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.interrupts++
	return nil
}

func (t *mockTransport) Events() iter.Seq2[live.Event, error] {
	if t.eventsFunc != nil {
		return t.eventsFunc()
	}
	return func(func(live.Event, error) bool) {}
}

func (t *mockTransport) Close() error {
	t.mu.Lock()
	t.closedCount++
	err := t.closeErr
	t.mu.Unlock()
	t.closeOnce.Do(func() {
		close(t.closeCh)
	})
	return err
}

func (t *mockTransport) sentMessages() []message.Message {
	t.mu.Lock()
	defer t.mu.Unlock()
	var out []message.Message
	for _, batch := range t.sent {
		out = append(out, batch...)
	}
	return out
}

type recordedStreamItem struct {
	source string
	data   any
}

type mockStreamWriter struct {
	mu    sync.Mutex
	items []recordedStreamItem
}

func (w *mockStreamWriter) Write(ctx context.Context, data any) error {
	md, _ := stream.MetadataFromContext(ctx)
	w.mu.Lock()
	w.items = append(w.items, recordedStreamItem{
		source: md.Source,
		data:   data,
	})
	w.mu.Unlock()
	return nil
}

func (w *mockStreamWriter) snapshot() []recordedStreamItem {
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make([]recordedStreamItem, len(w.items))
	copy(out, w.items)
	return out
}

func TestAudioFormatMIMEType(t *testing.T) {
	tests := []struct {
		name   string
		format live.AudioFormat
		want   string
	}{
		{
			name:   "empty",
			format: live.AudioFormat{},
			want:   "",
		},
		{
			name:   "rate only defaults to pcm",
			format: live.AudioFormat{SampleRate: 16000},
			want:   "audio/pcm;rate=16000",
		},
		{
			name:   "pcm16 with rate",
			format: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000, Channels: 1},
			want:   "audio/pcm;rate=24000",
		},
		{
			name:   "pcm16 without rate",
			format: live.AudioFormat{Encoding: "pcm16"},
			want:   "audio/pcm",
		},
		{
			name:   "l16 with rate",
			format: live.AudioFormat{Encoding: "L16", SampleRate: 16000},
			want:   "audio/pcm;rate=16000",
		},
		{
			name:   "pcmu",
			format: live.AudioFormat{Encoding: "pcmu"},
			want:   "audio/pcmu",
		},
		{
			name:   "pcma",
			format: live.AudioFormat{Encoding: "pcma"},
			want:   "audio/pcma",
		},
		{
			name:   "already mime type",
			format: live.AudioFormat{Encoding: "audio/opus"},
			want:   "audio/opus",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.format.MIMEType(); got != tc.want {
				t.Fatalf("MIMEType() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestModelConnectAndMerging(t *testing.T) {
	if _, err := live.NewModel(nil, "gemini-live", nil); err == nil {
		t.Fatal("expected error for nil provider")
	}
	if _, err := live.NewModel(&mockProvider{name: "mock"}, "", nil); err == nil {
		t.Fatal("expected error for empty model name")
	}

	toolA, err := tool.New("tool_a", "Tool A", "first tool", func(context.Context, struct{}) (string, error) {
		return "a", nil
	})
	if err != nil {
		t.Fatalf("tool.New failed: %v", err)
	}
	toolDefB := tool.Definition{Name: "tool_b", Description: "second tool"}
	toolDefC := tool.Definition{Name: "tool_c", Description: "request tool"}

	var captured []*live.ConnectRequest
	prov := &mockProvider{
		name: "google-genai",
		profiles: map[string]profile.Profile{
			"gemini-2.5-flash-live": {
				ID:   "gemini-2.5-flash-live",
				Name: "gemini-2.5-flash-live",
			},
		},
		connect: func(_ context.Context, req *live.ConnectRequest) (live.Transport, error) {
			captured = append(captured, req)
			return newMockTransport(), nil
		},
	}

	interruptibleTrue := true
	interruptibleFalse := false

	var mwOrder []string
	mw1 := func(next live.Connector) live.Connector {
		return func(ctx context.Context, req *live.ConnectRequest) (live.Transport, error) {
			mwOrder = append(mwOrder, "mw1_before")
			tr, err := next(ctx, req)
			mwOrder = append(mwOrder, "mw1_after")
			return tr, err
		}
	}
	mw2 := func(next live.Connector) live.Connector {
		return func(ctx context.Context, req *live.ConnectRequest) (live.Transport, error) {
			mwOrder = append(mwOrder, "mw2_before")
			tr, err := next(ctx, req)
			mwOrder = append(mwOrder, "mw2_after")
			return tr, err
		}
	}

	baseModel, err := live.NewModel(prov, "gemini-2.5-flash-live", &live.ModelConfig{
		Instructions: "base instructions",
		Config: live.SessionConfig{
			Modalities:   []profile.Modality{profile.ModalityAudio},
			Voice:        "Kore",
			InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 16000, Channels: 1},
			OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000, Channels: 1},
			TranscribeIn: true,
			TurnDetection: &live.TurnDetection{
				Mode:            "auto",
				SilenceDuration: 500 * time.Millisecond,
				Interruptible:   &interruptibleTrue,
			},
		},
		Extensions: map[string]live.Extension{
			"ext1": testExt{id: "ext1", val: "base1"},
			"ext2": testExt{id: "ext2", val: "base2"},
		},
	})
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}
	if baseModel.Profile() == nil || baseModel.Profile().ID != "gemini-2.5-flash-live" {
		t.Fatalf("expected profile lookup from provider, got %+v", baseModel.Profile())
	}

	configured := baseModel.
		BindTools(toolA).
		BindToolDefs(toolDefB).
		WithMiddleware(mw1, mw2).
		WithExtension(testExt{id: "ext3", val: "added"})

	// Verify baseModel was not mutated.
	if len(baseModel.Config().Extensions) != 2 {
		t.Fatalf("expected baseModel extensions untouched, got %d", len(baseModel.Config().Extensions))
	}

	// 1. Connect with nil request -> uses ModelConfig defaults.
	sess1, err := configured.Connect(context.Background(), nil)
	if err != nil {
		t.Fatalf("Connect(nil) failed: %v", err)
	}
	defer func() { _ = sess1.Close() }()

	if !reflect.DeepEqual(mwOrder, []string{"mw1_before", "mw2_before", "mw2_after", "mw1_after"}) {
		t.Fatalf("unexpected middleware order: %v", mwOrder)
	}

	req1 := captured[0]
	if req1.Model != "gemini-2.5-flash-live" {
		t.Fatalf("unexpected model %q", req1.Model)
	}
	if req1.Input.Instructions != "base instructions" {
		t.Fatalf("unexpected instructions %q", req1.Input.Instructions)
	}
	if len(req1.Input.Tools) != 2 || req1.Input.Tools[0].Name != "tool_a" || req1.Input.Tools[1].Name != "tool_b" {
		t.Fatalf("unexpected merged tools: %+v", req1.Input.Tools)
	}
	if req1.Config.Voice != "Kore" || !req1.Config.TranscribeIn {
		t.Fatalf("unexpected config: %+v", req1.Config)
	}
	if len(req1.Extensions) != 3 {
		t.Fatalf("expected 3 extensions, got %d", len(req1.Extensions))
	}

	// 2. Connect with override request -> merges without mutating caller req.
	callerReq := &live.ConnectRequest{
		Model: "gemini-live-custom",
		Input: live.SessionInput{
			Instructions: "override instructions",
			Tools:        []tool.Definition{toolDefC},
			History:      message.MessageList{message.NewUserText("prior turn")},
		},
		Config: live.SessionConfig{
			Modalities:    []profile.Modality{profile.ModalityText, profile.ModalityAudio},
			Voice:         "Puck",
			OutputFormat:  live.AudioFormat{Encoding: "pcmu"},
			TranscribeOut: true,
			TurnDetection: &live.TurnDetection{
				Mode:          "manual",
				Interruptible: &interruptibleFalse,
			},
		},
		Extensions: map[string]live.Extension{
			"ext2": testExt{id: "ext2", val: "override2"},
		},
	}

	sess2, err := configured.Connect(context.Background(), callerReq)
	if err != nil {
		t.Fatalf("Connect(callerReq) failed: %v", err)
	}
	defer func() { _ = sess2.Close() }()

	// Caller request must remain unchanged.
	if len(callerReq.Input.Tools) != 1 || callerReq.Input.Tools[0].Name != "tool_c" {
		t.Fatalf("caller request tools mutated: %+v", callerReq.Input.Tools)
	}
	if len(callerReq.Extensions) != 1 {
		t.Fatalf("caller request extensions mutated: %+v", callerReq.Extensions)
	}
	if callerReq.Config.InputFormat.SampleRate != 0 {
		t.Fatalf("caller request config mutated: %+v", callerReq.Config)
	}

	req2 := captured[1]
	if req2.Model != "gemini-live-custom" {
		t.Fatalf("unexpected override model %q", req2.Model)
	}
	if req2.Input.Instructions != "override instructions" {
		t.Fatalf("unexpected override instructions %q", req2.Input.Instructions)
	}
	if len(req2.Input.Tools) != 3 {
		t.Fatalf("expected 3 merged tools, got %d", len(req2.Input.Tools))
	}
	if req2.Config.Voice != "Puck" || !req2.Config.TranscribeIn || !req2.Config.TranscribeOut {
		t.Fatalf("unexpected merged config: %+v", req2.Config)
	}
	if req2.Config.InputFormat.SampleRate != 16000 {
		t.Fatalf("expected inherited InputFormat SampleRate 16000, got %+v", req2.Config.InputFormat)
	}
	if req2.Config.OutputFormat.Encoding != "pcmu" || req2.Config.OutputFormat.SampleRate != 24000 {
		t.Fatalf("unexpected merged OutputFormat: %+v", req2.Config.OutputFormat)
	}
	if req2.Config.TurnDetection == nil || req2.Config.TurnDetection.Mode != "manual" ||
		req2.Config.TurnDetection.SilenceDuration != 500*time.Millisecond ||
		req2.Config.TurnDetection.Interruptible == nil || *req2.Config.TurnDetection.Interruptible {
		t.Fatalf("unexpected merged TurnDetection: %+v", req2.Config.TurnDetection)
	}
	if req2.Extensions["ext2"].(testExt).val != "override2" || req2.Extensions["ext1"].(testExt).val != "base1" {
		t.Fatalf("unexpected merged extensions: %+v", req2.Extensions)
	}
}

func TestSessionControlsConcurrentSendsAndIdempotentClose(t *testing.T) {
	tr := newMockTransport()
	prov := &mockProvider{
		name: "openai",
		connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
			return tr, nil
		},
	}

	m, err := live.NewModel(prov, "gpt-realtime", nil)
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}

	sess, err := m.Connect(context.Background(), nil)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			msg := message.NewUser(&message.AudioBlock{
				Data:     []byte{byte(idx)},
				MIMEType: "audio/pcm;rate=24000",
			})
			if sendErr := sess.Send(context.Background(), msg); sendErr != nil {
				t.Errorf("concurrent Send failed: %v", sendErr)
			}
		}(i)
	}
	wg.Wait()

	if err := sess.Commit(context.Background()); err != nil {
		t.Fatalf("Commit failed: %v", err)
	}
	if err := sess.Interrupt(context.Background()); err != nil {
		t.Fatalf("Interrupt failed: %v", err)
	}

	if got := len(tr.sentMessages()); got != 20 {
		t.Fatalf("expected 20 sent messages, got %d", got)
	}

	tr.mu.Lock()
	commits := tr.commits
	interrupts := tr.interrupts
	tr.mu.Unlock()
	if commits != 1 || interrupts != 1 {
		t.Fatalf("expected 1 commit and 1 interrupt, got %d / %d", commits, interrupts)
	}

	// Idempotent Close
	if err := sess.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}
	if err := sess.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}

	tr.mu.Lock()
	closedCount := tr.closedCount
	tr.mu.Unlock()
	if closedCount != 1 {
		t.Fatalf("expected transport.Close called once, got %d", closedCount)
	}

	if err := sess.Send(context.Background(), message.NewUserText("after close")); !errors.Is(err, live.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed on Send after Close, got %v", err)
	}
	if err := sess.Commit(context.Background()); !errors.Is(err, live.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed on Commit after Close, got %v", err)
	}
	if err := sess.Interrupt(context.Background()); !errors.Is(err, live.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed on Interrupt after Close, got %v", err)
	}
}

func TestEventsStreamForwardingAndCostEstimation(t *testing.T) {
	tr := newMockTransport()
	tr.eventsFunc = func() iter.Seq2[live.Event, error] {
		return func(yield func(live.Event, error) bool) {
			events := []live.Event{
				&live.ReadyEvent{SessionID: "sess-1"},
				&live.VADEvent{Speaking: true},
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{
							&message.TextBlock{Text: "Hello!"},
						},
						Metrics: &message.TokenMetrics{
							TotalTokens: 150,
							Tokens: message.TokenDetails{
								Input:  100,
								Output: 50,
							},
						},
					},
				},
				&live.TurnCompleteEvent{
					Metrics: &message.TokenMetrics{
						TotalTokens: 150,
						Tokens: message.TokenDetails{
							Input:  100,
							Output: 50,
						},
					},
				},
			}
			for _, ev := range events {
				if !yield(ev, nil) {
					return
				}
			}
		}
	}

	prov := &mockProvider{
		name: "openai",
		connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
			return tr, nil
		},
	}

	prof := &profile.Profile{
		ID:   "gpt-realtime",
		Name: "gpt-realtime",
		Pricing: profile.Pricing{
			Input:  2.0,  // $2 / 1M input tokens
			Output: 10.0, // $10 / 1M output tokens
		},
	}

	m, err := live.NewModel(prov, "gpt-realtime", nil)
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}
	m = m.WithProfile(prof)

	sw := &mockStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	sess, err := m.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	var received []live.Event
	for ev, err := range sess.Events() {
		if err != nil {
			t.Fatalf("unexpected event error: %v", err)
		}
		received = append(received, ev)
	}

	if len(received) != 4 {
		t.Fatalf("expected 4 events, got %d", len(received))
	}

	// Verify cost estimation on ChunkEvent and TurnCompleteEvent.
	// 100 * 2.0 * 1000 + 50 * 10.0 * 1000 = 200_000 + 500_000 = 700_000 nano-dollars.
	chunkEv := received[2].(*live.ChunkEvent)
	if !chunkEv.Chunk.Metrics.Priced || chunkEv.Chunk.Metrics.TotalCost != 700_000 {
		t.Fatalf("unexpected chunk cost metrics: %+v", chunkEv.Chunk.Metrics)
	}
	turnEv := received[3].(*live.TurnCompleteEvent)
	if !turnEv.Metrics.Priced || turnEv.Metrics.TotalCost != 700_000 {
		t.Fatalf("unexpected turn cost metrics: %+v", turnEv.Metrics)
	}

	// Verify stream.Writer received AssistantChunk + on_live_event with Source "live:gpt-realtime".
	streamItems := sw.snapshot()
	if len(streamItems) != 4 {
		t.Fatalf("expected 4 stream items, got %d", len(streamItems))
	}
	for i, item := range streamItems {
		if item.source != "live:gpt-realtime" {
			t.Fatalf("item %d source = %q, want %q", i, item.source, "live:gpt-realtime")
		}
	}
	if _, ok := streamItems[0].data.(stream.Event); !ok {
		t.Fatalf("expected ReadyEvent wrapped as stream.Event, got %T", streamItems[0].data)
	}
	if le := streamItems[0].data.(stream.Event); le.Name != "on_live_event" {
		t.Fatalf("expected on_live_event, got %q", le.Name)
	}
	if ac, ok := streamItems[2].data.(message.AssistantChunk); !ok || ac.Content.Text() != "Hello!" {
		t.Fatalf("expected message.AssistantChunk with text Hello!, got %#v", streamItems[2].data)
	}
	if le, ok := streamItems[3].data.(stream.Event); !ok || le.Name != "on_live_event" {
		t.Fatalf("expected TurnCompleteEvent wrapped as on_live_event, got %#v", streamItems[3].data)
	}
}

func TestSessionHistoryRecording(t *testing.T) {
	tr := newMockTransport()
	tr.eventsFunc = func() iter.Seq2[live.Event, error] {
		return func(yield func(live.Event, error) bool) {
			events := []live.Event{
				// Echoed final transcript matching the text user message just sent -> deduplicated.
				&live.TranscriptEvent{Role: message.RoleUser, Text: "Hello text", Final: true},
				// Partial user transcript -> ignored.
				&live.TranscriptEvent{Role: message.RoleUser, Text: "Voice", Final: false},
				// Assistant text + audio chunks -> aggregated into Assistant on TurnCompleteEvent.
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "Hi "}},
					},
				},
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "there!"}},
					},
				},
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.AudioBlock{Data: []byte{1, 2}, MIMEType: "audio/pcm;rate=24000"}},
					},
				},
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.AudioBlock{Data: []byte{3, 4}, MIMEType: "audio/pcm;rate=24000"}},
					},
				},
				&live.TurnCompleteEvent{},
				// Spoken user turn via final transcript -> recorded.
				&live.TranscriptEvent{Role: message.RoleUser, Text: "What is the time?", Final: true},
				// Assistant response interrupted mid-turn -> non-empty partial flushed.
				&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "It is 3"}},
					},
				},
				&live.InterruptedEvent{Reason: "barge-in"},
				// Interrupted with empty buffer -> should NOT append empty assistant message.
				&live.InterruptedEvent{Reason: "empty"},
			}
			for _, ev := range events {
				if !yield(ev, nil) {
					return
				}
			}
		}
	}

	prov := &mockProvider{
		name: "google-genai",
		connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
			return tr, nil
		},
	}

	m, err := live.NewModel(prov, "gemini-live", nil)
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}
	m = m.WithHistory(true)

	sess, err := m.Connect(context.Background(), nil)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	// Raw mic audio chunk -> NOT recorded in history.
	if err := sess.Send(context.Background(), message.NewUser(&message.AudioBlock{
		Data:     []byte{9, 9, 9},
		MIMEType: "audio/pcm;rate=16000",
	})); err != nil {
		t.Fatalf("Send audio failed: %v", err)
	}
	// Discrete text user message -> recorded in history.
	if err := sess.Send(context.Background(), message.NewUserText("Hello text")); err != nil {
		t.Fatalf("Send text failed: %v", err)
	}
	// Discrete tool result -> recorded in history.
	if err := sess.Send(context.Background(), &message.Tool{
		ToolCallID: "call-0",
		Name:       "ping",
		Content:    message.Content{&message.TextBlock{Text: "pong"}},
	}); err != nil {
		t.Fatalf("Send tool failed: %v", err)
	}

	for _, evErr := range sess.Events() {
		if evErr != nil {
			t.Fatalf("unexpected event error: %v", evErr)
		}
	}

	hist := sess.History()
	if len(hist) != 5 {
		t.Fatalf("expected 5 history messages, got %d: %+v", len(hist), hist)
	}

	if u, ok := hist[0].(*message.User); !ok || u.Content.Text() != "Hello text" {
		t.Fatalf("hist[0] unexpected: %#v", hist[0])
	}
	if tm, ok := hist[1].(*message.Tool); !ok || tm.ToolCallID != "call-0" {
		t.Fatalf("hist[1] unexpected: %#v", hist[1])
	}
	if a, ok := hist[2].(*message.Assistant); !ok || a.Content.Text() != "Hi there!" || !a.Done {
		t.Fatalf("hist[2] unexpected: %#v", hist[2])
	} else if len(a.Audio()) != 1 || !reflect.DeepEqual(a.Audio()[0].Data, []byte{1, 2, 3, 4}) {
		t.Fatalf("expected aggregated audio bytes [1 2 3 4], got %+v", a.Audio())
	}
	if u, ok := hist[3].(*message.User); !ok || u.Content.Text() != "What is the time?" {
		t.Fatalf("hist[3] unexpected: %#v", hist[3])
	}
	if a, ok := hist[4].(*message.Assistant); !ok || a.Content.Text() != "It is 3" || a.Done {
		t.Fatalf("hist[4] unexpected: %#v", hist[4])
	}

	// Mutating returned slice must not affect session history.
	hist[0].(*message.User).Content[0].(*message.TextBlock).Text = "mutated"
	histAgain := sess.History()
	if histAgain[0].(*message.User).Content.Text() != "Hello text" {
		t.Fatal("History() did not return a deep clone")
	}
}

func TestSessionAutoToolsExecutionAndCancellation(t *testing.T) {
	t.Run("executes bound tool sends result and emits ToolResultEvent", func(t *testing.T) {
		type weatherIn struct {
			City string `json:"city"`
		}
		weatherTool, err := tool.New("get_weather", "Weather", "get weather",
			func(_ context.Context, in weatherIn) (string, error) {
				return fmt.Sprintf("sunny in %s", in.City), nil
			},
		)
		if err != nil {
			t.Fatalf("tool.New failed: %v", err)
		}

		toolSentCh := make(chan *message.Tool, 1)
		tr := newMockTransport()
		tr.sendHook = func(_ context.Context, msgs ...message.Message) error {
			for _, m := range msgs {
				if tm, ok := m.(*message.Tool); ok {
					toolSentCh <- tm
				}
			}
			return nil
		}
		tr.eventsFunc = func() iter.Seq2[live.Event, error] {
			return func(yield func(live.Event, error) bool) {
				if !yield(&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{
							&message.ToolCall{
								ID:   "tc-1",
								Name: "get_weather",
								Args: map[string]any{"city": "Tokyo"},
							},
						},
					},
				}, nil) {
					return
				}

				// Wait for the auto-executed tool result to be sent back.
				select {
				case <-toolSentCh:
				case <-time.After(2 * time.Second):
					t.Error("timed out waiting for auto-tool Send")
					return
				}

				if !yield(&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{&message.TextBlock{Text: "It is sunny in Tokyo."}},
					},
				}, nil) {
					return
				}
				yield(&live.TurnCompleteEvent{}, nil)
			}
		}

		prov := &mockProvider{
			name: "openai",
			connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
				return tr, nil
			},
		}

		m, err := live.NewModel(prov, "gpt-realtime", nil)
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}
		m = m.BindTools(weatherTool).WithAutoTools(true).WithHistory(true)

		sess, err := m.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		var events []live.Event
		for ev, err := range sess.Events() {
			if err != nil {
				t.Fatalf("unexpected event error: %v", err)
			}
			events = append(events, ev)
		}

		// Verify ChunkEvent was yielded BEFORE ToolResultEvent.
		chunkIdx := -1
		resultIdx := -1
		for i, ev := range events {
			switch e := ev.(type) {
			case *live.ChunkEvent:
				if chunkIdx == -1 && len(e.Chunk.Content) > 0 {
					chunkIdx = i
				}
			case *live.ToolResultEvent:
				resultIdx = i
				if len(e.Results) != 1 || e.Results[0].ToolCallID != "tc-1" {
					t.Fatalf("unexpected ToolResultEvent: %+v", e)
				}
				if e.Results[0].StructuredContent != "sunny in Tokyo" {
					t.Fatalf("unexpected StructuredContent: %v", e.Results[0].StructuredContent)
				}
			}
		}
		if chunkIdx == -1 || resultIdx == -1 || resultIdx <= chunkIdx {
			t.Fatalf("expected ChunkEvent before ToolResultEvent, got chunkIdx=%d resultIdx=%d", chunkIdx, resultIdx)
		}

		// Verify tool result was also captured in History.
		hist := sess.History()
		var foundToolInHist bool
		for _, msg := range hist {
			if tm, ok := msg.(*message.Tool); ok && tm.ToolCallID == "tc-1" {
				foundToolInHist = true
			}
		}
		if !foundToolInHist {
			t.Fatalf("expected tool result in history, got %+v", hist)
		}
	})

	t.Run("cancels slow in-flight tool on ToolCancelEvent and discards stale result", func(t *testing.T) {
		started := make(chan struct{})
		cancelled := make(chan struct{})
		var completedAfterCancel atomic.Bool

		slowTool, err := tool.New("slow_lookup", "Slow", "slow tool",
			func(ctx context.Context, _ struct{}) (string, error) {
				close(started)
				select {
				case <-ctx.Done():
					close(cancelled)
					return "stale-result", nil
				case <-time.After(2 * time.Second):
					completedAfterCancel.Store(true)
					return "too-late", nil
				}
			},
		)
		if err != nil {
			t.Fatalf("tool.New failed: %v", err)
		}

		tr := newMockTransport()
		tr.eventsFunc = func() iter.Seq2[live.Event, error] {
			return func(yield func(live.Event, error) bool) {
				if !yield(&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{
							&message.ToolCall{ID: "tc-slow", Name: "slow_lookup", Args: map[string]any{}},
						},
					},
				}, nil) {
					return
				}

				select {
				case <-started:
				case <-time.After(2 * time.Second):
					t.Error("slow tool did not start")
					return
				}

				if !yield(&live.ToolCancelEvent{IDs: []string{"tc-slow"}}, nil) {
					return
				}

				select {
				case <-cancelled:
				case <-time.After(2 * time.Second):
					t.Error("slow tool context was not cancelled")
					return
				}

				yield(&live.TurnCompleteEvent{}, nil)
			}
		}

		prov := &mockProvider{
			name: "google-genai",
			connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
				return tr, nil
			},
		}

		m, err := live.NewModel(prov, "gemini-live", nil)
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}
		m = m.BindTools(slowTool).WithAutoTools(true)

		sess, err := m.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		for ev, err := range sess.Events() {
			if err != nil {
				t.Fatalf("unexpected event error: %v", err)
			}
			if _, ok := ev.(*live.ToolResultEvent); ok {
				t.Fatalf("did not expect ToolResultEvent for cancelled tool, got %+v", ev)
			}
		}

		if completedAfterCancel.Load() {
			t.Fatal("slow tool was not cancelled promptly")
		}
		if sent := tr.sentMessages(); len(sent) != 0 {
			t.Fatalf("cancelled tool result must NOT be sent to transport, got %+v", sent)
		}
	})

	t.Run("cancels slow in-flight tool on InterruptedEvent", func(t *testing.T) {
		started := make(chan struct{})
		cancelled := make(chan struct{})

		slowTool, err := tool.New("slow_op", "Slow", "slow tool",
			func(ctx context.Context, _ struct{}) (string, error) {
				close(started)
				<-ctx.Done()
				close(cancelled)
				return "stale", nil
			},
		)
		if err != nil {
			t.Fatalf("tool.New failed: %v", err)
		}

		tr := newMockTransport()
		tr.eventsFunc = func() iter.Seq2[live.Event, error] {
			return func(yield func(live.Event, error) bool) {
				if !yield(&live.ChunkEvent{
					Chunk: message.AssistantChunk{
						Content: message.Content{
							&message.ToolCall{ID: "tc-int", Name: "slow_op", Args: map[string]any{}},
						},
					},
				}, nil) {
					return
				}

				select {
				case <-started:
				case <-time.After(2 * time.Second):
					t.Error("tool did not start")
					return
				}

				if !yield(&live.InterruptedEvent{Reason: "user spoke"}, nil) {
					return
				}

				select {
				case <-cancelled:
				case <-time.After(2 * time.Second):
					t.Error("tool was not cancelled on InterruptedEvent")
					return
				}
			}
		}

		prov := &mockProvider{
			name: "openai",
			connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
				return tr, nil
			},
		}

		m, err := live.NewModel(prov, "gpt-realtime", nil)
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}
		m = m.BindTools(slowTool).WithAutoTools(true)

		sess, err := m.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}
		defer func() { _ = sess.Close() }()

		for ev, err := range sess.Events() {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if _, ok := ev.(*live.ToolResultEvent); ok {
				t.Fatal("did not expect ToolResultEvent after InterruptedEvent")
			}
		}

		if sent := tr.sentMessages(); len(sent) != 0 {
			t.Fatalf("expected 0 sent messages for interrupted tool, got %+v", sent)
		}
	})
}

func TestTelemetryMiddleware(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	defer otel.SetTracerProvider(prevTP)

	t.Run("records live span attributes turns tool calls and token usage on Close", func(t *testing.T) {
		tr := newMockTransport()
		tr.eventsFunc = func() iter.Seq2[live.Event, error] {
			return func(yield func(live.Event, error) bool) {
				events := []live.Event{
					&live.ReadyEvent{SessionID: "live-sess-42"},
					&live.ChunkEvent{
						Chunk: message.AssistantChunk{
							Content: message.Content{
								&message.ToolCall{ID: "tc-1", Name: "lookup"},
							},
							Metrics: &message.TokenMetrics{
								TotalTokens: 30,
								Tokens:      message.TokenDetails{Input: 20, Output: 10},
							},
						},
					},
					&live.TurnCompleteEvent{
						Metrics: &message.TokenMetrics{
							TotalTokens: 30,
							Tokens:      message.TokenDetails{Input: 20, Output: 10},
						},
					},
					&live.ChunkEvent{
						Chunk: message.AssistantChunk{
							Content: message.Content{&message.TextBlock{Text: "Done"}},
						},
					},
					&live.TurnCompleteEvent{
						Metrics: &message.TokenMetrics{
							TotalTokens: 50,
							Tokens:      message.TokenDetails{Input: 30, Output: 20},
						},
					},
				}
				for _, ev := range events {
					if !yield(ev, nil) {
						return
					}
				}
			}
		}

		prov := &mockProvider{
			name: "google-genai",
			connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
				return tr, nil
			},
		}

		m, err := live.NewModel(prov, "gemini-2.5-flash-live", &live.ModelConfig{
			Instructions: "Be helpful",
			Config: live.SessionConfig{
				Modalities:   []profile.Modality{profile.ModalityText, profile.ModalityAudio},
				Voice:        "Kore",
				InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 16000},
				OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
				TurnDetection: &live.TurnDetection{
					Mode: "auto",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}

		ctx := context.WithValue(context.Background(), telemetry.KeyLoomThreadID, "thread-live-1")
		ctx = telemetry.WithContentRecording(ctx)

		sess, err := m.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}

		for _, evErr := range sess.Events() {
			if evErr != nil {
				t.Fatalf("unexpected error: %v", evErr)
			}
		}

		// Span must end on Close.
		beforeClose := len(spanRecorder.Ended())
		if err := sess.Close(); err != nil {
			t.Fatalf("Close failed: %v", err)
		}
		spans := spanRecorder.Ended()
		if len(spans) != beforeClose+1 {
			t.Fatalf("expected 1 new ended span on Close, got %d -> %d", beforeClose, len(spans))
		}

		sp := spans[len(spans)-1]
		if sp.Name() != "live gemini-2.5-flash-live" {
			t.Fatalf("unexpected span name %q", sp.Name())
		}

		attrs := attrToMap(sp.Attributes())
		checks := map[string]any{
			string(telemetry.KeyGenAIOperation):         string(telemetry.OpGenerateContent),
			string(telemetry.KeyGenAIProvider):          string(telemetry.ProviderGCPGemini),
			string(telemetry.KeyGenAIRequestModel):      "gemini-2.5-flash-live",
			string(telemetry.KeyGenAIConversationID):    "thread-live-1",
			string(telemetry.KeyGenAIResponseID):        "live-sess-42",
			string(telemetry.KeyContentSystemPrompt):    "Be helpful",
			"live.voice":                                "Kore",
			"live.input_format":                         "audio/pcm;rate=16000",
			"live.output_format":                        "audio/pcm;rate=24000",
			"live.turn_detection.mode":                  "auto",
			"live.turns":                                int64(2),
			"live.tool_calls":                           int64(1),
			"live.interrupts":                           int64(0),
			string(telemetry.KeyGenAIUsageInputTokens):  int64(50),
			string(telemetry.KeyGenAIUsageOutputTokens): int64(30),
		}
		for k, want := range checks {
			got, ok := attrs[k]
			if !ok {
				t.Errorf("missing span attribute %q", k)
				continue
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("attr %q = %v (%T), want %v (%T)", k, got, got, want, want)
			}
		}
	})

	t.Run("ends span when Events terminates with error", func(t *testing.T) {
		tr := newMockTransport()
		streamErr := errors.New("websocket reset")
		tr.eventsFunc = func() iter.Seq2[live.Event, error] {
			return func(yield func(live.Event, error) bool) {
				yield(nil, streamErr)
			}
		}

		prov := &mockProvider{
			name: "openai",
			connect: func(context.Context, *live.ConnectRequest) (live.Transport, error) {
				return tr, nil
			},
		}

		m, err := live.NewModel(prov, "gpt-realtime", nil)
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}

		sess, err := m.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}

		before := len(spanRecorder.Ended())
		for _, evErr := range sess.Events() {
			if !errors.Is(evErr, streamErr) {
				t.Fatalf("expected streamErr, got %v", evErr)
			}
		}

		afterEvents := len(spanRecorder.Ended())
		if afterEvents != before+1 {
			t.Fatalf("expected span ended when Events terminated with error, got %d -> %d", before, afterEvents)
		}

		// Subsequent Close must be safe and not double-end.
		if err := sess.Close(); err != nil {
			t.Fatalf("Close failed: %v", err)
		}
		if len(spanRecorder.Ended()) != afterEvents {
			t.Fatal("span ended twice after Close")
		}
	})
}

func attrToMap(attrs []attribute.KeyValue) map[string]any {
	out := make(map[string]any, len(attrs))
	for _, a := range attrs {
		out[string(a.Key)] = a.Value.AsInterface()
	}
	return out
}
