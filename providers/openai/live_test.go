package loomopenai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/gorilla/websocket"
	"github.com/masterkeysrd/loom/live"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/tool"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

type recordedLiveStreamItem struct {
	source string
	data   any
}

type testLiveStreamWriter struct {
	mu    sync.Mutex
	items []recordedLiveStreamItem
}

func (w *testLiveStreamWriter) Write(ctx context.Context, data any) error {
	md, _ := stream.MetadataFromContext(ctx)
	w.mu.Lock()
	w.items = append(w.items, recordedLiveStreamItem{
		source: md.Source,
		data:   data,
	})
	w.mu.Unlock()
	return nil
}

func (w *testLiveStreamWriter) snapshot() []recordedLiveStreamItem {
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make([]recordedLiveStreamItem, len(w.items))
	copy(out, w.items)
	return out
}

type mockRealtimeServer struct {
	server   *httptest.Server
	requests chan *http.Request
	conns    chan *websocket.Conn
	inbound  chan map[string]any
	writeMu  sync.Mutex
}

func newMockRealtimeServer(t *testing.T) *mockRealtimeServer {
	t.Helper()
	m := &mockRealtimeServer{
		requests: make(chan *http.Request, 4),
		conns:    make(chan *websocket.Conn, 4),
		inbound:  make(chan map[string]any, 64),
	}

	upgrader := websocket.Upgrader{
		CheckOrigin: func(*http.Request) bool { return true },
	}

	m.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		m.requests <- r.Clone(context.Background())
		ws, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Errorf("upgrade websocket: %v", err)
			return
		}
		m.conns <- ws
		defer func() { _ = ws.Close() }()

		for {
			_, data, err := ws.ReadMessage()
			if err != nil {
				return
			}
			var payload map[string]any
			if err := json.Unmarshal(data, &payload); err != nil {
				t.Errorf("unmarshal client frame: %v", err)
				return
			}
			m.inbound <- payload
		}
	}))
	t.Cleanup(m.server.Close)
	return m
}

func (m *mockRealtimeServer) newProvider() *Provider {
	client := openai.NewClient(
		option.WithBaseURL(m.server.URL),
		option.WithUnsafeAllowHTTP(),
		option.WithAPIKey("test-key"),
	)
	return NewProvider(&client)
}

func (m *mockRealtimeServer) waitConn(t *testing.T) *websocket.Conn {
	t.Helper()
	select {
	case ws := <-m.conns:
		return ws
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for websocket connection")
		return nil
	}
}

func (m *mockRealtimeServer) waitRequest(t *testing.T) *http.Request {
	t.Helper()
	select {
	case req := <-m.requests:
		return req
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for HTTP upgrade request")
		return nil
	}
}

func (m *mockRealtimeServer) nextClientEvent(t *testing.T) map[string]any {
	t.Helper()
	select {
	case ev := <-m.inbound:
		return ev
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for client realtime event")
		return nil
	}
}

func (m *mockRealtimeServer) sendServerJSON(t *testing.T, ws *websocket.Conn, payload any) {
	t.Helper()
	data, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal server payload: %v", err)
	}
	m.writeMu.Lock()
	err = ws.WriteMessage(websocket.TextMessage, data)
	m.writeMu.Unlock()
	if err != nil {
		t.Fatalf("write server message: %v", err)
	}
}

func (m *mockRealtimeServer) closeNormal(ws *websocket.Conn) {
	m.writeMu.Lock()
	_ = ws.WriteControl(
		websocket.CloseMessage,
		websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done"),
		time.Now().Add(time.Second),
	)
	_ = ws.Close()
	m.writeMu.Unlock()
}

func TestLiveInterfaceCompliance(t *testing.T) {
	var _ live.Provider = (*Provider)(nil)
	var _ live.Extension = RealtimeOptions{}
	var _ live.Extension = (*RealtimeOptions)(nil)
}

func TestConnectLiveValidation(t *testing.T) {
	ctx := context.Background()

	var nilProvider *Provider
	if _, err := nilProvider.ConnectLive(ctx, &live.ConnectRequest{Model: "gpt-realtime"}); err == nil {
		t.Fatal("expected error for nil provider")
	}

	p := NewProvider(nil)
	if _, err := p.ConnectLive(ctx, &live.ConnectRequest{Model: "gpt-realtime"}); err == nil {
		t.Fatal("expected error for nil client")
	}

	client := openai.NewClient(option.WithAPIKey("test-key"))
	p = NewProvider(&client)
	if _, err := p.ConnectLive(ctx, nil); err == nil {
		t.Fatal("expected error for nil request")
	}
	if _, err := p.ConnectLive(ctx, &live.ConnectRequest{}); err == nil {
		t.Fatal("expected error for empty model")
	}

	_, err := p.ConnectLive(ctx, &live.ConnectRequest{
		Model: "gpt-realtime",
		Config: live.SessionConfig{
			InputFormat: live.AudioFormat{Encoding: "opus", SampleRate: 24000},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for unsupported audio encoding, got %v", err)
	}

	_, err = p.ConnectLive(ctx, &live.ConnectRequest{
		Model: "gpt-realtime",
		Config: live.SessionConfig{
			TurnDetection: &live.TurnDetection{Mode: "invalid"},
		},
	})
	if err == nil {
		t.Fatal("expected error for unsupported turn detection mode")
	}
}

func TestConnectLive_SessionUpdateAndHistoryAndOptions(t *testing.T) {
	srv := newMockRealtimeServer(t)
	p := srv.newProvider()

	speed := 1.15
	interruptible := false
	model, err := live.NewModel(p, "gpt-realtime", &live.ModelConfig{
		Instructions: "You are concise.",
		Config: live.SessionConfig{
			Modalities:   []profile.Modality{profile.ModalityAudio},
			Voice:        "marin",
			InputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
			OutputFormat: live.AudioFormat{Encoding: "pcmu"},
			TranscribeIn: true,
			TurnDetection: &live.TurnDetection{
				Mode:            "auto",
				SilenceDuration: 600 * time.Millisecond,
				Interruptible:   &interruptible,
			},
		},
		Extensions: map[string]live.Extension{
			RealtimeExtensionID: RealtimeOptions{
				NoiseReduction:     "near_field",
				Speed:              &speed,
				MaxOutputTokens:    512,
				TranscriptionModel: "gpt-transcribe",
			},
		},
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	model = model.BindToolDefs(tool.Definition{
		Name:        "lookup",
		Description: "Look up record",
		InputSchema: &jsonschema.Schema{
			Type: "object",
			Properties: map[string]*jsonschema.Schema{
				"id": {Type: "string"},
			},
			Required: []string{"id"},
		},
	})

	ctx := context.Background()
	session, err := model.Connect(ctx, &live.ConnectRequest{
		Input: live.SessionInput{
			History: message.MessageList{
				message.NewUserText("Earlier question"),
				message.NewAssistantText("Earlier answer"),
			},
		},
	})
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer func() { _ = session.Close() }()

	req := srv.waitRequest(t)
	ws := srv.waitConn(t)
	if !strings.HasSuffix(req.URL.Path, "/realtime") {
		t.Fatalf("expected /realtime path, got %s", req.URL.Path)
	}
	if req.URL.Query().Get("model") != "gpt-realtime" {
		t.Fatalf("expected model=gpt-realtime query, got %q", req.URL.Query().Get("model"))
	}

	updateEv := srv.nextClientEvent(t)
	if updateEv["type"] != "session.update" {
		t.Fatalf("expected first event session.update, got %v", updateEv["type"])
	}
	sessObj := updateEv["session"].(map[string]any)
	if sessObj["type"] != "realtime" {
		t.Fatalf("expected session.type=realtime, got %v", sessObj["type"])
	}
	if sessObj["instructions"] != "You are concise." {
		t.Fatalf("unexpected instructions: %v", sessObj["instructions"])
	}
	if !reflect.DeepEqual(sessObj["output_modalities"], []any{"audio"}) {
		t.Fatalf("unexpected output_modalities: %v", sessObj["output_modalities"])
	}
	if sessObj["max_output_tokens"] != float64(512) {
		t.Fatalf("expected max_output_tokens=512, got %v", sessObj["max_output_tokens"])
	}

	audioObj := sessObj["audio"].(map[string]any)
	inObj := audioObj["input"].(map[string]any)
	if inFmt := inObj["format"].(map[string]any); inFmt["type"] != "audio/pcm" || inFmt["rate"] != float64(24000) {
		t.Fatalf("unexpected input audio format: %v", inFmt)
	}
	if nr := inObj["noise_reduction"].(map[string]any); nr["type"] != "near_field" {
		t.Fatalf("unexpected noise_reduction: %v", nr)
	}
	if tx := inObj["transcription"].(map[string]any); tx["model"] != "gpt-transcribe" {
		t.Fatalf("unexpected transcription: %v", tx)
	}
	td := inObj["turn_detection"].(map[string]any)
	if td["type"] != "server_vad" || td["silence_duration_ms"] != float64(600) || td["interrupt_response"] != false {
		t.Fatalf("unexpected turn_detection: %v", td)
	}

	outObj := audioObj["output"].(map[string]any)
	if outFmt := outObj["format"].(map[string]any); outFmt["type"] != "audio/pcmu" {
		t.Fatalf("unexpected output audio format: %v", outFmt)
	}
	if outObj["voice"] != "marin" {
		t.Fatalf("unexpected voice: %v", outObj["voice"])
	}
	if outObj["speed"] != 1.15 {
		t.Fatalf("unexpected speed: %v", outObj["speed"])
	}

	toolsList := sessObj["tools"].([]any)
	if len(toolsList) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(toolsList))
	}
	toolMap := toolsList[0].(map[string]any)
	if toolMap["type"] != "function" || toolMap["name"] != "lookup" || toolMap["description"] != "Look up record" {
		t.Fatalf("unexpected tool mapping: %v", toolMap)
	}

	histUser := srv.nextClientEvent(t)
	if histUser["type"] != "conversation.item.create" {
		t.Fatalf("expected history user item create, got %v", histUser["type"])
	}
	if histUser["item"].(map[string]any)["role"] != "user" {
		t.Fatalf("expected role=user, got %v", histUser["item"])
	}

	histAssistant := srv.nextClientEvent(t)
	if histAssistant["type"] != "conversation.item.create" {
		t.Fatalf("expected history assistant item create, got %v", histAssistant["type"])
	}
	if histAssistant["item"].(map[string]any)["role"] != "assistant" {
		t.Fatalf("expected role=assistant, got %v", histAssistant["item"])
	}

	// Ensure history seeding did not trigger response.create.
	select {
	case extra := <-srv.inbound:
		t.Fatalf("unexpected extra event after history: %v", extra)
	case <-time.After(50 * time.Millisecond):
	}

	_ = session.Close()
	srv.closeNormal(ws)
}

func TestConnectLive_SpanAttributes(t *testing.T) {
	srv := newMockRealtimeServer(t)
	p := srv.newProvider()

	spanRecorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	defer func() { _ = tp.Shutdown(context.Background()) }()
	tracer := tp.Tracer("test")

	ctx, span := tracer.Start(context.Background(), "realtime-connect")
	tr, err := p.ConnectLive(ctx, &live.ConnectRequest{Model: "gpt-realtime"})
	span.End()
	if err != nil {
		t.Fatalf("ConnectLive: %v", err)
	}
	ws := srv.waitConn(t)
	_ = srv.nextClientEvent(t)
	_ = tr.Close()
	srv.closeNormal(ws)

	spans := spanRecorder.Ended()
	var foundRealtimeAttr bool
	for _, sp := range spans {
		for _, attr := range sp.Attributes() {
			if attr.Key == "openai.api.type" && attr.Value.AsString() == "realtime" {
				foundRealtimeAttr = true
			}
		}
	}
	if !foundRealtimeAttr {
		t.Fatal("expected openai.api.type=realtime span attribute")
	}
}

func TestConnectLive_SemanticVADManualAndVoiceID(t *testing.T) {
	t.Run("semantic_vad and voice_id", func(t *testing.T) {
		srv := newMockRealtimeServer(t)
		p := srv.newProvider()

		model, err := live.NewModel(p, "gpt-realtime", &live.ModelConfig{
			Config: live.SessionConfig{
				Modalities: []profile.Modality{profile.ModalityText},
				TurnDetection: &live.TurnDetection{
					Mode: "auto",
				},
			},
			Extensions: map[string]live.Extension{
				RealtimeExtensionID: &RealtimeOptions{
					SemanticVAD: true,
					Eagerness:   "high",
					VoiceID:     "voice_custom_42",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		session, err := model.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		defer func() { _ = session.Close() }()
		ws := srv.waitConn(t)
		defer srv.closeNormal(ws)

		ev := srv.nextClientEvent(t)
		sess := ev["session"].(map[string]any)
		if !reflect.DeepEqual(sess["output_modalities"], []any{"text"}) {
			t.Fatalf("expected output_modalities=[text], got %v", sess["output_modalities"])
		}
		inObj := sess["audio"].(map[string]any)["input"].(map[string]any)
		td := inObj["turn_detection"].(map[string]any)
		if td["type"] != "semantic_vad" || td["eagerness"] != "high" {
			t.Fatalf("unexpected semantic_vad turn_detection: %v", td)
		}
		outObj := sess["audio"].(map[string]any)["output"].(map[string]any)
		voiceObj := outObj["voice"].(map[string]any)
		if voiceObj["id"] != "voice_custom_42" {
			t.Fatalf("unexpected custom voice object: %v", voiceObj)
		}
	})

	t.Run("manual turn detection sends null", func(t *testing.T) {
		srv := newMockRealtimeServer(t)
		p := srv.newProvider()

		model, err := live.NewModel(p, "gpt-realtime", &live.ModelConfig{
			Config: live.SessionConfig{
				TurnDetection: &live.TurnDetection{
					Mode: "manual",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		session, err := model.Connect(context.Background(), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		defer func() { _ = session.Close() }()
		ws := srv.waitConn(t)
		defer srv.closeNormal(ws)

		ev := srv.nextClientEvent(t)
		inObj := ev["session"].(map[string]any)["audio"].(map[string]any)["input"].(map[string]any)
		tdVal, exists := inObj["turn_detection"]
		if !exists || tdVal != nil {
			t.Fatalf("expected explicit turn_detection: null for manual mode, got exists=%v val=%v", exists, tdVal)
		}
	})
}

func TestOpenAILiveTransport_OutboundAndInboundEvents(t *testing.T) {
	srv := newMockRealtimeServer(t)
	p := srv.newProvider()

	model, err := live.NewModel(p, "gpt-realtime", &live.ModelConfig{
		Config: live.SessionConfig{
			OutputFormat: live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
		},
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}

	session, err := model.Connect(context.Background(), nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer func() { _ = session.Close() }()

	ws := srv.waitConn(t)
	_ = srv.nextClientEvent(t) // initial session.update

	ctx := context.Background()

	// 1. Audio-only user message -> input_audio_buffer.append (no response.create)
	rawAudio := []byte{1, 2, 3, 4, 5, 6}
	if err := session.Send(ctx, message.NewUser(&message.AudioBlock{
		Data:     rawAudio,
		MIMEType: "audio/pcm;rate=24000",
	})); err != nil {
		t.Fatalf("Send audio: %v", err)
	}
	appendEv := srv.nextClientEvent(t)
	if appendEv["type"] != "input_audio_buffer.append" || appendEv["audio"] != base64.StdEncoding.EncodeToString(rawAudio) {
		t.Fatalf("unexpected audio append event: %v", appendEv)
	}

	// Empty or URL-only audio fails fast with ErrUnsupportedModality.
	err = session.Send(ctx, message.NewUser(&message.AudioBlock{URL: "https://example.com/audio.wav"}))
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for URL-only audio, got %v", err)
	}
	err = session.Send(ctx, message.NewUser(&message.AudioBlock{}))
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for empty audio, got %v", err)
	}

	// 2. Image-only user message -> conversation.item.create without response.create
	imgData := []byte("png-bytes")
	if err := session.Send(ctx, message.NewUser(&message.ImageBlock{
		Data:     imgData,
		MIMEType: "image/png",
	})); err != nil {
		t.Fatalf("Send image: %v", err)
	}
	imgEv := srv.nextClientEvent(t)
	if imgEv["type"] != "conversation.item.create" {
		t.Fatalf("expected conversation.item.create for image, got %v", imgEv["type"])
	}
	imgContent := imgEv["item"].(map[string]any)["content"].([]any)[0].(map[string]any)
	wantURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(imgData)
	if imgContent["type"] != "input_image" || imgContent["image_url"] != wantURI {
		t.Fatalf("unexpected image content: %v", imgContent)
	}
	select {
	case unexpected := <-srv.inbound:
		t.Fatalf("unexpected event after image-only send: %v", unexpected)
	case <-time.After(40 * time.Millisecond):
	}

	// 3. Text user message -> conversation.item.create + response.create
	if err := session.Send(ctx, message.NewUserText("Hello realtime")); err != nil {
		t.Fatalf("Send text: %v", err)
	}
	txtItemEv := srv.nextClientEvent(t)
	if txtItemEv["type"] != "conversation.item.create" {
		t.Fatalf("expected conversation.item.create, got %v", txtItemEv["type"])
	}
	txtContent := txtItemEv["item"].(map[string]any)["content"].([]any)[0].(map[string]any)
	if txtContent["type"] != "input_text" || txtContent["text"] != "Hello realtime" {
		t.Fatalf("unexpected text content: %v", txtContent)
	}
	respCreateEv := srv.nextClientEvent(t)
	if respCreateEv["type"] != "response.create" {
		t.Fatalf("expected response.create after text item, got %v", respCreateEv["type"])
	}

	// 4. Batched tool messages -> multiple conversation.item.create + single response.create
	if err := session.Send(ctx,
		&message.Tool{ToolCallID: "call_1", Name: "fn1", Content: message.Content{&message.TextBlock{Text: "res1"}}},
		&message.Tool{ToolCallID: "call_2", Name: "fn2", Content: message.Content{&message.TextBlock{Text: "res2"}}},
	); err != nil {
		t.Fatalf("Send tool batch: %v", err)
	}
	toolEv1 := srv.nextClientEvent(t)
	toolEv2 := srv.nextClientEvent(t)
	toolCreate := srv.nextClientEvent(t)
	if toolEv1["type"] != "conversation.item.create" || toolEv1["item"].(map[string]any)["call_id"] != "call_1" || toolEv1["item"].(map[string]any)["output"] != "res1" {
		t.Fatalf("unexpected first tool event: %v", toolEv1)
	}
	if toolEv2["type"] != "conversation.item.create" || toolEv2["item"].(map[string]any)["call_id"] != "call_2" || toolEv2["item"].(map[string]any)["output"] != "res2" {
		t.Fatalf("unexpected second tool event: %v", toolEv2)
	}
	if toolCreate["type"] != "response.create" {
		t.Fatalf("expected single response.create after tool batch, got %v", toolCreate["type"])
	}

	// 5. System message -> session.update updating instructions
	if err := session.Send(ctx, message.NewSystemText("Speak like a pirate.")); err != nil {
		t.Fatalf("Send system: %v", err)
	}
	sysEv := srv.nextClientEvent(t)
	if sysEv["type"] != "session.update" || sysEv["session"].(map[string]any)["instructions"] != "Speak like a pirate." {
		t.Fatalf("unexpected system session.update: %v", sysEv)
	}

	// 6. Commit -> input_audio_buffer.commit + response.create
	if err := session.Commit(ctx); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if ev := srv.nextClientEvent(t); ev["type"] != "input_audio_buffer.commit" {
		t.Fatalf("expected input_audio_buffer.commit, got %v", ev["type"])
	}
	if ev := srv.nextClientEvent(t); ev["type"] != "response.create" {
		t.Fatalf("expected response.create after commit, got %v", ev["type"])
	}

	// 7. Interrupt -> response.cancel
	if err := session.Interrupt(ctx); err != nil {
		t.Fatalf("Interrupt: %v", err)
	}
	if ev := srv.nextClientEvent(t); ev["type"] != "response.cancel" {
		t.Fatalf("expected response.cancel, got %v", ev["type"])
	}

	// 8. Inbound events: ready, audio, text, transcripts, VAD + barge-in interrupt, tool call, done (completed + cancelled), error
	outAudio := []byte("pcm-out-chunk")
	serverFrames := []any{
		map[string]any{
			"type":     "session.created",
			"event_id": "evt_1",
			"session":  map[string]any{"id": "sess_abc", "type": "realtime", "model": "gpt-realtime"},
		},
		map[string]any{
			"type":           "conversation.item.input_audio_transcription.delta",
			"event_id":       "evt_2",
			"item_id":        "item_u1",
			"content_index":  0,
			"delta":          "Hi ",
		},
		map[string]any{
			"type":          "conversation.item.input_audio_transcription.completed",
			"event_id":      "evt_3",
			"item_id":       "item_u1",
			"content_index": 0,
			"transcript":    "Hi there",
			"usage":         map[string]any{"type": "duration", "seconds": 1.0},
		},
		map[string]any{
			"type":     "response.created",
			"event_id": "evt_4",
			"response": map[string]any{"id": "resp_1", "status": "in_progress"},
		},
		map[string]any{
			"type":          "response.output_audio.delta",
			"event_id":      "evt_5",
			"response_id":   "resp_1",
			"item_id":       "item_a1",
			"output_index":  0,
			"content_index": 0,
			"delta":         base64.StdEncoding.EncodeToString(outAudio),
		},
		map[string]any{
			"type":          "response.output_text.delta",
			"event_id":      "evt_6",
			"response_id":   "resp_1",
			"item_id":       "item_a1",
			"output_index":  0,
			"content_index": 0,
			"delta":         "Hello!",
		},
		map[string]any{
			"type":          "response.output_audio_transcript.delta",
			"event_id":      "evt_7",
			"response_id":   "resp_1",
			"item_id":       "item_a1",
			"output_index":  0,
			"content_index": 0,
			"delta":         "Hel",
		},
		map[string]any{
			"type":          "response.output_audio_transcript.done",
			"event_id":      "evt_8",
			"response_id":   "resp_1",
			"item_id":       "item_a1",
			"output_index":  0,
			"content_index": 0,
			"transcript":    "Hello!",
		},
		map[string]any{
			"type":           "input_audio_buffer.speech_started",
			"event_id":       "evt_9",
			"audio_start_ms": 100,
			"item_id":        "item_u2",
		},
		map[string]any{
			"type":         "input_audio_buffer.speech_stopped",
			"event_id":     "evt_10",
			"audio_end_ms": 400,
			"item_id":      "item_u2",
		},
		map[string]any{
			"type":         "response.output_item.done",
			"event_id":     "evt_11",
			"response_id":  "resp_1",
			"output_index": 1,
			"item": map[string]any{
				"type":      "function_call",
				"id":        "item_fc1",
				"call_id":   "call_99",
				"name":      "lookup",
				"arguments": `{"id":"42"}`,
			},
		},
		map[string]any{
			"type":     "response.done",
			"event_id": "evt_12",
			"response": map[string]any{
				"id":     "resp_1",
				"status": "cancelled",
				"usage": map[string]any{
					"total_tokens":  150,
					"input_tokens":  100,
					"output_tokens": 50,
					"input_token_details": map[string]any{
						"cached_tokens": 25,
					},
				},
			},
		},
		map[string]any{
			"type":     "error",
			"event_id": "evt_13",
			"error": map[string]any{
				"type":    "invalid_request_error",
				"code":    "context_length_exceeded",
				"message": "context limit reached",
			},
		},
	}

	go func() {
		for _, frame := range serverFrames {
			srv.sendServerJSON(t, ws, frame)
		}
		srv.closeNormal(ws)
	}()

	var events []live.Event
	var errs []error
	for ev, evErr := range session.Events() {
		if evErr != nil {
			errs = append(errs, evErr)
			continue
		}
		events = append(events, ev)
	}

	if len(errs) != 1 {
		t.Fatalf("expected 1 error event, got %d: %v", len(errs), errs)
	}
	var overflowErr *llm.ContextOverflowError
	if !errors.As(errs[0], &overflowErr) {
		t.Fatalf("expected ContextOverflowError, got %T: %v", errs[0], errs[0])
	}

	// Verify exact sequence of mapped live.Event values.
	if len(events) != 13 {
		t.Fatalf("expected 13 live events, got %d: %#v", len(events), events)
	}

	ready, ok := events[0].(*live.ReadyEvent)
	if !ok || ready.SessionID != "sess_abc" {
		t.Fatalf("event[0] = %#v, want ReadyEvent(sess_abc)", events[0])
	}
	if tx, ok := events[1].(*live.TranscriptEvent); !ok || tx.Role != message.RoleUser || tx.Text != "Hi " || tx.Final {
		t.Fatalf("event[1] = %#v", events[1])
	}
	if tx, ok := events[2].(*live.TranscriptEvent); !ok || tx.Role != message.RoleUser || tx.Text != "Hi there" || !tx.Final {
		t.Fatalf("event[2] = %#v", events[2])
	}
	audEv, ok := events[3].(*live.ChunkEvent)
	if !ok || audEv.Chunk.ID != "resp_1" {
		t.Fatalf("event[3] = %#v", events[3])
	}
	audBlk := audEv.Chunk.Content[0].(*message.AudioBlock)
	if audBlk.ID != "item_a1" || !slices.Equal(audBlk.Data, outAudio) || audBlk.MIMEType != "audio/pcm;rate=24000" {
		t.Fatalf("unexpected audio block: %#v", audBlk)
	}
	txtEv, ok := events[4].(*live.ChunkEvent)
	if !ok || txtEv.Chunk.Content[0].(*message.TextBlock).Text != "Hello!" {
		t.Fatalf("event[4] = %#v", events[4])
	}
	if tx, ok := events[5].(*live.TranscriptEvent); !ok || tx.Role != message.RoleAssistant || tx.Text != "Hel" || tx.Final {
		t.Fatalf("event[5] = %#v", events[5])
	}
	if tx, ok := events[6].(*live.TranscriptEvent); !ok || tx.Role != message.RoleAssistant || tx.Text != "Hello!" || !tx.Final {
		t.Fatalf("event[6] = %#v", events[6])
	}
	if vad, ok := events[7].(*live.VADEvent); !ok || !vad.Speaking {
		t.Fatalf("event[7] = %#v", events[7])
	}
	if intr, ok := events[8].(*live.InterruptedEvent); !ok || intr.Reason != "speech_started" {
		t.Fatalf("event[8] = %#v", events[8])
	}
	if vad, ok := events[9].(*live.VADEvent); !ok || vad.Speaking {
		t.Fatalf("event[9] = %#v", events[9])
	}
	tcEv, ok := events[10].(*live.ChunkEvent)
	if !ok {
		t.Fatalf("event[10] = %#v", events[10])
	}
	tc := tcEv.Chunk.Content[0].(*message.ToolCall)
	if tc.ID != "call_99" || tc.Name != "lookup" || tc.Args["id"] != "42" {
		t.Fatalf("unexpected tool call: %#v", tc)
	}
	if intr, ok := events[11].(*live.InterruptedEvent); !ok || intr.Reason != "cancelled" {
		t.Fatalf("event[11] = %#v", events[11])
	}
	doneEv, ok := events[12].(*live.TurnCompleteEvent)
	if !ok || doneEv.Metrics == nil {
		t.Fatalf("event[12] = %#v", events[12])
	}
	if doneEv.Metrics.TotalTokens != 150 || doneEv.Metrics.Tokens.Input != 100 || doneEv.Metrics.Tokens.Output != 50 || doneEv.Metrics.Tokens.CacheRead != 25 {
		t.Fatalf("unexpected token metrics: %#v", doneEv.Metrics)
	}

	// Close is idempotent and subsequent operations fail with ErrSessionClosed.
	if err := session.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := session.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if err := session.Send(ctx, message.NewUserText("after close")); !errors.Is(err, live.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed after Close, got %v", err)
	}
}

func TestOpenAILive_EndToEndAutoToolsHistoryAndStreamWriter(t *testing.T) {
	srv := newMockRealtimeServer(t)
	p := srv.newProvider()

	type weatherIn struct {
		City string `json:"city"`
	}
	type weatherOut struct {
		Forecast string `json:"forecast"`
	}

	weatherTool, err := tool.New(
		"get_weather",
		"Get Weather",
		"Get the current weather for a city.",
		func(_ context.Context, in weatherIn) (weatherOut, error) {
			return weatherOut{Forecast: "Sunny in " + in.City}, nil
		},
	)
	if err != nil {
		t.Fatalf("tool.New: %v", err)
	}

	model, err := live.NewModel(p, "gpt-realtime", &live.ModelConfig{
		Instructions: "Use tools when asked about weather.",
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	model = model.
		BindTools(weatherTool).
		WithAutoTools(true).
		WithHistory(true)

	sw := &testLiveStreamWriter{}
	ctx := stream.WithWriter(context.Background(), sw)

	session, err := model.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer func() { _ = session.Close() }()

	ws := srv.waitConn(t)
	_ = srv.nextClientEvent(t) // initial session.update

	if err := session.Send(ctx, message.NewUserText("What is the weather in Tokyo?")); err != nil {
		t.Fatalf("Send user text: %v", err)
	}
	_ = srv.nextClientEvent(t) // conversation.item.create
	_ = srv.nextClientEvent(t) // response.create

	// Server emits session.created + tool call + response.done for turn 1.
	srv.sendServerJSON(t, ws, map[string]any{
		"type":     "session.created",
		"event_id": "evt_s1",
		"session":  map[string]any{"id": "sess_e2e", "type": "realtime"},
	})
	srv.sendServerJSON(t, ws, map[string]any{
		"type":         "response.output_item.done",
		"event_id":     "evt_fc1",
		"response_id":  "resp_t1",
		"output_index": 0,
		"item": map[string]any{
			"type":      "function_call",
			"id":        "item_fc",
			"call_id":   "call_tokyo",
			"name":      "get_weather",
			"arguments": `{"city":"Tokyo"}`,
		},
	})
	srv.sendServerJSON(t, ws, map[string]any{
		"type":     "response.done",
		"event_id": "evt_done1",
		"response": map[string]any{
			"id":     "resp_t1",
			"status": "completed",
			"usage": map[string]any{
				"total_tokens":  20,
				"input_tokens":  15,
				"output_tokens": 5,
			},
		},
	})

	// Wait in background for auto-tool result to be sent back over WebSocket, then emit final response.
	toolRoundtripDone := make(chan struct{})
	go func() {
		defer close(toolRoundtripDone)
		fnOut := srv.nextClientEvent(t)
		if fnOut["type"] != "conversation.item.create" {
			t.Errorf("expected tool output item create, got %v", fnOut)
			return
		}
		item := fnOut["item"].(map[string]any)
		if item["type"] != "function_call_output" || item["call_id"] != "call_tokyo" || !strings.Contains(item["output"].(string), "Sunny in Tokyo") {
			t.Errorf("unexpected function_call_output item: %v", item)
			return
		}
		rc := srv.nextClientEvent(t)
		if rc["type"] != "response.create" {
			t.Errorf("expected response.create after auto-tool, got %v", rc)
			return
		}

		srv.sendServerJSON(t, ws, map[string]any{
			"type":          "response.output_text.delta",
			"event_id":      "evt_txt1",
			"response_id":   "resp_t2",
			"item_id":       "item_txt",
			"output_index":  0,
			"content_index": 0,
			"delta":         "It is sunny in Tokyo.",
		})
		srv.sendServerJSON(t, ws, map[string]any{
			"type":     "response.done",
			"event_id": "evt_done",
			"response": map[string]any{
				"id":     "resp_t2",
				"status": "completed",
				"usage": map[string]any{
					"total_tokens":  40,
					"input_tokens":  25,
					"output_tokens": 15,
				},
			},
		})
		srv.closeNormal(ws)
	}()

	var sawToolResult bool
	var sawTurnComplete bool
	for ev, evErr := range session.Events() {
		if evErr != nil {
			t.Fatalf("unexpected event error: %v", evErr)
		}
		switch e := ev.(type) {
		case *live.ToolResultEvent:
			if len(e.Results) == 1 && e.Results[0].ToolCallID == "call_tokyo" {
				sawToolResult = true
			}
		case *live.TurnCompleteEvent:
			sawTurnComplete = true
		}
	}
	<-toolRoundtripDone

	if !sawToolResult {
		t.Fatal("expected ToolResultEvent from auto-tools")
	}
	if !sawTurnComplete {
		t.Fatal("expected TurnCompleteEvent")
	}

	hist := session.History()
	if len(hist) != 4 {
		t.Fatalf("expected 4 history entries (user, assistant tool call, tool result, assistant answer), got %d: %#v", len(hist), hist)
	}
	if hist[0].Role() != message.RoleUser || hist[0].GetContent().Text() != "What is the weather in Tokyo?" {
		t.Fatalf("unexpected hist[0]: %#v", hist[0])
	}
	if hist[1].Role() != message.RoleAssistant {
		t.Fatalf("unexpected hist[1]: %#v", hist[1])
	}
	if hist[2].Role() != message.RoleTool || hist[2].(*message.Tool).ToolCallID != "call_tokyo" {
		t.Fatalf("unexpected hist[2]: %#v", hist[2])
	}
	if hist[3].Role() != message.RoleAssistant || hist[3].GetContent().Text() != "It is sunny in Tokyo." {
		t.Fatalf("unexpected hist[3]: %#v", hist[3])
	}

	items := sw.snapshot()
	var sawStreamChunk, sawOnLiveEvent bool
	for _, it := range items {
		switch v := it.data.(type) {
		case message.AssistantChunk:
			if it.source != "live:gpt-realtime" {
				t.Fatalf("expected stream source live:gpt-realtime, got %q", it.source)
			}
			sawStreamChunk = true
		case stream.Event:
			if v.Name == "on_live_event" {
				if it.source != "live:gpt-realtime" {
					t.Fatalf("expected stream source live:gpt-realtime, got %q", it.source)
				}
				sawOnLiveEvent = true
			}
		}
	}
	if !sawStreamChunk || !sawOnLiveEvent {
		t.Fatalf("expected stream chunks (%v) and on_live_event (%v)", sawStreamChunk, sawOnLiveEvent)
	}
}
