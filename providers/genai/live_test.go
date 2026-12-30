package loomgenai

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
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"
)

func newLiveTestServer(t *testing.T, handler func(t *testing.T, conn *websocket.Conn)) (*httptest.Server, *Provider) {
	t.Helper()
	upgrader := websocket.Upgrader{
		CheckOrigin: func(*http.Request) bool { return true },
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Errorf("websocket upgrade failed: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		handler(t, conn)
	}))
	t.Cleanup(ts.Close)

	p, err := New(context.Background(), &genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "test-api-key",
		HTTPClient: ts.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: strings.Replace(ts.URL, "http", "ws", 1),
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	return ts, p
}

func readJSONFrame(t *testing.T, conn *websocket.Conn) map[string]any {
	t.Helper()
	_, data, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("conn.ReadMessage failed: %v", err)
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatalf("json.Unmarshal(%s) failed: %v", string(data), err)
	}
	return out
}

func writeJSONFrame(t *testing.T, conn *websocket.Conn, body string) {
	t.Helper()
	if err := conn.WriteMessage(websocket.TextMessage, []byte(body)); err != nil {
		t.Fatalf("conn.WriteMessage failed: %v", err)
	}
}

func TestConnectLive_ValidationErrors(t *testing.T) {
	ctx := context.Background()

	var nilProvider *Provider
	if _, err := nilProvider.ConnectLive(ctx, &live.ConnectRequest{Model: "gemini-3.1-flash-live-preview"}); err == nil {
		t.Fatal("expected error for nil provider")
	}

	emptyClientProvider := &Provider{}
	if _, err := emptyClientProvider.ConnectLive(ctx, &live.ConnectRequest{Model: "gemini-3.1-flash-live-preview"}); err == nil {
		t.Fatal("expected error for uninitialized client")
	}

	_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {})

	if _, err := p.ConnectLive(ctx, nil); err == nil {
		t.Fatal("expected error for nil request")
	}
	if _, err := p.ConnectLive(ctx, &live.ConnectRequest{}); err == nil {
		t.Fatal("expected error for empty model")
	}
	_, err := p.ConnectLive(ctx, &live.ConnectRequest{
		Model: "gemini-3.1-flash-live-preview",
		Config: live.SessionConfig{
			Modalities: []profile.Modality{profile.ModalityPDF},
		},
	})
	if !errors.Is(err, profile.ErrUnsupportedModality) {
		t.Fatalf("expected ErrUnsupportedModality for PDF modality, got: %v", err)
	}
}

func TestConnectLive_SetupHandshakeAndHistory(t *testing.T) {
	var (
		mu          sync.Mutex
		setupFrame  map[string]any
		historyBody map[string]any
	)
	doneCh := make(chan struct{})

	_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
		defer close(doneCh)
		setup := readJSONFrame(t, conn)
		writeJSONFrame(t, conn, `{"setupComplete":{"sessionId":"sess-001"}}`)
		hist := readJSONFrame(t, conn)

		mu.Lock()
		setupFrame = setup
		historyBody = hist
		mu.Unlock()

		// Wait for client close cleanly.
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	})

	weatherDef := tool.Definition{
		Name:        "get_weather",
		Description: "Get current weather for a city",
		InputSchema: &jsonschema.Schema{
			Type: "object",
			Properties: map[string]*jsonschema.Schema{
				"city": {Type: "string", Description: "City name"},
			},
			Required: []string{"city"},
		},
	}

	model, err := live.NewModel(p, "gemini-3.1-flash-live-preview", &live.ModelConfig{
		Instructions: "Be concise and helpful.",
		Config: live.SessionConfig{
			Modalities:    []profile.Modality{profile.ModalityAudio, profile.ModalityText},
			Voice:         "Kore",
			InputFormat:   live.AudioFormat{Encoding: "pcm16", SampleRate: 16000},
			OutputFormat:  live.AudioFormat{Encoding: "pcm16", SampleRate: 24000},
			TranscribeIn:  true,
			TranscribeOut: true,
			TurnDetection: &live.TurnDetection{
				Mode:            "manual",
				SilenceDuration: 500 * time.Millisecond,
				Interruptible:   new(false),
			},
		},
		Extensions: map[string]live.Extension{
			LiveExtensionID: LiveOptions{
				ResumptionHandle:         "resume-handle-1",
				EnableAffectiveDialog:    new(true),
				ProactiveAudio:           new(true),
				Thinking:                 &llm.ThinkingConfig{Enabled: true, Budget: 1024, Effort: "medium"},
				ContextWindowCompression: true,
				MediaResolution:          genai.MediaResolutionMedium,
				Seed:                     new(int32(42)),
				Temperature:              new(float32(0.7)),
				TopP:                     new(float32(0.9)),
				TopK:                     new(float32(20)),
				MaxOutputTokens:          2048,
				LanguageCode:             "en-US",
			},
		},
	})
	if err != nil {
		t.Fatalf("live.NewModel failed: %v", err)
	}
	model = model.BindToolDefs(weatherDef)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	session, err := model.Connect(ctx, &live.ConnectRequest{
		Input: live.SessionInput{
			History: message.MessageList{
				message.NewUserText("Earlier question"),
				message.NewAssistantText("Earlier answer"),
			},
		},
	})
	if err != nil {
		t.Fatalf("model.Connect failed: %v", err)
	}

	var gotReady *live.ReadyEvent
	for ev, err := range session.Events() {
		if err != nil {
			t.Fatalf("session.Events error: %v", err)
		}
		if r, ok := ev.(*live.ReadyEvent); ok {
			gotReady = r
			break
		}
	}
	if gotReady == nil || gotReady.SessionID != "sess-001" {
		t.Fatalf("expected ReadyEvent with SessionID=sess-001, got %#v", gotReady)
	}

	if err := session.Close(); err != nil {
		t.Fatalf("session.Close failed: %v", err)
	}
	<-doneCh

	mu.Lock()
	defer mu.Unlock()

	setup, ok := setupFrame["setup"].(map[string]any)
	if !ok {
		t.Fatalf("expected setup object in frame: %#v", setupFrame)
	}
	if setup["model"] != "models/gemini-3.1-flash-live-preview" {
		t.Fatalf("unexpected setup.model: %v", setup["model"])
	}

	sysInst, _ := setup["systemInstruction"].(map[string]any)
	sysParts, _ := sysInst["parts"].([]any)
	if len(sysParts) != 1 || sysParts[0].(map[string]any)["text"] != "Be concise and helpful." {
		t.Fatalf("unexpected systemInstruction: %#v", setup["systemInstruction"])
	}

	tools, _ := setup["tools"].([]any)
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool wrapper, got %#v", setup["tools"])
	}
	decls, _ := tools[0].(map[string]any)["functionDeclarations"].([]any)
	if len(decls) != 1 || decls[0].(map[string]any)["name"] != "get_weather" {
		t.Fatalf("unexpected tool declarations: %#v", tools)
	}

	genCfg, _ := setup["generationConfig"].(map[string]any)
	if !reflect.DeepEqual(genCfg["responseModalities"], []any{"AUDIO", "TEXT"}) {
		t.Fatalf("unexpected responseModalities: %#v", genCfg["responseModalities"])
	}
	if genCfg["enableAffectiveDialog"] != true {
		t.Fatalf("unexpected enableAffectiveDialog: %#v", genCfg["enableAffectiveDialog"])
	}
	if genCfg["mediaResolution"] != "MEDIA_RESOLUTION_MEDIUM" {
		t.Fatalf("unexpected mediaResolution: %#v", genCfg["mediaResolution"])
	}
	if genCfg["seed"] != float64(42) {
		t.Fatalf("unexpected seed: %#v", genCfg["seed"])
	}
	if genCfg["maxOutputTokens"] != float64(2048) {
		t.Fatalf("unexpected maxOutputTokens: %#v", genCfg["maxOutputTokens"])
	}
	if genCfg["temperature"] == nil || genCfg["topP"] == nil || genCfg["topK"] == nil {
		t.Fatalf("expected sampling parameters in generationConfig: %#v", genCfg)
	}

	speechCfg, _ := genCfg["speechConfig"].(map[string]any)
	if speechCfg["languageCode"] != "en-US" {
		t.Fatalf("unexpected speechConfig.languageCode: %#v", speechCfg)
	}
	voiceName := speechCfg["voiceConfig"].(map[string]any)["prebuiltVoiceConfig"].(map[string]any)["voiceName"]
	if voiceName != "Kore" {
		t.Fatalf("unexpected voiceName: %v", voiceName)
	}

	thinkingCfg, _ := genCfg["thinkingConfig"].(map[string]any)
	if thinkingCfg["includeThoughts"] != true || thinkingCfg["thinkingBudget"] != float64(1024) || thinkingCfg["thinkingLevel"] != "MEDIUM" {
		t.Fatalf("unexpected thinkingConfig: %#v", thinkingCfg)
	}

	if _, ok := setup["inputAudioTranscription"].(map[string]any); !ok {
		t.Fatalf("expected inputAudioTranscription in setup: %#v", setup)
	}
	if _, ok := setup["outputAudioTranscription"].(map[string]any); !ok {
		t.Fatalf("expected outputAudioTranscription in setup: %#v", setup)
	}

	ric, _ := setup["realtimeInputConfig"].(map[string]any)
	if ric["activityHandling"] != "NO_INTERRUPTION" {
		t.Fatalf("unexpected activityHandling: %#v", ric["activityHandling"])
	}
	aad, _ := ric["automaticActivityDetection"].(map[string]any)
	if aad["disabled"] != true || aad["silenceDurationMs"] != float64(500) {
		t.Fatalf("unexpected automaticActivityDetection: %#v", aad)
	}

	if setup["sessionResumption"].(map[string]any)["handle"] != "resume-handle-1" {
		t.Fatalf("unexpected sessionResumption: %#v", setup["sessionResumption"])
	}
	cwc, _ := setup["contextWindowCompression"].(map[string]any)
	if _, ok := cwc["slidingWindow"].(map[string]any); !ok {
		t.Fatalf("expected slidingWindow in contextWindowCompression: %#v", setup["contextWindowCompression"])
	}
	if setup["proactivity"].(map[string]any)["proactiveAudio"] != true {
		t.Fatalf("unexpected proactivity: %#v", setup["proactivity"])
	}

	cc, _ := historyBody["clientContent"].(map[string]any)
	if tc, present := cc["turnComplete"]; present && tc != false {
		t.Fatalf("expected history clientContent turnComplete to be false/omitted, got %#v", cc)
	}
	turns, _ := cc["turns"].([]any)
	if len(turns) != 2 {
		t.Fatalf("expected 2 history turns, got %d (%#v)", len(turns), turns)
	}
	if turns[0].(map[string]any)["role"] != "user" || turns[1].(map[string]any)["role"] != "model" {
		t.Fatalf("unexpected history turn roles: %#v", turns)
	}
}

func TestConnectLive_VertexExplicitVADSignal(t *testing.T) {
	var (
		mu         sync.Mutex
		setupFrame map[string]any
	)
	doneCh := make(chan struct{})

	upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Errorf("upgrade failed: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		defer close(doneCh)

		frame := readJSONFrame(t, conn)
		mu.Lock()
		setupFrame = frame
		mu.Unlock()
		writeJSONFrame(t, conn, `{"setupComplete":{}}`)
		_, _, _ = conn.ReadMessage()
	}))
	defer ts.Close()

	p, err := New(context.Background(), &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		APIKey:     "test-vertex-key",
		HTTPClient: ts.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: strings.Replace(ts.URL, "http", "ws", 1),
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	transport, err := p.ConnectLive(context.Background(), &live.ConnectRequest{
		Model: "gemini-3.1-flash-live-preview",
		Extensions: map[string]live.Extension{
			LiveExtensionID: LiveOptions{ExplicitVADSignal: new(true)},
		},
	})
	if err != nil {
		t.Fatalf("ConnectLive failed: %v", err)
	}
	_ = transport.Close()
	<-doneCh

	mu.Lock()
	defer mu.Unlock()
	setup := setupFrame["setup"].(map[string]any)
	if setup["explicitVadSignal"] != true {
		t.Fatalf("expected explicitVadSignal=true in Vertex setup, got %#v", setup)
	}
}

func TestLiveTransport_SendCommitInterruptClose(t *testing.T) {
	runScenario := func(t *testing.T, manualVAD bool) {
		t.Helper()
		var (
			mu       sync.Mutex
			received []map[string]any
		)
		doneCh := make(chan struct{})

		_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
			defer close(doneCh)
			_ = readJSONFrame(t, conn) // setup
			writeJSONFrame(t, conn, `{"setupComplete":{}}`)
			for {
				_, data, err := conn.ReadMessage()
				if err != nil {
					return
				}
				var frame map[string]any
				if err := json.Unmarshal(data, &frame); err != nil {
					t.Errorf("unmarshal client frame: %v", err)
					return
				}
				mu.Lock()
				received = append(received, frame)
				mu.Unlock()
			}
		})

		mode := "auto"
		if manualVAD {
			mode = "manual"
		}
		model, err := live.NewModel(p, "gemini-3.1-flash-live-preview", &live.ModelConfig{
			Config: live.SessionConfig{
				TurnDetection: &live.TurnDetection{Mode: mode},
			},
		})
		if err != nil {
			t.Fatalf("NewModel failed: %v", err)
		}

		ctx := context.Background()
		session, err := model.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect failed: %v", err)
		}

		// URL-only or empty realtime media blocks must fail fast with ErrUnsupportedModality.
		if err := session.Send(ctx, message.NewUser(&message.AudioBlock{URL: "https://example.com/audio.wav"})); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for URL-only audio, got %v", err)
		}
		if err := session.Send(ctx, message.NewUser(&message.ImageBlock{URL: "https://example.com/img.png"})); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for URL-only image, got %v", err)
		}
		if err := session.Send(ctx, message.NewUser(&message.VideoBlock{})); !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for empty video, got %v", err)
		}

		pcmBytes := []byte{1, 2, 3, 4}
		imgBytes := []byte("fake-png")
		vidBytes := []byte("fake-mp4")

		// 1. Realtime audio (empty MIME -> default audio/pcm;rate=16000) + image
		if err := session.Send(ctx, message.NewUser(
			&message.AudioBlock{Data: pcmBytes},
			&message.ImageBlock{Data: imgBytes, MIMEType: "image/png"},
			&message.VideoBlock{Data: vidBytes, MIMEType: "video/mp4"},
		)); err != nil {
			t.Fatalf("Send realtime media failed: %v", err)
		}

		// 2. Text turn
		if err := session.Send(ctx, message.NewUserText("Hello Gemini")); err != nil {
			t.Fatalf("Send text failed: %v", err)
		}

		// 3. Batched consecutive *message.Tool responses
		if err := session.Send(ctx,
			&message.Tool{
				ToolCallID: "call-1",
				Name:       "weather",
				Content:    message.Content{&message.TextBlock{Text: "sunny"}},
			},
			&message.Tool{
				ToolCallID: "call-2",
				Name:       "time",
				IsError:    true,
				Content:    message.Content{&message.TextBlock{Text: "timeout"}},
			},
		); err != nil {
			t.Fatalf("Send batched tools failed: %v", err)
		}

		// 4. System context update & Assistant turn
		if err := session.Send(ctx,
			message.NewSystemText("Updated system instructions."),
			message.NewAssistantText("Acknowledged."),
		); err != nil {
			t.Fatalf("Send system/assistant failed: %v", err)
		}

		// 5. Commit & Interrupt
		if err := session.Commit(ctx); err != nil {
			t.Fatalf("Commit failed: %v", err)
		}
		if err := session.Interrupt(ctx); err != nil {
			t.Fatalf("Interrupt failed: %v", err)
		}

		// Close twice to verify idempotency.
		if err := session.Close(); err != nil {
			t.Fatalf("first Close failed: %v", err)
		}
		if err := session.Close(); err != nil {
			t.Fatalf("second Close failed: %v", err)
		}
		<-doneCh

		mu.Lock()
		defer mu.Unlock()

		// Expected frames:
		// 0: realtimeInput audio
		// 1: realtimeInput video (image/png)
		// 2: realtimeInput mediaChunks (video/mp4)
		// 3: clientContent user text (turnComplete=true)
		// 4: toolResponse (batched 2 responses)
		// 5: contextUpdate (systemInstruction)
		// 6: clientContent model (turnComplete=false)
		// 7: Commit (activityEnd if manual, audioStreamEnd if auto)
		// 8 (only if manual): Interrupt (activityStart)
		wantCount := 8
		if manualVAD {
			wantCount = 9
		}
		if len(received) != wantCount {
			t.Fatalf("expected %d frames, got %d: %#v", wantCount, len(received), received)
		}

		rtAudio := received[0]["realtimeInput"].(map[string]any)["audio"].(map[string]any)
		if rtAudio["mimeType"] != "audio/pcm;rate=16000" {
			t.Fatalf("unexpected default audio mimeType: %v", rtAudio["mimeType"])
		}
		if rtAudio["data"] != base64.StdEncoding.EncodeToString(pcmBytes) {
			t.Fatalf("unexpected audio data: %v", rtAudio["data"])
		}

		rtImage := received[1]["realtimeInput"].(map[string]any)["video"].(map[string]any)
		if rtImage["mimeType"] != "image/png" || rtImage["data"] != base64.StdEncoding.EncodeToString(imgBytes) {
			t.Fatalf("unexpected image realtimeInput: %#v", rtImage)
		}

		rtMedia := received[2]["realtimeInput"].(map[string]any)["mediaChunks"].([]any)
		if len(rtMedia) != 1 || rtMedia[0].(map[string]any)["mimeType"] != "video/mp4" {
			t.Fatalf("unexpected video realtimeInput: %#v", rtMedia)
		}

		userCC := received[3]["clientContent"].(map[string]any)
		if userCC["turnComplete"] != true {
			t.Fatalf("expected user clientContent turnComplete=true, got %#v", userCC)
		}
		userText := userCC["turns"].([]any)[0].(map[string]any)["parts"].([]any)[0].(map[string]any)["text"]
		if userText != "Hello Gemini" {
			t.Fatalf("unexpected user text: %v", userText)
		}

		toolResp := received[4]["toolResponse"].(map[string]any)["functionResponses"].([]any)
		if len(toolResp) != 2 {
			t.Fatalf("expected 2 batched functionResponses, got %d: %#v", len(toolResp), toolResp)
		}
		if toolResp[0].(map[string]any)["id"] != "call-1" || toolResp[1].(map[string]any)["id"] != "call-2" {
			t.Fatalf("unexpected batched functionResponses IDs: %#v", toolResp)
		}
		if toolResp[1].(map[string]any)["response"].(map[string]any)["error"] != "timeout" {
			t.Fatalf("expected error payload on call-2: %#v", toolResp[1])
		}

		ctxUpdate := received[5]["contextUpdate"].(map[string]any)
		ctxText := ctxUpdate["systemInstruction"].(map[string]any)["parts"].([]any)[0].(map[string]any)["text"]
		if ctxText != "Updated system instructions." {
			t.Fatalf("unexpected contextUpdate text: %v", ctxText)
		}

		modelCC := received[6]["clientContent"].(map[string]any)
		if tc, present := modelCC["turnComplete"]; present && tc != false {
			t.Fatalf("expected model clientContent turnComplete to be false/omitted, got %#v", modelCC)
		}

		commitRT := received[7]["realtimeInput"].(map[string]any)
		if manualVAD {
			if _, ok := commitRT["activityEnd"]; !ok {
				t.Fatalf("expected activityEnd in manual Commit, got %#v", commitRT)
			}
			intRT := received[8]["realtimeInput"].(map[string]any)
			if _, ok := intRT["activityStart"]; !ok {
				t.Fatalf("expected activityStart in manual Interrupt, got %#v", intRT)
			}
		} else {
			if commitRT["audioStreamEnd"] != true {
				t.Fatalf("expected audioStreamEnd=true in auto Commit, got %#v", commitRT)
			}
		}
	}

	t.Run("auto VAD", func(t *testing.T) { runScenario(t, false) })
	t.Run("manual VAD", func(t *testing.T) { runScenario(t, true) })
}

func TestLiveTransport_InboundEvents(t *testing.T) {
	audioPayload := base64.StdEncoding.EncodeToString([]byte("pcm-reply-bytes"))

	_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
		_ = readJSONFrame(t, conn) // setup

		frames := []string{
			`{"setupComplete":{"sessionId":"sess-events"}}`,
			`{"voiceActivity":{"voiceActivityType":"ACTIVITY_START"}}`,
			`{"serverContent":{"inputTranscription":{"text":"hello world","finished":true}}}`,
			`{"serverContent":{"outputTranscription":{"text":"hi there","finished":false}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"reasoning...","thought":true},{"inlineData":{"data":"` + audioPayload + `","mimeType":"audio/pcm;rate=24000"}},{"text":"Hello!"}]}}}`,
			`{"toolCall":{"functionCalls":[{"id":"tc-1","name":"lookup","args":{"q":"loom"}}]}}`,
			`{"toolCallCancellation":{"ids":["tc-1"]}}`,
			`{"serverContent":{"interrupted":true}}`,
			`{"sessionResumptionUpdate":{"newHandle":"handle-next","resumable":true}}`,
			`{"goAway":{"timeLeft":"30s"}}`,
			`{"voiceActivity":{"voiceActivityType":"ACTIVITY_END"}}`,
			`{"serverContent":{"outputTranscription":{"text":"hi there!","finished":true},"turnComplete":true},"usageMetadata":{"promptTokenCount":100,"responseTokenCount":50,"cachedContentTokenCount":10,"thoughtsTokenCount":5,"totalTokenCount":165}}`,
		}
		for _, f := range frames {
			writeJSONFrame(t, conn, f)
		}
		_ = conn.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done"))
	})

	model, err := live.NewModel(p, "gemini-3.1-flash-live-preview", nil)
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	session, err := model.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	defer func() { _ = session.Close() }()

	var events []live.Event
	for ev, err := range session.Events() {
		if err != nil {
			t.Fatalf("unexpected Events error: %v", err)
		}
		events = append(events, ev)
	}

	var (
		gotReady       bool
		gotVADStart    bool
		gotVADEnd      bool
		gotUserTrans   bool
		gotModelTrans  int
		gotAudioChunk  bool
		gotTextChunk   bool
		gotThinkChunk  bool
		gotToolCall    bool
		gotToolCancel  bool
		gotInterrupted bool
		gotResumption  bool
		gotGoAway      bool
		gotTurnComp    *live.TurnCompleteEvent
	)

	for _, ev := range events {
		switch e := ev.(type) {
		case *live.ReadyEvent:
			if e.SessionID == "sess-events" {
				gotReady = true
			}
		case *live.VADEvent:
			if e.Speaking {
				gotVADStart = true
			} else {
				gotVADEnd = true
			}
		case *live.TranscriptEvent:
			if e.Role == message.RoleUser && e.Text == "hello world" && e.Final {
				gotUserTrans = true
			}
			if e.Role == message.RoleAssistant {
				gotModelTrans++
			}
		case *live.ChunkEvent:
			for _, blk := range e.Chunk.Content {
				switch b := blk.(type) {
				case *message.AudioBlock:
					if string(b.Data) == "pcm-reply-bytes" && b.MIMEType == "audio/pcm;rate=24000" {
						gotAudioChunk = true
					}
				case *message.TextBlock:
					if b.Text == "Hello!" {
						gotTextChunk = true
					}
				case *message.ThinkingBlock:
					if b.Thinking == "reasoning..." {
						gotThinkChunk = true
					}
				case *message.ToolCall:
					if b.ID == "tc-1" && b.Name == "lookup" && b.Args["q"] == "loom" {
						gotToolCall = true
					}
				}
			}
		case *live.ToolCancelEvent:
			if slices.Equal(e.IDs, []string{"tc-1"}) {
				gotToolCancel = true
			}
		case *live.InterruptedEvent:
			gotInterrupted = true
		case *live.ResumptionEvent:
			if e.Handle == "handle-next" {
				gotResumption = true
			}
		case *live.GoAwayEvent:
			if e.TimeLeft == 30*time.Second {
				gotGoAway = true
			}
		case *live.TurnCompleteEvent:
			gotTurnComp = e
		}
	}

	if !gotReady || !gotVADStart || !gotVADEnd || !gotUserTrans || gotModelTrans != 2 ||
		!gotAudioChunk || !gotTextChunk || !gotThinkChunk || !gotToolCall ||
		!gotToolCancel || !gotInterrupted || !gotResumption || !gotGoAway || gotTurnComp == nil {
		t.Fatalf("missing expected events: ready=%v vad=(%v,%v) userTrans=%v modelTrans=%d audio=%v text=%v think=%v tool=%v cancel=%v intr=%v resume=%v goAway=%v turnComp=%v",
			gotReady, gotVADStart, gotVADEnd, gotUserTrans, gotModelTrans,
			gotAudioChunk, gotTextChunk, gotThinkChunk, gotToolCall,
			gotToolCancel, gotInterrupted, gotResumption, gotGoAway, gotTurnComp != nil)
	}

	if gotTurnComp.Metrics == nil {
		t.Fatal("expected TurnCompleteEvent.Metrics to be populated")
	}
	if gotTurnComp.Metrics.TotalTokens != 165 ||
		gotTurnComp.Metrics.Tokens.Input != 100 ||
		gotTurnComp.Metrics.Tokens.Output != 50 ||
		gotTurnComp.Metrics.Tokens.CacheRead != 10 ||
		gotTurnComp.Metrics.Tokens.Reasoning != 5 {
		t.Fatalf("unexpected token metrics: %#v", gotTurnComp.Metrics)
	}
	if !gotTurnComp.Metrics.Priced || gotTurnComp.Metrics.TotalCost <= 0 {
		t.Fatalf("expected profile cost estimation on TurnCompleteEvent.Metrics, got %#v", gotTurnComp.Metrics)
	}
}

func TestLiveTransport_ServerErrorPropagation(t *testing.T) {
	_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
		_ = readJSONFrame(t, conn)
		writeJSONFrame(t, conn, `{"setupComplete":{}}`)
		writeJSONFrame(t, conn, `{"error":{"code":400,"message":"bad live frame","status":"INVALID_ARGUMENT"}}`)
	})

	tr, err := p.ConnectLive(context.Background(), &live.ConnectRequest{
		Model: "gemini-3.1-flash-live-preview",
	})
	if err != nil {
		t.Fatalf("ConnectLive failed: %v", err)
	}
	defer func() { _ = tr.Close() }()

	var gotErr error
	for _, err := range tr.Events() {
		if err != nil {
			gotErr = err
			break
		}
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "bad live frame") {
		t.Fatalf("expected server error containing 'bad live frame', got %v", gotErr)
	}
}

func TestLiveTransport_HandshakeErrorPreservesAPIError(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusForbidden)
		_, _ = w.Write([]byte(`{"error":{"code":403,"message":"invalid live key","status":"PERMISSION_DENIED"}}`))
	}))
	t.Cleanup(ts.Close)

	p, err := New(context.Background(), &genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "test-api-key",
		HTTPClient: ts.Client(),
		HTTPOptions: genai.HTTPOptions{
			BaseURL: strings.Replace(ts.URL, "http", "ws", 1),
		},
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	_, err = p.ConnectLive(context.Background(), &live.ConnectRequest{
		Model: "gemini-3.1-flash-live-preview",
	})
	if err == nil {
		t.Fatal("expected handshake error, got nil")
	}
	if !errors.Is(err, websocket.ErrBadHandshake) {
		t.Fatalf("expected error matching websocket.ErrBadHandshake, got %v", err)
	}
	var apiErr genai.APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected error matching genai.APIError via errors.As, got %T (%v)", err, err)
	}
	if apiErr.Code != http.StatusForbidden {
		t.Fatalf("expected APIError.Code=%d, got %d (%+v)", http.StatusForbidden, apiErr.Code, apiErr)
	}
}

func TestLiveTransport_MultiSpeakerVoiceConfig(t *testing.T) {
	t.Run("serializes multiSpeakerVoiceConfig in setup frame", func(t *testing.T) {
		var setupFrame map[string]any
		done := make(chan struct{})
		_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
			defer close(done)
			setupFrame = readJSONFrame(t, conn)
			writeJSONFrame(t, conn, `{"setupComplete":{}}`)
		})

		tr, err := p.ConnectLive(context.Background(), &live.ConnectRequest{
			Model: "gemini-3.1-flash-live-preview",
			Config: live.SessionConfig{
				Modalities: []profile.Modality{profile.ModalityAudio},
			},
			Extensions: map[string]live.Extension{
				LiveExtensionID: LiveOptions{
					LanguageCode: "en-US",
					MultiSpeaker: []SpeakerVoice{
						{Speaker: "Joe", Voice: "Puck"},
						{Speaker: "Jane", Voice: "Zephyr"},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("ConnectLive failed: %v", err)
		}
		defer func() { _ = tr.Close() }()
		<-done

		setup, _ := setupFrame["setup"].(map[string]any)
		genCfg, _ := setup["generationConfig"].(map[string]any)
		speechCfg, _ := genCfg["speechConfig"].(map[string]any)
		if speechCfg["languageCode"] != "en-US" {
			t.Fatalf("languageCode = %v, want en-US", speechCfg["languageCode"])
		}
		if speechCfg["voiceConfig"] != nil {
			t.Fatalf("expected voiceConfig omitted when MultiSpeaker is set, got %v", speechCfg["voiceConfig"])
		}
		multi, _ := speechCfg["multiSpeakerVoiceConfig"].(map[string]any)
		speakers, _ := multi["speakerVoiceConfigs"].([]any)
		if len(speakers) != 2 {
			t.Fatalf("expected 2 speakerVoiceConfigs, got %#v", speechCfg)
		}
		first, _ := speakers[0].(map[string]any)
		firstVoice, _ := first["voiceConfig"].(map[string]any)
		firstPrebuilt, _ := firstVoice["prebuiltVoiceConfig"].(map[string]any)
		if first["speaker"] != "Joe" || firstPrebuilt["voiceName"] != "Puck" {
			t.Fatalf("unexpected first speaker config: %#v", first)
		}
	})

	t.Run("rejects Voice and MultiSpeaker together", func(t *testing.T) {
		_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {})
		_, err := p.ConnectLive(context.Background(), &live.ConnectRequest{
			Model: "gemini-3.1-flash-live-preview",
			Config: live.SessionConfig{
				Voice: "Kore",
			},
			Extensions: map[string]live.Extension{
				LiveExtensionID: LiveOptions{
					MultiSpeaker: []SpeakerVoice{{Speaker: "Joe", Voice: "Puck"}},
				},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "Voice and MultiSpeaker") {
			t.Fatalf("expected mutual-exclusivity error, got %v", err)
		}
	})
}

type recordingStreamWriter struct {
	mu    sync.Mutex
	items []recordedStreamItem
}

type recordedStreamItem struct {
	source string
	data   any
}

func (w *recordingStreamWriter) Write(ctx context.Context, data any) error {
	md, _ := stream.MetadataFromContext(ctx)
	w.mu.Lock()
	w.items = append(w.items, recordedStreamItem{source: md.Source, data: data})
	w.mu.Unlock()
	return nil
}

func (w *recordingStreamWriter) snapshot() []recordedStreamItem {
	w.mu.Lock()
	defer w.mu.Unlock()
	return slices.Clone(w.items)
}

func TestLiveModel_AutoToolsHistoryAndStreamWriter(t *testing.T) {
	type weatherIn struct {
		City string `json:"city"`
	}
	type weatherOut struct {
		Condition string `json:"condition"`
		TempC     int    `json:"temp_c"`
	}

	weatherTool, err := tool.New("get_weather", "Get Weather", "Gets weather for a city",
		func(ctx context.Context, in weatherIn) (weatherOut, error) {
			return weatherOut{Condition: "Sunny", TempC: 24}, nil
		},
	)
	if err != nil {
		t.Fatalf("tool.New failed: %v", err)
	}

	audioReply := base64.StdEncoding.EncodeToString([]byte("tokyo-audio"))
	var (
		mu              sync.Mutex
		gotToolResponse map[string]any
	)

	_, p := newLiveTestServer(t, func(t *testing.T, conn *websocket.Conn) {
		_ = readJSONFrame(t, conn) // setup
		writeJSONFrame(t, conn, `{"setupComplete":{"sessionId":"sess-e2e"}}`)

		// Wait for user prompt
		_ = readJSONFrame(t, conn)

		// Ask model to call get_weather
		writeJSONFrame(t, conn, `{"toolCall":{"functionCalls":[{"id":"call-tokyo","name":"get_weather","args":{"city":"Tokyo"}}]}}`)

		// Wait for auto-executed toolResponse
		trFrame := readJSONFrame(t, conn)
		mu.Lock()
		gotToolResponse = trFrame
		mu.Unlock()

		// Stream assistant audio + text + transcript + turnComplete
		writeJSONFrame(t, conn, `{"serverContent":{"outputTranscription":{"text":"It is 24C and sunny in Tokyo.","finished":true},"modelTurn":{"role":"model","parts":[{"inlineData":{"data":"`+audioReply+`","mimeType":"audio/pcm;rate=24000"}},{"text":"It is 24C and sunny in Tokyo."}]},"turnComplete":true},"usageMetadata":{"promptTokenCount":40,"responseTokenCount":20,"totalTokenCount":60}}`)

		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	})

	sr := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(sr))
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	defer func() {
		otel.SetTracerProvider(prevTP)
		_ = tp.Shutdown(context.Background())
	}()

	sw := &recordingStreamWriter{}
	baseCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ctx := stream.WithWriter(baseCtx, sw)

	model, err := live.NewModel(p, "gemini-3.1-flash-live-preview", &live.ModelConfig{
		Instructions: "Use tools when asked about weather.",
	})
	if err != nil {
		t.Fatalf("NewModel failed: %v", err)
	}
	model = model.
		BindTools(weatherTool).
		WithAutoTools(true).
		WithHistory(true)

	session, err := model.Connect(ctx, nil)
	if err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	if err := session.Send(ctx, message.NewUserText("What's the weather in Tokyo?")); err != nil {
		t.Fatalf("session.Send failed: %v", err)
	}

	var (
		gotToolResult   *live.ToolResultEvent
		gotTurnComplete *live.TurnCompleteEvent
	)
	for ev, err := range session.Events() {
		if err != nil {
			t.Fatalf("session.Events error: %v", err)
		}
		switch e := ev.(type) {
		case *live.ToolResultEvent:
			gotToolResult = e
		case *live.TurnCompleteEvent:
			gotTurnComplete = e
		}
		if gotToolResult != nil && gotTurnComplete != nil {
			break
		}
	}

	if err := session.Close(); err != nil {
		t.Fatalf("session.Close failed: %v", err)
	}

	if gotToolResult == nil || len(gotToolResult.Results) != 1 {
		t.Fatalf("expected 1 ToolResultEvent result, got %#v", gotToolResult)
	}
	sc, ok := gotToolResult.Results[0].StructuredContent.(weatherOut)
	if !ok || sc.Condition != "Sunny" || sc.TempC != 24 {
		t.Fatalf("unexpected tool StructuredContent: %#v", gotToolResult.Results[0].StructuredContent)
	}

	mu.Lock()
	frs := gotToolResponse["toolResponse"].(map[string]any)["functionResponses"].([]any)
	mu.Unlock()
	if len(frs) != 1 || frs[0].(map[string]any)["id"] != "call-tokyo" {
		t.Fatalf("unexpected server-received toolResponse: %#v", gotToolResponse)
	}
	frResp, _ := frs[0].(map[string]any)["response"].(map[string]any)
	if frResp["condition"] != "Sunny" || frResp["temp_c"] != float64(24) {
		t.Fatalf("unexpected server-received tool response payload: %#v", frResp)
	}

	// Verify stream.Writer forwarding
	items := sw.snapshot()
	var (
		sawPricedChunk bool
		sawToolChunk   bool
		sawLiveEv      int
	)
	for _, it := range items {
		switch d := it.data.(type) {
		case message.AssistantChunk:
			if it.source != "live:Gemini 3.1 Flash Live Preview" {
				t.Fatalf("unexpected AssistantChunk source: %q", it.source)
			}
			if d.Metrics != nil {
				if !d.Metrics.Priced {
					t.Fatalf("expected priced metrics on forwarded AssistantChunk, got %#v", d.Metrics)
				}
				sawPricedChunk = true
			}
		case message.ToolChunk:
			if it.source == "tool:get_weather" {
				sawToolChunk = true
			}
		case stream.Event:
			if it.source != "live:Gemini 3.1 Flash Live Preview" {
				t.Fatalf("unexpected stream.Event source: %q", it.source)
			}
			if d.Name == "on_live_event" {
				sawLiveEv++
			}
		}
	}
	if !sawPricedChunk || !sawToolChunk || sawLiveEv < 4 {
		t.Fatalf("unexpected stream.Writer items: sawPricedChunk=%v sawToolChunk=%v sawLiveEv=%d items=%#v", sawPricedChunk, sawToolChunk, sawLiveEv, items)
	}

	// Verify conversation history recording: User -> Tool -> aggregated Assistant (ToolCall + Audio + Text)
	hist := session.History()
	if len(hist) != 3 {
		t.Fatalf("expected 3 history messages, got %d: %#v", len(hist), hist)
	}
	if hist[0].Role() != message.RoleUser || hist[0].GetContent().Text() != "What's the weather in Tokyo?" {
		t.Fatalf("unexpected hist[0]: %#v", hist[0])
	}
	if hist[1].Role() != message.RoleTool || hist[1].(*message.Tool).ToolCallID != "call-tokyo" {
		t.Fatalf("unexpected hist[1]: %#v", hist[1])
	}
	asst, ok := hist[2].(*message.Assistant)
	if !ok || len(asst.ToolCalls()) != 1 || !strings.Contains(asst.Content.Text(), "24C") {
		t.Fatalf("unexpected hist[2]: %#v", hist[2])
	}

	// Verify OTel span attribute
	spans := sr.Ended()
	var foundLiveAttr bool
	for _, sp := range spans {
		for _, attr := range sp.Attributes() {
			if attr.Key == "genai.api.type" && attr.Value.AsString() == "live" {
				foundLiveAttr = true
			}
		}
	}
	if !foundLiveAttr {
		t.Fatal("expected OTel span with genai.api.type = \"live\"")
	}
}
