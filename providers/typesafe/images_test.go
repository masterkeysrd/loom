package loomtypesafe_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

var (
	pngBytes  = []byte("\x89PNG\r\n\x1a\nrest-of-file")
	jpegBytes = []byte("\xff\xd8\xff\xe0rest-of-file")
)

type capturedPart struct {
	contentType string
	data        []byte
}

type capturedRequest struct {
	header      http.Header
	contentType string
	body        map[string]any
	parts       map[string]capturedPart
}

func readMultipart(t *testing.T, r *http.Request, captured *capturedRequest) []byte {
	t.Helper()
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		t.Errorf("bad multipart content type: %v", err)
		return nil
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	var request []byte
	for i := 0; ; i++ {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Errorf("reading multipart: %v", err)
			break
		}
		data, _ := io.ReadAll(part)
		if i == 0 {
			if part.FormName() != "request" || part.Header.Get("Content-Type") != "application/json" {
				t.Errorf("first part must be the JSON request, got name=%q type=%q", part.FormName(), part.Header.Get("Content-Type"))
			}
			request = data
			continue
		}
		captured.parts[part.FormName()] = capturedPart{contentType: part.Header.Get("Content-Type"), data: data}
	}
	return request
}

func imageServer(t *testing.T, response string) (*httptest.Server, *capturedRequest) {
	t.Helper()
	captured := &capturedRequest{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured.header = r.Header.Clone()
		captured.contentType = r.Header.Get("Content-Type")
		captured.parts = map[string]capturedPart{}
		var raw []byte
		if strings.HasPrefix(captured.contentType, "multipart/form-data") {
			raw = readMultipart(t, r, captured)
		} else {
			raw, _ = io.ReadAll(r.Body)
		}
		captured.body = nil
		if err := json.Unmarshal(raw, &captured.body); err != nil {
			t.Errorf("request body is not JSON: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(response))
	}))
	t.Cleanup(srv.Close)
	return srv, captured
}

func imageProvider(t *testing.T, srv *httptest.Server) *loomtypesafe.Provider {
	t.Helper()
	p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(srv.URL),
		loomtypesafe.WithCompression(false))
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestEvaluateSendsImagesAsAssets(t *testing.T) {
	srv, got := imageServer(t, `{"model":"jev-1.16.0","answers":{"mug":{"type":"box","box":{"top":0.25,"bottom":0.82,"left":0.44,"right":0.84},"confidence":0.92},"seen":{"type":"noul","noul":0.9}},"usage":{"input_tokens":290,"output_tokens":21}}`)
	p := imageProvider(t, srv)

	resp, err := p.Evaluate(context.Background(), &decision.Request{
		Model: loomtypesafe.ModelJev1_16_0,
		Input: decision.Text("kitchen").WithImages(
			message.ImageBlock{Data: pngBytes, MIMEType: "image/png"},
			message.ImageBlock{Data: jpegBytes},
		),
		Questions: []decision.Question{
			decision.Predicate("seen", "Is there a mug in `state[1]`?"),
			decision.Box("mug", "the coffee mug in `state[1]`"),
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if got.header.Get(loomtypesafe.ImagesHeader) != "true" {
		t.Errorf("images header = %q", got.header.Get(loomtypesafe.ImagesHeader))
	}

	items, _ := got.body["state"].([]any)
	if len(items) != 3 || items[0] != "kitchen" {
		t.Fatalf("state = %v", got.body["state"])
	}
	refs := items[1:]

	if !strings.HasPrefix(got.contentType, "multipart/form-data") {
		t.Fatalf("multiple images must be sent as multipart, got %q", got.contentType)
	}
	if got.header.Get("Content-Encoding") != "" {
		t.Errorf("multipart bodies must not be gzipped, got %q", got.header.Get("Content-Encoding"))
	}
	assets, _ := got.body["assets"].(map[string]any)
	if len(assets) != 2 || len(got.parts) != 2 {
		t.Fatalf("assets = %v, parts = %d", got.body["assets"], len(got.parts))
	}
	wantFormats := []string{"png", "jpg"}
	wantTypes := []string{"image/png", "image/jpeg"}
	wantData := [][]byte{pngBytes, jpegBytes}
	for i, r := range refs {
		ref := r.(string)
		if !strings.HasPrefix(ref, "loom-image-") {
			t.Errorf("reference %q lacks the loom-image- prefix", ref)
		}
		a, _ := assets[ref].(map[string]any)
		if a["type"] != "image" || a["format"] != wantFormats[i] {
			t.Errorf("asset %d = %v", i, a)
		}
		if _, has := a["data_base64"]; has {
			t.Errorf("asset %d must not embed base64 in multipart mode: %v", i, a)
		}
		name, _ := a["part"].(string)
		part, ok := got.parts[name]
		if !ok || part.contentType != wantTypes[i] || !bytes.Equal(part.data, wantData[i]) {
			t.Errorf("part %q for asset %d = %+v (ok=%v)", name, i, part, ok)
		}
	}
	if refs[0] == refs[1] {
		t.Error("references must be unique")
	}

	questions, _ := got.body["questions"].(map[string]any)
	box, _ := questions["mug"].(map[string]any)
	if box["type"] != "box" || box["instructions"] != "the coffee mug in `state[1]`" {
		t.Errorf("box question = %v", box)
	}

	ans, ok := resp.Box("mug")
	if !ok || ans.Box == nil || ans.Confidence != 0.92 {
		t.Fatalf("mug answer = %+v", ans)
	}
	left, top, right, bottom := ans.Box.Rect(1000, 500)
	if left != 440 || top != 125 || right != 840 || bottom != 410 {
		t.Errorf("rect = %d %d %d %d", left, top, right, bottom)
	}
}

func TestEvaluateImagesWithoutStateAndWithoutHeaderWhenNoImages(t *testing.T) {
	srv, got := imageServer(t, `{"model":"m","answers":{"a":{"type":"noul","noul":0.5}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	p := imageProvider(t, srv)

	_, err := p.Evaluate(context.Background(), &decision.Request{
		Model:     loomtypesafe.ModelJevLatest,
		Input:     decision.Input{}.WithImages(message.ImageBlock{Data: pngBytes}),
		Questions: []decision.Question{decision.Predicate("a", "is it?")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if ref, _ := got.body["state"].(string); !strings.HasPrefix(ref, "loom-image-") {
		t.Fatalf("a single image must be the whole state, got %v", got.body["state"])
	}
	if got.contentType != "application/json" {
		t.Errorf("a single image must stay JSON, got %q", got.contentType)
	}
	for _, v := range got.body["assets"].(map[string]any) {
		a := v.(map[string]any)
		if a["data_base64"] != base64.StdEncoding.EncodeToString(pngBytes) || a["format"] != "png" {
			t.Errorf("single-image asset = %v", a)
		}
		if _, has := a["part"]; has {
			t.Errorf("single-image asset must not use a part: %v", a)
		}
	}

	_, err = p.Evaluate(context.Background(), &decision.Request{
		Model:     loomtypesafe.ModelJevLatest,
		Input:     decision.Text("plain"),
		Questions: []decision.Question{decision.Predicate("a", "is it?")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.header.Get(loomtypesafe.ImagesHeader) != "" {
		t.Errorf("images header must be absent for text-only requests, got %q", got.header.Get(loomtypesafe.ImagesHeader))
	}
	if _, has := got.body["assets"]; has {
		t.Errorf("assets must be omitted, got %v", got.body["assets"])
	}
	if got.body["state"] != "plain" {
		t.Errorf("text state must stay unwrapped, got %v", got.body["state"])
	}
}

func TestEvaluateImageAndBoxValidation(t *testing.T) {
	srv, got := imageServer(t, `{}`)
	p := imageProvider(t, srv)

	box := decision.Box("b", "the mug")
	cases := []struct {
		name    string
		req     decision.Request
		wantErr error
		wantMsg string
	}{
		{
			name:    "url image",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Text("x").WithImages(message.ImageBlock{URL: "https://example.com/a.png"}), Questions: []decision.Question{decision.Predicate("a", "?")}},
			wantErr: profile.ErrUnsupportedModality,
			wantMsg: "inline bytes",
		},
		{
			name:    "file id image",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Text("x").WithImages(message.ImageBlock{FileID: "file_1"}), Questions: []decision.Question{decision.Predicate("a", "?")}},
			wantErr: profile.ErrUnsupportedModality,
			wantMsg: "inline bytes",
		},
		{
			name:    "webp image",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Text("x").WithImages(message.ImageBlock{Data: []byte("RIFF"), MIMEType: "image/webp"}), Questions: []decision.Question{decision.Predicate("a", "?")}},
			wantErr: profile.ErrUnsupportedModality,
			wantMsg: "PNG and JPEG",
		},
		{
			name:    "box without images",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Text("x"), Questions: []decision.Question{box}},
			wantMsg: "requires at least one image",
		},
		{
			name:    "box on jev 1.13",
			req:     decision.Request{Model: loomtypesafe.ModelJev1_13_0, Input: decision.Text("x").WithImages(message.ImageBlock{Data: pngBytes}), Questions: []decision.Question{box}},
			wantErr: profile.ErrUnsupportedCapability,
			wantMsg: "Jev 1.14 or later",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got.body = nil
			_, err := p.Evaluate(context.Background(), &tc.req)
			if err == nil {
				t.Fatal("expected an error")
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Errorf("error %v is not %v", err, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantMsg) {
				t.Errorf("error %q does not contain %q", err, tc.wantMsg)
			}
			if got.body != nil {
				t.Error("no HTTP request may be sent when validation fails")
			}
		})
	}
}

func named(name string, b message.InputBlock) message.InputBlock {
	switch x := b.(type) {
	case *message.TextBlock:
		x.Extras = map[string]any{message.ExtraNameKey: name}
	case *message.StructuredBlock:
		x.Extras = map[string]any{message.ExtraNameKey: name}
	case *message.ImageBlock:
		x.Extras = map[string]any{message.ExtraNameKey: name}
	}
	return b
}

func TestEvaluateNamedBlocksBecomeObjectKeys(t *testing.T) {
	srv, got := imageServer(t, `{"model":"m","answers":{"a":{"type":"noul","noul":0.5}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	p := imageProvider(t, srv)

	structured, err := message.NewStructured(map[string]int{"count": 2})
	if err != nil {
		t.Fatal(err)
	}
	_, err = p.Evaluate(context.Background(), &decision.Request{
		Model: loomtypesafe.ModelJev1_16_0,
		Input: decision.Of(
			named("before", &message.ImageBlock{Data: pngBytes}),
			named("after", &message.ImageBlock{Data: jpegBytes}),
			named("meta", structured),
			&message.TextBlock{Text: "compare the two"},
			&message.ImageBlock{Data: pngBytes},
		),
		Questions: []decision.Question{decision.Predicate("a", "Did `after` change from `before`?")},
	})
	if err != nil {
		t.Fatal(err)
	}

	assets, _ := got.body["assets"].(map[string]any)
	if len(assets) != 2 {
		t.Fatalf("a repeated image must be uploaded once, got %d assets: %v", len(assets), assets)
	}
	state, _ := got.body["state"].(map[string]any)
	beforeRef, _ := state["before"].(string)
	afterRef, _ := state["after"].(string)
	if _, ok := assets[beforeRef]; !ok || !strings.HasPrefix(beforeRef, "loom-image-") {
		t.Errorf("before = %v", state["before"])
	}
	if _, ok := assets[afterRef]; !ok || beforeRef == afterRef {
		t.Errorf("after = %v", state["after"])
	}
	if meta, _ := state["meta"].(map[string]any); meta["count"] != float64(2) {
		t.Errorf("structured data must stay structured, got %v", state["meta"])
	}
	rest, _ := state["content"].([]any)
	if len(rest) != 2 || rest[0] != "compare the two" || rest[1] != beforeRef {
		t.Errorf("unnamed blocks = %v (want text then a reuse of the before reference %q)", rest, beforeRef)
	}
	if got.header.Get(loomtypesafe.ImagesHeader) != "true" {
		t.Errorf("images header = %q", got.header.Get(loomtypesafe.ImagesHeader))
	}
}

func TestEvaluateStructuredStateIsSentNatively(t *testing.T) {
	srv, got := imageServer(t, `{"model":"m","answers":{"a":{"type":"noul","noul":0.5}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	p := imageProvider(t, srv)

	_, err := p.Evaluate(context.Background(), &decision.Request{
		Model:     loomtypesafe.ModelJevLatest,
		Input:     decision.State(map[string]any{"customer": "Ana", "total": 120}),
		Questions: []decision.Question{decision.Predicate("a", "Is `customer` a VIP?")},
	})
	if err != nil {
		t.Fatal(err)
	}
	state, _ := got.body["state"].(map[string]any)
	if state["customer"] != "Ana" || state["total"] != float64(120) {
		t.Fatalf("structured state must be an object, got %v", got.body["state"])
	}
	if got.header.Get(loomtypesafe.ImagesHeader) != "" {
		t.Error("no images header expected")
	}
}

func TestEvaluateQuestionInstructionsWithImages(t *testing.T) {
	srv, got := imageServer(t, `{"model":"m","answers":{"a":{"type":"noul","noul":0.5}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	p := imageProvider(t, srv)

	q := decision.Predicate("a", "").WithInstructions(
		&message.TextBlock{Text: "Is the person in `state` the one in this badge photo:"},
		named("badge", &message.ImageBlock{Data: pngBytes}),
	)
	_, err := p.Evaluate(context.Background(), &decision.Request{
		Model:     loomtypesafe.ModelJev1_16_0,
		Input:     decision.Of(&message.ImageBlock{Data: jpegBytes}),
		Questions: []decision.Question{q},
	})
	if err != nil {
		t.Fatal(err)
	}
	assets, _ := got.body["assets"].(map[string]any)
	if len(assets) != 2 {
		t.Fatalf("assets = %v", assets)
	}
	instr, _ := got.body["questions"].(map[string]any)["a"].(map[string]any)["instructions"].(map[string]any)
	ref, _ := instr["badge"].(string)
	if _, ok := assets[ref]; !ok {
		t.Errorf("named instruction image must reference an asset, got %v", instr)
	}
	if text, _ := instr["content"].([]any); len(text) != 1 || !strings.Contains(text[0].(string), "badge photo") {
		t.Errorf("unnamed instruction text must be kept under content, got %v", instr)
	}
}

func TestEvaluateRejectsBadBlocks(t *testing.T) {
	srv, got := imageServer(t, `{}`)
	p := imageProvider(t, srv)
	predicate := []decision.Question{decision.Predicate("a", "?")}

	cases := []struct {
		name    string
		req     decision.Request
		wantErr error
		wantMsg string
	}{
		{
			name:    "audio",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Of(&message.AudioBlock{Data: []byte("a")}), Questions: predicate},
			wantErr: profile.ErrUnsupportedModality,
			wantMsg: "audio",
		},
		{
			name:    "video in instructions",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Text("x"), Questions: []decision.Question{decision.Predicate("a", "").WithInstructions(&message.VideoBlock{Data: []byte("v")})}},
			wantErr: profile.ErrUnsupportedModality,
			wantMsg: "video",
		},
		{
			name:    "duplicate names",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Of(named("x", &message.TextBlock{Text: "a"}), named("x", &message.TextBlock{Text: "b"})), Questions: predicate},
			wantMsg: "duplicate block name",
		},
		{
			name:    "reserved name",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.Of(named("content", &message.TextBlock{Text: "a"})), Questions: predicate},
			wantMsg: "reserved",
		},
		{
			name:    "unencodable state",
			req:     decision.Request{Model: loomtypesafe.ModelJevLatest, Input: decision.State(make(chan int)), Questions: predicate},
			wantMsg: "marshal",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got.body = nil
			_, err := p.Evaluate(context.Background(), &tc.req)
			if err == nil {
				t.Fatal("expected an error")
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Errorf("error %v is not %v", err, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantMsg) {
				t.Errorf("error %q does not contain %q", err, tc.wantMsg)
			}
			if got.body != nil {
				t.Error("no HTTP request may be sent when validation fails")
			}
		})
	}
}

func TestEvaluateBoxNeedsInputImage(t *testing.T) {
	srv, got := imageServer(t, `{"model":"m","answers":{"b":{"type":"box","box":{"top":0,"bottom":1,"left":0,"right":1},"confidence":null}},"usage":{"input_tokens":1,"output_tokens":1}}`)
	p := imageProvider(t, srv)

	_, err := p.Evaluate(context.Background(), &decision.Request{
		Model:     loomtypesafe.ModelJev1_16_0,
		Input:     decision.Of(named("photo", &message.ImageBlock{Data: pngBytes})),
		Questions: []decision.Question{decision.Box("b", "the mug in `photo`")},
	})
	if err != nil {
		t.Fatalf("a named input image must satisfy a box question: %v", err)
	}
	if got.header.Get(loomtypesafe.ImagesHeader) != "true" {
		t.Error("images header missing")
	}
	if photo, _ := got.body["state"].(map[string]any)["photo"].(string); !strings.HasPrefix(photo, "loom-image-") {
		t.Errorf("state = %v", got.body["state"])
	}
}
