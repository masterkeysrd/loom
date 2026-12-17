package loomantigravity

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/auth"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
	"github.com/masterkeysrd/loom/tool"
)

func TestStreamToolSchema(t *testing.T) {
	const claudeSchema = `{"type":"object","$defs":{"ids":{"type":"array","items":{"type":"integer"}}},"properties":{"ids":{"$ref":"#/$defs/ids"},"label":{"type":["string","null"]}}}`
	const geminiSchema = `{"type":"object","properties":{"label":{"type":["string","null"]}}}`
	for _, tc := range []struct{ model, target, schema, declarations string }{
		{"local-alias", "claude-sonnet-4-6", claudeSchema, `[{"name":"lookup","parametersJsonSchema":` + claudeSchema + `},{"name":"ping","parametersJsonSchema":{"type":"object","properties":{}}}]`},
		{"gemini-2.5-pro", "gemini-2.5-pro", geminiSchema, `[{"name":"lookup","parameters":{"type":"OBJECT","properties":{"label":{"type":"STRING","nullable":true}}}},{"name":"ping"}]`},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var env struct {
				Model   string
				Request struct {
					Tools []struct{ FunctionDeclarations []map[string]any }
				}
			}
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				defer func() { _ = r.Body.Close() }()
				if r.URL.Path != "/v1internal:streamGenerateContent" {
					return nil, fmt.Errorf("unexpected request: %s", r.URL.Path)
				}
				if err := json.NewDecoder(r.Body).Decode(&env); err != nil {
					return nil, err
				}
				rec := httptest.NewRecorder()
				rec.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(rec, "data: {\"response\":{\"candidates\":[{\"finishReason\":\"STOP\"}]}}\n\n")
				return rec.Result(), nil
			})}
			p, err := NewProvider(&Config{
				TokenSource: auth.StaticTokenSource("token"), HTTPClient: client, CompanionProject: "project",
				Resolver: func(_ string, req sdk.GenerateContentRequest, _ map[string]bool) (string, sdk.GenerateContentRequest) {
					return tc.target, req
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			p.recordAvailableModels([]sdk.AvailableModel{{ID: tc.target}}, "token")
			var schema jsonschema.Schema
			if err := json.Unmarshal([]byte(tc.schema), &schema); err != nil {
				t.Fatal(err)
			}
			stream, err := p.Stream(t.Context(), &llm.Request{
				Model: tc.model, Messages: []message.Message{message.NewUserText("hi")},
				Tools: []tool.Definition{{Name: "lookup", InputSchema: &schema}, {Name: "ping"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			for _, err := range stream {
				if err != nil {
					t.Fatal(err)
				}
			}
			if env.Model != tc.target || len(env.Request.Tools) != 1 {
				t.Fatalf("unexpected stream request: %+v", env)
			}
			var want []map[string]any
			if err := json.Unmarshal([]byte(tc.declarations), &want); err != nil {
				t.Fatal(err)
			}
			if got := env.Request.Tools[0].FunctionDeclarations; !reflect.DeepEqual(got, want) {
				t.Errorf("functionDeclarations = %v; want %s", got, tc.declarations)
			}
		})
	}
}
