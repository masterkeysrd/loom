package loomclaudecode

import (
	"bytes"
	"testing"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
)

func TestOptionsPopulateConfig(t *testing.T) {
	var trace bytes.Buffer
	handler := llm.IdleMessageHandler(func(message.Message) {})
	tools := []string{"Read", "Grep"}

	var cfg Config
	for _, opt := range []Option{
		WithRuntime(SpawnedStdio{Path: "/bin/claude"}),
		WithPermissionMode("plan"),
		WithAllowedNativeTools(tools...),
		WithSyncOnWrite(true),
		WithIdleTTL(time.Minute),
		WithShutdownTimeout(2 * time.Second),
		WithMaxSnapshots(7),
		WithQuotaCacheTTL(-1),
		WithIdleMessageHandler(handler),
		WithTraceWriter(&trace),
		nil,
	} {
		if opt != nil {
			opt(&cfg)
		}
	}

	tools[0] = "mutated"

	if rt := cfg.spawnedStdio(); rt.Path != "/bin/claude" {
		t.Errorf("runtime path = %q", rt.Path)
	}
	if cfg.Session.PermissionMode != "plan" || !cfg.Session.SyncOnWrite {
		t.Errorf("session = %+v", cfg.Session)
	}
	if len(cfg.Session.AllowedNativeTools) != 2 || cfg.Session.AllowedNativeTools[0] != "Read" {
		t.Errorf("native tools not copied: %v", cfg.Session.AllowedNativeTools)
	}
	if cfg.Proxy.IdleTTL != time.Minute || cfg.Proxy.ShutdownTimeout != 2*time.Second ||
		cfg.Proxy.MaxSnapshots != 7 || cfg.Proxy.QuotaCacheTTL != -1 {
		t.Errorf("proxy = %+v", cfg.Proxy)
	}
	if cfg.Observability.OnIdleMessage == nil || cfg.Observability.TraceWriter != &trace {
		t.Errorf("observability = %+v", cfg.Observability)
	}
}

func TestWithConfigReplacesAll(t *testing.T) {
	cfg := Config{Session: SessionOptions{PermissionMode: "plan"}}
	WithPermissionMode("acceptEdits")(&cfg)
	WithConfig(Config{Session: SessionOptions{SyncOnWrite: true}})(&cfg)
	if cfg.Session.PermissionMode != "" || !cfg.Session.SyncOnWrite {
		t.Fatalf("WithConfig should replace everything, got %+v", cfg.Session)
	}
}
