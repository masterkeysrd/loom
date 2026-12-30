package loomcopilot

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/masterkeysrd/loom/tool"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
)

func TestToTokenMetricsNormalization(t *testing.T) {
	t.Run("nil", func(t *testing.T) {
		if m := toTokenMetrics(nil); m != nil {
			t.Fatalf("expected nil metrics, got %+v", m)
		}
	})

	t.Run("openai includes cache_read in input", func(t *testing.T) {
		in := int64(1200)
		out := int64(150)
		cr := int64(800)
		dur := int64(320)
		ep := copilot.AssistantUsageAPIEndpointResponses

		m := toTokenMetrics(&copilot.AssistantUsageData{
			InputTokens:     &in,
			OutputTokens:    &out,
			CacheReadTokens: &cr,
			Duration:        &dur,
			APIEndpoint:     &ep,
		})
		if m.Tokens.Input != 1200 || m.Tokens.CacheRead != 800 || m.Tokens.Output != 150 {
			t.Fatalf("unexpected token breakdown: %+v", m.Tokens)
		}
		if m.TotalTokens != 1350 {
			t.Fatalf("expected TotalTokens=1350, got %d", m.TotalTokens)
		}
		if m.Timing.Total != 320*time.Millisecond {
			t.Fatalf("expected duration 320ms, got %v", m.Timing.Total)
		}
	})

	t.Run("credits from copilotUsage and multiplier", func(t *testing.T) {
		cost := 1.5
		status := copilot.AiCreditsStatusComplete
		m := toTokenMetrics(&copilot.AssistantUsageData{
			Cost:            &cost,
			AiCreditsStatus: &status,
			CopilotUsage: &copilot.AssistantUsageCopilotUsage{
				TotalNanoAiu: 250_000_000,
			},
		})
		if m.Credits.Amount != 0.25 || m.Credits.Unit != "ai_credits" || m.Credits.Multiplier != 1.5 || m.Credits.Status != "complete" || m.Credits.Estimated {
			t.Fatalf("unexpected credits: %+v", m.Credits)
		}
	})

	t.Run("credits fallback to multiplier as premium_requests", func(t *testing.T) {
		cost := 0.33
		m := toTokenMetrics(&copilot.AssistantUsageData{
			Cost: &cost,
		})
		if m.Credits.Amount != 0.33 || m.Credits.Unit != "premium_requests" || m.Credits.Multiplier != 0.33 {
			t.Fatalf("unexpected fallback credits: %+v", m.Credits)
		}
	})

	t.Run("anthropic v1_messages sums cache into input", func(t *testing.T) {
		in := int64(100)
		out := int64(50)
		cr := int64(500)
		cw := int64(200)
		reasoning := int64(40)
		ep := copilot.AssistantUsageAPIEndpointV1Messages

		m := toTokenMetrics(&copilot.AssistantUsageData{
			InputTokens:      &in,
			OutputTokens:     &out,
			CacheReadTokens:  &cr,
			CacheWriteTokens: &cw,
			ReasoningTokens:  &reasoning,
			APIEndpoint:      &ep,
		})
		if m.Tokens.Input != 800 {
			t.Fatalf("expected Input=800 (100+500+200), got %d", m.Tokens.Input)
		}
		if m.TotalTokens != 850 {
			t.Fatalf("expected TotalTokens=850, got %d", m.TotalTokens)
		}
		if m.Tokens.Reasoning != 40 {
			t.Fatalf("expected Reasoning=40, got %d", m.Tokens.Reasoning)
		}
	})
}

func TestSplitSystemAndConversation(t *testing.T) {
	msgs := []message.Message{
		message.NewSystem(&message.TextBlock{Text: "Sys 1"}),
		message.NewSystem(&message.TextBlock{Text: "Sys 2"}),
		message.NewUser(&message.TextBlock{Text: "Hi"}),
		message.NewSystem(&message.TextBlock{Text: "Mid system note"}),
	}

	sys, conv := splitSystemAndConversation(msgs)
	if sys != "Sys 1\n\nSys 2" {
		t.Fatalf("unexpected system prompt: %q", sys)
	}
	if len(conv) != 2 {
		t.Fatalf("expected 2 conversation messages, got %d", len(conv))
	}
	if conv[1].Role() != message.RoleSystem {
		t.Fatalf("expected mid-conversation system message preserved, got %s", conv[1].Role())
	}
}

func TestTranscriptPreambleFramesReplayedHistory(t *testing.T) {
	prompt, _, err := formatMessagesTranscript("gpt-5", []message.Message{
		message.NewUser(&message.TextBlock{Text: "turn 1"}),
		&message.Assistant{
			Content: message.Content{
				&message.TextBlock{Text: "answer 1"},
				&message.ToolCall{ID: "c1", Name: "edit", Args: map[string]any{"path": "a.go"}},
			},
		},
		&message.Tool{ToolCallID: "c1", Name: "edit", Content: message.Content{&message.TextBlock{Text: "ok"}}},
		message.NewUser(&message.TextBlock{Text: "turn 2"}),
	})
	if err != nil {
		t.Fatalf("formatMessagesTranscript: %v", err)
	}

	if !strings.HasPrefix(prompt, transcriptPreamble) {
		t.Fatalf("expected replayed transcript to start with anti-echo preamble, got %q", prompt[:min(len(prompt), 120)])
	}

	for _, marker := range []string{"[User]", "[Assistant]", "[ToolCall name=edit", "[ToolResult name=edit"} {
		if !strings.Contains(prompt, marker) {
			t.Fatalf("expected transcript body to contain %s, got %q", marker, prompt)
		}
	}

	// The single-user fast path must stay byte-identical: no preamble, no markers.
	single, _, err := formatMessagesTranscript("gpt-5", []message.Message{
		message.NewUser(&message.TextBlock{Text: "hello"}),
	})
	if err != nil {
		t.Fatalf("formatMessagesTranscript single user: %v", err)
	}
	if single != "hello" {
		t.Fatalf("expected single user prompt unchanged, got %q", single)
	}
}

func TestBuildToolFilterLists(t *testing.T) {
	avail, excl := buildToolFilterLists(nil, nil)
	if avail == nil || len(avail) != 0 {
		t.Fatalf("expected non-nil empty AvailableTools, got %#v", avail)
	}
	if len(excl) != 1 || excl[0] != "builtin:*" {
		t.Fatalf("expected ExcludedTools=[builtin:*], got %#v", excl)
	}

	tools := []tool.Definition{{Name: "shell_command"}}
	avail, excl = buildToolFilterLists(tools, nil)
	if len(avail) != 1 || avail[0] != "custom:*" {
		t.Fatalf("expected AvailableTools=[custom:*], got %#v", avail)
	}
	if len(excl) != 1 || excl[0] != "builtin:*" {
		t.Fatalf("expected ExcludedTools=[builtin:*], got %#v", excl)
	}

	avail, excl = buildToolFilterLists(tools, []string{"view", "grep"})
	if len(avail) != 3 || avail[0] != "builtin:view" || avail[1] != "builtin:grep" || avail[2] != "custom:*" {
		t.Fatalf("unexpected AvailableTools with native tools: %#v", avail)
	}
	if len(excl) != 0 {
		t.Fatalf("expected nil ExcludedTools, got %#v", excl)
	}
}

func TestBuildCopilotToolsOverridesBuiltIns(t *testing.T) {
	tools, err := buildCopilotTools([]tool.Definition{{Name: "view"}, {Name: "shell_command"}}, nil)
	if err != nil {
		t.Fatal(err)
	}

	if len(tools) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(tools))
	}

	for _, tl := range tools {
		if !tl.OverridesBuiltInTool {
			t.Fatalf("tool %q must override same-named built-ins", tl.Name)
		}
	}
}

func TestPrefixDigestChangesOnMutations(t *testing.T) {
	req := &llm.Request{
		Model: "gpt-5",
		Tools: []tool.Definition{{
			Name:        "shell_command",
			Description: "run shell",
			InputSchema: &jsonschema.Schema{Type: "object"},
		}},
	}
	prefix := []message.Message{
		message.NewUser(&message.TextBlock{Text: "hello"}),
	}

	base := computePrefixDigest(req, "sys", prefix, Session{}, nil, "/repo")
	if same := computePrefixDigest(req, "sys", prefix, Session{}, nil, "/repo"); same != base {
		t.Fatalf("expected deterministic digest, got %q != %q", same, base)
	}

	edited := []message.Message{
		message.NewUser(&message.TextBlock{Text: "hello edited"}),
	}
	if changed := computePrefixDigest(req, "sys", edited, Session{}, nil, "/repo"); changed == base {
		t.Fatal("expected digest to change when message text changes")
	}

	req2 := *req
	req2.Model = "claude-sonnet-4.6"
	if changed := computePrefixDigest(&req2, "sys", prefix, Session{}, nil, "/repo"); changed == base {
		t.Fatal("expected digest to change when model changes")
	}
}

func TestMapModelInfoAndQuota(t *testing.T) {
	maxWin := int64(200000)
	maxOut := int64(16384)
	prof := mapModelInfoToProfile(copilot.Model{
		ID:   "gpt-5",
		Name: "GPT-5",
		Capabilities: copilot.ModelCapabilities{
			Supports: &copilot.ModelCapabilitiesSupports{Vision: new(true), ReasoningEffort: new(true)},
			Limits:   &copilot.ModelCapabilitiesLimits{MaxContextWindowTokens: &maxWin, MaxOutputTokens: &maxOut},
		},
		SupportedReasoningEfforts: []string{"low", "medium", "high"},
		DefaultReasoningEffort:    new("medium"),
	})

	if prof.Capabilities.Decision {
		t.Fatal("expected Decision capability false for Copilot chat models")
	}
	if prof.Capabilities.Temperature {
		t.Fatal("expected Temperature capability false for Copilot SDK")
	}
	if !prof.Capabilities.Reasoning || len(prof.Capabilities.ReasoningOptions) != 1 {
		t.Fatalf("unexpected reasoning capabilities: %+v", prof.Capabilities)
	}
	if prof.Limits.Context != 200000 || prof.Limits.Output != 16384 {
		t.Fatalf("unexpected limits: %+v", prof.Limits)
	}

	reset := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	b := toQuotaBucket("premium_interactions", rpc.AccountQuotaSnapshot{
		EntitlementRequests: 300,
		UsedRequests:        52,
		RemainingPercentage: 82.5,
		Overage:             1.5,
		ResetDate:           &reset,
	})
	if b.ID != "premium_interactions" || b.Scope != "account" || b.Unit != llm.QuotaUnitRequests {
		t.Fatalf("unexpected bucket identity/unit: %+v", b)
	}
	if b.Limit != 300 || b.Used != 52 || b.Overage != 1.5 {
		t.Fatalf("unexpected bucket counters: %+v", b)
	}
	if b.RemainingFraction != 0.825 {
		t.Fatalf("expected RemainingFraction=0.825, got %v", b.RemainingFraction)
	}
	if b.ResetAt == nil || !b.ResetAt.Equal(reset) {
		t.Fatalf("unexpected ResetAt: %v", b.ResetAt)
	}
}

func TestMapModelInfoStaticEnrichment(t *testing.T) {
	const testModelID = "test-static-enrichment-model"
	staticProfiles[testModelID] = profile.Profile{
		ID:          testModelID,
		Name:        "Test Static Model",
		Description: "Synthetic static profile for enrichment tests",
		Family:      "gpt",
		Knowledge:   "2025-08-31",
		ReleaseDate: "2026-03-05",
		LastUpdated: "2026-03-05",
		Capabilities: profile.Capabilities{
			Completion:  true,
			Attachment:  true,
			Reasoning:   true,
			ToolCall:    true,
			Temperature: true,
			ReasoningOptions: []profile.ReasoningOption{
				{
					Type:   "effort",
					Values: []string{"none", "low", "medium", "high", "xhigh"},
				},
			},
		},
		Limits: profile.Limits{
			Context: 1050000,
			Output:  128000,
		},
		Modalities: profile.Modalities{
			Inputs: []profile.Modality{
				profile.ModalityText,
				profile.ModalityImage,
				profile.ModalityPDF,
			},
			Outputs: []profile.Modality{
				profile.ModalityText,
			},
		},
		Pricing: profile.Pricing{
			Input:     2.5,
			Output:    15,
			CacheRead: 0.25,
			TieredLimits: []profile.TierPricing{
				{
					Label:     "context>272000",
					Condition: profile.TierCondition{Type: profile.TierConditionContext, Size: 272000},
					Input:     5,
					Output:    22.5,
				},
			},
		},
	}
	t.Cleanup(func() {
		delete(staticProfiles, testModelID)
	})

	t.Run("prefers live limits and forces temperature false", func(t *testing.T) {
		maxWin := int64(500000)
		maxOut := int64(32000)
		prof := mapModelInfoToProfile(copilot.Model{
			ID:   testModelID,
			Name: "Test Model Live",
			Capabilities: copilot.ModelCapabilities{
				Supports: &copilot.ModelCapabilitiesSupports{Vision: new(false), ReasoningEffort: new(true)},
				Limits:   &copilot.ModelCapabilitiesLimits{MaxContextWindowTokens: &maxWin, MaxOutputTokens: &maxOut},
			},
			SupportedReasoningEfforts: []string{"low", "high"},
			DefaultReasoningEffort:    new("low"),
		})

		if prof.Name != "Test Model Live" {
			t.Fatalf("expected live Name preserved, got %q", prof.Name)
		}
		if prof.Capabilities.Temperature {
			t.Fatal("expected Temperature capability forced false even when static profile enables it")
		}
		if !prof.Capabilities.Attachment {
			t.Fatal("expected Attachment enriched from static profile")
		}
		if prof.Limits.Context != 500000 || prof.Limits.Output != 32000 {
			t.Fatalf("expected live limits preserved, got %+v", prof.Limits)
		}
		if len(prof.Capabilities.ReasoningOptions) != 1 || !slices.Equal(prof.Capabilities.ReasoningOptions[0].Values, []string{"low", "high"}) || prof.Capabilities.ReasoningOptions[0].Default != "low" {
			t.Fatalf("expected live ReasoningOptions preserved, got %+v", prof.Capabilities.ReasoningOptions)
		}
		if prof.Family != "gpt" || prof.Knowledge != "2025-08-31" || prof.ReleaseDate != "2026-03-05" || prof.Description == "" {
			t.Fatalf("expected static metadata enriched, got %+v", prof)
		}
		if prof.Pricing.Input != 2.5 || prof.Pricing.Output != 15 || len(prof.Pricing.TieredLimits) != 1 {
			t.Fatalf("expected static pricing and tiers enriched, got %+v", prof.Pricing)
		}
		if !slices.Contains(prof.Modalities.Inputs, profile.ModalityImage) || !slices.Contains(prof.Modalities.Inputs, profile.ModalityPDF) {
			t.Fatalf("expected static image and PDF modalities merged, got %+v", prof.Modalities.Inputs)
		}
	})

	t.Run("fills missing limits and reasoning from static profile", func(t *testing.T) {
		prof := mapModelInfoToProfile(copilot.Model{
			ID: testModelID,
		})
		if prof.Name != "Test Static Model" {
			t.Fatalf("expected static friendly Name, got %q", prof.Name)
		}
		if prof.Limits.Context != 1050000 || prof.Limits.Output != 128000 {
			t.Fatalf("expected static limits fallback, got %+v", prof.Limits)
		}
		if !prof.Capabilities.Reasoning || len(prof.Capabilities.ReasoningOptions) != 1 {
			t.Fatalf("expected static reasoning options fallback, got %+v", prof.Capabilities)
		}
		if prof.Capabilities.Temperature {
			t.Fatal("expected Temperature forced false")
		}
	})
}

func TestMapThinkingToReasoningEffort(t *testing.T) {
	if got := mapThinkingToReasoningEffort(nil); got != "" {
		t.Fatalf("expected empty, got %q", got)
	}
	if got := mapThinkingToReasoningEffort(&llm.ThinkingConfig{Effort: "HIGH"}); got != "high" {
		t.Fatalf("expected high, got %q", got)
	}
	if got := mapThinkingToReasoningEffort(&llm.ThinkingConfig{Budget: 8192}); got != "medium" {
		t.Fatalf("expected medium, got %q", got)
	}
	if got := mapThinkingToReasoningEffort(&llm.ThinkingConfig{Enabled: true}); got != "medium" {
		t.Fatalf("expected medium, got %q", got)
	}
}

func TestWireModalityValidationAndAttachments(t *testing.T) {
	pngBytes := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}
	expectedB64 := base64.StdEncoding.EncodeToString(pngBytes)

	t.Run("leading system rejects all media blocks", func(t *testing.T) {
		cases := []struct {
			name     string
			block    message.Block
			modality profile.Modality
		}{
			{"image", &message.ImageBlock{Data: pngBytes, MIMEType: "image/png"}, profile.ModalityImage},
			{"audio", &message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}, profile.ModalityAudio},
			{"video", &message.VideoBlock{Data: []byte("mp4"), MIMEType: "video/mp4"}, profile.ModalityVideo},
			{"document", &message.DocumentBlock{Data: []byte("%PDF"), MIMEType: "application/pdf"}, profile.ModalityPDF},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, _, err := splitSystemAndConversationChecked("gpt-5", []message.Message{
					message.NewSystem(&message.TextBlock{Text: "sys"}, tc.block),
					message.NewUser(&message.TextBlock{Text: "hi"}),
				})
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality, got %v", err)
				}
			})
		}
	})

	t.Run("user single message maps inline image to AttachmentBlob", func(t *testing.T) {
		msg := message.NewUser(
			&message.TextBlock{Text: "describe"},
			&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"},
		)
		prompt, atts, err := formatUserDeltaPrompt("gpt-5", []message.Message{msg})
		if err != nil {
			t.Fatalf("formatUserDeltaPrompt: %v", err)
		}
		if prompt != "describe" {
			t.Fatalf("unexpected prompt: %q", prompt)
		}
		if len(atts) != 1 {
			t.Fatalf("expected 1 attachment, got %d", len(atts))
		}
		blob, ok := atts[0].(*copilot.AttachmentBlob)
		if !ok {
			t.Fatalf("expected *copilot.AttachmentBlob, got %T", atts[0])
		}
		if blob.Data == nil || *blob.Data != expectedB64 || blob.MIMEType != "image/png" {
			t.Fatalf("unexpected blob attachment: %+v", blob)
		}

		// Also verify mime detection fallback when MIMEType is empty.
		_, atts2, err := formatMessagesTranscript("gpt-5", []message.Message{
			message.NewUser(&message.ImageBlock{Data: pngBytes}),
		})
		if err != nil {
			t.Fatalf("formatMessagesTranscript: %v", err)
		}
		if len(atts2) != 1 || atts2[0].(*copilot.AttachmentBlob).MIMEType != "image/png" {
			t.Fatalf("expected inferred image/png mime, got %+v", atts2)
		}
	})

	t.Run("user maps inline PDF to application/pdf AttachmentBlob", func(t *testing.T) {
		pdfBytes := []byte("%PDF-1.4 test")
		expectedPDFB64 := base64.StdEncoding.EncodeToString(pdfBytes)
		msg := message.NewUser(
			&message.TextBlock{Text: "summarize"},
			&message.DocumentBlock{Data: pdfBytes, MIMEType: "application/pdf"},
		)
		prompt, atts, err := formatUserDeltaPrompt("gpt-6.2-astra", []message.Message{msg})
		if err != nil {
			t.Fatalf("formatUserDeltaPrompt: %v", err)
		}
		if prompt != "summarize" {
			t.Fatalf("unexpected prompt: %q", prompt)
		}
		if len(atts) != 1 {
			t.Fatalf("expected 1 attachment, got %d", len(atts))
		}
		blob, ok := atts[0].(*copilot.AttachmentBlob)
		if !ok {
			t.Fatalf("expected *copilot.AttachmentBlob, got %T", atts[0])
		}
		if blob.Data == nil || *blob.Data != expectedPDFB64 || blob.MIMEType != "application/pdf" {
			t.Fatalf("unexpected pdf blob attachment: %+v", blob)
		}
	})

	t.Run("user rejects empty or url-only image and non-image media", func(t *testing.T) {
		cases := []struct {
			name  string
			block message.Block
		}{
			{"empty image", &message.ImageBlock{}},
			{"url-only image", &message.ImageBlock{URL: "https://example.com/img.png", MIMEType: "image/png"}},
			{"audio", &message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"}},
			{"video", &message.VideoBlock{Data: []byte("mp4"), MIMEType: "video/mp4"}},
			{"url-only document", &message.DocumentBlock{URL: "https://example.com/a.pdf", MIMEType: "application/pdf"}},
			{"empty document", &message.DocumentBlock{}},
			{"plain-text document", &message.DocumentBlock{Data: []byte("hello"), MIMEType: "text/plain"}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, _, err := formatUserDeltaPrompt("gpt-5", []message.Message{
					message.NewUser(&message.TextBlock{Text: "hi"}, tc.block),
				})
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality for %s, got %v", tc.name, err)
				}
			})
		}
	})

	t.Run("user rejects image formats the SDK will not forward", func(t *testing.T) {
		bmp := append([]byte("BM"), make([]byte, 100)...)
		cases := []struct {
			name  string
			block message.Block
		}{
			{"bmp declared", &message.ImageBlock{Data: []byte("data"), MIMEType: "image/bmp"}},
			{"tiff declared", &message.ImageBlock{Data: []byte("data"), MIMEType: "image/tiff"}},
			{"bmp detected", &message.ImageBlock{Data: bmp}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, _, err := formatUserDeltaPrompt("gpt-5", []message.Message{
					message.NewUser(&message.TextBlock{Text: "hi"}, tc.block),
				})
				if !errors.Is(err, profile.ErrUnsupportedModality) {
					t.Fatalf("expected ErrUnsupportedModality for %s, got %v", tc.name, err)
				}
			})
		}
	})

	t.Run("transcript allows thinking and final user image, rejects historical media", func(t *testing.T) {
		// Lenient ThinkingBlock on assistant + inline image on final user turn.
		prompt, atts, err := formatMessagesTranscript("gpt-5", []message.Message{
			message.NewUser(&message.TextBlock{Text: "turn 1"}),
			&message.Assistant{
				Content: message.Content{
					&message.ThinkingBlock{Thinking: "internal thought"},
					&message.TextBlock{Text: "answer 1"},
				},
			},
			message.NewUser(
				&message.TextBlock{Text: "turn 2"},
				&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"},
			),
		})
		if err != nil {
			t.Fatalf("expected thinking + final user image to succeed, got %v", err)
		}
		if len(atts) != 1 {
			t.Fatalf("expected 1 attachment on final user turn, got %d", len(atts))
		}
		if prompt == "" {
			t.Fatal("expected non-empty transcript prompt")
		}

		// Historical user image must error rather than drop or misattribute.
		_, _, err = formatMessagesTranscript("gpt-5", []message.Message{
			message.NewUser(&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"}),
			&message.Assistant{Content: message.Content{&message.TextBlock{Text: "answer 1"}}},
			message.NewUser(&message.TextBlock{Text: "turn 2"}),
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for historical user image, got %v", err)
		}

		// Assistant media must error.
		_, _, err = formatMessagesTranscript("gpt-5", []message.Message{
			&message.Assistant{Content: message.Content{&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"}}},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for assistant image, got %v", err)
		}

		// Mid-conversation system media must error.
		_, _, err = formatMessagesTranscript("gpt-5", []message.Message{
			message.NewUser(&message.TextBlock{Text: "hi"}),
			message.NewSystem(&message.AudioBlock{Data: []byte("a"), MIMEType: "audio/mp3"}),
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for mid-conversation system audio, got %v", err)
		}

		// Historical tool media in transcript must error.
		_, _, err = formatMessagesTranscript("gpt-5", []message.Message{
			&message.Tool{
				ToolCallID: "c1",
				Name:       "screenshot",
				Content:    message.Content{&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"}},
			},
		})
		if !errors.Is(err, profile.ErrUnsupportedModality) {
			t.Fatalf("expected ErrUnsupportedModality for historical tool image, got %v", err)
		}
	})

	t.Run("toToolResult maps inline image and rejects unsupported modalities", func(t *testing.T) {
		res, err := toToolResult(&message.Tool{
			ToolCallID: "c1",
			Name:       "screenshot",
			Content: message.Content{
				&message.TextBlock{Text: "ok"},
				&message.ImageBlock{Data: pngBytes, MIMEType: "image/png"},
			},
		}, "gpt-5", false)
		if err != nil {
			t.Fatalf("toToolResult inline image: %v", err)
		}
		if res.TextResultForLLM != "ok" || len(res.BinaryResultsForLLM) != 1 {
			t.Fatalf("unexpected tool result: %+v", res)
		}
		if res.BinaryResultsForLLM[0].Data != expectedB64 || res.BinaryResultsForLLM[0].MIMEType != "image/png" || res.BinaryResultsForLLM[0].Type != "image" {
			t.Fatalf("unexpected binary result: %+v", res.BinaryResultsForLLM[0])
		}

		pdfBytes := []byte("%PDF-1.4 test")
		resPDF, err := toToolResult(&message.Tool{
			ToolCallID: "c2",
			Name:       "fetch_doc",
			Content: message.Content{
				&message.TextBlock{Text: "done"},
				&message.DocumentBlock{Data: pdfBytes, MIMEType: "application/pdf"},
			},
		}, "gpt-5", false)
		if err != nil {
			t.Fatalf("toToolResult inline pdf: %v", err)
		}
		if len(resPDF.BinaryResultsForLLM) != 1 {
			t.Fatalf("unexpected pdf tool result: %+v", resPDF)
		}
		if resPDF.BinaryResultsForLLM[0].MIMEType != "application/pdf" || resPDF.BinaryResultsForLLM[0].Type != "resource" {
			t.Fatalf("unexpected pdf binary result: %+v", resPDF.BinaryResultsForLLM[0])
		}

		for _, blk := range []message.Block{
			&message.ImageBlock{},
			&message.ImageBlock{URL: "https://example.com/a.png"},
			&message.AudioBlock{Data: []byte("wav"), MIMEType: "audio/wav"},
			&message.VideoBlock{Data: []byte("mp4"), MIMEType: "video/mp4"},
			&message.DocumentBlock{URL: "https://example.com/a.pdf", MIMEType: "application/pdf"},
			&message.DocumentBlock{Data: []byte("hello"), MIMEType: "text/plain"},
		} {
			_, err := toToolResult(&message.Tool{
				ToolCallID: "c1",
				Name:       "t",
				Content:    message.Content{blk},
			}, "gpt-5", false)
			if !errors.Is(err, profile.ErrUnsupportedModality) {
				t.Fatalf("expected ErrUnsupportedModality for %T, got %v", blk, err)
			}
		}
	})
}

func TestToToolResultSkipLargeOutputProcessing(t *testing.T) {
	toolMsgs := []*message.Tool{
		{
			ToolCallID: "c1",
			Name:       "read_file",
			Content:    message.Content{&message.TextBlock{Text: "large output"}},
		},
		{
			ToolCallID: "c2",
			Name:       "run_cmd",
			IsError:    true,
			Content:    message.Content{&message.TextBlock{Text: "boom"}},
		},
	}

	t.Run("false leaves SkipLargeOutputProcessing nil and omitted from JSON", func(t *testing.T) {
		results, err := prepareToolResults("gpt-5", toolMsgs, false)
		if err != nil {
			t.Fatalf("prepareToolResults: %v", err)
		}
		if len(results) != 2 {
			t.Fatalf("expected 2 results, got %d", len(results))
		}
		for i, res := range results {
			if res.SkipLargeOutputProcessing != nil {
				t.Fatalf("result %d: expected nil SkipLargeOutputProcessing, got %v", i, *res.SkipLargeOutputProcessing)
			}
			raw, err := json.Marshal(res)
			if err != nil {
				t.Fatalf("marshal result %d: %v", i, err)
			}
			if strings.Contains(string(raw), "skipLargeOutputProcessing") {
				t.Fatalf("result %d: expected skipLargeOutputProcessing omitted from JSON, got %s", i, string(raw))
			}
		}

		fallback, err := toToolResult(nil, "gpt-5", false)
		if err != nil {
			t.Fatalf("toToolResult(nil): %v", err)
		}
		if fallback.SkipLargeOutputProcessing != nil {
			t.Fatalf("fallback: expected nil SkipLargeOutputProcessing, got %v", *fallback.SkipLargeOutputProcessing)
		}
	})

	t.Run("true sets SkipLargeOutputProcessing to *true and serializes it", func(t *testing.T) {
		results, err := prepareToolResults("gpt-5", toolMsgs, true)
		if err != nil {
			t.Fatalf("prepareToolResults: %v", err)
		}
		if len(results) != 2 {
			t.Fatalf("expected 2 results, got %d", len(results))
		}
		for i, res := range results {
			if res.SkipLargeOutputProcessing == nil || !*res.SkipLargeOutputProcessing {
				t.Fatalf("result %d: expected SkipLargeOutputProcessing=*true, got %v", i, res.SkipLargeOutputProcessing)
			}
			raw, err := json.Marshal(res)
			if err != nil {
				t.Fatalf("marshal result %d: %v", i, err)
			}
			if !strings.Contains(string(raw), `"skipLargeOutputProcessing":true`) {
				t.Fatalf("result %d: expected skipLargeOutputProcessing:true in JSON, got %s", i, string(raw))
			}
		}

		fallback, err := toToolResult(nil, "gpt-5", true)
		if err != nil {
			t.Fatalf("toToolResult(nil): %v", err)
		}
		if fallback.SkipLargeOutputProcessing == nil || !*fallback.SkipLargeOutputProcessing {
			t.Fatalf("fallback: expected SkipLargeOutputProcessing=*true, got %v", fallback.SkipLargeOutputProcessing)
		}
	})
}
