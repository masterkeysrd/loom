package loomcopilot

import (
	"context"
	"io"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
)

const (
	// SessionIDKey is the metadata/extras key on Assistant messages and chunks
	// storing the Copilot SDK session ID.
	SessionIDKey = "copilot.session_id"

	// TurnTokenKey is the metadata/extras key on Assistant messages and chunks
	// storing the opaque tip token: hash(session_id + turn_nonce + prefix_digest).
	TurnTokenKey = "copilot.turn_token"

	// PrefixDigestKey is the metadata key storing the prefix digest associated
	// with a TurnToken so retries, edits, and forks can verify history integrity.
	PrefixDigestKey = "copilot.prefix_digest"

	// EventIDKey is the metadata key storing the authoritative Copilot
	// assistant.message event ID for the turn when available.
	EventIDKey = "copilot.event_id"

	// CompactedKey is set to true in Assistant metadata when Copilot performed
	// context compaction (background or manual) for the turn.
	CompactedKey = "copilot.compacted"

	// CompactTriggerKey stores the compaction trigger ("auto" or "manual") in
	// Assistant metadata when compaction occurred.
	CompactTriggerKey = "copilot.compact_trigger"

	// CompactTokensRemovedKey stores the number of tokens freed by compaction.
	CompactTokensRemovedKey = "copilot.compact_tokens_removed"

	// CompactMessagesRemovedKey stores the number of messages removed by compaction.
	CompactMessagesRemovedKey = "copilot.compact_messages_removed"

	// SessionExtensionID is the unique identifier for the [Session] request extension.
	SessionExtensionID = "copilot.session"

	// IdleEventExtensionID is the [message.Extension] ID attached to idle
	// notification messages delivered via [llm.IdleMessageNotifier].
	IdleEventExtensionID = "copilot.idle_event"

	// SyncCheckpointExtensionID is the [message.Extension] ID attached to
	// replacement checkpoint messages delivered via OnIdleMessage or
	// [llm.OutOfSyncError.Messages] to authorize optimistic history re-basing.
	SyncCheckpointExtensionID = "copilot.sync_checkpoint"

	// DefaultCLIPath is the executable name looked up on PATH if COPILOT_CLI_PATH
	// and Connection are unset.
	DefaultCLIPath = "copilot"

	// DefaultSystemMessageMode controls how leading System messages are passed
	// to Copilot sessions ("replace" gives Loom full prompt control).
	DefaultSystemMessageMode = "replace"

	// DefaultIdleTTL is how long an idle or parked Copilot session is kept warm
	// before being disconnected by the session manager.
	DefaultIdleTTL = 15 * time.Minute
)

func init() {
	message.RegisterExtension(func() message.Extension {
		return &IdleEventExtension{}
	})
	message.RegisterExtension(func() message.Extension {
		return &SyncCheckpointExtension{}
	})
}

// IdleEventExtension is a typed [message.Extension] attached to idle
// notifications emitted via [llm.IdleMessageNotifier].
type IdleEventExtension struct {
	Kind            string `json:"kind"` // "compacting", "compacted", "truncated", "exited", "error"
	SessionID       string `json:"session_id,omitempty"`
	Trigger         string `json:"trigger,omitempty"` // "auto" or "manual"
	TokensRemoved   int64  `json:"tokens_removed,omitempty"`
	MessagesRemoved int64  `json:"messages_removed,omitempty"`
	Message         string `json:"message,omitempty"`
}

// ExtensionID returns [IdleEventExtensionID].
func (e *IdleEventExtension) ExtensionID() string { return IdleEventExtensionID }

// SyncCheckpointExtension is a typed [message.Extension] attached to
// replacement checkpoint messages emitted via OnIdleMessage or
// [llm.OutOfSyncError.Messages] so resubmitting re-arranged history re-bases
// the live Copilot session safely.
type SyncCheckpointExtension struct {
	SessionID string `json:"session_id"`
	TurnToken string `json:"turn_token"`
	SyncToken string `json:"sync_token"`
}

// ExtensionID returns [SyncCheckpointExtensionID].
func (e *SyncCheckpointExtension) ExtensionID() string { return SyncCheckpointExtensionID }

// Session is an [llm.Extension] that configures per-request Copilot SDK
// behavior such as working directory, opt-in native CLI tools, compaction, or
// bypassing session reuse.
type Session struct {
	EnableCitations *bool

	// WorkingDir overrides Config.WorkingDir for this request when creating a
	// new Copilot session.
	WorkingDir string

	// NativeTools opts in specific built-in Copilot CLI tools (e.g. "view",
	// "grep", "bash") in addition to Loom's bound tools. Empty disables built-in
	// CLI tools so Loom's bound tools own execution.
	NativeTools []string

	// ForceFresh forces a fresh Copilot session instead of reusing a warm or
	// parked session from message metadata.
	ForceFresh bool

	// Compact triggers Copilot's `session.history.compact` RPC on the active
	// session before sending any new prompt (or as a compaction-only turn if
	// there are no new messages after the last checkpoint).
	Compact bool

	// CompactInstructions supplies optional focus instructions passed to
	// `session.history.compact`.
	CompactInstructions string

	// SyncOnWrite overrides Config.SyncOnWrite for this request when non-nil.
	SyncOnWrite *bool

	// ReasoningSummary overrides the reasoning summary mode ("none", etc.)
	// when supported by the model.
	ReasoningSummary copilot.ReasoningSummary

	// SkipLargeOutputProcessing opts out of Copilot CLI spilling large Loom
	// tool results to temporary files on disk for this request.
	SkipLargeOutputProcessing *bool

	// MaxToolTurns overrides Config.MaxToolTurns for this session, bounding the
	// default maximum logical model turns per request.
	MaxToolTurns *uint32

	// EnableHostHooks overrides Config.EnableHostHooks for this session. When
	// false, user and plugin hooks from $COPILOT_HOME are disabled.
	EnableHostHooks *bool

	// ServiceTier overrides Config.ServiceTier for this session (e.g., flex).
	ServiceTier *copilot.ServiceTierOptions

	// ProgrammaticToolCalling overrides Config.ProgrammaticToolCalling for this
	// session, enabling or disabling the `run_program` tool.
	ProgrammaticToolCalling *copilot.ProgrammaticToolCallingConfig

	// LifecycleMode overrides Config.SessionLifecycleMode for fresh sessions
	// (e.g., SessionLifecycleModeInteractive or SessionLifecycleModePerTurn).
	LifecycleMode copilot.SessionLifecycleMode

	// MaxImagesRetained overrides Config.MaxImagesRetained for this session,
	// capping how many images remain in memory (must be >= 1 when non-nil).
	MaxImagesRetained *int

	// IncludeAdditionalDirectoryInstructions overrides
	// Config.IncludeAdditionalDirectoryInstructions for this session.
	IncludeAdditionalDirectoryInstructions *bool

	// RequireRepositoryTrust overrides Config.RequireRepositoryTrust for this
	// session, gating repository-configured extensions on workspace trust.
	RequireRepositoryTrust *bool
}

// ExtensionID returns [SessionExtensionID].
func (Session) ExtensionID() string { return SessionExtensionID }

func extractSessionExt(req *llm.Request) (Session, bool) {
	if req == nil || req.Extensions == nil {
		return Session{}, false
	}
	ext, ok := req.Extensions[SessionExtensionID]
	if !ok || ext == nil {
		return Session{}, false
	}
	switch v := ext.(type) {
	case Session:
		return v, true
	case *Session:
		if v == nil {
			return Session{}, false
		}
		return *v, true
	default:
		return Session{}, false
	}
}

// Config configures a Copilot SDK [Provider].
type Config struct {
	EnableCitations *bool

	// CLIPath is the path or binary name of the Copilot CLI runtime.
	// Defaults to COPILOT_CLI_PATH, then `copilot` on PATH, then the SDK's
	// embedded runtime (if bundled). Ignored when Connection is set.
	CLIPath string

	// Connection optionally overrides the Copilot SDK transport (SpawnedStdioConnection,
	// SpawnedTCPConnection, TCPConnection, or InProcessConnection).
	Connection copilot.RuntimeConnection

	// BaseDirectory sets COPILOT_HOME for spawned runtimes to isolate Copilot
	// session state and config from ~/.copilot. When empty, the Copilot SDK
	// uses its standard default (~/.copilot).
	BaseDirectory string

	// WorkingDir sets the default working directory for Copilot sessions.
	WorkingDir string

	// GitHubToken authenticates with GitHub Copilot explicitly (instead of
	// stored CLI/gh auth).
	GitHubToken string

	// GitHubClientID selects the GitHub OAuth app for runtime-managed GitHub.com
	// sign-in and Entra-to-GitHub token exchange.
	GitHubClientID string

	// GitHubClientSecret is the matching secret for browser sign-in when
	// GitHubClientID is configured.
	GitHubClientSecret string

	// UseLoggedInUser controls whether stored OAuth/gh CLI credentials are used.
	// When nil, the SDK defaults to true unless GitHubToken is set.
	UseLoggedInUser *bool

	// ClientMode controls the Copilot SDK client mode (ModeCodingAgent or
	// ModeEmpty). Defaults to ModeCodingAgent.
	ClientMode copilot.ClientMode

	// ClientName identifies this application on Copilot API requests.
	ClientName string

	// ClientInfo optionally declares editor/integration attribution on connect.
	ClientInfo *copilot.ClientInfo

	// SystemMessageMode selects "replace" (default) or "append" when a leading
	// Loom System message is present.
	SystemMessageMode string

	// PermissionHandler handles Copilot CLI permission requests for native tools
	// or MCP servers. Handlers can inspect PermissionInvocation policy helpers
	// (HostAutoApprovalAllowed, CanAcceptAssistedApproval, RequiresHumanApproval)
	// or return copilot.AcceptAssistedApproval(). When nil, requests are rejected
	// unless AllowAllPermissions is true (Copilot SDK v2.0.16 also denies
	// unhandled requests with user-not-available, while Loom's default handler
	// returns an explicit feedback message).
	PermissionHandler copilot.PermissionHandlerFunc

	// AllowAllPermissions uses copilot.PermissionHandler.ApproveAll when
	// PermissionHandler is nil.
	AllowAllPermissions bool

	// AllowedNativeTools lists built-in Copilot CLI tools to expose in addition
	// to Loom's bound tools (e.g. "view", "grep"). When empty (default),
	// built-in tools are disabled so Loom owns all tool execution.
	AllowedNativeTools []string

	// BYOKProvider configures a custom model provider (OpenAI, Azure,
	// Anthropic, or OpenAI-compatible local endpoints such as Ollama).
	BYOKProvider *copilot.ProviderConfig

	// BYOKModels optionally registers named model definitions alongside
	// BYOKProviders.
	BYOKModels []copilot.ProviderModelConfig

	// BYOKProviders optionally configures additive named BYOK provider
	// connections (cannot be combined with BYOKProvider).
	BYOKProviders []copilot.NamedProviderConfig

	// OnListModels overrides runtime `models.list` discovery (useful in BYOK mode).
	OnListModels func(ctx context.Context) ([]copilot.Model, error)

	// LogLevel sets the Copilot runtime log level ("none", "error", "warning",
	// "info", "debug", "all").
	LogLevel string

	// Env appends KEY=VALUE environment entries for child-process runtimes.
	Env []string

	// CLIArgs appends extra CLI flags for child-process runtimes.
	CLIArgs []string

	// IdleTTL controls how long idle or parked Copilot sessions stay warm before
	// being disconnected. Negative disables TTL reaping.
	IdleTTL time.Duration

	// SyncOnWrite enables optimistic sync-on-write checks: if the active
	// session compacted/truncated while idle or history diverges from the
	// session checkpoint, Stream returns *llm.OutOfSyncError instead of writing
	// or silently falling back to a fresh session.
	SyncOnWrite bool

	// OnIdleMessage registers an initial idle notification listener.
	OnIdleMessage llm.IdleMessageHandler

	// TraceWriter optionally receives structured SDK session/protocol trace lines.
	TraceWriter io.Writer

	// MaxToolTurns sets the default maximum logical model turns per request on
	// newly created sessions.
	MaxToolTurns *uint32

	// EnableHostHooks controls whether user ($COPILOT_HOME/hooks) and plugin
	// hooks run on newly created sessions. Nil inherits the SDK default (true).
	EnableHostHooks *bool

	// ServiceTier sets the default service tier preference (e.g., flex) on newly
	// created sessions.
	ServiceTier *copilot.ServiceTierOptions

	// ProgrammaticToolCalling sets the default programmatic tool calling opt-in
	// (`run_program` tool) on newly created sessions.
	ProgrammaticToolCalling *copilot.ProgrammaticToolCallingConfig

	// ReasoningSummary sets the default reasoning summary mode. A request-level
	// [Session.ReasoningSummary] overrides it.
	ReasoningSummary copilot.ReasoningSummary

	// SkipLargeOutputProcessing sets the default for opting out of Copilot CLI
	// spilling large Loom tool results to temporary files. A request-level
	// [Session.SkipLargeOutputProcessing] overrides it.
	SkipLargeOutputProcessing *bool

	// SessionLifecycleMode controls when local session end hooks run on newly
	// created sessions (empty inherits the SDK host default).
	SessionLifecycleMode copilot.SessionLifecycleMode

	// MaxImagesRetained caps how many images (user attachments and image tool
	// results) newly created sessions keep in memory (must be >= 1 when non-nil).
	MaxImagesRetained *int

	// IncludeAdditionalDirectoryInstructions controls whether newly created
	// sessions load always-on instructions from additional session directories.
	IncludeAdditionalDirectoryInstructions *bool

	// RequireRepositoryTrust requires repository trust before loading extensions
	// authorized by repository configuration on newly created sessions.
	RequireRepositoryTrust *bool
}

// Option customizes [Config] when constructing a [Provider] with [New].
type Option func(*Config)

// WithConfig replaces the whole provider configuration.
func WithConfig(cfg Config) Option { return func(c *Config) { *c = cfg } }

func sameCitationSetting(a, b *bool) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func WithEnableCitations(enabled bool) Option {
	return func(c *Config) { c.EnableCitations = new(enabled) }
}

// WithCLIPath sets the path to the Copilot CLI runtime executable.
func WithCLIPath(path string) Option {
	return func(c *Config) { c.CLIPath = path }
}

// WithConnection sets an explicit Copilot SDK [copilot.RuntimeConnection].
func WithConnection(conn copilot.RuntimeConnection) Option {
	return func(c *Config) { c.Connection = conn }
}

// WithBaseDirectory sets an explicit COPILOT_HOME directory.
func WithBaseDirectory(dir string) Option {
	return func(c *Config) { c.BaseDirectory = dir }
}

// WithWorkingDir sets the default working directory for Copilot sessions.
func WithWorkingDir(dir string) Option {
	return func(c *Config) { c.WorkingDir = dir }
}

// WithGitHubToken sets an explicit GitHub token for Copilot authentication.
func WithGitHubToken(token string) Option {
	return func(c *Config) { c.GitHubToken = token }
}

// WithGitHubOAuth selects a custom GitHub OAuth app for runtime-managed sign-in.
func WithGitHubOAuth(clientID, clientSecret string) Option {
	return func(c *Config) {
		c.GitHubClientID = clientID
		c.GitHubClientSecret = clientSecret
	}
}

// WithUseLoggedInUser controls whether stored OAuth/gh auth is used.
func WithUseLoggedInUser(use bool) Option {
	return func(c *Config) { c.UseLoggedInUser = &use }
}

// WithClientMode sets the Copilot SDK client mode (ModeCodingAgent or ModeEmpty).
func WithClientMode(mode copilot.ClientMode) Option {
	return func(c *Config) { c.ClientMode = mode }
}

// WithClientName sets the application identifier sent on API requests.
func WithClientName(name string) Option {
	return func(c *Config) { c.ClientName = name }
}

// WithSystemMessageMode sets how leading System messages are applied ("replace" or "append").
func WithSystemMessageMode(mode string) Option {
	return func(c *Config) { c.SystemMessageMode = mode }
}

// WithPermissionHandler sets a custom handler for Copilot runtime permission requests.
func WithPermissionHandler(fn copilot.PermissionHandlerFunc) Option {
	return func(c *Config) { c.PermissionHandler = fn }
}

// WithAllowAllPermissions enables auto-approval for Copilot runtime permission requests
// when no custom PermissionHandler is set.
func WithAllowAllPermissions(allow bool) Option {
	return func(c *Config) { c.AllowAllPermissions = allow }
}

// WithAllowedNativeTools enables specific built-in Copilot CLI tools.
func WithAllowedNativeTools(tools ...string) Option {
	return func(c *Config) {
		c.AllowedNativeTools = append([]string(nil), tools...)
	}
}

// WithBYOKProvider configures a custom model provider (OpenAI, Azure, Anthropic, Ollama).
func WithBYOKProvider(p *copilot.ProviderConfig) Option {
	return func(c *Config) { c.BYOKProvider = p }
}

// WithOnListModels sets a custom model catalog handler for ListModels.
func WithOnListModels(fn func(ctx context.Context) ([]copilot.Model, error)) Option {
	return func(c *Config) { c.OnListModels = fn }
}

// WithLogLevel sets the Copilot runtime log level.
func WithLogLevel(level string) Option {
	return func(c *Config) { c.LogLevel = level }
}

// WithEnv appends extra KEY=VALUE entries to child-process runtime environments.
func WithEnv(env ...string) Option {
	return func(c *Config) { c.Env = append(c.Env, env...) }
}

// WithCLIArgs appends extra flags to child-process runtime commands.
func WithCLIArgs(args ...string) Option {
	return func(c *Config) { c.CLIArgs = append(c.CLIArgs, args...) }
}

// WithIdleTTL sets the idle/parked session expiration duration.
func WithIdleTTL(ttl time.Duration) Option {
	return func(c *Config) { c.IdleTTL = ttl }
}

// WithSyncOnWrite enables or disables strict sync-on-write checks.
func WithSyncOnWrite(enabled bool) Option {
	return func(c *Config) { c.SyncOnWrite = enabled }
}

// WithIdleMessageHandler registers a handler for idle [message.Message] notifications.
func WithIdleMessageHandler(fn llm.IdleMessageHandler) Option {
	return func(c *Config) { c.OnIdleMessage = fn }
}

// WithTraceWriter sets an io.Writer that receives structured SDK trace lines.
func WithTraceWriter(w io.Writer) Option {
	return func(c *Config) { c.TraceWriter = w }
}

// WithMaxToolTurns sets the default maximum logical model turns per request.
func WithMaxToolTurns(turns uint32) Option {
	return func(c *Config) { c.MaxToolTurns = new(turns) }
}

// WithEnableHostHooks controls whether host user and plugin hooks are enabled.
func WithEnableHostHooks(enabled bool) Option {
	return func(c *Config) { c.EnableHostHooks = new(enabled) }
}

// WithServiceTier sets the default session service tier preference.
func WithServiceTier(tier *copilot.ServiceTierOptions) Option {
	return func(c *Config) {
		c.ServiceTier = cloneServiceTier(tier)
	}
}

func cloneServiceTier(tier *copilot.ServiceTierOptions) *copilot.ServiceTierOptions {
	if tier == nil {
		return nil
	}
	cp := *tier
	if cp.FallbackTier != nil {
		cp.FallbackTier = new(*cp.FallbackTier)
	}
	if cp.TimeoutSeconds != nil {
		cp.TimeoutSeconds = new(*cp.TimeoutSeconds)
	}
	return &cp
}

// WithProgrammaticToolCalling enables or disables programmatic tool calling (`run_program`).
func WithProgrammaticToolCalling(enabled bool) Option {
	return func(c *Config) {
		c.ProgrammaticToolCalling = &copilot.ProgrammaticToolCallingConfig{
			Enabled: new(enabled),
		}
	}
}

// WithClientInfo declares editor/integration attribution on connect.
func WithClientInfo(info *copilot.ClientInfo) Option {
	return func(c *Config) {
		if info == nil {
			c.ClientInfo = nil
			return
		}
		cp := *info
		c.ClientInfo = &cp
	}
}

// WithBYOKModels registers named model definitions alongside BYOK providers.
func WithBYOKModels(models ...copilot.ProviderModelConfig) Option {
	return func(c *Config) { c.BYOKModels = append([]copilot.ProviderModelConfig(nil), models...) }
}

// WithBYOKProviders configures additive named BYOK provider definitions.
func WithBYOKProviders(providers ...copilot.NamedProviderConfig) Option {
	return func(c *Config) { c.BYOKProviders = append([]copilot.NamedProviderConfig(nil), providers...) }
}

// WithReasoningSummary sets the default reasoning summary mode.
func WithReasoningSummary(mode copilot.ReasoningSummary) Option {
	return func(c *Config) { c.ReasoningSummary = mode }
}

// WithSkipLargeOutputProcessing sets whether Copilot CLI skips spilling large
// Loom tool results to temporary files by default.
func WithSkipLargeOutputProcessing(skip bool) Option {
	return func(c *Config) { c.SkipLargeOutputProcessing = new(skip) }
}

// WithSessionLifecycleMode controls when local session end hooks run.
func WithSessionLifecycleMode(mode copilot.SessionLifecycleMode) Option {
	return func(c *Config) { c.SessionLifecycleMode = mode }
}

// WithMaxImagesRetained sets the default maximum number of images kept in
// memory per session (must be >= 1).
func WithMaxImagesRetained(maxImages int) Option {
	return func(c *Config) { c.MaxImagesRetained = new(maxImages) }
}

// WithIncludeAdditionalDirectoryInstructions sets whether sessions load
// always-on instructions from additional session directories by default.
func WithIncludeAdditionalDirectoryInstructions(include bool) Option {
	return func(c *Config) { c.IncludeAdditionalDirectoryInstructions = new(include) }
}

// WithRequireRepositoryTrust sets whether sessions require repository trust
// before loading repository-configured extensions by default.
func WithRequireRepositoryTrust(required bool) Option {
	return func(c *Config) { c.RequireRepositoryTrust = new(required) }
}

func normalizeConfig(cfg *Config) Config {
	var out Config
	if cfg != nil {
		out = *cfg
		out.AllowedNativeTools = append([]string(nil), cfg.AllowedNativeTools...)
		out.Env = append([]string(nil), cfg.Env...)
		out.CLIArgs = append([]string(nil), cfg.CLIArgs...)
		out.BYOKModels = append([]copilot.ProviderModelConfig(nil), cfg.BYOKModels...)
		out.BYOKProviders = append([]copilot.NamedProviderConfig(nil), cfg.BYOKProviders...)
		if cfg.BYOKProvider != nil {
			cp := *cfg.BYOKProvider
			out.BYOKProvider = &cp
		}
		if cfg.MaxToolTurns != nil {
			out.MaxToolTurns = new(*cfg.MaxToolTurns)
		}
		if cfg.SkipLargeOutputProcessing != nil {
			out.SkipLargeOutputProcessing = new(*cfg.SkipLargeOutputProcessing)
		}
		if cfg.ClientInfo != nil {
			cp := *cfg.ClientInfo
			out.ClientInfo = &cp
		}
		if cfg.EnableHostHooks != nil {
			out.EnableHostHooks = new(*cfg.EnableHostHooks)
		}
		if cfg.ServiceTier != nil {
			out.ServiceTier = cloneServiceTier(cfg.ServiceTier)
		}
		if cfg.ProgrammaticToolCalling != nil {
			cp := *cfg.ProgrammaticToolCalling
			if cp.Enabled != nil {
				cp.Enabled = new(*cp.Enabled)
			}
			out.ProgrammaticToolCalling = &cp
		}
		if cfg.MaxImagesRetained != nil {
			out.MaxImagesRetained = new(*cfg.MaxImagesRetained)
		}
		if cfg.IncludeAdditionalDirectoryInstructions != nil {
			out.IncludeAdditionalDirectoryInstructions = new(*cfg.IncludeAdditionalDirectoryInstructions)
		}
		if cfg.RequireRepositoryTrust != nil {
			out.RequireRepositoryTrust = new(*cfg.RequireRepositoryTrust)
		}
	}

	if strings.TrimSpace(out.CLIPath) == "" && out.Connection == nil {
		if envPath := strings.TrimSpace(os.Getenv("COPILOT_CLI_PATH")); envPath != "" {
			out.CLIPath = envPath
		} else if found, err := exec.LookPath(DefaultCLIPath); err == nil {
			out.CLIPath = found
		}
	}

	if strings.TrimSpace(out.SystemMessageMode) == "" {
		out.SystemMessageMode = DefaultSystemMessageMode
	}

	if out.IdleTTL == 0 {
		out.IdleTTL = DefaultIdleTTL
	}

	return out
}
