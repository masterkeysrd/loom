package loomcopilot

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	copilot "github.com/microsoft/copilot-sdk/go/v2"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
)

type sessionManager struct {
	cfg Config

	clientMu sync.Mutex
	client   *copilot.Client

	mu      sync.Mutex
	closed  bool
	byToken map[string]*copilotSession
	allSess map[*copilotSession]struct{}

	idleMu        sync.Mutex
	idleListeners map[int64]llm.IdleMessageHandler
	nextIdleID    int64

	stopReap chan struct{}
	reapDone chan struct{}
}

func newSessionManager(cfg Config) (*sessionManager, error) {
	m := &sessionManager{
		cfg:           cfg,
		byToken:       make(map[string]*copilotSession),
		allSess:       make(map[*copilotSession]struct{}),
		idleListeners: make(map[int64]llm.IdleMessageHandler),
		stopReap:      make(chan struct{}),
		reapDone:      make(chan struct{}),
	}

	if cfg.OnIdleMessage != nil {
		m.addIdleListener(cfg.OnIdleMessage)
	}

	if cfg.IdleTTL > 0 {
		go m.reapLoop(cfg.IdleTTL)
	} else {
		close(m.reapDone)
	}

	return m, nil
}

func (m *sessionManager) ensureClient(ctx context.Context) (*copilot.Client, error) {
	m.mu.Lock()
	closed := m.closed
	m.mu.Unlock()
	if closed {
		return nil, fmt.Errorf("copilot: provider is closed")
	}

	m.clientMu.Lock()
	defer m.clientMu.Unlock()

	if m.client != nil {
		return m.client, nil
	}

	var env []string
	if len(m.cfg.Env) > 0 {
		env = append(os.Environ(), m.cfg.Env...)
	}

	baseDir := strings.TrimSpace(m.cfg.BaseDirectory)
	conn := m.cfg.Connection
	if conn == nil {
		conn = copilot.SpawnedStdioConnection{
			BaseDirectory:    baseDir,
			Path:             m.cfg.CLIPath,
			Args:             m.cfg.CLIArgs,
			Env:              env,
			WorkingDirectory: m.cfg.WorkingDir,
		}
	} else if baseDir != "" {
		switch c := conn.(type) {
		case copilot.SpawnedStdioConnection:
			if c.BaseDirectory == "" {
				c.BaseDirectory = baseDir
				conn = c
			}
		case copilot.SpawnedTCPConnection:
			if c.BaseDirectory == "" {
				c.BaseDirectory = baseDir
				conn = c
			}
		case copilot.InProcessConnection:
			if c.BaseDirectory == "" {
				c.BaseDirectory = baseDir
				conn = c
			}
		}
	}

	mode := m.cfg.ClientMode
	if mode == "" {
		mode = copilot.ModeCodingAgent
	}

	if (m.cfg.GitHubClientID != "" || m.cfg.GitHubClientSecret != "") && strings.TrimSpace(m.cfg.GitHubClientID) == "" {
		return nil, fmt.Errorf("copilot: GitHub OAuth requires a non-blank client ID")
	}
	if m.cfg.GitHubClientSecret != "" && strings.TrimSpace(m.cfg.GitHubClientSecret) == "" {
		return nil, fmt.Errorf("copilot: GitHub OAuth client secret cannot be blank")
	}

	clientOpts := &copilot.ClientOptions{
		Runtime:    conn,
		Mode:       mode,
		ClientInfo: m.cfg.ClientInfo,
		Observability: copilot.ClientObservabilityOptions{
			LogLevel: m.cfg.LogLevel,
		},
		GitHub: copilot.ClientGitHubOptions{
			Token:           m.cfg.GitHubToken,
			ClientID:        m.cfg.GitHubClientID,
			ClientSecret:    m.cfg.GitHubClientSecret,
			UseLoggedInUser: m.cfg.UseLoggedInUser,
		},
		Models: copilot.ClientModelOptions{
			OnListModels: m.cfg.OnListModels,
		},
	}

	client := copilot.NewClient(clientOpts)
	if err := client.Start(ctx); err != nil {
		return nil, fmt.Errorf("copilot: start sdk client: %w", err)
	}

	m.client = client
	return client, nil
}

func (m *sessionManager) listModels(ctx context.Context) ([]copilot.Model, error) {
	client, err := m.ensureClient(ctx)
	if err != nil {
		return nil, err
	}
	return client.ListModels(ctx)
}

func (m *sessionManager) listDecisionModels(ctx context.Context) ([]rpc.DecisionModelInfo, error) {
	client, err := m.ensureClient(ctx)
	if err != nil {
		return nil, err
	}
	return client.ListDecisionModels(ctx)
}

func (m *sessionManager) askDecision(ctx context.Context, req *rpc.DecisionsAskRequest) (*rpc.DecisionsAskResult, error) {
	client, err := m.ensureClient(ctx)
	if err != nil {
		return nil, err
	}
	return client.Decisions().Ask(ctx, req)
}

func (m *sessionManager) getQuotas(ctx context.Context) (*rpc.AccountGetQuotaResult, error) {
	client, err := m.ensureClient(ctx)
	if err != nil {
		return nil, err
	}
	if client.RPC == nil || client.RPC.Account == nil {
		return nil, fmt.Errorf("copilot: server account RPC is unavailable")
	}
	return client.RPC.Account.GetQuota(ctx, nil)
}

func (m *sessionManager) reapLoop(ttl time.Duration) {
	defer close(m.reapDone)
	interval := min(max(ttl/2, time.Second), time.Minute)
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-m.stopReap:
			return
		case now := <-ticker.C:
			m.reapExpired(now, ttl)
		}
	}
}

func (m *sessionManager) reapExpired(now time.Time, ttl time.Duration) {
	var toClose []*copilotSession
	m.mu.Lock()
	for tok, s := range m.byToken {
		s.mu.Lock()
		expired := !s.closed && now.Sub(s.lastUsed) > ttl
		s.mu.Unlock()
		if expired {
			delete(m.byToken, tok)
			delete(m.allSess, s)
			toClose = append(toClose, s)
		}
	}
	m.mu.Unlock()

	for _, s := range toClose {
		_ = s.close()
	}
}

func (m *sessionManager) close() error {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	toClose := make([]*copilotSession, 0, len(m.allSess))
	for s := range m.allSess {
		toClose = append(toClose, s)
	}
	m.byToken = make(map[string]*copilotSession)
	m.allSess = make(map[*copilotSession]struct{})
	m.mu.Unlock()

	close(m.stopReap)
	<-m.reapDone

	for _, s := range toClose {
		_ = s.close()
	}

	m.clientMu.Lock()
	c := m.client
	m.client = nil
	m.clientMu.Unlock()
	if c != nil {
		_ = c.Stop()
	}

	return nil
}

func (m *sessionManager) addIdleListener(fn llm.IdleMessageHandler) func() {
	if fn == nil {
		return func() {}
	}
	m.idleMu.Lock()
	m.nextIdleID++
	id := m.nextIdleID
	m.idleListeners[id] = fn
	m.idleMu.Unlock()

	return func() {
		m.idleMu.Lock()
		delete(m.idleListeners, id)
		m.idleMu.Unlock()
	}
}

func (m *sessionManager) handleSessionIdle(s *copilotSession, newToken string, msg message.Message) {
	if newToken != "" && s != nil {
		m.mu.Lock()
		if !m.closed {
			m.byToken[newToken] = s
		}
		m.mu.Unlock()
	}

	m.idleMu.Lock()
	listeners := make([]llm.IdleMessageHandler, 0, len(m.idleListeners))
	for _, fn := range m.idleListeners {
		listeners = append(listeners, fn)
	}
	m.idleMu.Unlock()

	for _, fn := range listeners {
		fn(msg)
	}
}

type routePlan struct {
	route         string // "parked_tool", "warm_user", "fresh"
	session       *copilotSession
	turnQueue     *turnQueue
	priorMessages []message.Message
	systemPrompt  string
	ext           Session
	workingDir    string
	compact       compactState
	compactOnly   bool
	sendFn        func() (compactState, error)
	onDone        func(turnResult)
}

func (m *sessionManager) buildPermissionHandler() copilot.PermissionHandlerFunc {
	if m.cfg.PermissionHandler != nil {
		return m.cfg.PermissionHandler
	}
	if m.cfg.AllowAllPermissions {
		return copilot.PermissionHandler.ApproveAll
	}
	return func(req copilot.PermissionRequest, _ copilot.PermissionInvocation) (rpc.PermissionDecision, error) {
		feedback := "permission denied by default; bind Loom tools or configure PermissionHandler/AllowAllPermissions"
		return &rpc.PermissionDecisionReject{
			Feedback: &feedback,
		}, nil
	}
}

func (m *sessionManager) prepareAndDispatch(ctx context.Context, req *llm.Request) (*routePlan, error) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, fmt.Errorf("copilot: provider is closed")
	}
	m.mu.Unlock()

	ext, _ := extractSessionExt(req)
	if ext.EnableCitations == nil {
		ext.EnableCitations = m.cfg.EnableCitations
	}
	if ext.EnableCitations != nil {
		ext.EnableCitations = new(*ext.EnableCitations)
	}
	if ext.MaxToolTurns == nil && m.cfg.MaxToolTurns != nil {
		ext.MaxToolTurns = new(*m.cfg.MaxToolTurns)
	}
	if ext.EnableHostHooks == nil && m.cfg.EnableHostHooks != nil {
		ext.EnableHostHooks = new(*m.cfg.EnableHostHooks)
	}
	if ext.ServiceTier == nil && m.cfg.ServiceTier != nil {
		ext.ServiceTier = cloneServiceTier(m.cfg.ServiceTier)
	}
	if ext.ProgrammaticToolCalling == nil && m.cfg.ProgrammaticToolCalling != nil {
		cp := *m.cfg.ProgrammaticToolCalling
		if cp.Enabled != nil {
			cp.Enabled = new(*cp.Enabled)
		}
		ext.ProgrammaticToolCalling = &cp
	}
	if ext.LifecycleMode == "" {
		ext.LifecycleMode = m.cfg.SessionLifecycleMode
	}
	if ext.ReasoningSummary == "" {
		ext.ReasoningSummary = m.cfg.ReasoningSummary
	}
	if ext.SkipLargeOutputProcessing == nil && m.cfg.SkipLargeOutputProcessing != nil {
		ext.SkipLargeOutputProcessing = new(*m.cfg.SkipLargeOutputProcessing)
	}
	if ext.MaxImagesRetained == nil && m.cfg.MaxImagesRetained != nil {
		ext.MaxImagesRetained = new(*m.cfg.MaxImagesRetained)
	}
	if ext.IncludeAdditionalDirectoryInstructions == nil && m.cfg.IncludeAdditionalDirectoryInstructions != nil {
		ext.IncludeAdditionalDirectoryInstructions = new(*m.cfg.IncludeAdditionalDirectoryInstructions)
	}
	if ext.RequireRepositoryTrust == nil && m.cfg.RequireRepositoryTrust != nil {
		ext.RequireRepositoryTrust = new(*m.cfg.RequireRepositoryTrust)
	}
	skipLargeOutput := ext.SkipLargeOutputProcessing != nil && *ext.SkipLargeOutputProcessing
	syncOnWrite := m.cfg.SyncOnWrite
	if ext.SyncOnWrite != nil {
		syncOnWrite = *ext.SyncOnWrite
	}

	systemPrompt, convMessages, err := splitSystemAndConversationChecked(req.Model, req.Messages)
	if err != nil {
		return nil, err
	}
	allowedNative := resolveAllowedNativeTools(m.cfg, ext)
	workingDir := m.cfg.WorkingDir
	if ext.WorkingDir != "" {
		workingDir = ext.WorkingDir
	}

	if !ext.ForceFresh {
		if meta, idx, found := findLastSessionCheckpoint(convMessages); found {
			prefixMsgs := convMessages[:idx+1]
			deltaMsgs := convMessages[idx+1:]
			currentDigest := computePrefixDigest(req, systemPrompt, prefixMsgs, ext, allowedNative, workingDir)

			sess, idleCS, syncErr := m.claimLiveSession(meta, currentDigest, syncOnWrite, ext.EnableCitations)
			if syncErr != nil {
				return nil, syncErr
			}
			if sess != nil {
				if toolMsgs, ok := areAllToolResults(deltaMsgs); ok && sess.hasParkedCalls() {
					preparedResults, err := prepareToolResults(req.Model, toolMsgs, skipLargeOutput)
					if err != nil {
						m.retireSession(sess)
						return nil, err
					}
					q := sess.beginTurn()
					return &routePlan{
						route:         "parked_tool",
						session:       sess,
						turnQueue:     q,
						priorMessages: convMessages,
						systemPrompt:  systemPrompt,
						ext:           ext,
						workingDir:    workingDir,
						compact:       idleCS,
						sendFn: func() (compactState, error) {
							sess.tracef("[tool.deliver] session=%s count=%d", sess.id, len(toolMsgs))
							return idleCS, sess.sendToolResults(toolMsgs, preparedResults, skipLargeOutput)
						},
					}, nil
				}

				if _, isTools := areAllToolResults(deltaMsgs); !isTools && !sess.hasParkedCalls() && (len(deltaMsgs) > 0 || ext.Compact) {
					if len(deltaMsgs) == 0 && ext.Compact {
						q := sess.beginTurn()
						return &routePlan{
							route:         "warm_user",
							session:       sess,
							turnQueue:     q,
							priorMessages: convMessages,
							systemPrompt:  systemPrompt,
							ext:           ext,
							workingDir:    workingDir,
							compact:       idleCS,
							compactOnly:   true,
						}, nil
					}

					prompt, attachments, err := formatUserDeltaPrompt(req.Model, deltaMsgs)
					if err != nil {
						m.retireSession(sess)
						return nil, err
					}
					msgOpts, err := buildMessageOptions(req, prompt, attachments)
					if err != nil {
						m.retireSession(sess)
						return nil, err
					}
					q := sess.beginTurn()

					return &routePlan{
						route:         "warm_user",
						session:       sess,
						turnQueue:     q,
						priorMessages: convMessages,
						systemPrompt:  systemPrompt,
						ext:           ext,
						workingDir:    workingDir,
						compact:       idleCS,
						sendFn: func() (compactState, error) {
							cs := idleCS
							if ext.Compact {
								mCS, cerr := sess.runCompactTurn(ctx, ext.CompactInstructions)
								if cerr != nil {
									return cs, cerr
								}
								cs = mCS
							}
							sess.tracef("[send] session=%s route=warm_user len=%d attachments=%d", sess.id, len(msgOpts.Prompt), len(msgOpts.Attachments))
							_, serr := sess.sdkSession.Send(ctx, msgOpts)
							return cs, serr
						},
					}, nil
				}

				// Mismatched delta shape for live session; retire it cleanly before fresh start.
				m.retireSession(sess)
			}

			if syncOnWrite {
				reason := "session_unavailable"
				if currentDigest != meta.PrefixDigest {
					reason = "prefix_mismatch"
				}
				return nil, &llm.OutOfSyncError{
					Provider: "copilot",
					Reason:   reason,
				}
			}
		}
	}

	// Path C: Create a fresh Copilot SDK session seeded from Request.Messages.
	prompt, attachments, err := formatMessagesTranscript(req.Model, convMessages)
	if err != nil {
		return nil, err
	}
	msgOpts, err := buildMessageOptions(req, prompt, attachments)
	if err != nil {
		return nil, err
	}

	client, err := m.ensureClient(ctx)
	if err != nil {
		return nil, err
	}

	wrapper := newCopilotSessionWrapper(
		req.Model,
		req.Tools,
		allowedNative,
		m.handleSessionIdle,
		m.cfg.TraceWriter,
	)

	wrapper.enableCitations = ext.EnableCitations
	tools, err := buildCopilotTools(req.Tools, wrapper.makeToolHandler())
	if err != nil {
		return nil, err
	}

	availableTools, excludedTools := buildToolFilterLists(req.Tools, allowedNative)
	sessionCfg := &copilot.CreateSessionOptions{
		Model:            req.Model,
		ClientName:       m.cfg.ClientName,
		WorkingDirectory: workingDir,
		Inference: copilot.SessionInferenceOptions{
			ReasoningEffort:  mapThinkingToReasoningEffort(req.Thinking),
			ReasoningSummary: ext.ReasoningSummary,
			EnableCitations:  ext.EnableCitations,
			ServiceTier:      ext.ServiceTier,
			Providers:        m.cfg.BYOKProviders,
			Models:           m.cfg.BYOKModels,
		},
		Tools: copilot.SessionToolOptions{
			Definitions:             tools,
			AvailableTools:          availableTools,
			ExcludedTools:           excludedTools,
			ProgrammaticToolCalling: ext.ProgrammaticToolCalling,
		},
		Hooks: copilot.SessionHookOptions{
			EnableHostHooks: ext.EnableHostHooks,
		},
		State: copilot.SessionStateOptions{
			MaxImagesRetained: ext.MaxImagesRetained,
		},
		Instructions: copilot.CreateSessionInstructionOptions{
			IncludeAdditionalDirectories: ext.IncludeAdditionalDirectoryInstructions,
		},
		Extensions: copilot.SessionExtensionOptions{
			RequireRepositoryTrust: ext.RequireRepositoryTrust,
		},
		Execution: copilot.SessionExecutionOptions{
			MaxToolTurns: ext.MaxToolTurns,
		},
		Agents: copilot.SessionAgentOptions{
			IncludedBuiltinAgents: []string{},
		},
		Permissions: copilot.SessionPermissionOptions{
			OnRequest: m.buildPermissionHandler(),
		},
		Events: copilot.SessionEventOptions{
			Streaming: new(true),
		},
	}
	if m.cfg.BYOKProvider != nil {
		p := m.cfg.BYOKProvider
		byokName := "byok"
		defaultProvider := &byokName
		sessionCfg.Inference.DefaultProvider = &defaultProvider
		sessionCfg.Inference.Providers = []copilot.NamedProviderConfig{{
			Name:                byokName,
			Type:                p.Type,
			WireAPI:             p.WireAPI,
			Transport:           p.Transport,
			ModelProvider:       p.ModelProvider,
			BaseURL:             p.BaseURL,
			APIKey:              p.APIKey,
			APIKeyCommand:       p.APIKeyCommand,
			BearerToken:         p.BearerToken,
			BearerTokenProvider: p.BearerTokenProvider,
			Azure:               p.Azure,
			Headers:             p.Headers,
		}}
		modelID := p.ModelID
		if modelID == "" {
			modelID = req.Model
		}
		sessionCfg.Inference.Models = []copilot.ProviderModelConfig{{
			ID:              modelID,
			Provider:        byokName,
			ModelID:         p.ModelID,
			WireModel:       p.WireModel,
			MaxPromptTokens: p.MaxPromptTokens,
			MaxOutputTokens: p.MaxOutputTokens,
		}}
		sessionCfg.GitHub.Capi = &copilot.CapiSessionOptions{
			Enabled: new(false),
		}
	}
	if systemPrompt != "" {
		sessionCfg.SystemMessage = &copilot.SystemMessageConfig{
			Mode:    m.cfg.SystemMessageMode,
			Content: systemPrompt,
		}
	}

	var sdkSess *copilot.Session
	if ext.LifecycleMode != "" {
		sdkSess, err = client.CreateSessionWithLifecycleMode(ctx, sessionCfg, ext.LifecycleMode)
	} else {
		sdkSess, err = client.CreateSession(ctx, sessionCfg)
	}
	if err != nil {
		return nil, fmt.Errorf("copilot: create session: %w", err)
	}
	wrapper.attach(sdkSess)
	wrapper.tracef("[session.create] id=%s model=%s tools=%d", sdkSess.SessionID, req.Model, len(tools))
	m.trackSession(wrapper)

	q := wrapper.beginTurn()

	return &routePlan{
		route:         "fresh",
		session:       wrapper,
		turnQueue:     q,
		priorMessages: convMessages,
		systemPrompt:  systemPrompt,
		ext:           ext,
		workingDir:    workingDir,
		sendFn: func() (compactState, error) {
			wrapper.tracef("[send] session=%s route=fresh len=%d attachments=%d", wrapper.id, len(msgOpts.Prompt), len(msgOpts.Attachments))
			_, serr := sdkSess.Send(ctx, msgOpts)
			return compactState{}, serr
		},
	}, nil
}

func (m *sessionManager) trackSession(s *copilotSession) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allSess[s] = struct{}{}
}

func (m *sessionManager) retireSession(s *copilotSession) {
	if s == nil {
		return
	}
	m.mu.Lock()
	m.deleteTokensForSessionLocked(s)
	delete(m.allSess, s)
	m.mu.Unlock()
	_ = s.close()
}

func (m *sessionManager) deleteTokensForSessionLocked(s *copilotSession) {
	for tok, cur := range m.byToken {
		if cur == s {
			delete(m.byToken, tok)
		}
	}
}

func (m *sessionManager) claimLiveSession(meta sessionMeta, currentDigest string, syncOnWrite bool, enableCitations *bool) (*copilotSession, compactState, error) {
	m.mu.Lock()
	s, ok := m.byToken[meta.TurnToken]
	m.mu.Unlock()
	if !ok {
		return nil, compactState{}, nil
	}

	if !sameCitationSetting(enableCitations, s.enableCitations) {
		return nil, compactState{}, nil
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, compactState{}, nil
	}

	if s.needsSync {
		if meta.SyncToken != "" && meta.SyncToken == s.pendingSyncToken {
			s.needsSync = false
			s.syncReason = ""
			s.pendingSyncToken = ""
			s.pendingSyncMessages = nil
			cs := s.pendingCompact
			s.pendingCompact = compactState{}
			s.prefixDigest = currentDigest
			s.expectedToken = ""
			s.lastUsed = time.Now()
			s.mu.Unlock()

			m.mu.Lock()
			m.deleteTokensForSessionLocked(s)
			m.mu.Unlock()
			return s, cs, nil
		}
		if syncOnWrite {
			reason := s.syncReason
			msgs := slices.Clone(s.pendingSyncMessages)
			s.mu.Unlock()
			return nil, compactState{}, &llm.OutOfSyncError{
				Provider: "copilot",
				Reason:   reason,
				Messages: msgs,
			}
		}
		if s.idleExited {
			s.mu.Unlock()
			m.retireSession(s)
			return nil, compactState{}, nil
		}
		if currentDigest != meta.PrefixDigest {
			s.mu.Unlock()
			return nil, compactState{}, nil
		}
		s.needsSync = false
		s.syncReason = ""
		s.pendingSyncToken = ""
		s.pendingSyncMessages = nil
		cs := s.pendingCompact
		s.pendingCompact = compactState{}
		s.expectedToken = ""
		s.lastUsed = time.Now()
		s.mu.Unlock()

		m.mu.Lock()
		m.deleteTokensForSessionLocked(s)
		m.mu.Unlock()
		return s, cs, nil
	}

	if s.expectedToken != meta.TurnToken || s.prefixDigest != currentDigest {
		s.mu.Unlock()
		return nil, compactState{}, nil
	}

	// Atomically invalidate expectedToken while this turn is in flight so a
	// concurrent branch or retry cannot reuse the same live session.
	s.expectedToken = ""
	s.lastUsed = time.Now()
	s.mu.Unlock()

	m.mu.Lock()
	m.deleteTokensForSessionLocked(s)
	m.mu.Unlock()
	return s, compactState{}, nil
}

func (m *sessionManager) completeTurn(s *copilotSession, res turnResult) {
	if res.errored || s == nil {
		m.retireSession(s)
		return
	}

	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		_ = s.close()
		return
	}
	m.deleteTokensForSessionLocked(s)
	if res.turnToken != "" {
		m.byToken[res.turnToken] = s
	}
	m.mu.Unlock()
}
