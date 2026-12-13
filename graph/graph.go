package graph

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/masterkeysrd/loom/checkpoint"
	internalctx "github.com/masterkeysrd/loom/internal/context"
	"github.com/masterkeysrd/loom/store"
	"github.com/masterkeysrd/loom/stream"
	"github.com/masterkeysrd/loom/telemetry"
)

// START is the reserved name for the virtual entry node of every graph.
// Execution always begins here, regardless of which real node is first.
const START = "__START__"

// END is the reserved name for the virtual terminal node of every graph.
// When the next-node list resolves to END, the graph is considered done.
const END = "__END__"

// ErrMaxStepsExceeded is returned when graph execution exceeds the configured step limit.
var ErrMaxStepsExceeded = errors.New("maximum graph execution steps exceeded")

// Graph is the runtime engine for a compiled workflow.
// It owns the node registry, the edge table, and an optional checkpointer,
// and it drives execution step-by-step through those structures.
//
// Create a Graph via [Builder.Build]; never instantiate it directly.
type Graph[S State[S]] struct {
	name         string
	nodes        map[string]Node[S]
	edges        map[string][]Edge[S]
	checkpointer checkpoint.Checkpointer
	store        store.Store
	maxSteps     int
	middleware   []Middleware[S]
}

// Name returns the name of the graph.
func (g *Graph[S]) Name() string {
	return g.name
}

// Checkpointer returns the checkpointer of the graph.
func (g *Graph[S]) Checkpointer() checkpoint.Checkpointer {
	return g.checkpointer
}

// SetCheckpointer sets the checkpointer of the graph.
func (g *Graph[S]) SetCheckpointer(cp checkpoint.Checkpointer) {
	if cp == nil {
		cp = checkpoint.Noop{}
	}
	g.checkpointer = cp
}

// Store returns the store of the graph.
func (g *Graph[S]) Store() store.Store {
	return g.store
}

// SetStore sets the store of the graph.
func (g *Graph[S]) SetStore(s store.Store) {
	g.store = s
}

// MaxSteps returns the maximum number of steps allowed per execution run.
func (g *Graph[S]) MaxSteps() int {
	return g.maxSteps
}

// SetMaxSteps sets the maximum number of steps allowed per execution run.
func (g *Graph[S]) SetMaxSteps(max int) {
	g.maxSteps = max
}

// Execute runs the graph to completion (or until an interrupt) and returns
// the resulting [Snapshot].
//
// If loc is non-nil, the graph resumes from the checkpoint identified by that
// [Location]; otherwise execution starts from [START]. The optional input
// [Command] is applied on top of the loaded (or zero-value) state before the
// first node runs.
//
// Execute is synchronous. For streaming token-by-token output, use [Graph.Stream].
func (g *Graph[State]) Execute(ctx context.Context, input Command[State], loc *checkpoint.Location) (Snapshot[State], error) {
	snapshot := Snapshot[State]{}
	var prevChannels checkpoint.StateMap

	if loc != nil {
		snapshot.Location = *loc

		snap, loadedChannels, err := g.loadWithChannels(ctx, *loc)
		if err != nil && err != checkpoint.ErrNotFound {
			return Snapshot[State]{}, fmt.Errorf("failed to load checkpoint: %w", err)
		}

		if snap != nil {
			snapshot = snap.Copy()
			prevChannels = loadedChannels
		}
	}

	// When the snapshot is loaded and is done we reset it from the start keeping the
	// state, this allows to re-run the graph from the start with the same state.
	if snapshot.IsDone() {
		snapshot.Next = []string{START}
	}

	currentStep := 0
	if len(snapshot.Metadata) > 0 {
		var meta checkpoint.Metadata
		if err := json.Unmarshal(snapshot.Metadata, &meta); err == nil {
			currentStep = meta.Step
		}
	}

	var initialBeforeState State
	if any(snapshot.State) != nil {
		initialBeforeState = snapshot.State.Copy()
	}

	if input != nil {
		// Make a copy of the state before applying the input command, to prevent
		snapshot.State = input.Apply(snapshot.State.Copy())
	}

	rec := newRecorder(g.name)
	ctx, rec = rec.startGraph(ctx, snapshot.Location)
	defer func() { rec.endGraph(ctx, nil) }() // Normal end if no error returned early

	isFirstLoop := true
	stepsInRun := 0

	for !snapshot.IsDone() {
		if err := ctx.Err(); err != nil {
			return snapshot, err
		}

		nodes, err := g.getNodes(snapshot.Next)
		if err != nil {
			return snapshot, err
		}

		nextCheckpointUUID, err := uuid.NewV7()
		if err != nil {
			return snapshot, fmt.Errorf("failed to generate checkpoint ID: %w", err)
		}
		checkpointID := nextCheckpointUUID.String()
		stepLoc := checkpoint.Location{
			ThreadID:     snapshot.Location.ThreadID,
			CheckpointNS: snapshot.Location.CheckpointNS,
			CheckpointID: checkpointID,
		}

		// 1. Check maxSteps across snapshot.Next for all nodeName != START
		for _, nodeName := range snapshot.Next {
			if nodeName != START {
				if g.maxSteps > 0 && stepsInRun >= g.maxSteps {
					return snapshot, fmt.Errorf("%w: limit of %d steps reached at node %q", ErrMaxStepsExceeded, g.maxSteps, nodeName)
				}
				stepsInRun++
			}
		}

		// 2. Prepare slices of size numNodes := len(nodes)
		numNodes := len(nodes)
		executedNames := make([]string, numNodes)
		copy(executedNames, snapshot.Next)

		cmds := make([]Command[State], numNodes)
		errs := make([]error, numNodes)
		spans := make([]telemetry.Span, numNodes)
		startTimes := make([]time.Time, numNodes)
		execCtxs := make([]context.Context, numNodes)
		wrappedNodes := make([]Node[State], numNodes)

		var sw stream.Writer
		if w, ok := stream.WriterFromContext(ctx); ok {
			sw = w
		}

		// 3. In a single setup loop for i := 0; i < numNodes; i++:
		for i := range numNodes {
			nodeName := executedNames[i]
			node := nodes[i]

			taskID := computeTaskID(snapshot.Location.ThreadID, snapshot.Location.CheckpointNS, currentStep, nodeName)

			nodeCtx, span := rec.startNode(ctx, nodeName, stepLoc)
			spans[i] = span
			startTimes[i] = time.Now()

			execCtx := WithExecutionCtx(nodeCtx, ExecutionCtx{
				GraphName: g.name,
				NodeName:  nodeName,
				TaskID:    taskID,
				Location:  stepLoc,
			})
			stateCopy := snapshot.State.Copy()
			execCtx = internalctx.WithState(execCtx, stateCopy)
			if g.store != nil {
				execCtx = store.WithStore(execCtx, g.store)
			}
			rt := &Runtime{
				RunID:    stepLoc.CheckpointID,
				TaskID:   taskID,
				NodeName: nodeName,
				Step:     currentStep,
				Location: stepLoc,
				State:    stateCopy,
				Store:    g.store,
				Stream:   sw,
			}
			execCtx = WithRuntime(execCtx, rt)

			if nodeName != START && nodeName != END && len(g.middleware) > 0 {
				node = ChainMiddleware(node, g.middleware...)
			}

			execCtxs[i] = execCtx
			wrappedNodes[i] = node
		}

		// 4. Execute:
		if numNodes == 1 {
			cmds[0], errs[0] = wrappedNodes[0].Execute(execCtxs[0], snapshot.State.Copy())
		} else {
			var wg sync.WaitGroup
			wg.Add(numNodes)
			for i := range numNodes {
				nodeState := snapshot.State.Copy()
				go func(idx int, st State) {
					defer wg.Done()
					cmds[idx], errs[idx] = wrappedNodes[idx].Execute(execCtxs[idx], st)
				}(i, nodeState)
			}
			wg.Wait()
		}

		// 5. Handle errors:
		var firstErr error
		for _, err := range errs {
			if err != nil {
				firstErr = err
				break
			}
		}
		if firstErr != nil {
			for i := range numNodes {
				rec.endNode(ctx, executedNames[i], spans[i], startTimes[i], errs[i])
			}
			return snapshot, fmt.Errorf("failed to execute node: %w", firstErr)
		}

		hasInterrupt := false
		for _, cmd := range cmds {
			if _, ok := cmd.(Interruptable); ok {
				hasInterrupt = true
				break
			}
		}

		applyAll := func(s State) State {
			for _, cmd := range cmds {
				if cmd != nil {
					s = cmd.Apply(s)
				}
			}
			return s
		}

		var combinedCmd Command[State]
		if hasInterrupt {
			combinedCmd = InterruptUpdate[State](applyAll)
		} else {
			combinedCmd = Update[State](applyAll)
		}

		var beforeState State
		if prevChannels == nil {
			if isFirstLoop {
				beforeState = initialBeforeState
			} else {
				beforeState = snapshot.State.Copy()
			}
		}
		isFirstLoop = false

		var interrupt bool
		snapshot, interrupt, err = g.transition(ctx, snapshot, combinedCmd, checkpointID)
		if err != nil {
			for i := range numNodes {
				rec.endNode(ctx, executedNames[i], spans[i], startTimes[i], err)
			}
			return snapshot, fmt.Errorf("failed to transition to next nodes: %w", err)
		}

		for i := range numNodes {
			rec.endNode(ctx, executedNames[i], spans[i], startTimes[i], nil)
		}

		source := "loop"
		if slices.Contains(executedNames, START) {
			source = "input"
		}

		if !interrupt {
			currentStep++
		}

		checkpointNodeName := strings.Join(executedNames, ",")
		prevChannels, err = g.recordCheckpoint(ctx, &snapshot, beforeState, prevChannels, checkpointNodeName, source, currentStep)
		if err != nil {
			return snapshot, fmt.Errorf("failed to store checkpoint: %w", err)
		}

		if interrupt {
			break
		}
	}

	return snapshot, nil
}

// Stream is the streaming variant of [Graph.Execute].
//
// It returns an iterator that yields [StreamEvent] values as the graph runs.
// LLM token chunks are surfaced as EventLLMChunk events so callers can forward
// them to clients in real time. The final event is either "completed" or
// "interrupted", each carrying the current state as its Data field.
func (g *Graph[State]) Stream(ctx context.Context, input Command[State], loc *checkpoint.Location) (iter.Seq2[StreamEvent, error], error) {
	return func(yield func(StreamEvent, error) bool) {
		adapter := &streamAdapter{
			eventYield: yield,
		}

		// Inject the unified writer
		execCtx := stream.WithWriter(ctx, adapter)

		snapshot, err := g.Execute(execCtx, input, loc)
		if err != nil {
			yield(StreamEvent{
				Graph: g.name,
				Event: "error",
				Data:  err,
			}, err)
			return
		}

		if snapshot.IsDone() {
			yield(StreamEvent{
				Graph: g.name,
				Event: EventCompleted,
				Data:  snapshot,
			}, nil)
		} else {
			yield(StreamEvent{
				Graph: g.name,
				Event: EventInterrupted,
				Data:  snapshot,
			}, nil)
		}
	}, nil
}

// Load retrieves a specific point-in-time snapshot without executing any nodes.
// This is essential for UI rendering, history auditing, and time-travel debugging.
func (g *Graph[State]) Load(ctx context.Context, loc checkpoint.Location) (*Snapshot[State], error) {
	snap, _, err := g.loadWithChannels(ctx, loc)
	return snap, err
}

// LoadMetadata retrieves the lightweight checkpoint header at loc without
// reconstructing channel state blobs.
func (g *Graph[State]) LoadMetadata(ctx context.Context, loc checkpoint.Location) (*checkpoint.Info, error) {
	info, err := g.checkpointer.LoadMetadata(ctx, loc)
	if err != nil {
		return nil, fmt.Errorf("failed to load checkpoint metadata: %w", err)
	}
	if info == nil {
		return nil, checkpoint.ErrNotFound
	}
	return info, nil
}

// ListCheckpoints returns checkpoint headers matching opts ordered newest-first
// without reconstructing channel state blobs.
func (g *Graph[State]) ListCheckpoints(ctx context.Context, opts checkpoint.ListOptions) ([]checkpoint.Info, error) {
	return g.checkpointer.List(ctx, opts)
}

func (g *Graph[State]) loadWithChannels(ctx context.Context, loc checkpoint.Location) (*Snapshot[State], checkpoint.StateMap, error) {
	cp, err := g.checkpointer.Load(ctx, loc)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to load checkpoint: %w", err)
	}

	if cp == nil {
		return nil, nil, checkpoint.ErrNotFound
	}

	var state State
	if err := checkpoint.RecomposeState(cp.State, &state); err != nil {
		return nil, nil, fmt.Errorf("failed to unmarshal checkpoint state: %w", err)
	}

	return &Snapshot[State]{
		State:      state,
		Next:       cp.Next,
		Location:   cp.Location,
		Parent:     cp.Parent,
		CreateTime: cp.Timestamp,
		Metadata:   cp.Metadata,
	}, cp.State, nil
}

// getNodes resolves a slice of node names into the corresponding [Node] values
// registered in the graph, returning an error if any name is missing.
func (g *Graph[State]) getNodes(names []string) ([]Node[State], error) {
	var nodes []Node[State]
	for _, name := range names {
		node, ok := g.nodes[name]
		if !ok {
			return nil, fmt.Errorf("node %q not found in graph", name)
		}
		nodes = append(nodes, node)
	}

	return nodes, nil
}

// transition applies a [Command] to the current [Snapshot], uses the pre-minted
// checkpoint location, and resolves the next set of nodes via the edge table.
// It returns the updated snapshot, a boolean indicating whether execution
// should pause (true when cmd is [Interruptable]), and any error encountered.
func (g *Graph[State]) transition(ctx context.Context, current Snapshot[State], cmd Command[State], checkpointID string) (Snapshot[State], bool, error) {
	current = current.Copy() // Avoid mutating the input snapshot

	if cmd != nil {
		current.State = cmd.Apply(current.State) // copy is not needed because the snapshot state is already copied above
	}

	parent := current.Location
	current.Parent = &parent
	current.CreateTime = time.Now()

	current.Location = checkpoint.Location{
		ThreadID:     parent.ThreadID,
		CheckpointNS: parent.CheckpointNS,
		CheckpointID: checkpointID,
	}

	_, interrupt := cmd.(Interruptable)
	if interrupt {
		return current, true, nil
	}

	var err error
	current.Next, err = g.getNextNodes(ctx, current.Next, current.State)
	if err != nil {
		return current, false, fmt.Errorf("failed to get next nodes: %w", err)
	}

	return current, false, nil
}

// getNextNodes evaluates the outgoing edges for each node in current and
// returns the names of all nodes whose conditions are satisfied by state.
// Edges pointing to [END] are excluded from the result.
func (g *Graph[State]) getNextNodes(ctx context.Context, current []string, state State) ([]string, error) {
	var next []string
	for _, name := range current {
		edges, ok := g.edges[name]
		if !ok {
			return nil, fmt.Errorf("edges for node %q not found in graph", name)
		}

		for _, edge := range edges {
			nextNode, err := edge.NextNode(ctx, state)
			if err != nil {
				return nil, fmt.Errorf("failed to evaluate edge from node %q: %w", name, err)
			}
			if nextNode == END {
				continue
			}
			if nextNode != "" {
				if !slices.Contains(next, nextNode) {
					next = append(next, nextNode)
				}
			}
		}
	}

	return next, nil
}

// CheckpointSavedEvent is the event name emitted after a checkpoint has been
// successfully persisted. The event Data is the [Location] of the new checkpoint.
const CheckpointSavedEvent = "on_checkpoint_saved"

// recordCheckpoint persists the given snapshot via the configured
// [Checkpointer]. If no checkpointer is set, the call is a no-op.
// After persisting, it emits a [CheckpointSavedEvent] on the [stream.Writer]
// stored in ctx (if any).
func (g *Graph[State]) recordCheckpoint(ctx context.Context, snapshot *Snapshot[State], beforeState State, beforeChannels checkpoint.StateMap, nodeName string, source string, step int) (checkpoint.StateMap, error) {
	if _, ok := g.checkpointer.(checkpoint.Noop); ok || g.checkpointer == nil {
		return nil, nil // No persistent checkpointer, skip storing
	}

	var err error
	if beforeChannels == nil {
		beforeChannels, err = checkpoint.DecomposeState(beforeState)
		if err != nil {
			return nil, fmt.Errorf("failed to decompose before state: %w", err)
		}
	}
	afterChannels, err := checkpoint.DecomposeState(snapshot.State)
	if err != nil {
		return nil, fmt.Errorf("failed to decompose after state: %w", err)
	}

	var channelWrites map[string]checkpoint.ChannelWrite
	var diffForMeta map[string]checkpoint.ChannelWrite
	if snapshot.Parent == nil || snapshot.Parent.CheckpointID == "" {
		channelWrites = checkpoint.DiffState(nil, afterChannels)
		diffForMeta = checkpoint.DiffState(beforeChannels, afterChannels)
	} else {
		channelWrites = checkpoint.DiffState(beforeChannels, afterChannels)
		diffForMeta = channelWrites
	}

	writes := make(map[string]json.RawMessage, len(diffForMeta))
	for name, cw := range diffForMeta {
		if len(cw.Value) == 0 {
			writes[name] = json.RawMessage("null")
			continue
		}
		writes[name] = json.RawMessage(cw.Value)
	}

	meta := struct {
		Node   string                     `json:"node,omitempty"`
		Source string                     `json:"source"`
		Writes map[string]json.RawMessage `json:"writes"`
		Step   int                        `json:"step"`
	}{
		Node:   nodeName,
		Source: source,
		Writes: writes,
		Step:   step,
	}

	metaBytes, err := json.Marshal(meta)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal checkpoint metadata: %w", err)
	}

	snapshot.Metadata = metaBytes

	cp := checkpoint.Checkpoint{
		Location:      snapshot.Location,
		Parent:        snapshot.Parent,
		State:         afterChannels,
		ChannelWrites: channelWrites,
		Next:          snapshot.Next,
		Timestamp:     snapshot.CreateTime,
		Metadata:      metaBytes,
	}

	if err := g.checkpointer.Record(ctx, cp); err != nil {
		return nil, err
	}

	// Notify stream consumers that a new checkpoint has been saved.
	if sw, ok := stream.WriterFromContext(ctx); ok {
		if err := sw.Write(ctx, stream.Event{Name: CheckpointSavedEvent, Data: snapshot.Location}); err != nil {
			return nil, fmt.Errorf("failed to emit checkpoint saved event: %w", err)
		}
	}

	return afterChannels, nil
}

// Node is the unit of work inside a graph.
// Each Node receives the current State, performs its logic (e.g. an LLM call,
// a database lookup, or a branching decision), and returns a [Command] that
// describes how the state should be updated before the next node runs.
// Node is the execution unit of a graph. Each node receives the current State,
// performs arbitrary work (LLM calls, tool invocations, etc.), and returns a
// [Command] that describes how to update the state before the next node runs.
type Node[State any] interface {
	Execute(context.Context, State) (Command[State], error)
}

// NodeFunc wraps a plain function into a [Node], allowing lightweight nodes
// to be defined inline without declaring a named type.
// NodeFunc wraps a plain function into a [Node], allowing inline node
// definitions without declaring a named type.
func NodeFunc[State any](fn func(context.Context, State) (Command[State], error)) Node[State] {
	return NodeFn[State](fn)
}

// NodeFn is the function type that backs [NodeFunc].
type NodeFn[State any] func(context.Context, State) (Command[State], error)

// Execute implements [Node] by calling the underlying function.
func (f NodeFn[State]) Execute(ctx context.Context, state State) (Command[State], error) {
	return f(ctx, state)
}

type startNode[State any] struct{}

func (n *startNode[State]) Execute(ctx context.Context, state State) (Command[State], error) {
	return nil, nil // No command, just pass through the state
}

type endNode[State any] struct{}

func (n *endNode[State]) Execute(ctx context.Context, state State) (Command[State], error) {
	return nil, nil // No command, just pass through the state
}

type State[T any] interface {
	Copy() T
}
