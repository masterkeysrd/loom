package sqlite_test

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/masterkeysrd/loom/checkpoint"
	"github.com/masterkeysrd/loom/checkpoint/sqlite"
	"github.com/masterkeysrd/loom/message"
	_ "modernc.org/sqlite"
)

type TestState struct {
	Count   int      `json:"count"`
	Message string   `json:"message"`
	Tags    []string `json:"tags"`
}

func marshalStateMap(m map[string][]byte) ([]byte, error) {
	raw := make(map[string]json.RawMessage, len(m))
	for k, v := range m {
		raw[k] = json.RawMessage(v)
	}
	return json.Marshal(raw)
}

func TestCheckpointer(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	threadID := "thread-1"

	// 1. Record initial checkpoint
	state1 := TestState{Count: 1, Message: "hello", Tags: []string{"a"}}
	loc1 := checkpoint.Location{
		ThreadID:     threadID,
		CheckpointNS: "",
		CheckpointID: uuid.Must(uuid.NewV7()).String(),
	}

	channels1, err := checkpoint.DecomposeState(state1)
	if err != nil {
		t.Fatal(err)
	}

	cp1 := checkpoint.Checkpoint{
		Location:  loc1,
		State:     channels1,
		Next:      []string{"node-2"},
		Timestamp: time.Now().UTC().Truncate(time.Second),
	}

	if err := cp.Record(ctx, cp1); err != nil {
		t.Fatalf("failed to record cp1: %v", err)
	}

	// 2. Load and verify
	loaded1, err := cp.Load(ctx, loc1)
	if err != nil {
		t.Fatalf("failed to load cp1: %v", err)
	}
	if loaded1 == nil {
		t.Fatal("expected cp1 to be found")
	}

	var loadedState1 TestState
	stateBytes1, err := marshalStateMap(loaded1.State)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(stateBytes1, &loadedState1); err != nil {
		t.Fatalf("failed to unmarshal state1: %v", err)
	}

	if !reflect.DeepEqual(state1, loadedState1) {
		t.Errorf("expected state %+v, got %+v", state1, loadedState1)
	}

	// 3. Record second checkpoint (update one field)
	state2 := state1
	state2.Count = 2 // Only Count changes
	loc2 := checkpoint.Location{
		ThreadID:     threadID,
		CheckpointNS: "",
		CheckpointID: uuid.Must(uuid.NewV7()).String(),
	}

	channels2, err := checkpoint.DecomposeState(state2)
	if err != nil {
		t.Fatal(err)
	}

	cp2 := checkpoint.Checkpoint{
		Location:  loc2,
		Parent:    &loc1,
		State:     channels2,
		Next:      []string{"node-3"},
		Timestamp: time.Now().UTC().Truncate(time.Second),
	}

	if err := cp.Record(ctx, cp2); err != nil {
		t.Fatalf("failed to record cp2: %v", err)
	}

	// 4. Verify CAS (Content-Addressable Storage)
	// Check how many unique blobs we have.
	// state1 has 3 fields. state2 has 1 field change.
	// Total should be: 3 (from state1) + 1 (new count from state2) = 4 blobs.
	var blobCount int
	err = db.QueryRow("SELECT COUNT(*) FROM checkpoint_blobs").Scan(&blobCount)
	if err != nil {
		t.Fatal(err)
	}
	if blobCount != 4 {
		t.Errorf("expected 4 blobs (Count1, Count2, Message, Tags), got %d", blobCount)
	}

	// 5. Verify state reconstruction
	loaded2, err := cp.Load(ctx, loc2)
	if err != nil {
		t.Fatalf("failed to load cp2: %v", err)
	}

	var loadedState2 TestState
	stateBytes2, err := marshalStateMap(loaded2.State)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(stateBytes2, &loadedState2); err != nil {
		t.Fatalf("failed to unmarshal state2: %v", err)
	}

	if !reflect.DeepEqual(state2, loadedState2) {
		t.Errorf("expected state %+v, got %+v", state2, loadedState2)
	}

	// 6. Time travel (load loc1 again)
	loaded1Again, err := cp.Load(ctx, loc1)
	if err != nil {
		t.Fatal(err)
	}
	var loadedState1Again TestState
	stateBytes1Again, err := marshalStateMap(loaded1Again.State)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(stateBytes1Again, &loadedState1Again); err != nil {
		t.Fatalf("failed to unmarshal state1 again: %v", err)
	}
	if !reflect.DeepEqual(state1, loadedState1Again) {
		t.Errorf("time travel failed: expected %+v, got %+v", state1, loadedState1Again)
	}
}

type SampleToolResult struct {
	Zebra string `json:"zebra"`
	Apple string `json:"apple"`
}

type AgentStateWithTool struct {
	Messages message.MessageList `json:"messages"`
}

func TestStructuredContent_SQLiteRoundTripDeterminism(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	loc := checkpoint.Location{
		ThreadID:     "thread-tool-test",
		CheckpointNS: "",
		CheckpointID: uuid.Must(uuid.NewV7()).String(),
	}

	toolMsg := &message.Tool{
		ToolCallID:        "call_123",
		Name:              "get_sample",
		StructuredContent: SampleToolResult{Zebra: "stripes", Apple: "red"},
	}

	state := AgentStateWithTool{
		Messages: message.MessageList{toolMsg},
	}

	// 1. Serialization BEFORE checkpoint:
	beforeToolBytes, err := json.Marshal(toolMsg)
	if err != nil {
		t.Fatalf("failed to marshal before checkpoint: %v", err)
	}

	beforeCanonBytes, err := toolMsg.CanonicalStructuredContent()
	if err != nil {
		t.Fatalf("failed to get canonical bytes before checkpoint: %v", err)
	}

	// 2. Record checkpoint into SQLite
	channels, err := checkpoint.DecomposeState(state)
	if err != nil {
		t.Fatalf("failed to decompose state: %v", err)
	}

	checkpoint := checkpoint.Checkpoint{
		Location:  loc,
		State:     channels,
		Next:      []string{"next-node"},
		Timestamp: time.Now().UTC(),
	}

	if err := cp.Record(ctx, checkpoint); err != nil {
		t.Fatalf("failed to record checkpoint: %v", err)
	}

	// 3. Load checkpoint from SQLite
	loadedCP, err := cp.Load(ctx, loc)
	if err != nil {
		t.Fatalf("failed to load checkpoint: %v", err)
	}
	if loadedCP == nil {
		t.Fatal("expected checkpoint to be found")
	}

	var loadedState AgentStateWithTool
	stateBytes, err := marshalStateMap(loadedCP.State)
	if err != nil {
		t.Fatalf("failed to marshal loaded state map: %v", err)
	}

	if err := json.Unmarshal(stateBytes, &loadedState); err != nil {
		t.Fatalf("failed to unmarshal loaded state: %v", err)
	}

	if len(loadedState.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(loadedState.Messages))
	}

	loadedTool, ok := loadedState.Messages[0].(*message.Tool)
	if !ok {
		t.Fatalf("expected loaded message to be *message.Tool, got %T", loadedState.Messages[0])
	}

	// 4. Serialization AFTER checkpoint:
	afterToolBytes, err := json.Marshal(loadedTool)
	if err != nil {
		t.Fatalf("failed to marshal after checkpoint: %v", err)
	}

	afterCanonBytes, err := loadedTool.CanonicalStructuredContent()
	if err != nil {
		t.Fatalf("failed to get canonical bytes after checkpoint: %v", err)
	}

	// VERIFICATION: Serialization is 100% deterministic before and after SQLite checkpoint!
	if string(beforeToolBytes) != string(afterToolBytes) {
		t.Fatalf("expected Tool JSON to be identical, but differed:\nBefore: %s\nAfter:  %s", string(beforeToolBytes), string(afterToolBytes))
	}

	if string(beforeCanonBytes) != string(afterCanonBytes) {
		t.Fatalf("expected CanonicalStructuredContent to be identical, but differed:\nBefore: %s\nAfter:  %s", string(beforeCanonBytes), string(afterCanonBytes))
	}
}

type MessagesState struct {
	Messages []string `json:"messages"`
}

func TestArrayAppendDeltaDeduplication(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	threadID := "thread-delta-test"

	var locs []checkpoint.Location
	var prevChannels checkpoint.StateMap
	var prevLoc *checkpoint.Location

	var expectedHistory [][]string
	currentMessages := []string{}

	// Record 5 checkpoints appending 1 message per step
	for step := 1; step <= 5; step++ {
		msg := "message-" + string(rune('0'+step))
		currentMessages = append(currentMessages, msg)
		expectedHistory = append(expectedHistory, append([]string(nil), currentMessages...))

		st := MessagesState{Messages: currentMessages}
		channels, err := checkpoint.DecomposeState(st)
		if err != nil {
			t.Fatal(err)
		}

		var writes map[string]checkpoint.ChannelWrite
		if prevLoc == nil {
			writes = checkpoint.DiffState(nil, channels)
		} else {
			writes = checkpoint.DiffState(prevChannels, channels)
		}

		loc := checkpoint.Location{
			ThreadID:     threadID,
			CheckpointNS: "",
			CheckpointID: uuid.Must(uuid.NewV7()).String(),
		}

		checkpoint := checkpoint.Checkpoint{
			Location:      loc,
			Parent:        prevLoc,
			State:         channels,
			ChannelWrites: writes,
			Next:          []string{"next"},
			Timestamp:     time.Now().UTC(),
		}

		if err := cp.Record(ctx, checkpoint); err != nil {
			t.Fatalf("step %d: record failed: %v", step, err)
		}

		locs = append(locs, loc)
		prevChannels = channels
		prevLoc = &locs[len(locs)-1]
	}

	// Verify only 5 total blobs exist in CAS (each step created 1 delta blob of 1 message)
	var blobCount int
	if err := db.QueryRow("SELECT COUNT(*) FROM checkpoint_blobs").Scan(&blobCount); err != nil {
		t.Fatal(err)
	}
	if blobCount != 5 {
		t.Fatalf("expected exactly 5 blobs (1 per appended message delta), got %d", blobCount)
	}

	// Verify time-travel and accurate state reconstruction for every checkpoint
	for i, loc := range locs {
		loaded, err := cp.Load(ctx, loc)
		if err != nil {
			t.Fatalf("failed to load checkpoint %d: %v", i+1, err)
		}
		if loaded == nil {
			t.Fatalf("checkpoint %d not found", i+1)
		}

		stateBytes, err := marshalStateMap(loaded.State)
		if err != nil {
			t.Fatal(err)
		}
		var loadedState MessagesState
		if err := json.Unmarshal(stateBytes, &loadedState); err != nil {
			t.Fatalf("unmarshal step %d state: %v", i+1, err)
		}

		if !reflect.DeepEqual(loadedState.Messages, expectedHistory[i]) {
			t.Fatalf("step %d reconstructed state mismatch:\nGot:  %v\nWant: %v", i+1, loadedState.Messages, expectedHistory[i])
		}
	}
}

func TestCompactionReplacementSeedReset(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	threadID := "thread-compaction-test"

	// Steps 1 to 3: append messages
	msgs := []string{"msg1"}
	s1 := MessagesState{Messages: msgs}
	ch1, _ := checkpoint.DecomposeState(s1)
	loc1 := checkpoint.Location{ThreadID: threadID, CheckpointID: uuid.Must(uuid.NewV7()).String()}
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location:      loc1,
		State:         ch1,
		ChannelWrites: checkpoint.DiffState(nil, ch1),
		Next:          []string{"next"},
		Timestamp:     time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	msgs = []string{"msg1", "msg2"}
	s2 := MessagesState{Messages: msgs}
	ch2, _ := checkpoint.DecomposeState(s2)
	loc2 := checkpoint.Location{ThreadID: threadID, CheckpointID: uuid.Must(uuid.NewV7()).String()}
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location:      loc2,
		Parent:        &loc1,
		State:         ch2,
		ChannelWrites: checkpoint.DiffState(ch1, ch2),
		Next:          []string{"next"},
		Timestamp:     time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	msgs = []string{"msg1", "msg2", "msg3"}
	s3 := MessagesState{Messages: msgs}
	ch3, _ := checkpoint.DecomposeState(s3)
	loc3 := checkpoint.Location{ThreadID: threadID, CheckpointID: uuid.Must(uuid.NewV7()).String()}
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location:      loc3,
		Parent:        &loc2,
		State:         ch3,
		ChannelWrites: checkpoint.DiffState(ch2, ch3),
		Next:          []string{"next"},
		Timestamp:     time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	// Step 4: Compaction / replacement with summary
	msgs = []string{"summary_of_1_to_3"}
	s4 := MessagesState{Messages: msgs}
	ch4, _ := checkpoint.DecomposeState(s4)
	diff4 := checkpoint.DiffState(ch3, ch4)
	if diff4["messages"].Op != checkpoint.WriteOpSet {
		t.Fatalf("expected step 4 to record WriteOpSet for compacted messages, got %s", diff4["messages"].Op)
	}

	loc4 := checkpoint.Location{ThreadID: threadID, CheckpointID: uuid.Must(uuid.NewV7()).String()}
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location:      loc4,
		Parent:        &loc3,
		State:         ch4,
		ChannelWrites: diff4,
		Next:          []string{"next"},
		Timestamp:     time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	var op4 string
	if err := db.QueryRow("SELECT op FROM checkpoint_writes WHERE checkpoint_id = ?", loc4.CheckpointID).Scan(&op4); err != nil {
		t.Fatal(err)
	}
	if op4 != "set" {
		t.Fatalf("expected step 4 op in database to be 'set', got %q", op4)
	}

	// Step 5: Append new message after compaction
	msgs = []string{"summary_of_1_to_3", "msg5"}
	s5 := MessagesState{Messages: msgs}
	ch5, _ := checkpoint.DecomposeState(s5)
	diff5 := checkpoint.DiffState(ch4, ch5)
	if diff5["messages"].Op != checkpoint.WriteOpAppend {
		t.Fatalf("expected step 5 to record WriteOpAppend, got %s", diff5["messages"].Op)
	}

	loc5 := checkpoint.Location{ThreadID: threadID, CheckpointID: uuid.Must(uuid.NewV7()).String()}
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location:      loc5,
		Parent:        &loc4,
		State:         ch5,
		ChannelWrites: diff5,
		Next:          []string{"next"},
		Timestamp:     time.Now().UTC(),
	}); err != nil {
		t.Fatal(err)
	}

	var op5 string
	if err := db.QueryRow("SELECT op FROM checkpoint_writes WHERE checkpoint_id = ?", loc5.CheckpointID).Scan(&op5); err != nil {
		t.Fatal(err)
	}
	if op5 != "append" {
		t.Fatalf("expected step 5 op in database to be 'append', got %q", op5)
	}

	// Load step 5: should reconstruct [summary_of_1_to_3, msg5] without reading steps 1..3
	loaded5, err := cp.Load(ctx, loc5)
	if err != nil {
		t.Fatalf("failed to load step 5: %v", err)
	}
	stateBytes5, err := marshalStateMap(loaded5.State)
	if err != nil {
		t.Fatal(err)
	}
	var loadedState5 MessagesState
	if err := json.Unmarshal(stateBytes5, &loadedState5); err != nil {
		t.Fatal(err)
	}

	expected5 := []string{"summary_of_1_to_3", "msg5"}
	if !reflect.DeepEqual(loadedState5.Messages, expected5) {
		t.Fatalf("step 5 mismatch: got %v, want %v", loadedState5.Messages, expected5)
	}

	// Time travel to step 2: should reconstruct [msg1, msg2]
	loaded2, err := cp.Load(ctx, loc2)
	if err != nil {
		t.Fatalf("failed to load step 2: %v", err)
	}
	stateBytes2, err := marshalStateMap(loaded2.State)
	if err != nil {
		t.Fatal(err)
	}
	var loadedState2 MessagesState
	if err := json.Unmarshal(stateBytes2, &loadedState2); err != nil {
		t.Fatal(err)
	}

	expected2 := []string{"msg1", "msg2"}
	if !reflect.DeepEqual(loadedState2.Messages, expected2) {
		t.Fatalf("step 2 mismatch: got %v, want %v", loadedState2.Messages, expected2)
	}
}

func TestCheckpointer_LoadMultiChannelManyAppends(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	type MultiState struct {
		Count    int      `json:"count"`
		Messages []string `json:"messages"`
		Notes    []string `json:"notes"`
	}

	ctx := context.Background()
	threadID := "multi-channel-appends"

	var (
		prevLoc *checkpoint.Location
		prevCh  checkpoint.StateMap
		want    MultiState
	)

	const steps = 60
	for i := range steps {
		want.Count = i + 1
		want.Messages = append(want.Messages, fmt.Sprintf("msg-%03d", i))
		if i%2 == 0 {
			want.Notes = append(want.Notes, fmt.Sprintf("note-%03d", i))
		}

		ch, err := checkpoint.DecomposeState(want)
		if err != nil {
			t.Fatal(err)
		}
		loc := checkpoint.Location{
			ThreadID:     threadID,
			CheckpointID: uuid.Must(uuid.NewV7()).String(),
		}
		if err := cp.Record(ctx, checkpoint.Checkpoint{
			Location:      loc,
			Parent:        prevLoc,
			State:         ch,
			ChannelWrites: checkpoint.DiffState(prevCh, ch),
			Next:          []string{"next"},
			Timestamp:     time.Now().UTC(),
		}); err != nil {
			t.Fatalf("record step %d: %v", i, err)
		}
		locCopy := loc
		prevLoc = &locCopy
		prevCh = ch
	}

	loaded, err := cp.Load(ctx, *prevLoc)
	if err != nil {
		t.Fatalf("load final checkpoint: %v", err)
	}
	raw, err := marshalStateMap(loaded.State)
	if err != nil {
		t.Fatal(err)
	}
	var got MultiState
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("reconstructed state mismatch:\ngot  count=%d msgs=%d notes=%d\nwant count=%d msgs=%d notes=%d",
			got.Count, len(got.Messages), len(got.Notes), want.Count, len(want.Messages), len(want.Notes))
	}
}

func TestCheckpointer_LoadMetadataListAndDeleteThread(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()

	cp, err := sqlite.NewCheckpointer(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	threadID := "meta-list-delete"
	otherThread := "untouched-thread"

	var locs []checkpoint.Location
	var prev *checkpoint.Location
	for i := range 4 {
		loc := checkpoint.Location{
			ThreadID:     threadID,
			CheckpointID: uuid.Must(uuid.NewV7()).String(),
		}
		var next []string
		if i == 3 {
			next = []string{"tools"}
		}
		if err := cp.Record(ctx, checkpoint.Checkpoint{
			Location: loc,
			Parent:   prev,
			State:    checkpoint.StateMap{"step": []byte(fmt.Sprintf("%d", i))},
			Next:     next,
			Metadata: json.RawMessage(fmt.Sprintf(`{"step":%d}`, i)),
		}); err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
		locs = append(locs, loc)
		locCopy := loc
		prev = &locCopy
	}

	// Record an unrelated thread to verify DeleteThread scoping.
	if err := cp.Record(ctx, checkpoint.Checkpoint{
		Location: checkpoint.Location{
			ThreadID:     otherThread,
			CheckpointID: uuid.Must(uuid.NewV7()).String(),
		},
		State: checkpoint.StateMap{"step": []byte("99")},
	}); err != nil {
		t.Fatal(err)
	}

	// LoadMetadata returns latest header including Next without loading blobs.
	head, err := cp.LoadMetadata(ctx, checkpoint.Location{ThreadID: threadID})
	if err != nil || head == nil {
		t.Fatalf("LoadMetadata(latest) = %+v, %v", head, err)
	}
	if head.Location.CheckpointID != locs[3].CheckpointID || !reflect.DeepEqual(head.Next, []string{"tools"}) {
		t.Fatalf("unexpected head metadata: %+v", head)
	}

	// LoadMetadata by explicit ID.
	first, err := cp.LoadMetadata(ctx, locs[0])
	if err != nil || first == nil || first.Location.CheckpointID != locs[0].CheckpointID || len(first.Next) != 0 {
		t.Fatalf("LoadMetadata(locs[0]) = %+v, %v", first, err)
	}

	// List with Limit and Before pagination (newest first).
	page1, err := cp.List(ctx, checkpoint.ListOptions{ThreadID: threadID, Limit: 2})
	if err != nil || len(page1) != 2 {
		t.Fatalf("List(limit=2) = %d, err=%v", len(page1), err)
	}
	if page1[0].Location.CheckpointID != locs[3].CheckpointID || page1[1].Location.CheckpointID != locs[2].CheckpointID {
		t.Fatalf("unexpected page1 order: %+v", page1)
	}

	page2, err := cp.List(ctx, checkpoint.ListOptions{
		ThreadID: threadID,
		Before:   page1[1].Location.CheckpointID,
		Limit:    2,
	})
	if err != nil || len(page2) != 2 {
		t.Fatalf("List(before, limit=2) = %d, err=%v", len(page2), err)
	}
	if page2[0].Location.CheckpointID != locs[1].CheckpointID || page2[1].Location.CheckpointID != locs[0].CheckpointID {
		t.Fatalf("unexpected page2 order: %+v", page2)
	}

	// DeleteThread removes all rows for threadID while preserving otherThread.
	if err := cp.DeleteThread(ctx, threadID); err != nil {
		t.Fatalf("DeleteThread: %v", err)
	}
	if gone, err := cp.LoadMetadata(ctx, checkpoint.Location{ThreadID: threadID}); err != nil || gone != nil {
		t.Fatalf("LoadMetadata after DeleteThread = %+v, %v, want nil, nil", gone, err)
	}
	if list, err := cp.List(ctx, checkpoint.ListOptions{ThreadID: threadID}); err != nil || len(list) != 0 {
		t.Fatalf("List after DeleteThread = %d, %v, want 0", len(list), err)
	}
	if other, err := cp.LoadMetadata(ctx, checkpoint.Location{ThreadID: otherThread}); err != nil || other == nil {
		t.Fatalf("DeleteThread removed unrelated thread: %+v, %v", other, err)
	}
}
