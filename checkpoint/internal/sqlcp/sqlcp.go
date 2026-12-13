// Package sqlcp provides the shared SQL checkpointer engine used by
// dialect-specific [graph.Checkpointer] implementations (such as SQLite and
// PostgreSQL).
//
// [Store] persists and reconstructs graph execution snapshots over a shared
// three-table schema (checkpoints, checkpoint_blobs, checkpoint_writes),
// parameterized by dialect-specific [Queries]. During [Store.Load], channel
// writes are streamed in (channel ASC, depth DESC) order and stitched per
// channel in one O(n) pass via [graph.ApplyChannelWrites].
package sqlcp

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"time"

	"github.com/masterkeysrd/loom/graph"
)

// Queries holds the dialect-specific SQL statements required by [Store].
type Queries struct {
	SaveCheckpoint     string
	SaveBlob           string
	SaveWrite          string
	LoadCheckpoint     string
	LoadCheckpointByID string
	LoadWrites         string
}

// Store implements [graph.Checkpointer] over a SQL database using the shared
// three-table schema (checkpoints, checkpoint_blobs, checkpoint_writes).
type Store struct {
	db      *sql.DB
	queries Queries
}

// New returns a [Store] backed by db using the dialect-specific queries.
func New(db *sql.DB, queries Queries) *Store {
	return &Store{
		db:      db,
		queries: queries,
	}
}

// Record persists checkpoint writes, blobs, and metadata in a single transaction.
// When checkpoint.ChannelWrites is provided, only modified channels are recorded,
// applying WriteOpAppend for deltas and WriteOpSet for seeds.
func (s *Store) Record(ctx context.Context, checkpoint graph.Checkpoint) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()

	writes := checkpoint.ChannelWrites
	if writes == nil {
		if checkpoint.Parent != nil && checkpoint.Parent.CheckpointID != "" {
			parentCP, err := s.Load(ctx, *checkpoint.Parent)
			if err == nil && parentCP != nil {
				writes = graph.DiffState(parentCP.State, checkpoint.State)
			}
		}
		if writes == nil {
			writes = graph.DiffState(nil, checkpoint.State)
		}
	}

	for channel, cw := range writes {
		blobID := hashValue(cw.Value)

		if _, err := tx.ExecContext(ctx, s.queries.SaveBlob,
			checkpoint.Location.ThreadID,
			checkpoint.Location.CheckpointNS,
			blobID,
			cw.Value,
		); err != nil {
			return fmt.Errorf("save blob for channel %q: %w", channel, err)
		}

		if _, err := tx.ExecContext(ctx, s.queries.SaveWrite,
			checkpoint.Location.ThreadID,
			checkpoint.Location.CheckpointNS,
			checkpoint.Location.CheckpointID,
			channel,
			blobID,
			string(cw.Op),
		); err != nil {
			return fmt.Errorf("save write for channel %q: %w", channel, err)
		}
	}

	meta := checkpointMetadata{
		Next:      checkpoint.Next,
		Timestamp: checkpoint.Timestamp,
	}
	metaBytes, err := json.Marshal(meta)
	if err != nil {
		return err
	}

	parentID := sql.NullString{}
	if checkpoint.Parent != nil && checkpoint.Parent.CheckpointID != "" {
		parentID.String = checkpoint.Parent.CheckpointID
		parentID.Valid = true
	}

	if _, err := tx.ExecContext(ctx, s.queries.SaveCheckpoint,
		checkpoint.Location.ThreadID,
		checkpoint.Location.CheckpointNS,
		checkpoint.Location.CheckpointID,
		parentID,
		metaBytes,
		checkpoint.Metadata,
	); err != nil {
		return fmt.Errorf("save checkpoint: %w", err)
	}

	return tx.Commit()
}

// Load reconstructs the checkpoint state by streaming each channel's write
// history from the latest WriteOpSet seed and stitching appends in one pass.
func (s *Store) Load(ctx context.Context, location graph.Location) (*graph.Checkpoint, error) {
	query := s.queries.LoadCheckpoint
	args := []any{location.ThreadID, location.CheckpointNS}
	if location.CheckpointID != "" {
		query = s.queries.LoadCheckpointByID
		args = append(args, location.CheckpointID)
	}

	var threadID, checkpointNS, checkpointID string
	var parentCheckpointID sql.NullString
	var metaBytes, metadataBytes []byte

	err := s.db.QueryRowContext(ctx, query, args...).Scan(
		&threadID,
		&checkpointNS,
		&checkpointID,
		&parentCheckpointID,
		&metaBytes,
		&metadataBytes,
	)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, nil
		}
		return nil, err
	}

	var meta checkpointMetadata
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return nil, err
	}

	rows, err := s.db.QueryContext(ctx, s.queries.LoadWrites,
		threadID, checkpointNS, checkpointID,
		threadID, checkpointNS,
		threadID, checkpointNS,
		threadID, checkpointNS,
	)
	if err != nil {
		return nil, fmt.Errorf("load writes: %w", err)
	}
	defer rows.Close()

	stateMap, err := scanStateMap(rows)
	if err != nil {
		return nil, err
	}

	checkpoint := &graph.Checkpoint{
		Location: graph.Location{
			ThreadID:     threadID,
			CheckpointNS: checkpointNS,
			CheckpointID: checkpointID,
		},
		State:     stateMap,
		Next:      meta.Next,
		Timestamp: meta.Timestamp,
		Metadata:  metadataBytes,
	}

	if parentCheckpointID.Valid {
		checkpoint.Parent = &graph.Location{
			ThreadID:     threadID,
			CheckpointNS: checkpointNS,
			CheckpointID: parentCheckpointID.String,
		}
	}

	return checkpoint, nil
}

// scanStateMap reconstructs channel states from rows ordered by
// (channel ASC, depth DESC), flushing one channel at a time through
// [graph.ApplyChannelWrites].
func scanStateMap(rows *sql.Rows) (graph.StateMap, error) {
	stateMap := make(graph.StateMap)
	var (
		curChannel    string
		hasChannel    bool
		channelWrites []graph.ChannelWrite
	)

	flushChannel := func() error {
		if !hasChannel {
			return nil
		}
		val, err := graph.ApplyChannelWrites(channelWrites)
		if err != nil {
			return fmt.Errorf("apply channel write for %q: %w", curChannel, err)
		}
		stateMap[curChannel] = val
		clear(channelWrites)
		channelWrites = channelWrites[:0]
		return nil
	}

	for rows.Next() {
		var channel, op string
		var value []byte
		if err := rows.Scan(&channel, &op, &value); err != nil {
			return nil, err
		}
		if hasChannel && channel != curChannel {
			if err := flushChannel(); err != nil {
				return nil, err
			}
		}
		curChannel = channel
		hasChannel = true
		channelWrites = append(channelWrites, graph.ChannelWrite{
			Op:    graph.WriteOp(op),
			Value: value,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("load writes rows: %w", err)
	}
	if err := flushChannel(); err != nil {
		return nil, err
	}

	return stateMap, nil
}

func hashValue(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

type checkpointMetadata struct {
	Next      []string  `json:"next"`
	Timestamp time.Time `json:"timestamp"`
}
