// Package sqlcp provides the shared SQL checkpointer engine used by
// dialect-specific [checkpoint.Checkpointer] implementations (such as SQLite
// and PostgreSQL).
//
// [Store] persists and reconstructs graph execution snapshots over a shared
// three-table schema (checkpoints, checkpoint_blobs, checkpoint_writes),
// parameterized by dialect-specific [Queries]. During [Store.Load], channel
// writes are streamed in (channel ASC, depth DESC) order and stitched per
// channel in one O(n) pass via [checkpoint.ApplyChannelWrites].
package sqlcp

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"time"

	"github.com/masterkeysrd/loom/checkpoint"
)

// Queries holds the dialect-specific SQL statements required by [Store].
type Queries struct {
	SaveCheckpoint             string
	SaveBlob                   string
	SaveWrite                  string
	LoadCheckpoint             string
	LoadCheckpointByID         string
	LoadWrites                 string
	ListCheckpoints            string
	ListCheckpointsLimit       string
	ListCheckpointsBefore      string
	ListCheckpointsBeforeLimit string
	DeleteWrites               string
	DeleteBlobs                string
	DeleteCheckpoints          string
}

// Store implements [checkpoint.Checkpointer] over a SQL database using the
// shared three-table schema (checkpoints, checkpoint_blobs, checkpoint_writes).
type Store struct {
	db      *sql.DB
	queries Queries
}

var _ checkpoint.Checkpointer = (*Store)(nil)

// New returns a [Store] backed by db using the dialect-specific queries.
func New(db *sql.DB, queries Queries) *Store {
	return &Store{
		db:      db,
		queries: queries,
	}
}

// Record persists checkpoint writes, blobs, and metadata in a single transaction.
// When cp.ChannelWrites is provided, only modified channels are recorded,
// applying WriteOpAppend for deltas and WriteOpSet for seeds.
func (s *Store) Record(ctx context.Context, cp checkpoint.Checkpoint) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	writes := cp.ChannelWrites
	if writes == nil {
		if cp.Parent != nil && cp.Parent.CheckpointID != "" {
			parentCP, err := s.Load(ctx, *cp.Parent)
			if err == nil && parentCP != nil {
				writes = checkpoint.DiffState(parentCP.State, cp.State)
			}
		}
		if writes == nil {
			writes = checkpoint.DiffState(nil, cp.State)
		}
	}

	for channel, cw := range writes {
		blobID := hashValue(cw.Value)

		if _, err := tx.ExecContext(ctx, s.queries.SaveBlob,
			cp.Location.ThreadID,
			cp.Location.CheckpointNS,
			blobID,
			cw.Value,
		); err != nil {
			return fmt.Errorf("save blob for channel %q: %w", channel, err)
		}

		if _, err := tx.ExecContext(ctx, s.queries.SaveWrite,
			cp.Location.ThreadID,
			cp.Location.CheckpointNS,
			cp.Location.CheckpointID,
			channel,
			blobID,
			string(cw.Op),
		); err != nil {
			return fmt.Errorf("save write for channel %q: %w", channel, err)
		}
	}

	meta := checkpointMetadata{
		Next:      cp.Next,
		Timestamp: cp.Timestamp,
	}
	metaBytes, err := json.Marshal(meta)
	if err != nil {
		return err
	}

	parentID := sql.NullString{}
	if cp.Parent != nil && cp.Parent.CheckpointID != "" {
		parentID.String = cp.Parent.CheckpointID
		parentID.Valid = true
	}

	if _, err := tx.ExecContext(ctx, s.queries.SaveCheckpoint,
		cp.Location.ThreadID,
		cp.Location.CheckpointNS,
		cp.Location.CheckpointID,
		parentID,
		metaBytes,
		cp.Metadata,
	); err != nil {
		return fmt.Errorf("save checkpoint: %w", err)
	}

	return tx.Commit()
}

// LoadMetadata retrieves the lightweight checkpoint header identified by loc
// without reading or stitching channel state blobs.
func (s *Store) LoadMetadata(ctx context.Context, loc checkpoint.Location) (*checkpoint.Info, error) {
	query := s.queries.LoadCheckpoint
	args := []any{loc.ThreadID, loc.CheckpointNS}
	if loc.CheckpointID != "" {
		query = s.queries.LoadCheckpointByID
		args = append(args, loc.CheckpointID)
	}

	row := s.db.QueryRowContext(ctx, query, args...)
	info, err := scanInfo(row)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, nil
		}
		return nil, err
	}

	return info, nil
}

// List returns checkpoint headers matching opts ordered newest-first
// (checkpoint_id DESC) without reading channel state blobs.
func (s *Store) List(ctx context.Context, opts checkpoint.ListOptions) ([]checkpoint.Info, error) {
	var (
		query string
		args  []any
	)

	switch {
	case opts.Before != "" && opts.Limit > 0:
		query = s.queries.ListCheckpointsBeforeLimit
		args = []any{opts.ThreadID, opts.CheckpointNS, opts.Before, opts.Limit}
	case opts.Before != "":
		query = s.queries.ListCheckpointsBefore
		args = []any{opts.ThreadID, opts.CheckpointNS, opts.Before}
	case opts.Limit > 0:
		query = s.queries.ListCheckpointsLimit
		args = []any{opts.ThreadID, opts.CheckpointNS, opts.Limit}
	default:
		query = s.queries.ListCheckpoints
		args = []any{opts.ThreadID, opts.CheckpointNS}
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("list checkpoints: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []checkpoint.Info
	for rows.Next() {
		info, err := scanInfo(rows)
		if err != nil {
			return nil, fmt.Errorf("scan checkpoint info: %w", err)
		}
		out = append(out, *info)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("list checkpoints rows: %w", err)
	}

	return out, nil
}

// Load reconstructs the checkpoint state by streaming each channel's write
// history from the latest WriteOpSet seed and stitching appends in one pass.
func (s *Store) Load(ctx context.Context, loc checkpoint.Location) (*checkpoint.Checkpoint, error) {
	info, err := s.LoadMetadata(ctx, loc)
	if err != nil || info == nil {
		return nil, err
	}

	rows, err := s.db.QueryContext(ctx, s.queries.LoadWrites,
		info.Location.ThreadID, info.Location.CheckpointNS, info.Location.CheckpointID,
		info.Location.ThreadID, info.Location.CheckpointNS,
		info.Location.ThreadID, info.Location.CheckpointNS,
		info.Location.ThreadID, info.Location.CheckpointNS,
	)
	if err != nil {
		return nil, fmt.Errorf("load writes: %w", err)
	}
	defer func() { _ = rows.Close() }()

	stateMap, err := scanStateMap(rows)
	if err != nil {
		return nil, err
	}

	return &checkpoint.Checkpoint{
		Location:  info.Location,
		Parent:    info.Parent,
		State:     stateMap,
		Next:      info.Next,
		Timestamp: info.Timestamp,
		Metadata:  info.Metadata,
	}, nil
}

// DeleteThread removes all checkpoints, writes, and blobs belonging to
// threadID across all namespaces in a single transaction.
func (s *Store) DeleteThread(ctx context.Context, threadID string) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	for _, step := range []struct {
		name  string
		query string
	}{
		{"checkpoint_writes", s.queries.DeleteWrites},
		{"checkpoint_blobs", s.queries.DeleteBlobs},
		{"checkpoints", s.queries.DeleteCheckpoints},
	} {
		if _, err := tx.ExecContext(ctx, step.query, threadID); err != nil {
			return fmt.Errorf("delete %s for %q: %w", step.name, threadID, err)
		}
	}

	return tx.Commit()
}

type rowScanner interface {
	Scan(dest ...any) error
}

func scanInfo(r rowScanner) (*checkpoint.Info, error) {
	var threadID, checkpointNS, checkpointID string
	var parentCheckpointID sql.NullString
	var metaBytes, metadataBytes []byte

	if err := r.Scan(
		&threadID,
		&checkpointNS,
		&checkpointID,
		&parentCheckpointID,
		&metaBytes,
		&metadataBytes,
	); err != nil {
		return nil, err
	}

	var meta checkpointMetadata
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return nil, err
	}

	info := &checkpoint.Info{
		Location: checkpoint.Location{
			ThreadID:     threadID,
			CheckpointNS: checkpointNS,
			CheckpointID: checkpointID,
		},
		Next:      meta.Next,
		Timestamp: meta.Timestamp,
		Metadata:  metadataBytes,
	}

	if parentCheckpointID.Valid {
		info.Parent = &checkpoint.Location{
			ThreadID:     threadID,
			CheckpointNS: checkpointNS,
			CheckpointID: parentCheckpointID.String,
		}
	}

	return info, nil
}

// scanStateMap reconstructs channel states from rows ordered by
// (channel ASC, depth DESC), flushing one channel at a time through
// [checkpoint.ApplyChannelWrites].
func scanStateMap(rows *sql.Rows) (checkpoint.StateMap, error) {
	stateMap := make(checkpoint.StateMap)
	var (
		curChannel    string
		hasChannel    bool
		channelWrites []checkpoint.ChannelWrite
	)

	flushChannel := func() error {
		if !hasChannel {
			return nil
		}
		val, err := checkpoint.ApplyChannelWrites(channelWrites)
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
		channelWrites = append(channelWrites, checkpoint.ChannelWrite{
			Op:    checkpoint.WriteOp(op),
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
