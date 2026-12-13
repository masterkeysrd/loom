package pg

import (
	"context"
	"database/sql"

	"github.com/masterkeysrd/loom/checkpoint"
	"github.com/masterkeysrd/loom/checkpoint/internal/sqlcp"
)

var queries = sqlcp.Queries{
	SaveCheckpoint: `
INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE
SET parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
	checkpoint = EXCLUDED.checkpoint,
	metadata = EXCLUDED.metadata
`,
	SaveBlob: `
INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, blob_id, value)
VALUES ($1, $2, $3, $4)
ON CONFLICT (thread_id, checkpoint_ns, blob_id) DO NOTHING
`,
	SaveWrite: `
INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, channel, blob_id, op)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, channel) DO UPDATE
SET blob_id = EXCLUDED.blob_id,
	op = EXCLUDED.op
`,
	LoadCheckpoint: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2
ORDER BY checkpoint_id DESC
LIMIT 1
`,
	LoadCheckpointByID: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3
ORDER BY checkpoint_id DESC
LIMIT 1
`,
	LoadWrites: `
WITH RECURSIVE path(id, parent, depth) AS (
    SELECT checkpoint_id, parent_checkpoint_id, 0
    FROM checkpoints
    WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3
    UNION ALL
    SELECT c.checkpoint_id, c.parent_checkpoint_id, p.depth + 1
    FROM path p
    JOIN checkpoints c ON c.thread_id = $4 AND c.checkpoint_ns = $5 AND c.checkpoint_id = p.parent
),
writes_with_seed AS (
    SELECT w.channel, coalesce(w.op, 'set') AS op, w.blob_id, p.depth,
           MIN(CASE WHEN coalesce(w.op, 'set') = 'set' THEN p.depth END) OVER (PARTITION BY w.channel) AS seed_depth
    FROM path p
    JOIN checkpoint_writes w
      ON w.thread_id = $6 AND w.checkpoint_ns = $7 AND w.checkpoint_id = p.id
)
SELECT ws.channel, ws.op, b.value
FROM writes_with_seed ws
JOIN checkpoint_blobs b
  ON b.thread_id = $8 AND b.checkpoint_ns = $9 AND b.blob_id = ws.blob_id
WHERE ws.seed_depth IS NOT NULL AND ws.depth <= ws.seed_depth
ORDER BY ws.channel ASC, ws.depth DESC
`,
	ListCheckpoints: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2
ORDER BY checkpoint_id DESC
`,
	ListCheckpointsLimit: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2
ORDER BY checkpoint_id DESC
LIMIT $3
`,
	ListCheckpointsBefore: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id < $3
ORDER BY checkpoint_id DESC
`,
	ListCheckpointsBeforeLimit: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id < $3
ORDER BY checkpoint_id DESC
LIMIT $4
`,
	DeleteWrites:      `DELETE FROM checkpoint_writes WHERE thread_id = $1`,
	DeleteBlobs:       `DELETE FROM checkpoint_blobs WHERE thread_id = $1`,
	DeleteCheckpoints: `DELETE FROM checkpoints WHERE thread_id = $1`,
}

// Checkpointer persists graph checkpoints in a PostgreSQL database using a
// three-table schema (checkpoints, blobs, writes) for storage efficiency.
type Checkpointer struct {
	store *sqlcp.Store
}

var _ checkpoint.Checkpointer = (*Checkpointer)(nil)

// NewCheckpointer opens a connection to db, runs any pending schema migrations,
// and returns a ready-to-use [Checkpointer].
func NewCheckpointer(db *sql.DB) (*Checkpointer, error) {
	if err := Migrate(db); err != nil {
		return nil, err
	}

	return &Checkpointer{store: sqlcp.New(db, queries)}, nil
}

// Record records checkpoint writes into PostgreSQL. When cp.ChannelWrites
// is provided, only modified channels are recorded, applying WriteOpAppend for
// deltas and WriteOpSet for seeds.
func (c *Checkpointer) Record(ctx context.Context, cp checkpoint.Checkpoint) error {
	return c.store.Record(ctx, cp)
}

// Load reconstructs the state by collecting the latest version of each channel
// from the thread's history.
func (c *Checkpointer) Load(ctx context.Context, location checkpoint.Location) (*checkpoint.Checkpoint, error) {
	return c.store.Load(ctx, location)
}

// LoadMetadata retrieves the checkpoint header without reading channel blobs.
func (c *Checkpointer) LoadMetadata(ctx context.Context, location checkpoint.Location) (*checkpoint.Info, error) {
	return c.store.LoadMetadata(ctx, location)
}

// List returns checkpoint headers matching opts ordered newest-first without
// reading channel blobs.
func (c *Checkpointer) List(ctx context.Context, opts checkpoint.ListOptions) ([]checkpoint.Info, error) {
	return c.store.List(ctx, opts)
}

// DeleteThread removes all checkpoints, writes, and blobs for threadID.
func (c *Checkpointer) DeleteThread(ctx context.Context, threadID string) error {
	return c.store.DeleteThread(ctx, threadID)
}
