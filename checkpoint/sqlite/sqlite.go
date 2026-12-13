package sqlite

import (
	"context"
	"database/sql"

	"github.com/masterkeysrd/loom/checkpoint/internal/sqlcp"
	"github.com/masterkeysrd/loom/graph"
)

var queries = sqlcp.Queries{
	SaveCheckpoint: `
INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE
SET parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
	checkpoint = EXCLUDED.checkpoint,
	metadata = EXCLUDED.metadata
`,
	SaveBlob: `
INSERT OR IGNORE INTO checkpoint_blobs (thread_id, checkpoint_ns, blob_id, value)
VALUES (?, ?, ?, ?)
`,
	SaveWrite: `
INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, channel, blob_id, op)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, channel) DO UPDATE
SET blob_id = EXCLUDED.blob_id,
	op = EXCLUDED.op
`,
	LoadCheckpoint: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = ? AND checkpoint_ns = ?
ORDER BY checkpoint_id DESC
LIMIT 1
`,
	LoadCheckpointByID: `
SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
FROM checkpoints
WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
ORDER BY checkpoint_id DESC
LIMIT 1
`,
	LoadWrites: `
WITH RECURSIVE path(id, parent, depth) AS (
    SELECT checkpoint_id, parent_checkpoint_id, 0
    FROM checkpoints
    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
    UNION ALL
    SELECT c.checkpoint_id, c.parent_checkpoint_id, p.depth + 1
    FROM path p
    JOIN checkpoints c ON c.thread_id = ? AND c.checkpoint_ns = ? AND c.checkpoint_id = p.parent
),
writes_with_seed AS (
    SELECT w.channel, coalesce(w.op, 'set') AS op, w.blob_id, p.depth,
           MIN(CASE WHEN coalesce(w.op, 'set') = 'set' THEN p.depth END) OVER (PARTITION BY w.channel) AS seed_depth
    FROM path p
    JOIN checkpoint_writes w
      ON w.thread_id = ? AND w.checkpoint_ns = ? AND w.checkpoint_id = p.id
)
SELECT ws.channel, ws.op, b.value
FROM writes_with_seed ws
JOIN checkpoint_blobs b
  ON b.thread_id = ? AND b.checkpoint_ns = ? AND b.blob_id = ws.blob_id
WHERE ws.seed_depth IS NOT NULL AND ws.depth <= ws.seed_depth
ORDER BY ws.channel ASC, ws.depth DESC
`,
}

// Checkpointer persists graph checkpoints in a SQLite database using a
// three-table schema (checkpoints, blobs, writes) for storage efficiency.
type Checkpointer struct {
	store *sqlcp.Store
}

// NewCheckpointer opens a connection to db, runs any pending schema migrations,
// and returns a ready-to-use [Checkpointer].
func NewCheckpointer(db *sql.DB) (*Checkpointer, error) {
	if err := Migrate(db); err != nil {
		return nil, err
	}

	return &Checkpointer{store: sqlcp.New(db, queries)}, nil
}

// Record records checkpoint writes into SQLite. When checkpoint.ChannelWrites
// is provided, only modified channels are recorded, applying WriteOpAppend for deltas
// and WriteOpSet for seeds.
func (c *Checkpointer) Record(ctx context.Context, checkpoint graph.Checkpoint) error {
	return c.store.Record(ctx, checkpoint)
}

// Load reconstructs the state by collecting the latest version of each channel
// from the thread's history.
func (c *Checkpointer) Load(ctx context.Context, location graph.Location) (*graph.Checkpoint, error) {
	return c.store.Load(ctx, location)
}
