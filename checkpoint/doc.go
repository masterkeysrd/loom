// Package checkpoint defines the persistence contracts and channel-state
// codecs for durable graph execution.
//
// Backends such as [github.com/masterkeysrd/loom/checkpoint/sqlite] and
// [github.com/masterkeysrd/loom/checkpoint/pg] implement [Checkpointer] without
// depending on the graph engine itself. Callers that only need lightweight
// checkpoint headers (for example, checking whether a thread is paused or
// building a rewind picker) can use [Checkpointer.LoadMetadata] and
// [Checkpointer.List] without loading or stitching channel state blobs.
package checkpoint
