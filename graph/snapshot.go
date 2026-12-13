package graph

import (
	"encoding/json"
	"slices"
	"time"

	"github.com/masterkeysrd/loom/checkpoint"
)

// Snapshot captures the full execution state of a graph at a single point in
// time. It is the value type exchanged between [Graph.Execute], the
// [checkpoint.Checkpointer], and callers resuming a paused graph.
type Snapshot[S State[S]] struct {
	State      S                    `json:"state"`
	Next       []string             `json:"next"`
	Location   checkpoint.Location  `json:"location"`
	Parent     *checkpoint.Location `json:"parent,omitempty"`
	CreateTime time.Time            `json:"create_time"`
	Metadata   json.RawMessage      `json:"metadata,omitempty"`
}

// IsDone reports whether the graph has reached a terminal state (no next nodes).
func (s Snapshot[S]) IsDone() bool {
	return len(s.Next) == 0
}

// Copy returns a deep copy of the snapshot so mutations do not alias prior steps.
func (s Snapshot[S]) Copy() Snapshot[S] {
	var stateCopy S
	if any(s.State) != nil {
		stateCopy = s.State.Copy()
	}

	var parentCopy *checkpoint.Location
	if s.Parent != nil {
		p := *s.Parent
		parentCopy = &p
	}

	var metaCopy json.RawMessage
	if len(s.Metadata) > 0 {
		metaCopy = slices.Clone(s.Metadata)
	}

	return Snapshot[S]{
		State:      stateCopy,
		Next:       slices.Clone(s.Next),
		Location:   s.Location,
		Parent:     parentCopy,
		CreateTime: s.CreateTime,
		Metadata:   metaCopy,
	}
}
