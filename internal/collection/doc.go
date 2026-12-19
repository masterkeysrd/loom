// Package collection provides small generic helpers shared across Loom
// packages.
//
// It is internal to the Loom module and offers:
//
//   - [OrderedMap], a map that remembers the insertion order of its keys. The
//     zero value is an empty map ready to use. Keys iterate in the order they
//     were first set, and updating an existing key keeps its position. With
//     string-kind keys it also encodes to and decodes from a JSON object while
//     preserving member order, which matters for wire formats where order is
//     meaningful, such as question and choice lists.
//   - [MergeMap], which merges one map into another without mutating the
//     source.
//
// Types here are not safe for concurrent use unless stated otherwise.
package collection
