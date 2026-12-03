package loomantigravity

import (
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
)

type groundingPart struct {
	block, base  int
	text         string
	continuation bool
}

type groundingHistory struct {
	parts     []groundingPart
	lastChunk int
	payloads  []string
}

func (h *groundingHistory) recordPayload(raw json.RawMessage) bool {
	payload := string(raw)
	if payload == "" || slices.Contains(h.payloads, payload) {
		return false
	}
	h.payloads = append(h.payloads, payload)
	return true
}

func (g *groundingState) metadataSnapshot() map[int][]json.RawMessage {
	snapshot := make(map[int][]json.RawMessage)
	for index, history := range g.candidates {
		for _, payload := range history.payloads {
			snapshot[index] = append(snapshot[index], json.RawMessage(payload))
		}
	}
	return snapshot
}

type groundingKey struct {
	web   sdk.GroundingWeb
	block int
	span  message.CitationSpan
}

type groundingState struct {
	candidates        map[int]*groundingHistory
	blocks, textBytes int
	last              message.BlockKind
	seen              map[groundingKey]bool
}

func (g *groundingState) history(index int) *groundingHistory {
	if g.candidates == nil {
		g.candidates = make(map[int]*groundingHistory)
	}
	h := g.candidates[index]
	if h == nil {
		h = new(groundingHistory)
		g.candidates[index] = h
	}
	return h
}

func (g *groundingState) record(b message.Block, first bool) groundingPart {
	kind := b.Kind()
	mergeable := kind == message.BlockKindText || kind == message.BlockKindThinking
	if kind != g.last || !mergeable {
		g.blocks++
		g.textBytes = 0
	}
	g.last = kind
	if t, ok := b.(*message.TextBlock); ok && t.Text != "" {
		p := groundingPart{block: g.blocks - 1, base: g.textBytes, text: t.Text, continuation: first}
		g.textBytes += len(t.Text)
		return p
	}
	return groundingPart{block: -1}
}

func (p groundingPart) matchesContinuation(next groundingPart, end int) bool {
	return next.continuation && next.block == p.block && next.base == end
}

func joinedGroundingParts(parts []groundingPart) []groundingPart {
	var out []groundingPart
	for i := 0; i < len(parts); {
		p := parts[i]
		j := i + 1
		end := p.base + len(p.text)
		for j < len(parts) && p.block >= 0 && p.matchesContinuation(parts[j], end) {
			end += len(parts[j].text)
			j++
		}
		if j > i+1 {
			var b strings.Builder
			b.Grow(end - p.base)
			for _, f := range parts[i:j] {
				b.WriteString(f.text)
			}
			p.text = b.String()
		}
		out = append(out, p)
		i = j
	}
	return out
}

func (p groundingPart) span(segment sdk.GroundingSegment) *message.CitationSpan {
	if segment.EndIndex == nil {
		return nil
	}
	start, end := 0, *segment.EndIndex
	if segment.StartIndex != nil {
		start = *segment.StartIndex
	} else if len(segment.Text) != end {
		return nil
	}
	if start < 0 || end <= start || end > len(p.text) {
		return nil
	}
	quote := p.text[start:end]
	if !utf8.ValidString(quote) || (segment.Text != "" && segment.Text != quote) {
		return nil
	}
	return &message.CitationSpan{StartByte: p.base + start, EndByte: p.base + end}
}

func segmentParts(parts []groundingPart, index *int) []groundingPart {
	if index == nil {
		return parts
	}
	if *index < 0 || *index >= len(parts) {
		return nil
	}
	return parts[*index : *index+1]
}

func locateSegment(segment sdk.GroundingSegment, layouts [][]groundingPart, fallback int) (int, *message.CitationSpan) {
	var span *message.CitationSpan
	matchedBlock, selectedBlock := -1, -1
	var ambiguousSpan, ambiguousBlock bool
	for _, layout := range layouts {
		for _, part := range segmentParts(layout, segment.PartIndex) {
			if part.block < 0 {
				continue
			}
			if selectedBlock >= 0 && selectedBlock != part.block {
				ambiguousBlock = true
			}
			selectedBlock = part.block
			match := part.span(segment)
			if match == nil {
				continue
			}
			if span != nil && (matchedBlock != part.block || *span != *match) {
				ambiguousSpan = true
			}
			span, matchedBlock = match, part.block
		}
	}
	if span != nil && !ambiguousSpan {
		return matchedBlock, span
	}
	if selectedBlock >= 0 && !ambiguousBlock {
		return selectedBlock, nil
	}
	return fallback, nil
}

func (g *groundingState) citation(web *sdk.GroundingWeb, block int, span *message.CitationSpan) *message.Citation {
	if web == nil || strings.TrimSpace(web.URI) == "" {
		return nil
	}
	key := groundingKey{web: *web, block: block}
	if span != nil {
		key.span = *span
	}
	if g.seen[key] {
		return nil
	}
	if g.seen == nil {
		g.seen = make(map[groundingKey]bool)
	}
	g.seen[key] = true
	return &message.Citation{URL: web.URI, Title: web.Title, Span: span}
}

func (h *groundingHistory) firstTextBlock() int {
	for _, part := range h.parts {
		if part.block >= 0 {
			return part.block
		}
	}
	return -1
}

func (g *groundingState) citationUpdates(meta *sdk.GroundingMetadata, history *groundingHistory) []message.Block {
	if len(meta.GroundingSupports) == 0 {
		return nil
	}
	fallback := history.firstTextBlock()
	if fallback < 0 {
		return nil
	}
	layouts := [][]groundingPart{history.parts}
	if history.lastChunk > 0 {
		layouts = append(layouts, history.parts[history.lastChunk:], joinedGroundingParts(history.parts))
	}
	var updates []message.Block
	for _, support := range meta.GroundingSupports {
		block, span := locateSegment(support.Segment, layouts, fallback)
		update := &message.TextAnnotationChunk{BlockIndex: block}
		for _, index := range support.GroundingChunkIndices {
			if index == nil {
				continue
			}
			i := *index
			if i < 0 || i >= len(meta.GroundingChunks) {
				continue
			}
			if citation := g.citation(meta.GroundingChunks[i].Web, block, span); citation != nil {
				update.Annotations = append(update.Annotations, citation)
			}
		}
		if len(update.Annotations) > 0 {
			updates = append(updates, update)
		}
	}
	return updates
}
