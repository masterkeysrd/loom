package loomgenai

import (
	"bytes"
	"encoding/json"
	"maps"
	"net/url"
	"slices"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/internal/citations"
	"google.golang.org/genai"
)

type citationState struct {
	layout     citations.Layout
	candidates map[int32]*candidateHistory
	metadata   map[string]map[int32][]json.RawMessage
}

type candidateHistory struct {
	text             citations.Text
	parts, fragments []partRange
	frameStart       int
	sources          []reference
	pending          []reference
	seen             map[citationKey]bool
}

type partRange struct{ start, end, block int }

type citationKey struct {
	url, title string
	block      int
	span       message.CitationSpan
}

func (s *citationState) history(index int32) *candidateHistory {
	if s.candidates == nil {
		s.candidates = make(map[int32]*candidateHistory)
	}
	if s.candidates[index] == nil {
		s.candidates[index] = new(candidateHistory)
	}
	return s.candidates[index]
}

func (s *citationState) addCandidate(chunk *message.AssistantChunk, c *genai.Candidate) error {
	h := s.history(c.Index)
	if c.Content != nil && len(c.Content.Parts) != 0 {
		h.frameStart = len(h.fragments)
		for i, part := range c.Content.Parts {
			r := s.appendBlock(chunk, h, responseBlock(part))
			h.record(r, i == 0)
		}
	}
	if meta := c.CitationMetadata; meta != nil {
		for _, source := range meta.Citations {
			if source == nil {
				continue
			}
			r := reference{uri: source.URI, title: source.Title}
			r.segment.StartIndex = source.StartIndex
			r.segment.EndIndex = source.EndIndex
			h.queue(r)
		}
		if err := s.save(chunk, "citation_metadata", c.Index, meta); err != nil {
			return err
		}
	}
	if meta := c.GroundingMetadata; meta != nil {
		h.queueGrounding(meta)
		if err := s.save(chunk, "grounding_metadata", c.Index, meta); err != nil {
			return err
		}
	}
	s.resolve(chunk, h, c.FinishReason != "")
	return nil
}

func (s *citationState) appendBlock(chunk *message.AssistantChunk, h *candidateHistory, b message.Block) partRange {
	if b == nil {
		return partRange{block: -1}
	}
	block, offset := s.layout.Observe(b)
	chunk.Content = append(chunk.Content, b)
	text, ok := b.(*message.TextBlock)
	if !ok || text.Text == "" {
		return partRange{block: -1}
	}
	start := len(h.text.String())
	h.text.Append(text.Text, block, offset)
	return partRange{start: start, end: start + len(text.Text), block: block}
}

func (h *candidateHistory) record(r partRange, first bool) {
	h.fragments = append(h.fragments, r)
	if n := len(h.parts); first && n != 0 && r.block >= 0 && h.parts[n-1].block == r.block {
		h.parts[n-1].end = r.end
	} else {
		h.parts = append(h.parts, r)
	}
}

func (h *candidateHistory) segment(seg *genai.Segment) (int, *message.CitationSpan) {
	fallback := h.text.FirstBlock()
	if seg == nil || seg.PartIndex < 0 {
		return fallback, nil
	}
	var match *message.CitationSpan
	matchedBlock, selected := -1, -1
	var ambiguous, differentBlocks bool
	for _, parts := range [][]partRange{h.parts, h.fragments, h.fragments[h.frameStart:]} {
		if int(seg.PartIndex) >= len(parts) {
			continue
		}
		p := parts[seg.PartIndex]
		if p.block < 0 {
			continue
		}
		differentBlocks = differentBlocks || (selected >= 0 && selected != p.block)
		selected = p.block
		if seg.StartIndex < 0 || seg.EndIndex <= seg.StartIndex || int(seg.EndIndex) > p.end-p.start {
			continue
		}
		start, end := p.start+int(seg.StartIndex), p.start+int(seg.EndIndex)
		if seg.Text != "" && h.text.String()[start:end] != seg.Text {
			continue
		}
		block, span := h.text.Locate(int64(start), int64(end), citations.Bytes)
		if span == nil {
			continue
		}
		ambiguous = ambiguous || (match != nil && (matchedBlock != block || *match != *span))
		matchedBlock, match = block, span
	}
	if match != nil && !ambiguous {
		return matchedBlock, match
	}
	if selected >= 0 && !differentBlocks {
		return selected, nil
	}
	return fallback, nil
}

type reference struct {
	uri, title   string
	partRelative bool
	segment      genai.Segment
}

func (h *candidateHistory) queue(r reference) {
	u, err := url.Parse(r.uri)
	if err == nil && u.Scheme != "" && u.Host != "" && !slices.Contains(h.pending, r) {
		h.pending = append(h.pending, r)
	}
}

func (h *candidateHistory) queueGrounding(meta *genai.GroundingMetadata) {
	if meta.GroundingChunks != nil {
		h.sources = make([]reference, len(meta.GroundingChunks))
		for i, source := range meta.GroundingChunks {
			h.sources[i] = groundedReference(source)
		}
	}
	for _, support := range meta.GroundingSupports {
		if support == nil {
			continue
		}
		for _, i := range support.GroundingChunkIndices {
			if i < 0 || int(i) >= len(h.sources) {
				continue
			}
			r := h.sources[i]
			if support.Segment != nil {
				r.segment = *support.Segment
			}
			h.queue(r)
		}
	}
}

func groundedReference(source *genai.GroundingChunk) reference {
	r := reference{partRelative: true}
	switch {
	case source == nil:
		return r
	case source.Image != nil:
		r.uri, r.title = source.Image.SourceURI, source.Image.Title
	case source.Web != nil:
		r.uri, r.title = source.Web.URI, source.Web.Title
	case source.Maps != nil:
		r.uri, r.title = source.Maps.URI, source.Maps.Title
	case source.RetrievedContext != nil:
		r.uri, r.title = source.RetrievedContext.URI, source.RetrievedContext.Title
	}
	return r
}

func (r reference) locate(h *candidateHistory) (block int, span *message.CitationSpan, ready bool) {
	if h.text.FirstBlock() < 0 {
		return -1, nil, false
	}
	seg := r.segment
	if r.partRelative {
		block, span = h.segment(&seg)
		return block, span, span != nil || seg.EndIndex <= seg.StartIndex
	}
	block, span = h.text.Locate(int64(seg.StartIndex), int64(seg.EndIndex), citations.Bytes)
	return block, span, int(seg.EndIndex) <= len(h.text.String())
}

func (s *citationState) finish(chunk *message.AssistantChunk) {
	for _, i := range slices.Sorted(maps.Keys(s.candidates)) {
		s.resolve(chunk, s.candidates[i], true)
	}
}

func (s *citationState) resolve(chunk *message.AssistantChunk, h *candidateHistory, final bool) {
	pending := h.pending[:0]
	for _, r := range h.pending {
		block, span, ready := r.locate(h)
		if !ready && !final {
			pending = append(pending, r)
			continue
		}
		if block >= 0 {
			citation := &message.Citation{URL: r.uri, Title: r.title, Span: span}
			if update := h.annotation(block, citation); update != nil {
				s.layout.Observe(update)
				chunk.Content = append(chunk.Content, update)
			}
		}
	}
	clear(h.pending[len(pending):])
	h.pending = pending
}

func (h *candidateHistory) annotation(block int, c *message.Citation) *message.TextAnnotationChunk {
	key := citationKey{url: c.URL, title: c.Title, block: block}
	if c.Span != nil {
		key.span = *c.Span
	}
	if h.seen[key] {
		return nil
	}
	if h.seen == nil {
		h.seen = make(map[citationKey]bool)
	}
	h.seen[key] = true
	return &message.TextAnnotationChunk{
		BlockIndex:  block,
		Annotations: message.Annotations{c},
	}
}

func (s *citationState) save(chunk *message.AssistantChunk, key string, index int32, meta any) error {
	raw, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	if s.metadata == nil {
		s.metadata = make(map[string]map[int32][]json.RawMessage)
	}
	history := s.metadata[key]
	if history == nil {
		history = make(map[int32][]json.RawMessage)
		s.metadata[key] = history
	}
	if slices.ContainsFunc(history[index], func(prev json.RawMessage) bool { return bytes.Equal(prev, raw) }) {
		return nil
	}
	history[index] = append(history[index], raw)
	if chunk.Metadata == nil {
		chunk.Metadata = make(map[string]any)
	}
	snapshot := make(map[int32][]json.RawMessage, len(history))
	for i, payloads := range history {
		for _, payload := range payloads {
			snapshot[i] = append(snapshot[i], bytes.Clone(payload))
		}
	}
	chunk.Metadata[key] = snapshot
	return nil
}
