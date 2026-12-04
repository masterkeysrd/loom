package loomopenai

import (
	"encoding/json"
	"strings"
	"unicode/utf8"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/internal/citations"
	"github.com/openai/openai-go/v3/responses"
)

type responseTextStream struct {
	id         string
	layout     citations.Layout
	parts      map[responsePartKey]*responseTextPart
	order      []*responseTextPart
	outputByID map[string]int64
	send       func(message.AssistantChunk, error) bool
}

type responsePartKey struct{ output, content int64 }

type responseTextPart struct {
	text    citations.Text
	runes   int64
	seen    map[int64]bool
	pending []responseAnnotation
}

type responseAnnotation struct {
	annotation message.Annotation
	start, end int64
}

func (s *responseTextStream) part(id string, output, content int64) *responseTextPart {
	if s.parts == nil {
		s.parts = make(map[responsePartKey]*responseTextPart)
		s.outputByID = make(map[string]int64)
	}
	if id != "" {
		if known, ok := s.outputByID[id]; ok {
			output = known
		} else {
			s.outputByID[id] = output
		}
	}
	key := responsePartKey{output, content}
	p := s.parts[key]
	if p == nil {
		p = &responseTextPart{seen: make(map[int64]bool)}
		s.parts[key] = p
		s.order = append(s.order, p)
	}
	return p
}

func (s *responseTextStream) emit(chunk message.AssistantChunk) bool {
	for _, b := range chunk.Content {
		s.layout.Observe(b)
	}
	return s.send(chunk, nil)
}

func (s *responseTextStream) chunk(b message.Block) message.AssistantChunk {
	return message.AssistantChunk{
		BaseChunk: message.BaseChunk{ID: s.id},
		Content:   message.Content{b},
		Metadata:  map[string]any{ResponseIDKey: s.id},
	}
}

func (p *responseTextPart) append(fragment *message.TextBlock, index, offset int) {
	first := p.text.FirstBlock() < 0
	p.text.Append(fragment.Text, index, offset)
	p.runes += int64(utf8.RuneCountInString(fragment.Text))
	if !first {
		return
	}
	p.drain(false, func(_ int, annotation message.Annotation) bool {
		if c, ok := annotation.(*message.Citation); ok && c.Span != nil {
			c.Span.StartByte -= offset
			c.Span.EndByte -= offset
		}
		fragment.Annotations = append(fragment.Annotations, annotation)
		return true
	})
}

func (p *responseTextPart) add(index int64, raw string) {
	if p.seen[index] {
		return
	}
	var source message.GenericAnnotation
	if json.Unmarshal([]byte(raw), &source) != nil {
		return
	}
	a := responseAnnotation{annotation: &source, start: -1, end: -1}
	switch source.Type {
	case "url_citation", "container_file_citation":
		a.start = responseOffset(source.Fields["start_index"])
		a.end = responseOffset(source.Fields["end_index"])
	case "file_citation":
		a.start = responseOffset(source.Fields["index"])
	}
	if url, _ := source.Fields["url"].(string); source.Type == "url_citation" && strings.TrimSpace(url) != "" {
		title, _ := source.Fields["title"].(string)
		a.annotation = &message.Citation{URL: url, Title: title}
	}
	p.seen[index] = true
	p.pending = append(p.pending, a)
}

func responseOffset(v any) int64 {
	if number, ok := v.(json.Number); ok {
		if n, err := number.Int64(); err == nil {
			return n
		}
	}
	return -1
}

func (s *responseTextStream) flush(p *responseTextPart, final bool) bool {
	return p.drain(final, func(index int, a message.Annotation) bool {
		update := &message.TextAnnotationChunk{BlockIndex: index, Annotations: message.Annotations{a}}
		return s.emit(s.chunk(update))
	})
}

func (p *responseTextPart) drain(final bool, deliver func(int, message.Annotation) bool) bool {
	if p.text.FirstBlock() < 0 {
		return true
	}
	remaining := p.pending[:0]
	for _, a := range p.pending {
		index := p.blockFor(a, final)
		if index < 0 {
			remaining = append(remaining, a)
			continue
		}
		if !deliver(index, a.annotation) {
			return false
		}
	}
	clear(p.pending[len(remaining):])
	p.pending = remaining
	return true
}

func (p *responseTextPart) blockFor(a responseAnnotation, final bool) int {
	start, end := a.start, a.end
	if a.annotation.Kind() == "file_citation" && start >= 0 {
		switch {
		case start < p.runes:
			end = start + 1
		case !final:
			return -1
		case start == p.runes:
			start, end = start-1, start
		}
	}
	if start < 0 || end <= start {
		return p.text.FirstBlock()
	}
	if !final && end > p.runes {
		return -1
	}
	index, span := p.text.Locate(start, end, citations.Runes)
	if c, ok := a.annotation.(*message.Citation); ok {
		c.Span = span
	}
	return index
}

func (s *responseTextStream) finish() bool {
	for _, p := range s.order {
		if !s.flush(p, true) {
			return false
		}
	}
	return true
}

func (s *responseTextStream) text(p *responseTextPart, text string, final bool) bool {
	if text != "" {
		b := &message.TextBlock{Text: text, Extras: map[string]any{ResponseIDKey: s.id}}
		index, offset := s.layout.Observe(b)
		p.append(b, index, offset)
		if !s.send(s.chunk(b), nil) {
			return false
		}
	}
	return s.flush(p, final)
}

func (s *responseTextStream) snapshot(p *responseTextPart, text string, annotations []responses.ResponseOutputTextAnnotationUnion) bool {
	if text != "" {
		var matches bool
		text, matches = strings.CutPrefix(text, p.text.String())
		if !matches {
			return true
		}
	}
	for i, a := range annotations {
		p.add(int64(i), a.RawJSON())
	}
	return s.text(p, text, true)
}

func (s *responseTextStream) item(output int64, item responses.ResponseOutputItemUnion) bool {
	if item.Type != "message" {
		return true
	}
	for i, content := range item.AsMessage().Content {
		if content.Type == "output_text" {
			p := s.part(item.ID, output, int64(i))
			if !s.snapshot(p, content.Text, content.Annotations) {
				return false
			}
		}
	}
	return true
}
