package loomcopilot

import (
	"bytes"
	"encoding/json"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/internal/citations"
	"github.com/microsoft/copilot-sdk/go/v2/rpc"
)

type citedMessage struct {
	text citations.Text
	seen map[annotationKey]bool
}

type annotationKey struct {
	block      int
	annotation string
}

func (m *citedMessage) annotations(final string, refs *rpc.Citations) message.Content {
	if m == nil || refs == nil || m.text.FirstBlock() < 0 {
		return nil
	}
	sources := make(map[string]rpc.CitationSource, len(refs.Sources))
	for _, source := range refs.Sources {
		if source.ID != "" {
			sources[source.ID] = source
		}
	}
	matches := final == m.text.String()
	var blocks message.Content
	for _, citation := range refs.Spans {
		index := m.text.FirstBlock()
		var span *message.CitationSpan
		if matches {
			index, span = m.text.Locate(citation.StartIndex, citation.EndIndex, citations.UTF16)
		}
		var annotations message.Annotations
		for _, ref := range citation.References {
			source, ok := sources[ref.SourceID]
			if !ok {
				continue
			}
			a := sourceAnnotation(source, ref, span)
			data, err := json.Marshal(a)
			if err != nil {
				continue
			}
			key := annotationKey{index, string(data)}
			if m.seen[key] {
				continue
			}
			if m.seen == nil {
				m.seen = make(map[annotationKey]bool)
			}
			m.seen[key] = true
			annotations = append(annotations, a)
		}
		if len(annotations) > 0 {
			blocks = append(blocks, &message.TextAnnotationChunk{BlockIndex: index, Annotations: annotations})
		}
	}
	return blocks
}

func sourceAnnotation(source rpc.CitationSource, ref rpc.CitationReference, span *message.CitationSpan) message.Annotation {
	if source.URL != nil && *source.URL != "" {
		c := &message.Citation{URL: *source.URL, Span: span}
		if source.Title != nil {
			c.Title = *source.Title
		}
		return c
	}
	fields := map[string]any{"source_id": source.ID, "provider": string(source.Provider)}
	if source.Path != nil {
		fields["path"] = *source.Path
	}
	if source.Title != nil {
		fields["title"] = *source.Title
	}
	if ref.CitedText != nil {
		fields["cited_text"] = *ref.CitedText
	}
	setCitationField(fields, "location", ref.Location)
	setCitationField(fields, "provider_metadata", ref.ProviderMetadata)
	if span != nil {
		fields["span"] = map[string]any{"start_byte": span.StartByte, "end_byte": span.EndByte}
	}
	return &message.GenericAnnotation{Type: "copilot.citation", Fields: fields}
}

func setCitationField(fields map[string]any, key string, value any) {
	if value == nil {
		return
	}
	data, err := json.Marshal(value)
	if err != nil {
		return
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var decoded any
	if decoder.Decode(&decoded) == nil {
		fields[key] = decoded
	}
}
