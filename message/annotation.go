package message

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
)

type AnnotationKind string

const AnnotationKindCitation AnnotationKind = "citation"

type Annotation interface {
	Kind() AnnotationKind
}

type CitationSpan struct {
	StartByte int `json:"start_byte"`
	EndByte   int `json:"end_byte"`
}

type Citation struct {
	URL   string        `json:"url"`
	Title string        `json:"title,omitempty"`
	Span  *CitationSpan `json:"span,omitempty"`
}

func (Citation) Kind() AnnotationKind { return AnnotationKindCitation }

func (c Citation) cloneAt(byteOffset int) Citation {
	if c.Span != nil {
		span := *c.Span
		span.StartByte += byteOffset
		span.EndByte += byteOffset
		c.Span = &span
	}
	return c
}

func (c Citation) MarshalJSON() ([]byte, error) {
	type fields Citation
	return json.Marshal(struct {
		Type AnnotationKind `json:"type"`
		fields
	}{c.Kind(), fields(c)})
}

type GenericAnnotation struct {
	Type   AnnotationKind
	Fields map[string]any
}

func (a GenericAnnotation) Kind() AnnotationKind { return a.Type }

func (a GenericAnnotation) clone() GenericAnnotation {
	a.Fields = cloneAnnotationFields(a.Fields)
	return a
}

func cloneAnnotationFields(fields map[string]any) map[string]any {
	out := maps.Clone(fields)
	for k, v := range out {
		out[k] = cloneAnnotationValue(v)
	}
	return out
}

func cloneAnnotationValue(value any) any {
	switch v := value.(type) {
	case map[string]any:
		return cloneAnnotationFields(v)
	case []any:
		out := slices.Clone(v)
		for i, item := range out {
			out[i] = cloneAnnotationValue(item)
		}
		return out
	default:
		return value
	}
}

func (a GenericAnnotation) MarshalJSON() ([]byte, error) {
	if a.Type == "" || a.Type == AnnotationKindCitation {
		return nil, fmt.Errorf("invalid generic annotation kind %q", a.Type)
	}
	fields := make(map[string]any, len(a.Fields)+1)
	maps.Copy(fields, a.Fields)
	fields["type"] = a.Type
	return json.Marshal(fields)
}

func (a *GenericAnnotation) UnmarshalJSON(data []byte) error {
	var fields map[string]any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(&fields); err != nil {
		return err
	}
	kind, _ := fields["type"].(string)
	if kind == "" || AnnotationKind(kind) == AnnotationKindCitation {
		return fmt.Errorf("invalid generic annotation kind %q", kind)
	}
	delete(fields, "type")
	*a = GenericAnnotation{Type: AnnotationKind(kind), Fields: fields}
	return nil
}

type Annotations []Annotation

func (a Annotations) Clone() Annotations {
	return a.cloneAt(0)
}

func (a Annotations) cloneAt(byteOffset int) Annotations {
	out := slices.Clone(a)
	for i, annotation := range a {
		switch item := annotation.(type) {
		case *Citation:
			if item != nil {
				c := item.cloneAt(byteOffset)
				out[i] = &c
			}
		case Citation:
			out[i] = item.cloneAt(byteOffset)
		case *GenericAnnotation:
			if item != nil {
				c := item.clone()
				out[i] = &c
			}
		case GenericAnnotation:
			out[i] = item.clone()
		}
	}
	return out
}

func (a Annotations) MarshalJSON() ([]byte, error) {
	if a == nil {
		return []byte("null"), nil
	}
	items := make([]json.RawMessage, len(a))
	for i, annotation := range a {
		data, err := json.Marshal(annotation)
		if err != nil {
			return nil, fmt.Errorf("annotation %d: %w", i, err)
		}
		if bytes.Equal(data, []byte("null")) {
			return nil, fmt.Errorf("annotation %d: missing object", i)
		}
		switch annotation.(type) {
		case Citation, *Citation, GenericAnnotation, *GenericAnnotation:
			items[i] = data
		default:
			var fields map[string]json.RawMessage
			if err := json.Unmarshal(data, &fields); err != nil {
				return nil, fmt.Errorf("annotation %d: %w", i, err)
			}
			if annotation.Kind() == "" {
				return nil, fmt.Errorf("annotation %d: missing type", i)
			}
			fields["type"], _ = json.Marshal(annotation.Kind())
			items[i], err = json.Marshal(fields)
			if err != nil {
				return nil, fmt.Errorf("annotation %d: %w", i, err)
			}
		}
	}
	return json.Marshal(items)
}

func (a *Annotations) UnmarshalJSON(data []byte) error {
	var items []json.RawMessage
	if err := json.Unmarshal(data, &items); err != nil {
		return err
	}
	var result Annotations
	for i, item := range items {
		var header struct {
			Type AnnotationKind `json:"type"`
		}
		if err := json.Unmarshal(item, &header); err != nil {
			return fmt.Errorf("annotation %d: %w", i, err)
		}
		var annotation Annotation
		switch header.Type {
		case "":
			return fmt.Errorf("annotation %d: missing type", i)
		case AnnotationKindCitation:
			annotation = &Citation{}
		default:
			annotation = &GenericAnnotation{}
		}
		if err := json.Unmarshal(item, annotation); err != nil {
			return fmt.Errorf("annotation %d: %w", i, err)
		}
		result = append(result, annotation)
	}
	*a = result
	return nil
}
