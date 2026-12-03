package message

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
)

func TestCitationHistoryRoundTrip(t *testing.T) {
	const data = `[{
		"role": "assistant",
		"content": [{
			"kind": "text",
			"text": "café",
			"annotations": [{
				"type": "citation",
				"url": "source",
				"title": "Result",
				"span": {"start_byte": 0, "end_byte": 5}
			}]
		}]
	}]`

	var history MessageList
	if err := json.Unmarshal([]byte(data), &history); err != nil {
		t.Fatalf("decode citation history: %v", err)
	}
	if len(history) != 1 {
		t.Fatalf("decoded %d messages, want 1", len(history))
	}
	text := textBlockAt(t, history[0].GetContent(), 0)
	if len(text.Annotations) != 1 {
		t.Fatalf("decoded %d annotations, want 1 citation", len(text.Annotations))
	}
	citation := citationAt(t, text.Annotations, 0)
	if citation.URL != "source" {
		t.Errorf("decoded citation URL = %q, want source", citation.URL)
	}
	if citation.Title != "Result" {
		t.Errorf("decoded citation title = %q, want Result", citation.Title)
	}
	checkCitationSpan(t, citation.Span, CitationSpan{StartByte: 0, EndByte: len("café")})

	encoded, err := history.MarshalText()
	if err != nil {
		t.Fatalf("encode citation history: %v", err)
	}
	if bytes.Contains(encoded, []byte(`"block_index"`)) {
		t.Errorf("block-local citation encoded a block index: %s", encoded)
	}
	var restored MessageList
	if err := restored.UnmarshalText(encoded); err != nil {
		t.Fatalf("restore citation history: %v", err)
	}
	if !reflect.DeepEqual(restored, history) {
		t.Errorf("citation history changed after round trip: %s", encoded)
	}
}

func TestUnknownAnnotationPreservesKindAndLargeNumber(t *testing.T) {
	const data = `[{
		"type": "provider:tag",
		"detail": [{"id": 9007199254740993}]
	}]`
	wantFields := map[string]any{
		"detail": []any{
			map[string]any{"id": json.Number("9007199254740993")},
		},
	}

	var annotations Annotations
	if err := json.Unmarshal([]byte(data), &annotations); err != nil {
		t.Fatalf("decode provider annotation: %v", err)
	}
	if len(annotations) != 1 {
		t.Fatalf("decoded %d annotations, want 1", len(annotations))
	}
	providerTag, ok := annotations[0].(*GenericAnnotation)
	if !ok || providerTag == nil {
		t.Fatalf("decoded %T, want a non-nil *GenericAnnotation", annotations[0])
	}
	if providerTag.Kind() != "provider:tag" {
		t.Errorf("annotation kind = %q, want provider:tag", providerTag.Kind())
	}
	if !reflect.DeepEqual(providerTag.Fields, wantFields) {
		t.Errorf("provider fields = %#v, want %#v", providerTag.Fields, wantFields)
	}

	encoded, err := json.Marshal(annotations)
	if err != nil {
		t.Fatalf("encode provider annotation: %v", err)
	}
	var restored Annotations
	if err := json.Unmarshal(encoded, &restored); err != nil {
		t.Fatalf("restore provider annotation: %v", err)
	}
	if !reflect.DeepEqual(restored, annotations) {
		t.Errorf("provider annotation changed after round trip: %s", encoded)
	}
}

func TestUnannotatedTextOmitsAnnotations(t *testing.T) {
	message := NewAssistantText("text only")

	encoded, err := json.Marshal(message)
	if err != nil {
		t.Fatalf("encode unannotated text: %v", err)
	}

	if bytes.Contains(encoded, []byte(`"annotations"`)) {
		t.Errorf("unannotated text encoded an annotations field: %s", encoded)
	}
}

type annotationCloneFixture struct {
	annotations Annotations
	citation    *Citation
	node        map[string]any
}

func newAnnotationCloneFixture() annotationCloneFixture {
	citation := &Citation{
		URL:  "source",
		Span: &CitationSpan{EndByte: 5},
	}
	node := map[string]any{
		"type": "record",
		"id":   "original",
	}
	tag := &GenericAnnotation{
		Type: "tag",
		Fields: map[string]any{
			"nested": []any{node},
		},
	}
	return annotationCloneFixture{
		annotations: Annotations{citation, tag},
		citation:    citation,
		node:        node,
	}
}

func (source annotationCloneFixture) changeOriginal() {
	source.citation.URL = "changed"
	source.citation.Span.EndByte = 9
	source.node["id"] = "changed"
}

func checkOriginalAnnotationValues(t *testing.T, cloned Annotations) {
	t.Helper()

	if len(cloned) != 2 {
		t.Fatalf("cloned %d annotations, want 2", len(cloned))
	}
	citation := citationAt(t, cloned, 0)
	if citation.URL != "source" {
		t.Errorf("cloned URL = %q after source mutation, want source", citation.URL)
	}
	wantSpan := CitationSpan{EndByte: 5}
	if citation.Span == nil || *citation.Span != wantSpan {
		t.Errorf("cloned span = %+v after source mutation, want %+v", citation.Span, wantSpan)
	}
	tag, ok := cloned[1].(*GenericAnnotation)
	if !ok || tag == nil {
		t.Fatalf("cloned annotation[1] is %T, want a non-nil *GenericAnnotation", cloned[1])
	}
	if tag.Kind() != "tag" {
		t.Errorf("cloned annotation kind = %q, want tag", tag.Kind())
	}
	wantNested := []any{map[string]any{
		"type": "record",
		"id":   "original",
	}}
	if got := tag.Fields["nested"]; !reflect.DeepEqual(got, wantNested) {
		t.Errorf("cloned nested field = %#v after source mutation, want %#v", got, wantNested)
	}
}

func TestAnnotationsCloneIsolation(t *testing.T) {
	source := newAnnotationCloneFixture()

	cloned := source.annotations.Clone()

	source.changeOriginal()
	checkOriginalAnnotationValues(t, cloned)
}

func TestCloneMessageAnnotationIsolation(t *testing.T) {
	source := newAnnotationCloneFixture()
	text := &TextBlock{Text: "hello", Annotations: source.annotations}
	message := &Assistant{Content: Content{text}}

	cloned := CloneMessage(message)

	clonedText := textBlockAt(t, cloned.GetContent(), 0)
	source.changeOriginal()
	checkOriginalAnnotationValues(t, clonedText.Annotations)
}

func TestCloneAssistantChunkAnnotationIsolation(t *testing.T) {
	source := newAnnotationCloneFixture()
	patch := &TextAnnotationChunk{
		BlockIndex:  2,
		Annotations: source.annotations,
	}
	chunk := AssistantChunk{Content: Content{patch}}

	cloned := CloneAssistantChunk(chunk)

	clonedPatch := onlyAnnotationPatch(t, cloned)
	if clonedPatch.BlockIndex != 2 {
		t.Errorf("cloned target block = %d, want 2", clonedPatch.BlockIndex)
	}
	source.changeOriginal()
	checkOriginalAnnotationValues(t, clonedPatch.Annotations)
}

func onlyAnnotationPatch(t *testing.T, chunk AssistantChunk) *TextAnnotationChunk {
	t.Helper()
	if len(chunk.Content) != 1 {
		t.Fatalf("chunk contains %d blocks, want 1 annotation patch", len(chunk.Content))
	}
	patch, ok := chunk.Content[0].(*TextAnnotationChunk)
	if !ok || patch == nil {
		t.Fatalf("chunk contains %T, want a non-nil *TextAnnotationChunk", chunk.Content[0])
	}
	return patch
}

func TestTextAnnotationChunkJSONRoundTrip(t *testing.T) {
	citation := &Citation{
		URL:  "source",
		Span: &CitationSpan{StartByte: 2, EndByte: 6},
	}
	patch := &TextAnnotationChunk{
		BlockIndex:  1,
		Annotations: Annotations{citation},
	}
	terminal := AssistantChunk{Done: true, Content: Content{patch}}

	encoded, err := json.Marshal(terminal)
	if err != nil {
		t.Fatalf("encode terminal chunk: %v", err)
	}
	if !bytes.Contains(encoded, []byte(`"kind":"text_annotation_chunk"`)) {
		t.Fatalf("missing text_annotation_chunk discriminator: %s", encoded)
	}
	var restored AssistantChunk
	if err := json.Unmarshal(encoded, &restored); err != nil {
		t.Fatalf("decode terminal chunk: %v", err)
	}

	if !restored.Done {
		t.Error("decoded terminal chunk is not marked done")
	}
	decodedPatch := onlyAnnotationPatch(t, restored)
	if decodedPatch.Kind() != "text_annotation_chunk" {
		t.Errorf("decoded block kind = %q, want text_annotation_chunk", decodedPatch.Kind())
	}
	if decodedPatch.BlockIndex != patch.BlockIndex {
		t.Errorf("decoded target block = %d, want %d", decodedPatch.BlockIndex, patch.BlockIndex)
	}
	if !reflect.DeepEqual(decodedPatch.Annotations, patch.Annotations) {
		t.Errorf("decoded annotations differ from the original citation: %s", encoded)
	}
}

func TestAnnotationRejectsMissingType(t *testing.T) {
	for _, data := range []string{`[{}]`, `[null]`, `[{"type":7}]`} {
		var annotations Annotations
		if err := json.Unmarshal([]byte(data), &annotations); err == nil {
			t.Errorf("accepted %s", data)
		}
	}
}
