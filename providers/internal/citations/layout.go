package citations

import (
	"strings"
	"unicode/utf8"

	"github.com/masterkeysrd/loom/message"
)

type blockKey struct {
	kind  message.BlockKind
	id    string
	index int
}

type Layout struct {
	blocks    int
	last      blockKey
	textBytes int
	audioMIME string
	byKey     map[blockKey]int
}

func (l *Layout) Observe(block message.Block) (blockIndex, byteOffset int) {
	key := blockKey{kind: block.Kind()}
	switch b := block.(type) {
	case *message.TextBlock:
		if l.last != key {
			l.appendBlock(key)
		}
		offset := l.textBytes
		l.textBytes += len(b.Text)
		return l.blocks - 1, offset

	case *message.TextAnnotationChunk:
		return b.BlockIndex, 0

	case *message.ThinkingBlock:
		key.id = b.ID
		if key.id == "" {
			if key == l.last {
				return l.blocks - 1, 0
			}
			return l.appendBlock(key), 0
		}

	case *message.ToolCallChunk:
		key.index = b.Index
	case *message.ServerToolCallChunk:
		key.index = b.Index
	case *message.ServerToolResult:
		if b.ToolCallID == "" {
			return l.appendBlock(key), 0
		}
		key.id = b.ToolCallID
	case *message.AudioBlock:
		if b.ID != "" {
			key.id = b.ID
		} else if key == l.last && b.URL == "" && message.IsStreamableAudioMIME(b.MIMEType) && strings.EqualFold(l.audioMIME, b.MIMEType) {
			return l.blocks - 1, 0
		} else {
			index := l.appendBlock(key)
			if b.URL == "" {
				l.audioMIME = b.MIMEType
			}
			return index, 0
		}
	default:
		return l.appendBlock(key), 0
	}

	if index, ok := l.byKey[key]; ok {
		return index, 0
	}
	if l.byKey == nil {
		l.byKey = make(map[blockKey]int)
	}
	index := l.appendBlock(key)
	l.byKey[key] = index
	return index, 0
}

func (l *Layout) appendBlock(key blockKey) int {
	l.blocks++
	l.last = key
	l.textBytes = 0
	l.audioMIME = ""
	return l.blocks - 1
}

type Unit uint8

const (
	Bytes Unit = iota
	Runes
	UTF16
)

type textRun struct {
	start       int
	end         int
	block       int
	blockOffset int
}

type Text struct {
	text strings.Builder
	runs []textRun
}

func (t *Text) String() string { return t.text.String() }

func (t *Text) FirstBlock() int {
	if len(t.runs) == 0 {
		return -1
	}
	return t.runs[0].block
}

func (t *Text) Append(fragment string, blockIndex, byteOffset int) {
	if fragment == "" {
		return
	}
	start := t.text.Len()
	t.text.WriteString(fragment)
	end := t.text.Len()

	if n := len(t.runs); n > 0 {
		last := &t.runs[n-1]
		nextOffset := last.blockOffset + last.end - last.start
		if last.block == blockIndex && nextOffset == byteOffset {
			last.end = end
			return
		}
	}
	t.runs = append(t.runs, textRun{
		start:       start,
		end:         end,
		block:       blockIndex,
		blockOffset: byteOffset,
	})
}

func (t *Text) Locate(start, end int64, unit Unit) (int, *message.CitationSpan) {
	if start < 0 || end <= start {
		return t.FirstBlock(), nil
	}
	text := t.String()
	from := byteIndex(text, start, unit)
	if from < 0 {
		return t.FirstBlock(), nil
	}
	length := byteIndex(text[from:], end-start, unit)
	for _, run := range t.runs {
		if from < run.start || from >= run.end {
			continue
		}
		if length < 0 || from+length > run.end || !utf8.ValidString(text[from:from+length]) {
			return run.block, nil
		}
		local := run.blockOffset + from - run.start
		return run.block, &message.CitationSpan{StartByte: local, EndByte: local + length}
	}
	return t.FirstBlock(), nil
}

func byteIndex(text string, offset int64, unit Unit) int {
	if offset < 0 || offset > int64(len(text)) {
		return -1
	}
	if unit == Bytes {
		if offset == int64(len(text)) || utf8.RuneStart(text[offset]) {
			return int(offset)
		}
		return -1
	}
	if unit != Runes && unit != UTF16 {
		return -1
	}
	for index, r := range text {
		if offset == 0 {
			return index
		}
		offset--
		if unit == UTF16 && r > 0xFFFF {
			offset--
		}
		if offset < 0 {
			return -1
		}
	}
	if offset == 0 {
		return len(text)
	}
	return -1
}
