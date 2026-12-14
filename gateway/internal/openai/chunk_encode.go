package openai

import (
	"strconv"
	"unicode/utf8"
)

const hexDigits = "0123456789abcdef"

// ChunkEncoder appends chat.completion.chunk documents that differ only in their delta. The part every
// chunk of a response shares is encoded once; the bytes equal what encoding/json writes for a ChatChunk.
type ChunkEncoder struct {
	head []byte
}

// NewChunkEncoder prepares the shared part of the chunks of one response.
func NewChunkEncoder(id string, created int64, model string) *ChunkEncoder {
	head := append(make([]byte, 0, len(id)+len(model)+chunkHeadOverhead), `{"id":`...)
	head = appendJSONString(head, id)
	head = append(head, `,"object":`...)
	head = appendJSONString(head, ObjectChatChunk)
	head = append(head, `,"created":`...)
	head = strconv.AppendInt(head, created, 10)
	head = append(head, `,"model":`...)
	head = appendJSONString(head, model)
	return &ChunkEncoder{head: head}
}

// chunkHeadOverhead is the room NewChunkEncoder reserves for the keys around the id and the model.
const chunkHeadOverhead = 96

// AppendText appends a chunk that carries one piece of text of the choice: content, or the reasoning
// fields when reasoning is set.
func (e *ChunkEncoder) AppendText(dst []byte, index int, reasoning bool, text string) []byte {
	dst = append(dst, e.head...)
	dst = append(dst, `,"choices":[{"index":`...)
	dst = strconv.AppendInt(dst, int64(index), 10)
	if reasoning {
		dst = append(dst, `,"delta":{"reasoning_content":`...)
		dst = appendJSONString(dst, text)
		dst = append(dst, `,"reasoning":`...)
		dst = appendJSONString(dst, text)
	} else {
		dst = append(dst, `,"delta":{"content":`...)
		dst = appendJSONString(dst, text)
	}
	return append(dst, `},"logprobs":null,"finish_reason":null}]}`...)
}

// appendJSONString appends s as a JSON string with the escaping of encoding/json: quotes, backslashes,
// control characters, the HTML characters <, > and &, U+2028 and U+2029; invalid UTF-8 becomes the replacement character.
func appendJSONString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if needsEscape(b) {
				dst = append(dst, s[start:i]...)
				dst = appendEscapedByte(dst, b)
				start = i + 1
			}
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			dst = append(dst, s[start:i]...)
			dst = utf8.AppendRune(dst, utf8.RuneError)
			start = i + size
		case r == '\u2028' || r == '\u2029':
			dst = append(dst, s[start:i]...)
			dst = append(dst, `\u202`...)
			dst = append(dst, hexDigits[r&0xF])
			start = i + size
		}
		i += size
	}
	dst = append(dst, s[start:]...)
	return append(dst, '"')
}

func needsEscape(b byte) bool {
	return b < ' ' || b == '"' || b == '\\' || b == '<' || b == '>' || b == '&'
}

func appendEscapedByte(dst []byte, b byte) []byte {
	switch b {
	case '"', '\\':
		return append(dst, '\\', b)
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	case '\b':
		return append(dst, '\\', 'b')
	case '\f':
		return append(dst, '\\', 'f')
	}
	return append(dst, '\\', 'u', '0', '0', hexDigits[b>>4], hexDigits[b&0xF])
}
