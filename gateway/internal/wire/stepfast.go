package wire

import (
	"bytes"
	"unicode/utf16"
	"unicode/utf8"
)

const (
	// maxFastDigits bounds the digits of a token count the fast step decoder accepts, so the value cannot overflow.
	maxFastDigits = 9
	hexBase       = 16
	hexByteBits   = 4
	// unicodeEscapeLen is the length of the XXXX of a \uXXXX escape.
	unicodeEscapeLen = 4
	// stringScratch is the room reserved for a string that holds escapes.
	stringScratch = 32
)

// decodeStepFast decodes the step frames the engine writes for ordinary streaming: every delta carries only
// id, c, t and n. It is a single pass over the bytes without reflection. ok is false for any frame it does not
// fully understand (other keys, odd whitespace, unusual escapes); the caller then uses encoding/json, which gives
// the same result for the frames this function accepts.
func decodeStepFast(payload []byte) (step Step, ok bool) {
	p := stepParser{b: payload}
	if !p.lit(`{`) || !p.lit(`"ev"`) || !p.lit(`:`) || !p.lit(`"step"`) || !p.lit(`,`) ||
		!p.lit(`"d"`) || !p.lit(`:`) || !p.lit(`[`) {
		return Step{}, false
	}
	step.Deltas = []Delta{}
	if !p.lit(`]`) {
		for {
			d, ok := p.delta()
			if !ok {
				return Step{}, false
			}
			step.Deltas = append(step.Deltas, d)
			if p.lit(`,`) {
				continue
			}
			if p.lit(`]`) {
				break
			}
			return Step{}, false
		}
	}
	if !p.lit(`}`) {
		return Step{}, false
	}
	p.skipSpaces()
	return step, p.i == len(p.b)
}

type stepParser struct {
	b []byte
	i int
}

func (p *stepParser) skipSpaces() {
	for p.i < len(p.b) && p.b[p.i] == ' ' {
		p.i++
	}
}

// lit consumes lit after optional spaces.
func (p *stepParser) lit(lit string) bool {
	p.skipSpaces()
	if !bytes.HasPrefix(p.b[p.i:], []byte(lit)) {
		return false
	}
	p.i += len(lit)
	return true
}

func (p *stepParser) delta() (Delta, bool) {
	var d Delta
	if !p.lit(`{`) {
		return d, false
	}
	if p.lit(`}`) {
		return d, true
	}
	for {
		key, ok := p.key()
		if !ok || !p.lit(`:`) {
			return d, false
		}
		switch key {
		case "id":
			d.ID, ok = p.str()
		case "c":
			d.Channel, ok = p.channel()
		case "t":
			d.Text, ok = p.str()
		case "n":
			d.Tokens, ok = p.count()
		default:
			return d, false
		}
		if !ok {
			return d, false
		}
		if p.lit(`,`) {
			continue
		}
		return d, p.lit(`}`)
	}
}

// channel reads the channel name, which is one of two constants and so needs no new string.
func (p *stepParser) channel() (string, bool) {
	for _, name := range [...]string{ChannelContent, ChannelReasoning} {
		if q := (stepParser{b: p.b, i: p.i}); q.lit(`"` + name + `"`) {
			p.i = q.i
			return name, true
		}
	}
	return p.str()
}

// key reads an object key that has no escapes.
func (p *stepParser) key() (string, bool) {
	p.skipSpaces()
	if p.i >= len(p.b) || p.b[p.i] != '"' {
		return "", false
	}
	rest := p.b[p.i+1:]
	end := bytes.IndexByte(rest, '"')
	if end < 0 || bytes.IndexByte(rest[:end], '\\') >= 0 {
		return "", false
	}
	p.i += end + 2
	return string(rest[:end]), true
}

// count reads a non-negative integer without sign, fraction or exponent.
func (p *stepParser) count() (int, bool) {
	p.skipSpaces()
	start := p.i
	n := 0
	for p.i < len(p.b) && p.b[p.i] >= '0' && p.b[p.i] <= '9' {
		n = n*10 + int(p.b[p.i]-'0')
		p.i++
	}
	digits := p.i - start
	if digits == 0 || digits > maxFastDigits || (digits > 1 && p.b[start] == '0') {
		return 0, false
	}
	return n, true
}

// str reads a JSON string. Text with a lone surrogate, bad UTF-8 or an unknown escape is left to encoding/json.
func (p *stepParser) str() (string, bool) {
	p.skipSpaces()
	if p.i >= len(p.b) || p.b[p.i] != '"' {
		return "", false
	}
	start := p.i + 1
	end := start
	for end < len(p.b) && p.b[end] != '"' && p.b[end] != '\\' && p.b[end] >= ' ' {
		end++
	}
	if end >= len(p.b) {
		return "", false
	}
	if p.b[end] == '"' {
		if !utf8.Valid(p.b[start:end]) {
			return "", false
		}
		p.i = end + 1
		return string(p.b[start:end]), true
	}
	return p.escaped(start, end)
}

// escaped finishes a string whose first escape is at b[at]; the plain text before it starts at start.
func (p *stepParser) escaped(start, at int) (string, bool) {
	if !utf8.Valid(p.b[start:at]) {
		return "", false
	}
	buf := append(make([]byte, 0, at-start+stringScratch), p.b[start:at]...)
	i := at
	for i < len(p.b) {
		c := p.b[i]
		switch {
		case c == '"':
			p.i = i + 1
			return string(buf), true
		case c < ' ':
			return "", false
		case c != '\\':
			run := i
			for i < len(p.b) && p.b[i] != '"' && p.b[i] != '\\' && p.b[i] >= ' ' {
				i++
			}
			if !utf8.Valid(p.b[run:i]) {
				return "", false
			}
			buf = append(buf, p.b[run:i]...)
		default:
			var ok bool
			if buf, i, ok = p.appendEscape(buf, i); !ok {
				return "", false
			}
		}
	}
	return "", false
}

// appendEscape decodes the escape that starts at b[i] (the backslash) and returns the index after it.
func (p *stepParser) appendEscape(buf []byte, i int) (out []byte, next int, ok bool) {
	if i+1 >= len(p.b) {
		return buf, i, false
	}
	switch p.b[i+1] {
	case '"', '\\', '/':
		return append(buf, p.b[i+1]), i + 2, true
	case 'b':
		return append(buf, '\b'), i + 2, true
	case 'f':
		return append(buf, '\f'), i + 2, true
	case 'n':
		return append(buf, '\n'), i + 2, true
	case 'r':
		return append(buf, '\r'), i + 2, true
	case 't':
		return append(buf, '\t'), i + 2, true
	case 'u':
		r, valid := p.hex4(i + 2)
		if !valid {
			return buf, i, false
		}
		end := i + 2 + unicodeEscapeLen
		if utf16.IsSurrogate(r) {
			if !p.surrogatePairFollows(end) {
				return buf, i, false
			}
			low, _ := p.hex4(end + 2)
			if r = utf16.DecodeRune(r, low); r == utf8.RuneError {
				return buf, i, false
			}
			end += 2 + unicodeEscapeLen
		}
		return utf8.AppendRune(buf, r), end, true
	}
	return buf, i, false
}

func (p *stepParser) surrogatePairFollows(at int) bool {
	if at+2+unicodeEscapeLen > len(p.b) || p.b[at] != '\\' || p.b[at+1] != 'u' {
		return false
	}
	low, ok := p.hex4(at + 2)
	return ok && utf16.IsSurrogate(low)
}

func (p *stepParser) hex4(at int) (rune, bool) {
	if at+unicodeEscapeLen > len(p.b) {
		return 0, false
	}
	var r rune
	for _, c := range p.b[at : at+unicodeEscapeLen] {
		var v byte
		switch {
		case c >= '0' && c <= '9':
			v = c - '0'
		case c >= 'a' && c <= 'f':
			v = c - 'a' + 10
		case c >= 'A' && c <= 'F':
			v = c - 'A' + 10
		default:
			return 0, false
		}
		r = r<<hexByteBits | rune(v)
	}
	return r, true
}
