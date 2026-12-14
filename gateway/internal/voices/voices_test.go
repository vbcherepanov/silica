package voices

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func wav(seconds int) []byte {
	const rate = 8000
	data := make([]byte, seconds*rate*2)
	h := make([]byte, 44)
	copy(h, "RIFF")
	binary.LittleEndian.PutUint32(h[4:], uint32(36+len(data)))
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], 16)
	binary.LittleEndian.PutUint16(h[20:], 1)
	binary.LittleEndian.PutUint16(h[22:], 1)
	binary.LittleEndian.PutUint32(h[24:], rate)
	binary.LittleEndian.PutUint32(h[28:], rate*2)
	binary.LittleEndian.PutUint16(h[32:], 2)
	binary.LittleEndian.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], uint32(len(data)))
	return append(h, data...)
}

func open(t *testing.T, lim Limits) (*Store, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "voices")
	s, err := Open(dir, lim, nil)
	if err != nil {
		t.Fatal(err)
	}
	return s, dir
}

func TestCreateListResolveDelete(t *testing.T) {
	s, dir := open(t, Limits{})
	v, err := s.Create("tk_a", "alice", "narrator", wav(1), "words")
	if err != nil {
		t.Fatal(err)
	}
	if v.Format != "wav" || v.Seconds != 1 || v.ReferenceText != "words" || v.Owner != "tk_a" || !strings.HasPrefix(v.ID, "voice_") {
		t.Fatalf("%+v", v)
	}
	st, err := os.Stat(filepath.Join(dir, v.File))
	if err != nil || st.Mode().Perm() != 0o600 || strings.Contains(v.File, "narrator") {
		t.Fatalf("%v %v", st, err)
	}
	if _, ok := s.Resolve("tk_b", "narrator"); ok {
		t.Fatal("another token resolved a private voice")
	}
	if got, ok := s.Resolve("tk_a", v.ID); !ok || got.ID != v.ID {
		t.Fatal("owner cannot resolve by id")
	}
	shared, err := s.Create("", "", "narrator", wav(1), "")
	if err != nil {
		t.Fatalf("a shared voice may reuse a private name: %v", err)
	}
	if got, _ := s.Resolve("tk_a", "narrator"); got.ID != v.ID {
		t.Fatal("own voice must win over shared")
	}
	if got, _ := s.Resolve("tk_b", "narrator"); got.ID != shared.ID {
		t.Fatal("others get the shared voice")
	}
	if len(s.List("tk_b", false)) != 1 || len(s.List("tk_a", false)) != 2 || len(s.List("", true)) != 2 {
		t.Fatal("listing")
	}
	if err := s.Delete("tk_b", v.ID, false); !errors.Is(err, ErrNotFound) {
		t.Fatalf("%v", err)
	}
	if err := s.Delete("tk_a", shared.ID, false); !errors.Is(err, ErrNotFound) {
		t.Fatalf("a token deleted a shared voice: %v", err)
	}
	if err := s.Delete("tk_a", v.ID, false); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, v.File)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("sample left: %v", err)
	}
}

func TestPersistenceAndOrphanSweep(t *testing.T) {
	s, dir := open(t, Limits{})
	v, err := s.Create("tk_a", "a", "keep", wav(1), "")
	if err != nil {
		t.Fatal(err)
	}
	orphan := filepath.Join(dir, "v-"+strings.Repeat("0", 32)+".wav")
	if err := os.WriteFile(orphan, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	again, err := Open(dir, Limits{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := again.Resolve("tk_a", "keep"); !ok {
		t.Fatal("voice lost after reopen")
	}
	if _, err := os.Stat(orphan); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("orphan not swept")
	}
	if _, err := again.Read(v); err != nil {
		t.Fatal(err)
	}
}

func TestRejections(t *testing.T) {
	s, _ := open(t, Limits{MaxPerOwner: 2, MaxBytesPerOwner: int64(len(wav(1))*2 + 5), MaxSampleBytes: int64(len(wav(3))), MaxSampleSeconds: 2})
	cases := map[string]struct {
		name   string
		sample []byte
		ref    string
		want   error
	}{
		"empty name":   {"", wav(1), "", ErrBadName},
		"slash":        {"a/b", wav(1), "", ErrBadName},
		"dots":         {"..", wav(1), "", ErrBadName},
		"long name":    {strings.Repeat("n", 200), wav(1), "", ErrBadName},
		"control":      {"a\x00b", wav(1), "", ErrBadName},
		"not audio":    {"x", []byte("plain text, not audio at all"), "", ErrNotAudio},
		"empty sample": {"x", nil, "", ErrEmptySample},
		"too long":     {"x", wav(3), "", ErrSampleLong},
		"too big":      {"x", wav(4), "", ErrSampleBig},
		"ref too long": {"x", wav(1), strings.Repeat("r", 5000), ErrRefText},
	}
	for name, c := range cases {
		if _, err := s.Create("tk", "l", c.name, c.sample, c.ref); !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", name, err, c.want)
		}
	}
	for _, n := range []string{"one", "two"} {
		if _, err := s.Create("tk", "l", n, wav(1), ""); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Create("tk", "l", "one", wav(1), ""); !errors.Is(err, ErrExists) {
		t.Errorf("duplicate: %v", err)
	}
	if _, err := s.Create("tk", "l", "three", wav(1), ""); !errors.Is(err, ErrQuotaCount) {
		t.Errorf("count: %v", err)
	}
	if _, err := s.Create("other", "l", "big", wav(2), ""); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Create("other", "l", "bigger", wav(2), ""); !errors.Is(err, ErrQuotaBytes) {
		t.Errorf("bytes: %v", err)
	}
}
