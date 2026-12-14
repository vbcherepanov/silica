package hub

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestTokenStoreSetStatusDelete(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, TokenFileName)
	var changes atomic.Int32
	s := OpenTokenStore(path, "", nil, func() { changes.Add(1) })
	if st := s.Status(); st.Configured || st.Source != TokenSourceNone || s.Token() != "" {
		t.Fatalf("fresh store %+v", st)
	}
	st, err := s.Set("  hf_abcdefghijklmnop \n")
	if err != nil || !st.Configured || st.Source != TokenSourceFile || s.Token() != "hf_abcdefghijklmnop" {
		t.Fatalf("set: %+v %v", st, err)
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("token file %v %v", info, err)
	}
	reopened := OpenTokenStore(path, "", nil, nil)
	if reopened.Token() != "hf_abcdefghijklmnop" {
		t.Fatal("token not persisted")
	}
	if st, err = s.Delete(); err != nil || st.Configured {
		t.Fatalf("delete: %+v %v", st, err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("file left behind: %v", err)
	}
	if _, err := s.Delete(); err != nil {
		t.Fatalf("delete is idempotent: %v", err)
	}
	if changes.Load() != 3 {
		t.Fatalf("change callbacks %d", changes.Load())
	}
}

func TestTokenStoreEnvFallbackAndPrecedence(t *testing.T) {
	s := OpenTokenStore("", " hf_fromenvfromenv ", nil, nil)
	if st := s.Status(); !st.Configured || st.Source != TokenSourceEnv || s.Token() != "hf_fromenvfromenv" {
		t.Fatalf("env: %+v", st)
	}
	if _, err := s.Set("hf_storedstoredstored"); err != nil {
		t.Fatal(err)
	}
	if st := s.Status(); st.Source != TokenSourceFile || s.Token() != "hf_storedstoredstored" {
		t.Fatalf("stored token must win: %+v", st)
	}
	if st, _ := s.Delete(); st.Source != TokenSourceEnv {
		t.Fatalf("after delete: %+v", st)
	}
}

func TestTokenStoreRejectsBadTokensWithoutEchoingThem(t *testing.T) {
	s := OpenTokenStore(filepath.Join(t.TempDir(), TokenFileName), "", nil, nil)
	for _, bad := range []string{"", "   ", "has space inside", "tab\there", strings.Repeat("a", maxTokenLen+1), "café"} {
		_, err := s.Set(bad)
		if !errors.Is(err, ErrInvalidToken) {
			t.Errorf("%q: %v", bad, err)
			continue
		}
		if bad != "" && strings.Contains(err.Error(), strings.TrimSpace(bad)) && strings.TrimSpace(bad) != "" {
			t.Errorf("error echoes the token: %v", err)
		}
	}
	if s.Status().Configured {
		t.Fatal("a rejected token was stored")
	}
}

func TestTokenStoreTightensAndSetsAsideBadFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, TokenFileName)
	if err := os.WriteFile(path, []byte(`{"version":1,"token":"hf_abcdefghijklmnop"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	s := OpenTokenStore(path, "", nil, nil)
	if s.Token() == "" {
		t.Fatal("token not loaded")
	}
	if info, _ := os.Stat(path); info.Mode().Perm()&0o077 != 0 {
		t.Fatalf("permissions not tightened: %v", info.Mode())
	}
	if err := os.WriteFile(path, []byte(`{"version":9,"token":"x y"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	s = OpenTokenStore(path, "", nil, nil)
	if s.Token() != "" {
		t.Fatal("bad token file was used")
	}
	if m, _ := filepath.Glob(path + ".corrupt-*"); len(m) != 1 {
		t.Fatalf("not set aside: %v", m)
	}
}

func TestTokenNeverReachesLogsOrErrors(t *testing.T) {
	e := newTestEnv(t)
	secret := "hf_neverlogthistoken0123456789"
	r := e.hub.smallRepo("acme/private", 100)
	r.gated, r.token = true, "hf_someotherrightone0000000"
	if _, err := e.token.Set(secret); err != nil {
		t.Fatal(err)
	}
	_, err := e.startErr("acme/private")
	if !errors.Is(err, ErrGated) {
		t.Fatalf("err = %v", err)
	}
	if strings.Contains(err.Error(), secret) || strings.Contains(e.logText(), secret) {
		t.Fatal("secret leaked")
	}
	if !strings.Contains(err.Error(), MaskedToken) {
		t.Fatalf("expected a masked token in %q", err)
	}
	raw, rerr := os.ReadFile(filepath.Join(e.state, DownloadsFileName))
	if rerr == nil && strings.Contains(string(raw), secret) {
		t.Fatal("token in the download state file")
	}
}
