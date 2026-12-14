package tokens

import (
	"errors"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

type counters struct {
	mu         sync.Mutex
	requests   map[string]int
	rejections map[string]int
}

func newCounters() *counters {
	return &counters{requests: map[string]int{}, rejections: map[string]int{}}
}

func (c *counters) TokenRequest(id string) {
	c.mu.Lock()
	c.requests[id]++
	c.mu.Unlock()
}

func (c *counters) TokenRejection(r string) {
	c.mu.Lock()
	c.rejections[r]++
	c.mu.Unlock()
}

func newStore(t *testing.T) (*Store, *clock, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "state", FileName)
	s := OpenStore(path, nil)
	clk := &clock{t: time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)}
	s.now = clk.now
	s.lastPersist = clk.now()
	return s, clk, path
}

var peer = netip.MustParseAddr("192.168.1.20")

func rejection(t *testing.T, err error) *Rejection {
	t.Helper()
	var rj *Rejection
	if !errors.As(err, &rj) {
		t.Fatalf("not a rejection: %v", err)
	}
	return rj
}

func TestGeneratedTokensAreWellFormedUniqueAndChecksummed(t *testing.T) {
	seen := map[string]bool{}
	for range 200 {
		tok, err := Generate()
		if err != nil {
			t.Fatal(err)
		}
		if len(tok) != Length || Length != 59 || !strings.HasPrefix(tok, Prefix) || !WellFormed(tok) || seen[tok] {
			t.Fatalf("bad token %q", tok)
		}
		seen[tok] = true
	}
}

func TestTyposAreRejectedByTheChecksum(t *testing.T) {
	tok, err := Generate()
	if err != nil {
		t.Fatal(err)
	}
	for i := len(Prefix); i < len(tok); i++ {
		b := []byte(tok)
		if b[i] == 'A' {
			b[i] = 'B'
		} else {
			b[i] = 'A'
		}
		if WellFormed(string(b)) {
			t.Fatalf("a changed character at %d was accepted", i)
		}
	}
	for _, bad := range []string{"", tok[:len(tok)-1], tok + "0", "sk-other-" + tok[len(Prefix):], strings.Replace(tok, tok[len(Prefix)+1:len(Prefix)+2], "-", 1)} {
		if WellFormed(bad) {
			t.Errorf("%q accepted", bad)
		}
	}
}

func TestSpecValidationNamesEveryField(t *testing.T) {
	err := Spec{Label: "", Models: []string{"nope"}, ExpiresIn: "soon", RatePerMin: -1, MaxParallel: -2, CIDRs: []string{"x"}}.
		Validate(func(string) bool { return false })
	var ve *ValidationError
	if !errors.As(err, &ve) {
		t.Fatalf("%v", err)
	}
	got := map[string]bool{}
	for _, f := range ve.Fields {
		got[f.Path] = true
	}
	for _, p := range []string{"label", "models[0]", "expires_in", "rate_per_min", "max_parallel", "cidrs[0]"} {
		if !got[p] {
			t.Errorf("missing field error for %s: %v", p, ve.Fields)
		}
	}
	if err := (Spec{Label: "ok", ExpiresIn: "90d", CIDRs: []string{"10.0.0.0/8", "::1"}}).Validate(nil); err != nil {
		t.Fatal(err)
	}
	for in, want := range map[string]time.Duration{"90d": 90 * 24 * time.Hour, "12h": 12 * time.Hour} {
		if d, err := ParseDuration(in); err != nil || d != want {
			t.Errorf("%s: %v %v", in, d, err)
		}
	}
}

func TestTokenLifecycleCreateUseExpireRevoke(t *testing.T) {
	s, clk, path := newStore(t)
	obs := newCounters()
	a := NewAuth(Options{Store: s, Observer: obs, Now: clk.now})
	if !a.Open() {
		t.Fatal("no tokens at all must be open")
	}
	secret, info, err := s.Create(Spec{Label: "laptop", ExpiresIn: "1h", Models: []string{"m1"}})
	if err != nil {
		t.Fatal(err)
	}
	if a.Open() {
		t.Fatal("a token exists, the gateway must not be open")
	}
	if info.State != StateActive || info.Source != SourceManaged || !strings.HasPrefix(info.ID, "tk_") {
		t.Fatalf("%+v", info)
	}
	g, err := a.Authenticate(secret, peer)
	if err != nil || g.ID != info.ID || g.Label != "laptop" {
		t.Fatalf("%v %v", g, err)
	}
	g.Release()
	if obs.requests[info.ID] != 1 {
		t.Fatalf("requests: %v", obs.requests)
	}
	clk.advance(2 * time.Hour)
	if _, err := a.Authenticate(secret, peer); rejection(t, err).Reason != ReasonExpired {
		t.Fatalf("%v", err)
	}
	if got, _ := s.Get(info.ID); got.State != StateExpired {
		t.Fatalf("%+v", got)
	}
	secret2, info2, err := s.Create(Spec{Label: "second"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Revoke(info2.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Authenticate(secret2, peer); rejection(t, err).Reason != ReasonRevoked {
		t.Fatalf("%v", err)
	}
	if again, err := s.Revoke(info2.ID); err != nil || !again.Revoked {
		t.Fatalf("revoking twice: %+v %v", again, err)
	}
	if _, err := s.Revoke("tk_missing"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("%v", err)
	}
	if a.Open() || a.Usable() != 0 {
		t.Fatalf("all tokens are expired or revoked: open=%v usable=%d", a.Open(), a.Usable())
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), secret) || strings.Contains(string(raw), secret2) {
		t.Fatal("the file contains a secret")
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("file mode: %v %v", fi, err)
	}
}

func TestRejectionsOfMalformedUnknownAndMissingTokens(t *testing.T) {
	s, clk, _ := newStore(t)
	obs := newCounters()
	a := NewAuth(Options{Store: s, Observer: obs, Now: clk.now, Keys: []string{"sk-config"}, Labels: map[string]string{"sk-config": "ide"}})
	other, err := Generate()
	if err != nil {
		t.Fatal(err)
	}
	typo := []byte(other)
	typo[len(typo)-1] ^= 1
	for bearer, want := range map[string]Reason{"": ReasonMissing, "sk-nope": ReasonUnknown, other: ReasonUnknown, string(typo): ReasonMalformed, Prefix + "short": ReasonMalformed} {
		if _, err := a.Authenticate(bearer, peer); rejection(t, err).Reason != want {
			t.Errorf("%q: %v, want %s", bearer, err, want)
		}
	}
	g, err := a.Authenticate("sk-config", peer)
	if err != nil || g.Label != "ide" || !strings.HasPrefix(g.ID, "cfg-") || len(g.ID) != 12 {
		t.Fatalf("%v %v", g, err)
	}
	if obs.rejections["malformed"] != 2 || obs.rejections["unknown"] != 2 || obs.rejections["missing"] != 1 || obs.requests[g.ID] != 1 {
		t.Fatalf("%v %v", obs.rejections, obs.requests)
	}
	if list := a.ConfigTokens(); len(list) != 1 || list[0].Label != "ide" || list[0].Source != "config" {
		t.Fatalf("%+v", list)
	}
}

func TestRotationOverlap(t *testing.T) {
	s, clk, _ := newStore(t)
	a := NewAuth(Options{Store: s, Now: clk.now})
	old, info, err := s.Create(Spec{Label: "x", ExpiresIn: "30m"})
	if err != nil {
		t.Fatal(err)
	}
	fresh, rotated, err := s.Rotate(info.ID, 10*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	if fresh == old || rotated.PreviousValidUntil == nil {
		t.Fatalf("%+v", rotated)
	}
	for _, tok := range []string{old, fresh} {
		if g, err := a.Authenticate(tok, peer); err != nil || g.ID != info.ID {
			t.Fatalf("during the overlap: %v", err)
		}
	}
	clk.advance(11 * time.Minute)
	if _, err := a.Authenticate(old, peer); rejection(t, err).Reason != ReasonUnknown {
		t.Fatalf("old secret after the overlap: %v", err)
	}
	if _, err := a.Authenticate(fresh, peer); err != nil {
		t.Fatal(err)
	}
	fresh2, _, err := s.Rotate(info.ID, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Authenticate(fresh, peer); err == nil {
		t.Fatal("overlap 0 must cut the old secret at once")
	}
	if _, err := a.Authenticate(fresh2, peer); err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Rotate(info.ID, 25*time.Hour); !errors.Is(err, ErrOverlap) {
		t.Fatalf("%v", err)
	}
	if _, _, err := s.Rotate("tk_missing", 0); !errors.Is(err, ErrNotFound) {
		t.Fatalf("%v", err)
	}
	if _, err := s.Revoke(info.ID); err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Rotate(info.ID, 0); !errors.Is(err, ErrRevoked) {
		t.Fatalf("%v", err)
	}
}

func TestOverlapNeverOutlivesTheTokenExpiry(t *testing.T) {
	s, clk, _ := newStore(t)
	_, info, err := s.Create(Spec{Label: "x", ExpiresIn: "5m"})
	if err != nil {
		t.Fatal(err)
	}
	_, rotated, err := s.Rotate(info.ID, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	if !rotated.PreviousValidUntil.Equal(*rotated.ExpiresAt) || rotated.ExpiresAt.Before(clk.now()) {
		t.Fatalf("%+v", rotated)
	}
}

func TestEnforcementCIDRModelsRateAndParallel(t *testing.T) {
	s, clk, _ := newStore(t)
	obs := newCounters()
	a := NewAuth(Options{Store: s, Observer: obs, Now: clk.now})

	cidr, _, err := s.Create(Spec{Label: "lan", CIDRs: []string{"192.168.1.0/24"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Authenticate(cidr, peer); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Authenticate(cidr, netip.MustParseAddr("10.0.0.5")); rejection(t, err).Reason != ReasonCIDR {
		t.Fatalf("%v", err)
	}

	rate, _, err := s.Create(Spec{Label: "rate", RatePerMin: 2})
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := a.Authenticate(rate, peer); err != nil {
			t.Fatal(err)
		}
	}
	rj := rejection(t, func() error { _, err := a.Authenticate(rate, peer); return err }())
	if rj.Reason != ReasonRateLimit || rj.RetryAfter < 25*time.Second || rj.RetryAfter > 31*time.Second {
		t.Fatalf("%+v", rj)
	}
	clk.advance(31 * time.Second)
	if _, err := a.Authenticate(rate, peer); err != nil {
		t.Fatalf("bucket must refill: %v", err)
	}

	par, _, err := s.Create(Spec{Label: "par", MaxParallel: 2})
	if err != nil {
		t.Fatal(err)
	}
	g1, err := a.Authenticate(par, peer)
	if err != nil {
		t.Fatal(err)
	}
	g2, err := a.Authenticate(par, peer)
	if err != nil {
		t.Fatal(err)
	}
	if rj := rejection(t, func() error { _, err := a.Authenticate(par, peer); return err }()); rj.Reason != ReasonMaxParallel || rj.RetryAfter != time.Second {
		t.Fatalf("%+v", rj)
	}
	g1.Release()
	g1.Release()
	g3, err := a.Authenticate(par, peer)
	if err != nil {
		t.Fatalf("a released slot must be reusable: %v", err)
	}
	if _, err := a.Authenticate(par, peer); err == nil {
		t.Fatal("double Release must not free two slots")
	}
	g2.Release()
	g3.Release()

	scoped, _, err := s.Create(Spec{Label: "scoped", Models: []string{"big", "small-alias"}})
	if err != nil {
		t.Fatal(err)
	}
	g, err := a.Authenticate(scoped, peer)
	if err != nil {
		t.Fatal(err)
	}
	canon := func(n string) string {
		if n == "small-alias" {
			return "small"
		}
		return n
	}
	for model, want := range map[string]bool{"big": true, "small": true, "other": false} {
		if got := g.Allows(model, canon); got != want {
			t.Errorf("Allows(%s) = %v", model, got)
		}
	}
	if g.RejectModel().Reason != ReasonModelNotAllowed || obs.rejections["model_not_allowed"] != 1 {
		t.Fatalf("%v", obs.rejections)
	}
	var anon *Grant
	if !anon.Allows("x", nil) || anon.Scoped() {
		t.Fatal("anonymous grants allow everything")
	}
}

func TestPersistenceAndLastUsedThrottle(t *testing.T) {
	s, clk, path := newStore(t)
	a := NewAuth(Options{Store: s, Now: clk.now})
	secret, info, err := s.Create(Spec{Label: "p", Models: []string{"m"}, RatePerMin: 5, CIDRs: []string{"10.0.0.0/8"}})
	if err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Authenticate(secret, netip.MustParseAddr("10.1.1.1")); err != nil {
		t.Fatal(err)
	}
	if after, _ := os.ReadFile(path); string(after) != string(before) {
		t.Fatal("last-used must not be written on every request")
	}
	clk.advance(2 * time.Minute)
	if _, err := a.Authenticate(secret, netip.MustParseAddr("10.1.1.1")); err != nil {
		t.Fatal(err)
	}
	if after, _ := os.ReadFile(path); string(after) == string(before) {
		t.Fatal("last-used was not written after a minute")
	}
	reopened := OpenStore(path, nil)
	list := reopened.List()
	if len(list) != 1 || list[0].ID != info.ID || list[0].LastUsedAt == nil || list[0].RatePerMin != 5 || list[0].Models[0] != "m" {
		t.Fatalf("%+v", list)
	}
	if _, err := NewAuth(Options{Store: reopened}).Authenticate(secret, netip.MustParseAddr("10.1.1.1")); err != nil {
		t.Fatalf("a restored token must authenticate: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCorruptFileIsSetAside(t *testing.T) {
	for name, content := range map[string]string{
		"garbage":        "{not json",
		"unknown field":  `{"version":1,"tokens":[],"extra":1}`,
		"wrong version":  `{"version":9,"tokens":[]}`,
		"bad hash":       `{"version":1,"tokens":[{"id":"a","label":"x","secret_sha256":"zz"}]}`,
		"duplicate id":   `{"version":1,"tokens":[{"id":"a","label":"x","secret_sha256":"` + strings.Repeat("0", 64) + `"},{"id":"a","label":"y","secret_sha256":"` + strings.Repeat("1", 64) + `"}]}`,
		"duplicate hash": `{"version":1,"tokens":[{"id":"a","label":"x","secret_sha256":"` + strings.Repeat("0", 64) + `"},{"id":"b","label":"y","secret_sha256":"` + strings.Repeat("0", 64) + `"}]}`,
		"trailing":       `{"version":1,"tokens":[]} {}`,
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, FileName)
			if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
			s := OpenStore(path, nil)
			if total, _ := s.Counts(); total != 0 {
				t.Fatalf("%d tokens from a corrupt file", total)
			}
			matches, _ := filepath.Glob(path + ".corrupt-*")
			if len(matches) != 1 {
				t.Fatalf("file not set aside: %v", matches)
			}
			if _, _, err := s.Create(Spec{Label: "fresh"}); err != nil {
				t.Fatalf("store must be usable after a corrupt file: %v", err)
			}
		})
	}
}

func TestFailedWriteKeepsTheOldSet(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "file")
	if err := os.WriteFile(blocker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	s := OpenStore(filepath.Join(blocker, "sub", FileName), nil)
	if _, _, err := s.Create(Spec{Label: "x"}); err == nil {
		t.Fatal("create succeeded although nothing could be written")
	}
	if total, _ := s.Counts(); total != 0 {
		t.Fatalf("%d tokens kept after a failed write", total)
	}
}

func TestTokenLimit(t *testing.T) {
	s := OpenStore("", nil)
	for i := range MaxTokens {
		if _, _, err := s.Create(Spec{Label: "t"}); err != nil {
			t.Fatalf("token %d: %v", i, err)
		}
	}
	if _, _, err := s.Create(Spec{Label: "one too many"}); !errors.Is(err, ErrTooMany) {
		t.Fatalf("%v", err)
	}
}

func TestConcurrentUseIsRaceFree(t *testing.T) {
	s := OpenStore(filepath.Join(t.TempDir(), FileName), nil)
	a := NewAuth(Options{Store: s, Keys: []string{"sk-cfg"}})
	secret, info, err := s.Create(Spec{Label: "c", MaxParallel: 4, RatePerMin: 100000})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	var inFlight, peak atomic.Int32
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 200 {
				g, err := a.Authenticate(secret, peer)
				if err != nil {
					continue
				}
				n := inFlight.Add(1)
				for {
					p := peak.Load()
					if n <= p || peak.CompareAndSwap(p, n) {
						break
					}
				}
				inFlight.Add(-1)
				g.Release()
				_, _ = a.Authenticate("sk-cfg", peer)
			}
		}()
	}
	wg.Add(2)
	go func() {
		defer wg.Done()
		for range 20 {
			_, _, _ = s.Create(Spec{Label: "n"})
			_ = s.List()
		}
	}()
	go func() {
		defer wg.Done()
		for range 20 {
			_, _, _ = s.Rotate(info.ID, time.Minute)
		}
	}()
	wg.Wait()
	if peak.Load() > 4 {
		t.Fatalf("max_parallel exceeded: %d", peak.Load())
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestParseDurationRejectsDayCountsThatOverflow(t *testing.T) {
	for _, in := range []string{"213504d", "106752d", "9999999999d", "36501d"} {
		if d, err := ParseDuration(in); err == nil {
			t.Errorf("%s accepted as %v", in, d)
		}
	}
	if d, err := ParseDuration("36500d"); err != nil || d != 36500*24*time.Hour {
		t.Fatalf("%v %v", d, err)
	}
	spec := Spec{Label: "x", ExpiresIn: "213504d"}
	var ve *ValidationError
	if err := spec.Validate(nil); !errors.As(err, &ve) || ve.Fields[0].Path != "expires_in" {
		t.Fatalf("a wrapped duration must not become a token that expires in minutes: %v", err)
	}
}

func TestParallelRefusalDoesNotSpendTheRateBudget(t *testing.T) {
	s, clk, _ := newStore(t)
	a := NewAuth(Options{Store: s, Observer: newCounters(), Now: clk.now})
	secret, _, err := s.Create(Spec{Label: "both", RatePerMin: 2, MaxParallel: 1})
	if err != nil {
		t.Fatal(err)
	}
	g1, err := a.Authenticate(secret, peer)
	if err != nil {
		t.Fatal(err)
	}
	for range 5 {
		if rj := rejection(t, func() error { _, err := a.Authenticate(secret, peer); return err }()); rj.Reason != ReasonMaxParallel {
			t.Fatalf("%+v", rj)
		}
	}
	g1.Release()
	g2, err := a.Authenticate(secret, peer)
	if err != nil {
		t.Fatalf("refused requests spent the rate budget: %v", err)
	}
	g2.Release()
	if rj := rejection(t, func() error { _, err := a.Authenticate(secret, peer); return err }()); rj.Reason != ReasonRateLimit {
		t.Fatalf("two admitted requests exhaust a budget of two: %+v", rj)
	}
}
