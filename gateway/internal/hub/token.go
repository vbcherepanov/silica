package hub

import (
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/security"
)

const (
	// TokenFileName is the hub token file in the state directory.
	TokenFileName = "hub-token.json"
	tokenVersion  = 1
	maxTokenLen   = 512
)

// Sources of the hub token.
const (
	TokenSourceFile = "file"
	TokenSourceEnv  = "env"
	TokenSourceNone = "none"
)

var tokenChars = regexp.MustCompile(`^[\x21-\x7e]+$`)

// TokenStatus says whether a token is configured, never what it is.
type TokenStatus struct {
	Configured bool `json:"configured"`
	// Source is file (set through the admin API), env (SILICA_HUB_TOKEN) or none. A stored token wins over the environment.
	Source string `json:"source"`
}

type tokenFile struct {
	Version int    `json:"version"`
	Token   string `json:"token"`
}

// TokenStore keeps the hub access token: in <state dir>/hub-token.json (mode 0600), else from the environment.
type TokenStore struct {
	path   string
	envTok string
	log    *slog.Logger
	now    func() time.Time

	mu       sync.RWMutex
	stored   string
	onChange func()
}

// OpenTokenStore loads the token file at path ("" keeps the token in memory only). envToken is the
// value of the token environment variable, used while no token is stored. onChange runs after every
// change (it may be nil).
func OpenTokenStore(path, envToken string, log *slog.Logger, onChange func()) *TokenStore {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	s := &TokenStore{path: path, envTok: strings.TrimSpace(envToken), log: log, now: time.Now, onChange: onChange}
	if path == "" {
		return s
	}
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return s
	}
	if err == nil {
		var tf tokenFile
		if err = decodeStrict(raw, &tf); err == nil && (tf.Version != tokenVersion || !validToken(tf.Token)) {
			err = errors.New("unsupported version or malformed token")
		}
		if err == nil {
			s.stored = tf.Token
			if tightened, terr := security.EnsurePrivateFile(path); terr != nil {
				log.Warn("hub token file permissions could not be restricted", slog.String("file", path), slog.String("error", terr.Error()))
			} else if tightened {
				log.Warn("hub token file was readable by others, access removed", slog.String("file", path))
			}
			return s
		}
	}
	setAside(path, errors.New(Scrub(err.Error(), "")), s.now(), log)
	return s
}

func validToken(t string) bool { return len(t) <= maxTokenLen && tokenChars.MatchString(t) }

// Token returns the token to send to the hub, "" when there is none.
func (s *TokenStore) Token() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.stored != "" {
		return s.stored
	}
	return s.envTok
}

// Status reports whether and from where a token is configured.
func (s *TokenStore) Status() TokenStatus {
	s.mu.RLock()
	defer s.mu.RUnlock()
	switch {
	case s.stored != "":
		return TokenStatus{Configured: true, Source: TokenSourceFile}
	case s.envTok != "":
		return TokenStatus{Configured: true, Source: TokenSourceEnv}
	}
	return TokenStatus{Source: TokenSourceNone}
}

// Set stores a token. The text of the token never appears in the returned error.
func (s *TokenStore) Set(token string) (TokenStatus, error) {
	token = strings.TrimSpace(token)
	if !validToken(token) {
		return TokenStatus{}, fmt.Errorf("%w: expected 1 to %d printable characters without spaces", ErrInvalidToken, maxTokenLen)
	}
	if err := s.persist(token); err != nil {
		return TokenStatus{}, err
	}
	s.mu.Lock()
	s.stored = token
	s.mu.Unlock()
	s.changed()
	return s.Status(), nil
}

// Delete removes the stored token; a token from the environment stays in effect.
func (s *TokenStore) Delete() (TokenStatus, error) {
	if s.path != "" {
		if err := os.Remove(s.path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return TokenStatus{}, fmt.Errorf("remove hub token file: %w", err)
		}
	}
	s.mu.Lock()
	s.stored = ""
	s.mu.Unlock()
	s.changed()
	return s.Status(), nil
}

func (s *TokenStore) persist(token string) error {
	if s.path == "" {
		return nil
	}
	raw, err := marshalJSON(tokenFile{Version: tokenVersion, Token: token})
	if err != nil {
		return err
	}
	return writeFileAtomic(s.path, raw)
}

func (s *TokenStore) changed() {
	if s.onChange != nil {
		s.onChange()
	}
}
