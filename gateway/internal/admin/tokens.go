package admin

import (
	"errors"
	"net/http"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

const tokensPath = apiPrefix + "/tokens"

var errTokenReadOnly = errors.New("token comes from the config file and is read-only")

// TokenService is what the token routes need: the managed store, the config tokens and the known models.
type TokenService struct {
	Store *tokens.Store
	Auth  *tokens.Auth
	// KnownModel tells whether a model id or alias exists.
	KnownModel func(name string) bool
}

// TokenList is the answer of GET /admin/api/tokens.
type TokenList struct {
	Tokens       []tokens.Info       `json:"tokens"`
	ConfigTokens []tokens.ConfigInfo `json:"config_tokens"`
}

// TokenCreated is the answer of create and rotate: the only time the secret is shown.
type TokenCreated struct {
	Token string      `json:"token"`
	Info  tokens.Info `json:"info"`
}

// RotateRequest is the optional body of a rotation.
type RotateRequest struct {
	Overlap string `json:"overlap"`
}

func (h *Handlers) registerTokens(r *api.Router) {
	r.Handle("GET "+tokensPath, "admin_tokens", http.HandlerFunc(h.tokenList))
	r.Handle("POST "+tokensPath, "admin_token_create", http.HandlerFunc(h.tokenCreate))
	r.Handle("DELETE "+tokensPath+"/{id}", "admin_token_revoke", http.HandlerFunc(h.tokenRevoke))
	r.Handle("POST "+tokensPath+"/{id}/rotate", "admin_token_rotate", http.HandlerFunc(h.tokenRotate))
}

func (h *Handlers) tokenList(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, TokenList{Tokens: h.tok.Store.List(), ConfigTokens: h.tok.Auth.ConfigTokens()})
}

func (h *Handlers) tokenCreate(w http.ResponseWriter, r *http.Request) {
	spec, ok := decodeToken[tokens.Spec](w, r, false)
	if !ok {
		return
	}
	if err := spec.Validate(h.tok.KnownModel); err != nil {
		fail(w, err)
		return
	}
	secret, info, err := h.tok.Store.Create(spec)
	reply(w, http.StatusCreated, TokenCreated{Token: secret, Info: info}, err)
}

func (h *Handlers) tokenRevoke(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if h.isConfigToken(id) {
		fail(w, errTokenReadOnly)
		return
	}
	info, err := h.tok.Store.Revoke(id)
	reply(w, http.StatusOK, info, err)
}

func (h *Handlers) tokenRotate(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if h.isConfigToken(id) {
		fail(w, errTokenReadOnly)
		return
	}
	body, ok := decodeToken[RotateRequest](w, r, true)
	if !ok {
		return
	}
	var overlap time.Duration
	if body.Overlap != "" {
		d, err := tokens.ParseDuration(body.Overlap)
		if err != nil {
			fail(w, &tokens.ValidationError{Fields: []tokens.FieldError{{Path: "overlap", Message: err.Error()}}})
			return
		}
		overlap = d
	}
	secret, info, err := h.tok.Store.Rotate(id, overlap)
	reply(w, http.StatusOK, TokenCreated{Token: secret, Info: info}, err)
}

func (h *Handlers) isConfigToken(id string) bool {
	for _, c := range h.tok.Auth.ConfigTokens() {
		if c.ID == id {
			return true
		}
	}
	return false
}

// NetworkView is the answer of GET /admin/api/network.
type NetworkView struct {
	Listen   ListenView `json:"listen"`
	TLS      TLSView    `json:"tls"`
	Tokens   TokensView `json:"tokens"`
	BaseURLs []string   `json:"base_urls"`
}

// ListenView is the listen address.
type ListenView struct {
	Host     string `json:"host"`
	Port     int    `json:"port"`
	Loopback bool   `json:"loopback"`
	// AllowedHosts are the extra Host names in force (server.allowed_hosts and --allowed-hosts).
	AllowedHosts []string `json:"allowed_hosts"`
}

// TLSView describes the transport security.
type TLSView struct {
	Mode        string             `json:"mode"`
	MinVersion  string             `json:"min_version"`
	HSTS        bool               `json:"hsts"`
	CA          *security.CertInfo `json:"ca,omitempty"`
	Certificate *security.CertInfo `json:"certificate,omitempty"`
}

// TokensView counts the tokens.
type TokensView struct {
	Required bool `json:"required"`
	// HostsRequired is true when a request under a name other than the loopback ones needs a token: the
	// names of server.allowed_hosts and of the certificate always do, whether or not a token exists.
	HostsRequired bool `json:"hosts_required"`
	Usable        int  `json:"usable"`
}

func (h *Handlers) network(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.net())
}
