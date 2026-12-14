package security

import (
	"bytes"
	"errors"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// shortDir returns a temp dir whose path stays under the socket path limit.
func shortDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "sil")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			t.Error(err)
		}
	})
	return dir
}

func fixedUID(uid uint32) CredReader {
	return func(net.Conn) (uint32, error) { return uid, nil }
}

func dialAndRead(t *testing.T, path string) error {
	t.Helper()
	c, err := net.Dial("unix", path)
	if err != nil {
		return err
	}
	defer c.Close()
	if err := c.SetReadDeadline(time.Now().Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	_, err = c.Read(make([]byte, 1))
	return err
}

func TestAdminSocketPermissionsAndCleanup(t *testing.T) {
	path := filepath.Join(shortDir(t), "run", "admin.sock")
	ln, err := ListenAdminSocket(path, 501, fixedUID(501), nil)
	if err != nil {
		t.Fatal(err)
	}
	dirInfo, err := os.Stat(filepath.Dir(path))
	if err != nil || dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf("dir: %v %v", dirInfo, err)
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0o600 || info.Mode()&os.ModeSocket == 0 {
		t.Fatalf("socket: %v %v", info, err)
	}
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("socket must be removed on close: %v", err)
	}
}

func TestAdminSocketTightensAnOpenParentDirectory(t *testing.T) {
	dir := filepath.Join(shortDir(t), "open")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	var logs bytes.Buffer
	ln, err := ListenAdminSocket(filepath.Join(dir, "a.sock"), 1, fixedUID(1), slog.New(slog.NewJSONHandler(&logs, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	if info, _ := os.Stat(dir); info.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode %v", info.Mode())
	}
	if !strings.Contains(logs.String(), "restricted") {
		t.Fatalf("no warning: %s", logs.String())
	}
}

func TestAdminSocketRejectsOtherUsersAndKeepsAccepting(t *testing.T) {
	path := filepath.Join(shortDir(t), "a.sock")
	var logs bytes.Buffer
	uids := make(chan uint32, 2)
	uids <- 777
	uids <- 501
	creds := func(net.Conn) (uint32, error) { return <-uids, nil }
	ln, err := ListenAdminSocket(path, 501, creds, slog.New(slog.NewJSONHandler(&logs, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	accepted := make(chan net.Conn, 1)
	go func() {
		c, err := ln.Accept()
		if err == nil {
			accepted <- c
		}
	}()
	if err := dialAndRead(t, path); err == nil {
		t.Fatal("a foreign uid must see the connection closed")
	}
	good, err := net.Dial("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer good.Close()
	select {
	case c := <-accepted:
		c.Close()
	case <-time.After(2 * time.Second):
		t.Fatal("the owner's connection was not accepted after a rejection")
	}
	if !strings.Contains(logs.String(), `"peer_uid":777`) || !strings.Contains(logs.String(), `"level":"WARN"`) {
		t.Fatalf("rejection not logged: %s", logs.String())
	}
}

func TestAdminSocketRejectsWhenCredentialsCannotBeRead(t *testing.T) {
	path := filepath.Join(shortDir(t), "a.sock")
	ln, err := ListenAdminSocket(path, 501, func(net.Conn) (uint32, error) { return 0, errors.New("boom") }, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() { _, _ = ln.Accept() }()
	if err := dialAndRead(t, path); err == nil {
		t.Fatal("unreadable credentials must close the connection")
	}
}

func TestAdminSocketPeerUIDReadsTheRealCredentials(t *testing.T) {
	path := filepath.Join(shortDir(t), "a.sock")
	ln, err := ListenAdminSocket(path, uint32(os.Geteuid()), PeerUID, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	accepted := make(chan net.Conn, 1)
	go func() {
		if c, err := ln.Accept(); err == nil {
			accepted <- c
		}
	}()
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	select {
	case s := <-accepted:
		s.Close()
	case <-time.After(2 * time.Second):
		t.Fatal("same-user connection refused: PeerUID is wrong")
	}
}

func TestStaleSocketIsReplacedOnlyWhenNothingListens(t *testing.T) {
	dir := shortDir(t)
	path := filepath.Join(dir, "a.sock")
	dead, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	// closing a listener would unlink the file; keep the file as a dead process leaves it
	ul := dead.(*net.UnixListener)
	ul.SetUnlinkOnClose(false)
	if err := ul.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(path); err != nil {
		t.Fatalf("stale socket file missing: %v", err)
	}
	ln, err := ListenAdminSocket(path, 1, fixedUID(1), nil)
	if err != nil {
		t.Fatalf("stale socket must be replaced: %v", err)
	}
	defer ln.Close()

	if _, err := ListenAdminSocket(path, 1, fixedUID(1), nil); err == nil || !strings.Contains(err.Error(), "in use") {
		t.Fatalf("a live socket must not be taken over: %v", err)
	}
	if err := dialAndRead(t, path); errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the live socket was removed: %v", err)
	}
}

func TestAdminSocketNeverReplacesARegularFile(t *testing.T) {
	path := filepath.Join(shortDir(t), "a.sock")
	if err := os.WriteFile(path, []byte("precious"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ListenAdminSocket(path, 1, fixedUID(1), nil); err == nil || !strings.Contains(err.Error(), "not a socket") {
		t.Fatalf("got %v", err)
	}
	if data, _ := os.ReadFile(path); string(data) != "precious" {
		t.Fatalf("file was modified: %q", data)
	}
}

func TestAdminSocketPathLimit(t *testing.T) {
	long := filepath.Join(shortDir(t), strings.Repeat("x", MaxSocketPath))
	if _, err := ListenAdminSocket(long, 1, fixedUID(1), nil); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Fatalf("got %v", err)
	}
}
