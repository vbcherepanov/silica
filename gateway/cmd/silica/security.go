package main

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"io"
	"log/slog"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/security"
)

const generatedKeyBytes = 32

// keygen prints a random 32-byte hex key for server.api_keys.
func keygen(stdout, stderr io.Writer) int {
	raw := make([]byte, generatedKeyBytes)
	if _, err := rand.Read(raw); err != nil {
		fmt.Fprintf(stderr, "silica: generate key: %v\n", err)
		return exitFailure
	}
	fmt.Fprintln(stdout, hex.EncodeToString(raw))
	return exitOK
}

// preparePrivateDirs makes sure the directories that hold engine caches are not readable by other users.
func preparePrivateDirs(cfg config.Config, log *slog.Logger) error {
	if cfg.Engine.CacheDir == "" || cfg.Engine.CacheDisk == 0 {
		return nil
	}
	tightened, err := security.EnsurePrivateDir(cfg.Engine.CacheDir)
	if err != nil {
		return err
	}
	if tightened {
		log.Warn("cache directory was accessible to other users, permissions restricted to the owner",
			slog.String("dir", cfg.Engine.CacheDir))
	}
	return nil
}
