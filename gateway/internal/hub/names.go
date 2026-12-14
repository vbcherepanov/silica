package hub

import (
	"fmt"
	"path"
	"regexp"
	"strings"
)

const (
	maxRepoPart    = 96
	maxRevisionLen = 128
	maxNameLen     = 128
	maxFilePathLen = 1024
	maxFileCount   = 20000
	// maxFileBytes and maxPlanBytes bound the sizes the hub may list: far above any model, far below what
	// would overflow the sums made of them.
	maxFileBytes    = 8 << 40
	maxPlanBytes    = 32 << 40
	commitHexLength = 40
)

var (
	repoPart    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	revisionRe  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]*$`)
	commitRe    = regexp.MustCompile(`^[0-9a-f]{40}$`)
	targetNameR = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
)

// ValidRepo checks an "owner/name" repository id.
func ValidRepo(id string) error {
	owner, name, ok := strings.Cut(id, "/")
	if !ok || strings.Contains(name, "/") {
		return badArg("repo", "must look like owner/name")
	}
	for _, part := range []string{owner, name} {
		if len(part) > maxRepoPart || !repoPart.MatchString(part) || strings.Contains(part, "..") {
			return badArg("repo", "%q is not a valid repository id", id)
		}
	}
	return nil
}

// validRevision checks a branch, tag or commit name before it goes into a URL.
func validRevision(rev string) error {
	if len(rev) > maxRevisionLen || !revisionRe.MatchString(rev) || strings.Contains(rev, "..") || strings.HasSuffix(rev, "/") {
		return badArg("revision", "%q is not a valid branch, tag or commit", rev)
	}
	return nil
}

// validTargetName checks the directory name of an installed model: one visible path component.
func validTargetName(name string) error {
	if len(name) > maxNameLen || !targetNameR.MatchString(name) || strings.Contains(name, "..") {
		return badArg("name", "%q is not a valid directory name (letters, digits, '.', '_' and '-', not starting with a dot)", name)
	}
	return nil
}

// cleanRelPath validates a file name given by the hub: it must stay inside the target directory when
// joined to it. Absolute paths, parent references, empty or dot components, backslashes, control
// characters and over-long names are refused.
func cleanRelPath(p string) (string, error) {
	switch {
	case p == "" || len(p) > maxFilePathLen:
		return "", fmt.Errorf("%w: file name of %d bytes", ErrBadResponse, len(p))
	case strings.HasPrefix(p, "/") || strings.Contains(p, `\`) || path.Clean(p) != p:
		return "", fmt.Errorf("%w: unsafe file name %q", ErrBadResponse, p)
	}
	for _, r := range p {
		if r < ' ' || r == 0x7f {
			return "", fmt.Errorf("%w: control character in file name %q", ErrBadResponse, p)
		}
	}
	for _, part := range strings.Split(p, "/") {
		if part == "" || part == "." || part == ".." {
			return "", fmt.Errorf("%w: unsafe file name %q", ErrBadResponse, p)
		}
	}
	return p, nil
}
