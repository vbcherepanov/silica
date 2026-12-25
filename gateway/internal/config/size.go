package config

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// Size is a byte count that parses KiB/MiB/GiB/TiB (binary) and KB/MB/GB/TB (decimal).
type Size int64

const (
	kib = 1 << 10
	mib = 1 << 20
	gib = 1 << 30
	tib = 1 << 40
)

var sizeUnits = []struct {
	suffix string
	mult   float64
}{
	{"TIB", tib}, {"GIB", gib}, {"MIB", mib}, {"KIB", kib},
	{"TB", 1e12}, {"GB", 1e9}, {"MB", 1e6}, {"KB", 1e3},
	{"B", 1},
}

// ParseSize parses "20GiB", "512 MB", "1024".
func ParseSize(s string) (Size, error) {
	t := strings.ToUpper(strings.TrimSpace(s))
	if t == "" {
		return 0, fmt.Errorf("empty size")
	}
	mult := 1.0
	for _, u := range sizeUnits {
		if strings.HasSuffix(t, u.suffix) {
			mult = u.mult
			t = strings.TrimSpace(strings.TrimSuffix(t, u.suffix))
			break
		}
	}
	v, err := strconv.ParseFloat(t, 64)
	if err != nil || v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, fmt.Errorf("invalid size %q", s)
	}
	return Size(v * mult), nil
}

func (s *Size) UnmarshalYAML(n *yaml.Node) error {
	if n.Kind != yaml.ScalarNode {
		return fmt.Errorf("line %d: size must be a scalar", n.Line)
	}
	v, err := ParseSize(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*s = v
	return nil
}

// Set implements flag.Value for size flags.
func (s *Size) Set(v string) error {
	parsed, err := ParseSize(v)
	if err != nil {
		return err
	}
	*s = parsed
	return nil
}

func (s *Size) String() string {
	if s == nil {
		return ""
	}
	return strconv.FormatInt(int64(*s), 10)
}

// CacheDiskAutoWord is the spelling of the automatic cache disk budget.
const CacheDiskAutoWord = "auto"

// CacheDiskSize is a per-model disk cache limit: a size (0 turns the disk tier off) or CacheDiskAuto.
type CacheDiskSize Size

func parseCacheDisk(s string) (CacheDiskSize, error) {
	if strings.EqualFold(strings.TrimSpace(s), CacheDiskAutoWord) {
		return CacheDiskAuto, nil
	}
	v, err := ParseSize(s)
	if err != nil {
		return 0, fmt.Errorf("invalid cache disk size %q: want a size, 0 or %s", s, CacheDiskAutoWord)
	}
	return CacheDiskSize(v), nil
}

// UnmarshalYAML accepts a size, 0 or `auto`.
func (c *CacheDiskSize) UnmarshalYAML(n *yaml.Node) error {
	if n.Kind != yaml.ScalarNode {
		return fmt.Errorf("line %d: cache_disk must be a size, 0 or %s", n.Line, CacheDiskAutoWord)
	}
	v, err := parseCacheDisk(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*c = v
	return nil
}

// Set implements flag.Value.
func (c *CacheDiskSize) Set(v string) error {
	parsed, err := parseCacheDisk(v)
	if err != nil {
		return err
	}
	*c = parsed
	return nil
}

func (c *CacheDiskSize) String() string {
	switch {
	case c == nil:
		return ""
	case *c == CacheDiskAuto:
		return CacheDiskAutoWord
	}
	return strconv.FormatInt(int64(*c), 10)
}

// AutoWord is the spelling of a size the gateway derives from the machine.
const AutoWord = "auto"

// AutoSize is a size or SizeAuto: the gateway then derives the value from the machine it runs on.
type AutoSize Size

// SizeAuto is an AutoSize that is not set: any value of 0 or more is the user's own.
const SizeAuto AutoSize = -1

func parseAutoSize(s string) (AutoSize, error) {
	if strings.EqualFold(strings.TrimSpace(s), AutoWord) {
		return SizeAuto, nil
	}
	v, err := ParseSize(s)
	if err != nil {
		return 0, fmt.Errorf("invalid size %q: want a size, 0 or %s", s, AutoWord)
	}
	return AutoSize(v), nil
}

// UnmarshalYAML accepts a size, 0 or `auto`.
func (a *AutoSize) UnmarshalYAML(n *yaml.Node) error {
	if n.Kind != yaml.ScalarNode {
		return fmt.Errorf("line %d: want a size, 0 or %s", n.Line, AutoWord)
	}
	v, err := parseAutoSize(n.Value)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*a = v
	return nil
}

// Set implements flag.Value.
func (a *AutoSize) Set(v string) error {
	parsed, err := parseAutoSize(v)
	if err != nil {
		return err
	}
	*a = parsed
	return nil
}

func (a *AutoSize) String() string {
	switch {
	case a == nil:
		return ""
	case *a == SizeAuto:
		return AutoWord
	}
	return strconv.FormatInt(int64(*a), 10)
}

// Or is the size itself, or derived when it is SizeAuto.
func (a AutoSize) Or(derived int64) int64 {
	if a == SizeAuto {
		return derived
	}
	return int64(a)
}
