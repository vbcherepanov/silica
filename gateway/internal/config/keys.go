package config

import (
	"errors"
	"fmt"
	"unicode"
	"unicode/utf8"

	"gopkg.in/yaml.v3"
)

// APIKeyEntry is one api_keys item: a plain string, or a mapping with an optional label.
type APIKeyEntry struct {
	Key   string
	Label string
}

// UnmarshalYAML accepts "key" and {key: ..., label: ...}; other fields are rejected.
func (e *APIKeyEntry) UnmarshalYAML(n *yaml.Node) error {
	switch n.Kind {
	case yaml.ScalarNode:
		var key string
		if err := n.Decode(&key); err != nil {
			return fmt.Errorf("line %d: api key must be a string: %w", n.Line, err)
		}
		*e = APIKeyEntry{Key: key}
		return nil
	case yaml.MappingNode:
		for i := 0; i+1 < len(n.Content); i += 2 {
			if name := n.Content[i].Value; name != "key" && name != "label" {
				return fmt.Errorf("line %d: field %q not found in api key entry (use key and label)", n.Content[i].Line, name)
			}
		}
		var raw struct {
			Key   string `yaml:"key"`
			Label string `yaml:"label"`
		}
		if err := n.Decode(&raw); err != nil {
			return fmt.Errorf("line %d: %w", n.Line, err)
		}
		*e = APIKeyEntry{Key: raw.Key, Label: raw.Label}
		return nil
	}
	return fmt.Errorf("line %d: an api key is a string or a {key, label} mapping", n.Line)
}

func validateLabel(label string) error {
	if utf8.RuneCountInString(label) > MaxLabelLen {
		return fmt.Errorf("label must be at most %d characters", MaxLabelLen)
	}
	for _, r := range label {
		if !unicode.IsPrint(r) {
			return errors.New("label must contain printable characters only")
		}
	}
	return nil
}
