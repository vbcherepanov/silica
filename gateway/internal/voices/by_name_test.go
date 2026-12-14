package voices

import (
	"errors"
	"testing"
)

func TestGetAndDeleteAcceptIDOrName(t *testing.T) {
	s, _ := open(t, Limits{})
	own, err := s.Create("tok", "", "mine", wav(1), "")
	if err != nil {
		t.Fatal(err)
	}
	shared, err := s.Create("", "", "common", wav(1), "")
	if err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{own.ID, "mine"} {
		if v, err := s.Get("tok", ref, false); err != nil || v.ID != own.ID {
			t.Fatalf("get %q: %v %v", ref, v, err)
		}
	}
	if v, err := s.Get("tok", "common", false); err != nil || v.ID != shared.ID {
		t.Fatalf("shared by name: %v %v", v, err)
	}
	if _, err := s.Get("other", "mine", false); !errors.Is(err, ErrNotFound) {
		t.Fatalf("another owner must not see it: %v", err)
	}
	if err := s.Delete("tok", "common", false); !errors.Is(err, ErrNotFound) {
		t.Fatalf("a token must not delete a shared voice: %v", err)
	}
	if err := s.Delete("tok", "mine", false); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Get("tok", own.ID, false); !errors.Is(err, ErrNotFound) {
		t.Fatalf("deleted: %v", err)
	}
}
