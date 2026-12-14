package models_test

import (
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func TestAdmissionReadyAndUnknown(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit()})
	if _, err := h.m.Admission("ghost"); !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("%v", err)
	}
	adm, err := h.m.Admission("a")
	if err != nil || adm.Ready || adm.FitsErr != nil || len(adm.Victims) != 0 || adm.State != models.StateUnloaded {
		t.Fatalf("%+v %v", adm, err)
	}
	h.acquire("a").Release()
	if adm, _ = h.m.Admission("a"); !adm.Ready || adm.ID != "a" {
		t.Fatalf("%+v", adm)
	}
	if ids := h.m.ReadyIDs(); len(ids) != 1 || ids[0] != "a" {
		t.Fatalf("ready = %v", ids)
	}
}

func TestAdmissionPredictsTheLRUVictimWithoutChangingAnything(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: twoFit()})
	h.acquire("a").Release()
	time.Sleep(5 * time.Millisecond)
	l := h.acquire("b")
	l.Release()
	adm, err := h.m.Admission("c")
	if err != nil || adm.FitsErr != nil || len(adm.Victims) != 1 || adm.Victims[0].ID != "a" {
		t.Fatalf("a is the least recently used: %+v %v", adm, err)
	}
	if v := adm.Victims[0]; v.Served != 1 || time.Since(v.Since) > time.Minute {
		t.Fatalf("victim details: %+v", v)
	}
	if h.state("a") != models.StateReady || h.fake.Starts("c") != 0 {
		t.Fatal("Admission must not change anything")
	}
}

func TestAdmissionReportsModelsThatCannotFit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: oneFits(), specs: func(s *models.Spec) { s.Pinned = s.ID == "a" }})
	h.acquire("a").Release()
	adm, err := h.m.Admission("b")
	if err != nil || !errors.Is(adm.FitsErr, models.ErrInsufficientMemory) {
		t.Fatalf("pinned a leaves no room: %+v %v", adm, err)
	}
	if len(adm.Victims) != 0 {
		t.Fatalf("a pinned model is never a victim: %+v", adm.Victims)
	}
}

func TestAutoIsReservedAndResolvesToTheDefaultModel(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit()})
	id, fellBack, err := h.m.Resolve(models.AutoModel)
	if err != nil || id != "a" || fellBack {
		t.Fatalf("%q %t %v", id, fellBack, err)
	}
	l := h.acquire("auto")
	defer l.Release()
	if l.ModelID != "a" {
		t.Fatalf("%q", l.ModelID)
	}
	root := t.TempDir()
	for name, spec := range map[string]models.Spec{
		"id":    {ID: "auto", Path: mkModel(t, root, "x"), KVBudget: kvBudget},
		"alias": {ID: "real", Aliases: []string{"auto"}, Path: mkModel(t, root, "y"), KVBudget: kvBudget},
	} {
		_, err := models.NewManager(models.Config{MemoryLimit: twoFit(), MaxQueue: 1}, []models.Spec{spec}, models.Deps{})
		if err == nil || !strings.Contains(err.Error(), "reserved") {
			t.Fatalf("%s named auto: %v", name, err)
		}
	}
}
