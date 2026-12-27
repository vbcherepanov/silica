package models

// FitVerdict is how a model's footprint compares with the memory the gateway can give: the three answers it
// has for a local model (load now, load after other models are unloaded, never load).
type FitVerdict string

// Fit verdicts; the values are what the hub routes of the admin API return.
const (
	// FitNow means the footprint is within the memory that is free right now.
	FitNow FitVerdict = "fits"
	// FitAfterUnloading means it is within the memory limit but not within what is free: loading it evicts others.
	FitAfterUnloading FitVerdict = "fits_after_unloading"
	// FitExceedsLimit means it is above the memory limit: load admission refuses it.
	FitExceedsLimit FitVerdict = "exceeds_limit"
)

// FitEstimate is the memory a model that is not on disk yet would reserve once loaded.
type FitEstimate struct {
	// FootprintBytes is what the model would reserve; LimitBytes is the memory limit it is checked against.
	FootprintBytes int64
	LimitBytes     int64
	// FreeBytes is what can be reserved now: the limit less what the loaded models reserve, and no more than
	// the Mac has available when load admission checks that.
	FreeBytes int64
	// KVBudgetBytes is the KV (or scratch, for a non-chat kind) part of the footprint and Sequences the number of
	// parallel sequences it is sized for (1 for a non-chat kind).
	KVBudgetBytes int64
	Sequences     int
}

// Verdict applies the rule load admission uses for a local model: the footprint is compared with the memory
// limit first, then with the memory that is free now.
func (f FitEstimate) Verdict() FitVerdict {
	switch {
	case f.FootprintBytes > f.LimitBytes:
		return FitExceedsLimit
	case f.FootprintBytes > f.FreeBytes:
		return FitAfterUnloading
	}
	return FitNow
}

// EstimateFit sizes a model of the given kind and weights size by the rules that apply to a model
// whose probe has not run: a non-chat model gets the scratch default, a chat or vision model the
// configured default KV budget, else the budget derived from cost (the per-token figure of its
// config.json, see ParseKV) and modelLen (its max_position_embeddings, 0 when unknown) by the formula of a
// local model, so the estimate equals what the model reserves once it is downloaded. kind is chat, vision,
// embedding, rerank, asr, tts, image or separation; an empty kind is treated as chat.
func (m *Manager) EstimateFit(kind string, weightsBytes int64, cost KVCost, modelLen int) FitEstimate {
	m.mu.Lock()
	defer m.mu.Unlock()
	kv, seqs := NonChatScratchBytes, 1
	// A model that is not downloaded has no probe and no measurement: it is sized as its first load would be,
	// from the weights and the runtime of the default interpreter of its kind.
	s := m.estimateSizingLocked(kind)
	if IsChatKind(kind) {
		d := m.cfg.Defaults
		kv = d.KVBudget
		if kv == 0 {
			kv, _ = s.FitKV(s.DerivedKV(cost, d.MaxNumSeqs, firstPositive(d.MaxModelLen, modelLen), m.cfg.MemoryLimit), weightsBytes, m.cfg.MemoryLimit, cost)
		}
		seqs = firstPositive(d.MaxNumSeqs, EngineDefaultNumSeqs)
	}
	free := max(m.cfg.MemoryLimit-m.reservedLocked(), 0)
	if avail, checked := m.availableLocked(); checked {
		free = min(free, max(avail, 0))
	}
	return FitEstimate{FootprintBytes: s.Hard(weightsBytes, kv), LimitBytes: m.cfg.MemoryLimit, FreeBytes: free, KVBudgetBytes: kv, Sequences: seqs}
}
