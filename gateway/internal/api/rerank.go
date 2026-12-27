package api

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"sort"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type rerankJob struct {
	req    *openai.RerankRequest
	params openai.RerankParams
}

func (h *Handlers) rerank(w http.ResponseWriter, r *http.Request) {
	maxItems := h.maxItems
	serveModal(h, modalEndpoint[rerankJob]{
		route: RouteRerank, need: models.NeedRerank,
		parse: func(r *http.Request) (*rerankJob, *openai.Error) {
			req, oerr := decodeBody[openai.RerankRequest](r)
			if oerr != nil {
				return nil, oerr
			}
			p, oerr := req.Normalize()
			if oerr == nil && maxItems > 0 && len(req.Documents) > maxItems {
				oerr = modalFailure(http.StatusBadRequest, wire.CodeTooManyItems, "documents", "documents has %d items, the gateway accepts at most %d per request", len(req.Documents), maxItems)
			}
			return &rerankJob{req: &req, params: p}, oerr
		},
		model:   func(j *rerankJob) string { return j.req.Model },
		prepare: checkRerankLimits,
		exec:    execRerank,
		cache:   h.gen.rerankCacheSpec,
		replay:  replayRerank,
	}, w, r)
}

func checkRerankLimits(_ *rerankJob, l *models.Lease) (func(), error) {
	if _, err := engineCaps(l, func(c *wire.Capabilities) *wire.RerankCaps { return c.Rerank }); err != nil {
		return nil, err
	}
	return nil, nil
}

// execRerank splits a document list above the model's max_documents into engine-sized requests, scores them
// (in parallel up to the model's max_concurrency), puts the scores back in document order and only then sorts
// and applies top_n, so the result equals one request's.
func execRerank(w http.ResponseWriter, run *ModalRun, j *rerankJob) (Units, error) {
	spans := splitSpans(len(j.req.Documents), run.Caps().Rerank.MaxDocuments)
	scores := make([]float64, len(j.req.Documents))
	tokens := make([]int, len(spans))
	err := runSpans(run.Context(), spans, run.Caps().MaxConcurrency, func(ctx context.Context, i int, s span) error {
		res, err := run.Client().Rerank(ctx, wire.Rerank{
			Query: j.req.Query, Documents: j.req.Documents[s.lo:s.hi], Instruction: j.req.Instruction, Truncate: j.params.Truncate,
		})
		if err != nil {
			return err
		}
		if len(res.Scores) != s.hi-s.lo {
			return fmt.Errorf("%w: %d scores for %d documents", engine.ErrUnexpectedReply, len(res.Scores), s.hi-s.lo)
		}
		copy(scores[s.lo:s.hi], res.Scores)
		tokens[i] = res.Usage.PromptTokens
		return nil
	})
	if err != nil {
		return Units{}, err
	}
	for _, sc := range scores {
		if math.IsNaN(sc) || sc < 0 || sc > 1 {
			return Units{}, fmt.Errorf("%w: score %v is not a probability", engine.ErrUnexpectedReply, sc)
		}
	}
	var total int
	for _, t := range tokens {
		total += t
	}
	resp := openai.RerankResponse{
		ID: run.ID(), Object: openai.ObjectRerank, Model: run.Model, Results: rankResults(scores, j),
		Usage: openai.TokenUsage{PromptTokens: total, TotalTokens: total},
	}
	units := Units{Items: len(j.req.Documents), InputTokens: total}
	if run.StoreJSON(modalInfo{Units: units}, resp) {
		w.Header().Set(HeaderCache, CacheStored)
	}
	WriteJSON(w, http.StatusOK, resp)
	return units, nil
}

// replayRerank answers from a stored result, with a response id of its own.
func replayRerank(w http.ResponseWriter, run *ModalRun, _ *rerankJob) (Units, error) {
	v, resp, err := cachedResult[openai.RerankResponse](run)
	if err != nil {
		return Units{}, err
	}
	resp.ID, resp.Model = run.ID(), run.Model
	WriteJSON(w, http.StatusOK, resp)
	return v.Info.Units, nil
}

// rankResults sorts the documents by score, best first (ties keep the request order), and keeps top_n.
func rankResults(scores []float64, j *rerankJob) []openai.RerankResult {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
	out := make([]openai.RerankResult, 0, j.params.TopN)
	for _, i := range order[:j.params.TopN] {
		res := openai.RerankResult{Index: i, RelevanceScore: scores[i]}
		if j.params.ReturnDocuments {
			res.Document = &openai.RerankDocument{Text: j.req.Documents[i]}
		}
		out = append(out, res)
	}
	return out
}
