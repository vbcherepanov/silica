package api

import (
	"context"
	"sync"
)

// span is the half-open range [lo, hi) of the items of one engine request.
type span struct{ lo, hi int }

// splitSpans cuts n items into consecutive ranges of at most size items (one range when size is 0 or not smaller than n).
func splitSpans(n, size int) []span {
	if size <= 0 || size >= n {
		return []span{{0, n}}
	}
	out := make([]span, 0, (n+size-1)/size)
	for lo := 0; lo < n; lo += size {
		out = append(out, span{lo, min(lo+size, n)})
	}
	return out
}

// runSpans runs fn for every span, up to parallel at a time (below 2 means one after another), and returns the
// first error; the context given to fn is cancelled at the first failure so the rest stops early. Results are
// kept by the caller under the span index, so the order of the input is never disturbed.
func runSpans(ctx context.Context, spans []span, parallel int, fn func(ctx context.Context, i int, s span) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var (
		wg    sync.WaitGroup
		once  sync.Once
		first error
		slots = make(chan struct{}, max(parallel, 1))
	)
	fail := func(err error) {
		once.Do(func() { first = err; cancel() })
	}
	for i, s := range spans {
		select {
		case slots <- struct{}{}:
		case <-ctx.Done():
			wg.Wait()
			if first != nil {
				return first
			}
			return context.Cause(ctx)
		}
		wg.Go(func() {
			defer func() { <-slots }()
			if err := fn(ctx, i, s); err != nil {
				fail(err)
			}
		})
	}
	wg.Wait()
	return first
}
