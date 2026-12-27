package live

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// Errors of Registry.Enter.
var (
	// ErrModelFull means the model already serves as many live sessions as its capabilities allow.
	ErrModelFull = errors.New("the model serves as many live sessions as it can")
	// ErrTokenFull means the token already has as many live sessions as parallel requests it may run.
	ErrTokenFull = errors.New("the token has as many live sessions as parallel requests")
)

// Registry counts the open live sessions per model and per token, and lets a shutdown wait for them.
type Registry struct {
	mu     sync.Mutex
	models map[string]int
	tokens map[string]int
	wg     sync.WaitGroup
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry {
	return &Registry{models: map[string]int{}, tokens: map[string]int{}}
}

// Enter registers a session of model, opened with token ("" when anonymous). A limit of 0 or less means none.
// The returned function unregisters it and is safe to call more than once.
func (r *Registry) Enter(model string, modelMax int, token string, tokenMax int) (leave func(), err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if modelMax > 0 && r.models[model] >= modelMax {
		return nil, fmt.Errorf("%w: %s allows %d", ErrModelFull, model, modelMax)
	}
	if token != "" && tokenMax > 0 && r.tokens[token] >= tokenMax {
		return nil, fmt.Errorf("%w: %d", ErrTokenFull, tokenMax)
	}
	r.models[model]++
	if token != "" {
		r.tokens[token]++
	}
	r.wg.Add(1)
	var once sync.Once
	return func() {
		once.Do(func() {
			r.mu.Lock()
			defer r.mu.Unlock()
			dec(r.models, model)
			if token != "" {
				dec(r.tokens, token)
			}
			r.wg.Done()
		})
	}, nil
}

func dec(m map[string]int, key string) {
	m[key]--
	if m[key] <= 0 {
		delete(m, key)
	}
}

// Count is the number of open sessions of a model.
func (r *Registry) Count(model string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.models[model]
}

// Wait blocks until every session has ended or ctx is done.
func (r *Registry) Wait(ctx context.Context) error {
	done := make(chan struct{})
	go func() {
		r.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return fmt.Errorf("waiting for live sessions: %w", context.Cause(ctx))
	}
}
