## What and why

<!-- What does this change, and why is it needed? Link the issue it closes. -->

## Component

- [ ] gateway
- [ ] engine
- [ ] app
- [ ] docs / brand / CI

## Checks run

- [ ] gateway: `gofmt -l .`, `go vet ./...`, `make test`, `make lint`
- [ ] engine: `ruff check`, `ruff format --check`, `mypy`, tests (say which, and on which model)
- [ ] app: `swift build`, `swift test`
- [ ] docs updated if the API, config or wire protocol changed

## Notes for the reviewer

<!-- Risks, follow-ups, measurements (machine, model, command, raw output). -->
