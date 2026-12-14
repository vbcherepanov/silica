VERSION ?= 0.1.0-dev
BIN := bin/silica

.PHONY: build test lint clean

build:
	go build -trimpath -ldflags "-X main.version=$(VERSION)" -o $(BIN) ./cmd/silica

test:
	go test -race ./...

lint:
	golangci-lint run

clean:
	rm -rf bin
