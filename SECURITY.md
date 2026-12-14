# Security policy

## Supported versions

Security fixes go to the latest released version.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub Security Advisories: open the [Security tab](https://github.com/vbcherepanov/silica/security/advisories/new) of this repository and choose "Report a vulnerability".

Include what you found, the version, steps to reproduce, and the impact you see. You can expect an acknowledgement within a few days and a status update as the fix progresses. Please allow time for a fix before any public disclosure; we will credit you in the release notes unless you prefer otherwise.

## Scope

The gateway's network surface (HTTP API, admin socket, tokens, TLS), the engine process boundary, and the macOS app and its signing are in scope. The threat model is described in the "Security" section of [docs/gateway-spec.md](docs/gateway-spec.md).
