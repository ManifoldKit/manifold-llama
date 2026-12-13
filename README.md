# manifold-llama

> **Maintenance paused — 13 December 2026.** This project is inactive. The
> published code and documentation remain available as historical reference,
> provided as-is under the [existing MIT license](LICENSE). Forks and adaptations
> are welcome under those terms. There is no timetable for upstream reviews,
> merges, fixes, releases, compatibility updates, or security responses.
> See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for the
> current contribution and security-support status. Technical documentation below
> describes the published implementation, not an ongoing maintenance commitment.

llama.cpp (GGUF) inference backend for [ManifoldKit](https://github.com/ManifoldKit/ManifoldKit) — the `ManifoldLlama` module, split out of the core package as part of the v0.48 packaging release (ManifoldKit#1749) so that `swift build` of core never drags the llama.cpp xcframework, and heavy backends are one `.package` line away.

It wraps llama.cpp (via the prebuilt xcframework from the upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) releases, pinned by `url` + `checksum` in a local `.binaryTarget`) behind ManifoldKit's `InferenceBackend` contract: GGUF model loading, streaming generation, KV-cache persistence/reuse, embeddings, reranking, grammar/DRY/XTC/Mirostat sampling, and GGUF tool-call parsing.

> **Temporary module name — pre-0.48 only.** Until ManifoldKit's C2 removal PR deletes the in-core `ManifoldLlama` target, SwiftPM's graph-wide target-name uniqueness forces this package to ship the module as **`ManifoldLlama`**. It is renamed to `ManifoldLlama` in one commit before the first `0.1.0` tag (see the `NOTE(C2)` in `Package.swift`). This is a historical packaging note, not a request for new upstream issue reports.

## Install

Requires iOS 26 or macOS 26. Apps supporting older systems should stay on the
ManifoldKit 0.78-compatible release line until they can raise their deployment target.

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/ManifoldKit/ManifoldKit", .upToNextMinor(from: "0.80.0")),
    .package(url: "https://github.com/ManifoldKit/manifold-llama", .upToNextMinor(from: "0.4.11")),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "ManifoldKit", package: "ManifoldKit"),
        .product(name: "ManifoldLlama", package: "manifold-llama"),
    ]),
]
```

Register the backend via the `LlamaBackends` registrar (the seam shipped in core's B2 work; the registrar moved here in core's C2 split):

```swift
import ManifoldKit
import ManifoldLlama

let kit = try await ManifoldKit.quickStart(backends: [LlamaBackends.self])
```

## Compatibility

| manifold-llama | ManifoldKit |
|---|---|
| `0.4.11` | `0.80.x` (`.upToNextMinor` pin) |

## Tests

```bash
swift build
swift test   # no --parallel: the contract-suite claims registry is process-global
```

The suite is the Llama-family subset of core's `ManifoldBackendsTests` plus the shared `ManifoldBackendTestKit` contract/conformance checks. Tests that need a real GGUF model on disk skip themselves on machines without one.

## Provenance & history

Imported as a fresh copy from `ManifoldKit/ManifoldKit` (see the `Imported-From:` trailer on the import commit). **History before 2026-06 lives in [ManifoldKit](https://github.com/ManifoldKit/ManifoldKit)** — `git log` there for the archaeology. The llama.cpp upgrade procedure and C-API contract notes are in [`docs/LLAMA_CONTRACT.md`](docs/LLAMA_CONTRACT.md).

## License

MIT — see [LICENSE](LICENSE).
