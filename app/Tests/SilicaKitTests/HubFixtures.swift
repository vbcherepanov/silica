import Foundation

@testable import SilicaKit

/// JSON bodies from docs/gateway-spec.md, "Model hub".
enum HubFixtures {
    static let status = """
        {"base_url":"https://huggingface.co","downloads_enabled":true,"models_dir":"/Users/me/models",
         "token":{"configured":false,"source":"none"}}
        """

    static let statusNoDir = """
        {"base_url":"https://huggingface.co","downloads_enabled":false,"models_dir":null,
         "token":{"configured":true,"source":"env"}}
        """

    static let searchEntry = """
        {"id":"mlx-community/Qwen3-1.7B-4bit","author":"mlx-community","name":"Qwen3-1.7B-4bit",
         "kind":"chat","format":"mlx","quantization":"4-bit","pipeline_tag":"text-generation",
         "downloads":123456,"likes":12,"last_modified":"2026-03-01T10:00:00Z","license":"apache-2.0",
         "gated":false,"size_bytes":984000000,"weights_bytes":983000000,"variant_count":0,
         "fit":{"verdict":"fits","footprint_bytes":3000000000,"limit_bytes":25769803776},
         "installed":false,"installed_as":null}
        """

    static let search = """
        {"results":[\(searchEntry)],"next_cursor":"eyJ","sizes_complete":true}
        """

    /// A newer gateway: unknown kind, format, verdict and extra fields must not break decoding.
    static let searchFuture = """
        {"results":[{"id":"acme/odd-model","kind":"hologram","format":"onnx","gated":"manual",
          "fit":{"verdict":"fits_in_a_parallel_universe","footprint_bytes":5,"extra":1},"brand_new":true,
          "size_bytes":null,"last_modified":"2026-03-01T10:00:00.123Z"}],
         "next_cursor":null,"sizes_complete":false,"also_new":[1,2]}
        """

    static let detail = """
        {"id":"Qwen/Qwen3-8B-GGUF","author":"Qwen","name":"Qwen3-8B-GGUF","kind":"chat","format":"gguf",
         "gated":false,"size_bytes":null,"variant_count":2,"installed":false,
         "fit":{"verdict":"unknown"},
         "revision":"main","commit":"0123456789abcdef0123456789abcdef01234567",
         "files":[{"path":"Qwen3-8B-Q4_K_M.gguf","size_bytes":5027783488,"sha256":"aa","lfs":true},
                  {"path":"Qwen3-8B-Q8_0.gguf","size_bytes":8709518528,"sha256":"bb","lfs":true},
                  {"path":"README.md","size_bytes":1234,"sha256":null,"lfs":false}],
         "variants":[{"id":"Q4_K_M","quantization":"Q4_K_M","files":["Qwen3-8B-Q4_K_M.gguf"],
                      "size_bytes":5027784722,"weights_bytes":5027783488,
                      "fit":{"verdict":"fits","footprint_bytes":6000000000,"limit_bytes":25769803776}},
                     {"id":"Q8_0","quantization":"Q8_0","files":["Qwen3-8B-Q8_0.gguf"],
                      "size_bytes":8709519762,"weights_bytes":8709518528,
                      "fit":{"verdict":"exceeds_limit","footprint_bytes":30000000000,"limit_bytes":25769803776}}]}
        """

    static let featured = """
        {"models":[{"id":"mlx-community/Qwen3-0.6B-4bit","kind":"chat","format":"mlx",
                    "note":"Smallest chat model, a quick first download","variant":"","files":[],"live":true,
                    "size_bytes":400000000,"fit":{"verdict":"fits","footprint_bytes":2000000000,"limit_bytes":25769803776}},
                   {"id":"acme/embed-gguf","kind":"embedding","format":"gguf","note":"Embeddings","variant":"Q4_K_M",
                    "files":["*.json"],"live":false,"fit":{"verdict":"unknown"}}],
         "offline":true}
        """

    static let download = """
        {"id":"dl_0123456789abcdef","repo":"mlx-community/Qwen3-1.7B-4bit","revision":"main",
         "commit":"0123456789abcdef0123456789abcdef01234567","name":"Qwen3-1.7B-4bit","variant":null,
         "state":"running","phase":"downloading","error":null,"interrupted":false,
         "total_bytes":984000000,"done_bytes":10485760,"speed_bps":52428800,"eta_ms":18000,
         "files_total":6,"files_done":2,"attempt":0,"retry_at":null,
         "created_at":"2026-03-01T10:00:00Z","updated_at":"2026-03-01T10:00:05Z",
         "started_at":"2026-03-01T10:00:00Z","finished_at":null,"installed_as":null,
         "files":[{"path":"model.safetensors","size_bytes":983000000,"done_bytes":10485760,"state":"downloading"}]}
        """

    static func download(
        id: String = "dl_1", repo: String = "acme/model", state: String = "running", phase: String = "downloading",
        total: Int = 1000, done: Int = 100, speed: Int = 50, installedAs: String? = nil,
        error: String = "null"
    ) -> String {
        """
        {"id":"\(id)","repo":"\(repo)","name":"\(repo.split(separator: "/").last ?? "")","state":"\(state)",
         "phase":"\(phase)","error":\(error),"interrupted":false,"total_bytes":\(total),"done_bytes":\(done),
         "speed_bps":\(speed),"eta_ms":2000,"files_total":3,"files_done":1,"attempt":0,
         "installed_as":\(installedAs.map { "\"\($0)\"" } ?? "null")}
        """
    }

    static func error(_ code: String, _ message: String = "msg", details: String? = nil) -> String {
        #"{"error":{"code":"\#(code)","message":"\#(message)"\#(details.map { ",\"details\":" + $0 } ?? "")}}"#
    }
}

func hubDownload(
    _ id: String = "dl_1", repo: String = "acme/model", state: DownloadState = .running, total: Int = 1000,
    done: Int = 100, installedAs: String? = nil
) -> Download {
    Download(
        id: id, repo: repo, state: state, phase: state == .running ? .downloading : nil, totalBytes: total,
        doneBytes: done, speedBps: state == .running ? 50 : nil, etaMs: state == .running ? 2000 : nil,
        installedAs: installedAs)
}

func hubModel(
    _ id: String = "acme/model", kind: ModelKind = .chat, format: HubFormat = .mlx, size: Int? = 1_000_000_000,
    verdict: HubFitVerdict = .fits, footprint: Int? = 2_000_000_000, gated: Bool = false, installed: Bool = false,
    variants: Int = 0
) -> HubModel {
    HubModel(
        id: id, kind: kind, format: format, gated: gated, sizeBytes: size, variantCount: variants,
        fit: HubFit(verdict: verdict, footprintBytes: footprint, limitBytes: 25_769_803_776), installed: installed)
}
