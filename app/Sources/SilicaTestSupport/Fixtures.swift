import Foundation

/// JSON samples taken from docs/gateway-spec.md ("Admin API") and the panel's test fixtures.
public enum Fixtures {
    public static let overview = """
        {"version":"0.1.0","started_at":"2026-12-10T10:00:00Z","uptime_ms":123456,
         "host":{"chip":"Apple M2 Max","memory_total_bytes":68719476736},
         "memory":{"limit_bytes":48103633715,"reserved_bytes":9663676416,"engine_active_bytes":4200000000,
                  "swap_limit_bytes":1073741824,"engine_footprint_bytes":5300000000,"engine_swapped_bytes":12000000},
         "totals":{"running":12,"waiting":3,"requests_total":9812,"errors_total":4,
                   "prompt_tokens_total":1203345,"generation_tokens_total":412004,
                   "tokens_per_second":1180.5,"requests_per_second":3.2},
         "default_model":"qwen3-1.7b","auth_required":true}
        """

    /// An older gateway: no swap fields, no default model.
    public static let overviewOld = """
        {"version":"0.0.9","started_at":"2026-12-10T10:00:00.123456789Z","uptime_ms":5,
         "host":{"chip":"Apple M1","memory_total_bytes":17179869184},
         "memory":{"limit_bytes":100,"reserved_bytes":10,"engine_active_bytes":5},
         "totals":{"running":0,"waiting":0,"requests_total":0,"errors_total":0,
                   "prompt_tokens_total":0,"generation_tokens_total":0,
                   "tokens_per_second":0,"requests_per_second":0},
         "default_model":null,"auth_required":false}
        """

    public static let engineStats = """
        {"ev":"stats","running":12,"waiting":3,"lanes":2,"kv_used_bytes":3221225472,"kv_budget_bytes":6442450944,
         "active_memory_bytes":4200000000,"peak_memory_bytes":4900000000,"mlx_cache_bytes":100,
         "prefix_ram_bytes":1048576,"prefix_ram_entries":4,"prefix_disk_bytes":2097152,"prefix_disk_entries":9,
         "prefix_queries_total":200,"prefix_hits_total":150,"prefix_cached_tokens_total":9000,"spills_total":1,
         "disk_loads_total":2,"preemptions_total":7,"prompt_tokens_total":1203345,"generation_tokens_total":412004,
         "steps_total":55555,"last_step_ms":12.5}
        """

    public static let modelReady = """
        {"id":"qwen3-1.7b","path":"/models/Qwen3-1.7B-4bit","aliases":["gpt-4o-mini"],"source":"config",
         "state":"ready","pinned":false,"is_default":true,"error":null,
         "weights_bytes":1021313024,"footprint_bytes":8068792320,"kv_budget_bytes":6442450944,
         "footprint_actual_bytes":5300000000,"swapped_bytes":12000000,"hard_limit_bytes":8068792320,
         "max_model_len":32768,"max_num_seqs":32,"idle_ttl_ms":900000,
         "loaded_at":"2026-12-10T10:01:00.5Z","last_used_at":"2026-12-10T10:05:00+00:00","load_ms":1840,
         "inflight":12,"waiting":3,"tokens_per_second":1180.5,
         "capabilities":{"chat_template":true,"thinking":true,"tool_calling":true},
         "engine":\(engineStats)}
        """

    public static let modelUnloaded = """
        {"id":"llama-8b","path":"/models/Llama-8B","aliases":[],"source":"discovered",
         "state":"unloaded","pinned":false,"is_default":false,"error":null,
         "weights_bytes":4000000000,"footprint_bytes":9000000000,"kv_budget_bytes":2147483648,
         "max_model_len":8192,"max_num_seqs":16,"idle_ttl_ms":null,
         "loaded_at":null,"last_used_at":null,"load_ms":null,
         "inflight":0,"waiting":0,"tokens_per_second":0,
         "capabilities":{"chat_template":true,"thinking":false,"tool_calling":false},"engine":null}
        """

    public static let modelFailed = """
        {"id":"big-70b","path":"/models/Big-70B","aliases":["big"],"source":"cli",
         "state":"failed","pinned":true,"is_default":false,
         "error":"engine exited: engine killed by the kernel at its memory limit (hard limit 8068792320 bytes): signal: killed",
         "weights_bytes":40000000000,"footprint_bytes":45000000000,"kv_budget_bytes":2147483648,
         "max_model_len":8192,"max_num_seqs":16,"idle_ttl_ms":null,
         "loaded_at":null,"last_used_at":"2026-12-10T09:00:00Z","load_ms":null,
         "inflight":0,"waiting":0,"tokens_per_second":0,
         "capabilities":{"chat_template":false,"thinking":false,"tool_calling":false},"engine":null}
        """

    public static var models: String {
        "{\"models\":[\(modelReady),\(modelUnloaded),\(modelFailed)]}"
    }

    public static var snapshot: String {
        "{\"overview\":\(overview),\"models\":[\(modelReady),\(modelUnloaded),\(modelFailed)]}"
    }

    public static let requests = """
        {"requests":[
         {"id":"chatcmpl-1","model":"qwen3-1.7b","route":"chat","stream":true,"state":"running",
          "started_at":"2026-12-10T10:05:00.25Z","queue_ms":3.1,"ttft_ms":44.0,"duration_ms":1980.0,
          "prompt_tokens":812,"cached_tokens":768,"completion_tokens":128,
          "tokens_per_second":64.6,"finish_reason":null,"error":null,
          "requested_model":"auto","rule":"cfg-short-chat-to-the-small-model"},
         {"id":"cmpl-2","model":"qwen3-1.7b","route":"completions","stream":false,"state":"error",
          "started_at":"2026-12-10T10:04:00Z","queue_ms":null,"ttft_ms":null,"duration_ms":12.0,
          "prompt_tokens":null,"cached_tokens":null,"completion_tokens":null,
          "tokens_per_second":null,"finish_reason":null,"error":"engine_crashed"},
         {"id":"chatcmpl-3","model":"llama-8b","route":"chat","stream":false,"state":"done",
          "started_at":"2026-12-10T10:03:00Z","queue_ms":0.4,"ttft_ms":80.0,"duration_ms":900.0,
          "prompt_tokens":10,"cached_tokens":0,"completion_tokens":20,
          "tokens_per_second":22.2,"finish_reason":"stop","error":null}]}
        """

    public static let errorUnauthorized = #"{"error":{"code":"unauthorized","message":"invalid admin key"}}"#
    public static let errorInsufficientMemory =
        #"{"error":{"code":"insufficient_memory","message":"needs 9000000000 bytes, the Mac has 100 bytes available right now"}}"#
}
