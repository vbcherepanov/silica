import Foundation

/// Stateful stand-in for the gateway's admin API: models change state on load/unload/pin/default,
/// the event stream sends a snapshot every second. Used by the launch check and by integration tests.
public final class FakeGateway: @unchecked Sendable {
    public struct Options: Sendable {
        public var requiredKey: String?
        public var snapshotInterval: Double

        public init(requiredKey: String? = nil, snapshotInterval: Double = 1) {
            self.requiredKey = requiredKey
            self.snapshotInterval = snapshotInterval
        }
    }

    private let options: Options
    private let lock = NSLock()
    private var models: [[String: Any]]
    private var overview: [String: Any]
    private var requestsJSON: String
    private var tokens: [[String: Any]] = [
        [
            "id": "tok_demo1", "label": "laptop-anna", "models": [String](), "rate_per_min": 60, "max_parallel": 2,
            "cidrs": ["192.168.1.0/24"], "created_at": "2026-12-01T10:00:00Z", "expires_at": "2027-03-01T10:00:00Z",
            "last_used_at": "2026-12-10T09:00:00Z", "revoked": false, "state": "active",
        ]
    ]

    public init(options: Options = Options()) {
        self.options = options
        models = Self.parseArray([Fixtures.modelReady, Fixtures.modelUnloaded, Fixtures.modelFailed])
        overview = Self.parse(Fixtures.overview)
        requestsJSON = Fixtures.requests
    }

    public func handle(_ request: FakeRequest) -> FakeReply {
        if let key = options.requiredKey, request.header("authorization") != "Bearer \(key)" {
            return .json(401, Fixtures.errorUnauthorized)
        }
        let path = request.target.split(separator: "?", maxSplits: 1).first.map(String.init) ?? request.target
        switch (request.method, path) {
        case ("GET", "/admin/api/overview"):
            return .json(200, lock.withLock { Self.encode(overview) })
        case ("GET", "/admin/api/models"):
            return .json(200, lock.withLock { Self.encode(["models": models]) })
        case ("GET", "/admin/api/requests"):
            return .json(200, requestsJSON)
        case ("GET", "/admin/api/events"):
            return events()
        case ("POST", "/admin/api/rescan"):
            return .json(200, #"{"added":["new-model"],"removed":[]}"#)
        case ("GET", "/admin/api/network"):
            return .json(200, Self.networkJSON)
        case ("GET", "/admin/api/limits"):
            return .json(200, Self.limitsJSON)
        case ("PUT", "/admin/api/limits/global"), ("DELETE", "/admin/api/limits/global"):
            return .json(200, Self.globalChangeJSON)
        case ("GET", "/admin/api/tokens"):
            return .json(200, lock.withLock { Self.encode(["tokens": tokens, "config_tokens": [[String: String]]()]) })
        case ("POST", "/admin/api/tokens"):
            return createToken(request)
        default:
            if path.hasPrefix("/admin/api/tokens/") { return tokenAction(request, path: path) }
            return modelAction(request, path: path)
        }
    }

    static let globalJSON = """
        {"memory_limit_bytes":12884901888,"source":"utilization","utilization":0.75,"physical_memory_bytes":17179869184,
         "minimum_memory_limit_bytes":2147483648,"swap_limit_bytes":1073741824,"swap_limit_source":"default",
         "swap_growth_bytes":0,"require_available":true,"require_available_source":"default",
         "available_memory_bytes":6442450944}
        """

    static let limitsJSON = """
        {"global":\(globalJSON),"models":[]}
        """

    static let globalChangeJSON = """
        {"limits":\(globalJSON),"applies":"immediate","pending_until_idle":false,"evicting":[]}
        """

    static let networkJSON = """
        {"listen":{"host":"127.0.0.1","port":8000,"loopback":true},"tls":{"mode":"none","hsts":false},
         "tokens":{"required":false,"usable":1},"base_urls":["http://127.0.0.1:8000"]}
        """

    private static func secret() -> String {
        let alphabet = Array("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        return "sk-silica-" + String((0..<49).map { _ in alphabet[Int.random(in: 0..<alphabet.count)] })
    }

    private func createToken(_ request: FakeRequest) -> FakeReply {
        let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] ?? [:]
        let label = (body["label"] as? String ?? "").trimmingCharacters(in: .whitespaces)
        guard !label.isEmpty, label.count <= 64 else {
            return .json(
                400,
                #"{"error":{"code":"invalid_token_spec","message":"invalid token","fields":[{"path":"label","message":"1 to 64 characters"}]}}"#
            )
        }
        return lock.withLock {
            let info: [String: Any] = [
                "id": "tok_\(tokens.count + 1)x", "label": label, "models": body["models"] ?? [String](),
                "rate_per_min": body["rate_per_min"] ?? 0, "max_parallel": body["max_parallel"] ?? 0,
                "cidrs": body["cidrs"] ?? [String](), "created_at": "2026-12-11T10:00:00Z", "revoked": false,
                "state": "active",
            ]
            tokens.append(info)
            return .json(201, Self.encode(["token": Self.secret(), "info": info]))
        }
    }

    private func tokenAction(_ request: FakeRequest, path: String) -> FakeReply {
        let parts = path.split(separator: "/").map(String.init)
        guard parts.count >= 4, let id = parts[3].removingPercentEncoding else {
            return .json(404, #"{"error":{"code":"not_found","message":"no such route"}}"#)
        }
        return lock.withLock {
            guard let index = tokens.firstIndex(where: { $0["id"] as? String == id }) else {
                return .json(404, #"{"error":{"code":"token_not_found","message":"no such token"}}"#)
            }
            if request.method == "DELETE", parts.count == 4 {
                tokens[index]["revoked"] = true
                tokens[index]["state"] = "revoked"
                return .json(200, Self.encode(tokens[index]))
            }
            if request.method == "POST", parts.count == 5, parts[4] == "rotate" {
                if tokens[index]["revoked"] as? Bool == true {
                    return .json(409, #"{"error":{"code":"token_revoked","message":"token is revoked"}}"#)
                }
                return .json(200, Self.encode(["token": Self.secret(), "info": tokens[index]]))
            }
            return .json(404, #"{"error":{"code":"not_found","message":"no such route"}}"#)
        }
    }

    private func modelAction(_ request: FakeRequest, path: String) -> FakeReply {
        let parts = path.split(separator: "/").map(String.init)
        guard request.method == "POST", parts.count == 5, parts[0] == "admin", parts[1] == "api", parts[2] == "models",
            let id = parts[3].removingPercentEncoding
        else { return .json(404, #"{"error":{"code":"not_found","message":"no such route"}}"#) }
        let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]
        return lock.withLock {
            guard let index = models.firstIndex(where: { $0["id"] as? String == id }) else {
                return .json(404, #"{"error":{"code":"not_found","message":"unknown model \#(id)"}}"#)
            }
            switch parts[4] {
            case "load":
                models[index]["state"] = "ready"
                return .json(202, #"{"state":"loading"}"#)
            case "unload":
                models[index]["state"] = "unloaded"
                _ = body?["force"]
                return .json(202, #"{"state":"unloaded"}"#)
            case "pin":
                models[index]["pinned"] = body?["pinned"] as? Bool ?? false
                return .json(200, Self.encode(models[index]))
            case "default":
                for other in models.indices { models[other]["is_default"] = other == index }
                return .json(200, Self.encode(models[index]))
            case "activate":
                for other in models.indices { models[other]["is_default"] = other == index }
                models[index]["state"] = "ready"
                return .json(202, #"{"state":"loading"}"#)
            default:
                return .json(404, #"{"error":{"code":"not_found","message":"no such action"}}"#)
            }
        }
    }

    private func events() -> FakeReply {
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n"
            + "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        let interval = options.snapshotInterval
        return FakeReply(steps: [
            .send(Data(head.utf8)),
            .stream(interval: interval) { [self] index in
                let payload = lock.withLock { () -> String in
                    var totals = overview["totals"] as? [String: Any] ?? [:]
                    totals["tokens_per_second"] = 1000.0 + Double(index % 10) * 25
                    overview["totals"] = totals
                    return Self.encode(["overview": overview, "models": models])
                }
                let event = "event: snapshot\ndata: \(payload)\n\n"
                return Self.chunk(event)
            },
        ])
    }

    public static func chunk(_ text: String) -> Data {
        let body = Data(text.utf8)
        return Data(String(body.count, radix: 16).utf8) + Data("\r\n".utf8) + body + Data("\r\n".utf8)
    }

    private static func parse(_ json: String) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] ?? [:]
    }

    private static func parseArray(_ items: [String]) -> [[String: Any]] {
        items.map(parse)
    }

    private static func encode(_ object: Any) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            return "{}"
        }
        return String(decoding: data, as: UTF8.self)
    }
}
