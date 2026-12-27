import Foundation
import SilicaKit
import SilicaTestSupport

/// In-memory stand-in for the Keychain.
final class InMemorySecretStore: SecretStore, @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String: String] = [:]
    var failWrites = false

    func read(account: String) throws -> Secret? {
        lock.withLock { items[account].map(Secret.init) }
    }

    func write(_ secret: Secret, account: String) throws {
        if failWrites { throw SecretStoreError.keychain(status: -25293) }
        lock.withLock { items[account] = secret.reveal() }
    }

    func delete(account: String) throws {
        lock.withLock { _ = items.removeValue(forKey: account) }
    }

    var accounts: [String] { lock.withLock { Array(items.keys).sorted() } }
    var values: [String] { lock.withLock { Array(items.values) } }
}

final class InMemorySettingsStore: ConnectionSettingsStore, @unchecked Sendable {
    private let lock = NSLock()
    private var settings: ConnectionSettings

    init(_ settings: ConnectionSettings = ConnectionSettings()) {
        self.settings = settings
    }

    func load() -> ConnectionSettings { lock.withLock { settings } }
    func save(_ settings: ConnectionSettings) { lock.withLock { self.settings = settings } }
}

/// Client whose every call is a closure the test sets; unstubbed calls fail loudly.
final class StubClient: AdminClient, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []

    var onOverview: @Sendable () async throws -> Overview = { throw AdminError.configuration("overview unstubbed") }
    var onModels: @Sendable () async throws -> [Model] = { throw AdminError.configuration("models unstubbed") }
    var onRequests: @Sendable () async throws -> [RequestRecord] = {
        throw AdminError.configuration("requests unstubbed")
    }
    var onLoad: @Sendable (String) async throws -> ModelState = { _ in throw AdminError.configuration("load unstubbed")
    }
    var onUnload: @Sendable (String, Bool) async throws -> ModelState = { _, _ in
        throw AdminError.configuration("unload unstubbed")
    }
    var onPin: @Sendable (String, Bool) async throws -> Model = { _, _ in
        throw AdminError.configuration("pin unstubbed")
    }
    var onDefault: @Sendable (String) async throws -> Model = { _ in throw AdminError.configuration("default unstubbed")
    }
    var onActivate: @Sendable (String) async throws -> ModelState = { _ in
        throw AdminError.configuration("activate unstubbed")
    }
    var onRescan: @Sendable () async throws -> RescanResult = { throw AdminError.configuration("rescan unstubbed") }
    var onRouting: @Sendable () async throws -> RoutingState = { throw AdminError.configuration("routing unstubbed") }
    var onCreateRule: @Sendable (RuleBody) async throws -> RoutingRule = { _ in
        throw AdminError.configuration("create unstubbed")
    }
    var onReplaceRule: @Sendable (String, RuleBody) async throws -> RoutingRule = { _, _ in
        throw AdminError.configuration("replace unstubbed")
    }
    var onDeleteRule: @Sendable (String) async throws -> Void = { _ in
        throw AdminError.configuration("delete unstubbed")
    }
    var onOrder: @Sendable ([String]) async throws -> [RoutingRule] = { _ in
        throw AdminError.configuration("order unstubbed")
    }
    var onEnabled: @Sendable (Bool) async throws -> Bool = { _ in throw AdminError.configuration("enabled unstubbed") }
    var onTest: @Sendable (RoutingTestRequest) async throws -> RoutingTestResult = { _ in
        throw AdminError.configuration("test unstubbed")
    }
    var onEvents: @Sendable () -> AsyncThrowingStream<AdminStreamEvent, any Error> = {
        AsyncThrowingStream { $0.finish(throwing: AdminError.configuration("events unstubbed")) }
    }

    /// The hub of this gateway; unset, every hub call fails as it does without a gateway.
    var hubClient: (any HubClient)?
    var hub: any HubClient { hubClient ?? UnavailableHub(error: .admin(.configuration("hub unstubbed"))) }

    var calls: [String] { lock.withLock { log } }
    private func record(_ call: String) { lock.withLock { log.append(call) } }

    func overview() async throws -> Overview {
        record("overview")
        return try await onOverview()
    }

    func models() async throws -> [Model] {
        record("models")
        return try await onModels()
    }

    func requests(limit: Int) async throws -> [RequestRecord] {
        record("requests")
        return try await onRequests()
    }

    func load(modelID: String) async throws -> ModelState {
        record("load \(modelID)")
        return try await onLoad(modelID)
    }

    func unload(modelID: String, force: Bool) async throws -> ModelState {
        record("unload \(modelID) force=\(force)")
        return try await onUnload(modelID, force)
    }

    func pin(modelID: String, pinned: Bool) async throws -> Model {
        record("pin \(modelID) \(pinned)")
        return try await onPin(modelID, pinned)
    }

    func makeDefault(modelID: String) async throws -> Model {
        record("default \(modelID)")
        return try await onDefault(modelID)
    }

    func activate(modelID: String) async throws -> ModelState {
        record("activate \(modelID)")
        return try await onActivate(modelID)
    }

    func rescan() async throws -> RescanResult {
        record("rescan")
        return try await onRescan()
    }

    func routing() async throws -> RoutingState {
        record("routing")
        return try await onRouting()
    }

    func createRule(_ body: RuleBody) async throws -> RoutingRule {
        record("create \(body.name)")
        return try await onCreateRule(body)
    }

    func replaceRule(id: String, _ body: RuleBody) async throws -> RoutingRule {
        record("replace \(id)")
        return try await onReplaceRule(id, body)
    }

    func deleteRule(id: String) async throws {
        record("delete \(id)")
        try await onDeleteRule(id)
    }

    func setRuleOrder(_ order: [String]) async throws -> [RoutingRule] {
        record("order \(order.joined(separator: ","))")
        return try await onOrder(order)
    }

    func setRoutingEnabled(_ enabled: Bool) async throws -> Bool {
        record("enabled \(enabled)")
        return try await onEnabled(enabled)
    }

    func testRouting(_ request: RoutingTestRequest) async throws -> RoutingTestResult {
        record("test")
        return try await onTest(request)
    }

    var onNetwork: @Sendable () async throws -> NetworkStatus = { throw AdminError.configuration("network unstubbed") }
    var onTokens: @Sendable () async throws -> TokenList = { throw AdminError.configuration("tokens unstubbed") }
    var onCreateToken: @Sendable (TokenSpec) async throws -> IssuedToken = { _ in
        throw AdminError.configuration("createToken unstubbed")
    }
    var onRevokeToken: @Sendable (String) async throws -> TokenInfo = { _ in
        throw AdminError.configuration("revokeToken unstubbed")
    }
    var onRotateToken: @Sendable (String, String?) async throws -> IssuedToken = { _, _ in
        throw AdminError.configuration("rotateToken unstubbed")
    }

    func network() async throws -> NetworkStatus {
        record("network")
        return try await onNetwork()
    }

    func tokens() async throws -> TokenList {
        record("tokens")
        return try await onTokens()
    }

    func createToken(_ spec: TokenSpec) async throws -> IssuedToken {
        record("createToken \(spec.label)")
        return try await onCreateToken(spec)
    }

    func revokeToken(id: String) async throws -> TokenInfo {
        record("revokeToken \(id)")
        return try await onRevokeToken(id)
    }

    func rotateToken(id: String, overlap: String?) async throws -> IssuedToken {
        record("rotateToken \(id) \(overlap ?? "-")")
        return try await onRotateToken(id, overlap)
    }

    var onLimits: @Sendable () async throws -> LimitsSnapshot = { throw AdminError.configuration("limits unstubbed") }
    var onSetGlobal: @Sendable (GlobalLimitsPatch) async throws -> GlobalLimitsChange = { _ in
        throw AdminError.configuration("setGlobalLimits unstubbed")
    }
    var onSetModel: @Sendable (String, ModelLimitsPatch) async throws -> ModelLimitsChange = { _, _ in
        throw AdminError.configuration("setModelLimits unstubbed")
    }

    func limits() async throws -> LimitsSnapshot {
        record("limits")
        return try await onLimits()
    }

    func setGlobalLimits(_ patch: GlobalLimitsPatch) async throws -> GlobalLimitsChange {
        record("setGlobalLimits")
        return try await onSetGlobal(patch)
    }

    func resetGlobalLimits() async throws -> GlobalLimitsChange {
        record("resetGlobalLimits")
        return try await onSetGlobal(GlobalLimitsPatch())
    }

    func setModelLimits(id: String, _ patch: ModelLimitsPatch) async throws -> ModelLimitsChange {
        record("setModelLimits \(id)")
        return try await onSetModel(id, patch)
    }

    func resetModelLimits(id: String) async throws -> ModelLimitsChange {
        record("resetModelLimits \(id)")
        return try await onSetModel(id, ModelLimitsPatch())
    }

    func resetCalibration() async throws -> LimitsSnapshot {
        record("resetCalibration")
        return try await onLimits()
    }

    var onResponseCache: @Sendable () async throws -> ResponseCacheStats = {
        throw AdminError.configuration("responseCache unstubbed")
    }
    var onSetResponseCache: @Sendable (ResponseCachePatch) async throws -> ResponseCacheSettings = { _ in
        throw AdminError.configuration("setResponseCacheSettings unstubbed")
    }
    var onClearResponseCache: @Sendable (String?, String?) async throws -> ResponseCacheCleared = { _, _ in
        throw AdminError.configuration("clearResponseCache unstubbed")
    }

    func responseCache() async throws -> ResponseCacheStats {
        record("responseCache")
        return try await onResponseCache()
    }

    func setResponseCacheSettings(_ patch: ResponseCachePatch) async throws -> ResponseCacheSettings {
        record("setResponseCacheSettings")
        return try await onSetResponseCache(patch)
    }

    func clearResponseCache(kind: String?, model: String?) async throws -> ResponseCacheCleared {
        record("clearResponseCache \(kind ?? "-") \(model ?? "-")")
        return try await onClearResponseCache(kind, model)
    }

    func events() -> AsyncThrowingStream<AdminStreamEvent, any Error> {
        record("events")
        return onEvents()
    }
}

/// Transport answering from a closure; records requests.
final class StubTransport: AdminTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var seen: [HTTPRequest] = []
    var handler: @Sendable (HTTPRequest) throws -> HTTPResponse
    var streamHandler: @Sendable (HTTPRequest) throws -> HTTPStreamResponse = { _ in
        throw TransportError.connectionClosed
    }

    init(handler: @escaping @Sendable (HTTPRequest) throws -> HTTPResponse) {
        self.handler = handler
    }

    var requests: [HTTPRequest] { lock.withLock { seen } }

    func send(_ request: HTTPRequest) async throws -> HTTPResponse {
        lock.withLock { seen.append(request) }
        return try handler(request)
    }

    func openStream(_ request: HTTPRequest) async throws -> HTTPStreamResponse {
        lock.withLock { seen.append(request) }
        return try streamHandler(request)
    }

    static func json(_ status: Int = 200, _ body: String, headers: [(String, String)] = []) -> HTTPResponse {
        HTTPResponse(
            head: HTTPResponseHead(status: status, reason: "", headers: HTTPHeaders(headers)), body: Data(body.utf8))
    }
}

/// Connection that replays scripted chunks and records what was sent.
final class ScriptedConnection: ByteConnection, @unchecked Sendable {
    private let lock = NSLock()
    private var chunks: [Data]
    private var written = Data()
    private(set) var closed = false
    let delayBetweenChunks: Double

    init(chunks: [Data], delayBetweenChunks: Double = 0) {
        self.chunks = chunks
        self.delayBetweenChunks = delayBetweenChunks
    }

    var sent: Data { lock.withLock { written } }

    func send(_ data: Data) async throws {
        lock.withLock { written.append(data) }
    }

    func receive() async throws -> Data? {
        if delayBetweenChunks > 0 { try await Task.sleep(for: .seconds(delayBetweenChunks)) }
        return lock.withLock { chunks.isEmpty ? nil : chunks.removeFirst() }
    }

    func close() { lock.withLock { closed = true } }
}

struct ScriptedFactory: ConnectionFactory {
    let connection: ScriptedConnection

    func open() async throws -> any ByteConnection { connection }
}

struct FailingFactory: ConnectionFactory {
    func open() async throws -> any ByteConnection { throw TransportError.connectFailed("refused") }
}

/// Collects values from the runner's callback.
actor Collector<Value: Sendable> {
    private(set) var values: [Value] = []
    func add(_ value: Value) { values.append(value) }
}

/// Sleep that returns at once and records the requested durations.
final class InstantSleeper: @unchecked Sendable {
    static let runawayLimit = 20_000
    private let lock = NSLock()
    private var recorded: [Double] = []

    var delays: [Double] { lock.withLock { recorded } }

    var sleep: EventStreamRunner.Sleep {
        { [self] seconds in
            let count = lock.withLock { () -> Int in
                recorded.append(seconds)
                return recorded.count
            }
            try Task.checkCancellation()
            // A stream nobody stopped would otherwise spin forever and grow `recorded` without bound.
            if count > Self.runawayLimit { throw CancellationError() }
            await Task.yield()
        }
    }
}

func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try AdminJSON.makeDecoder().decode(T.self, from: Data(json.utf8))
}

func makeModel(
    _ id: String, state: ModelState = .unloaded, isDefault: Bool = false, pinned: Bool = false, inflight: Int = 0
) -> Model {
    Model(id: id, path: "/models/\(id)", state: state, pinned: pinned, isDefault: isDefault, inflight: inflight)
}

func makeOverview(running: Int = 0, tokensPerSecond: Double = 0) throws -> Overview {
    var value = try decode(Overview.self, Fixtures.overview)
    value.totals.running = running
    value.totals.tokensPerSecond = tokensPerSecond
    return value
}

// A loaded CI runner can stall a test process for seconds. The limit is spent only when the condition never holds.
let defaultWaitSeconds: Double = 15

func waitUntil(timeout: Double = defaultWaitSeconds, _ condition: @MainActor () -> Bool) async -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if await condition() { return true }
        try? await Task.sleep(for: .milliseconds(5))
    }
    return await condition()
}

/// Defaults that live only in memory. A real suite always leaves a plist in ~/Library/Preferences (the preferences
/// daemon rewrites it a few seconds after the domain is removed), so tests never create one.
final class VolatileDefaults: UserDefaults, @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String: Any] = [:]

    init() { super.init(suiteName: nil)! }

    override func set(_ value: Any?, forKey defaultName: String) {
        lock.withLock { storage[defaultName] = value }
    }

    override func object(forKey defaultName: String) -> Any? { lock.withLock { storage[defaultName] } }
    override func string(forKey defaultName: String) -> String? { object(forKey: defaultName) as? String }
    override func stringArray(forKey defaultName: String) -> [String]? { object(forKey: defaultName) as? [String] }
    override func removeObject(forKey defaultName: String) { lock.withLock { storage[defaultName] = nil } }
}

/// A throwaway defaults object for one test; nothing reaches the disk.
func withTemporaryDefaults<T>(_ body: (UserDefaults) throws -> T) rethrows -> T {
    try body(VolatileDefaults())
}

final class InMemoryServeStore: ServeSettingsStore, @unchecked Sendable {
    private let lock = NSLock()
    private var settings: ServeSettings

    init(_ settings: ServeSettings = ServeSettings()) {
        self.settings = settings
    }

    func load() -> ServeSettings { lock.withLock { settings } }
    func save(_ settings: ServeSettings) { lock.withLock { self.settings = settings } }
}

final class RecordingClipboard: Clipboard, @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String] = []

    var copied: [String] { lock.withLock { items } }

    @MainActor func copy(_ text: String) { lock.withLock { items.append(text) } }

    private var secretItems: [String] = []
    var secrets: [String] { lock.withLock { secretItems } }

    @MainActor func copySecret(_ text: String) {
        lock.withLock {
            items.append(text)
            secretItems.append(text)
        }
    }
}

/// Launcher that must never be used.
struct ForbiddenLauncher: ProcessLauncher {
    func launch(executable: String, arguments: [String], environment: [String: String]) throws -> any RunningChild {
        throw LaunchError.failed("launching is not expected in this test")
    }
}

func testDependencies(
    store: InMemoryServeStore = InMemoryServeStore(), clipboard: RecordingClipboard = RecordingClipboard(),
    launcher: any ProcessLauncher = ForbiddenLauncher(), preflight: any StartPreflight = SkippedPreflight()
) -> ServerDependencies {
    ServerDependencies(
        serveStore: store, clipboard: clipboard, launcher: launcher,
        locator: BinaryLocator(resourceDirectory: nil, searchPath: []),
        modelFiles: MemoryFiles(), commands: FakeCommandRunner(), interfaces: FakeInterfaces(),
        preflight: preflight)
}

/// Records the commands it was asked to run and answers from a queue.
final class FakeCommandRunner: CommandRunner, @unchecked Sendable {
    private let lock = NSLock()
    private var results: [CommandResult]
    private var calls: [[String]] = []

    init(results: [CommandResult] = []) {
        self.results = results
    }

    var invocations: [[String]] { lock.withLock { calls } }

    func run(executable: String, arguments: [String]) async throws -> CommandResult {
        lock.withLock {
            calls.append(arguments)
            return results.isEmpty ? CommandResult(status: 0) : results.removeFirst()
        }
    }
}

struct FakeInterfaces: NetworkInterfaceProvider {
    var addresses: [(interface: String, address: String)] = [("en0", "192.168.1.20")]
    var name = "mac.local"

    func ipv4Addresses() -> [(interface: String, address: String)] { addresses }
    func hostName() -> String { name }
}
