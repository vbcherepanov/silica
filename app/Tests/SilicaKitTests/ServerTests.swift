import Darwin
import Foundation
import Testing

@testable import SilicaKit

@Suite(.english) struct ServeArgumentsTests {
    let socket = "/tmp/a.sock"

    func plan(_ settings: ServeSettings, readiness: NetworkReadiness = NetworkReadiness()) throws -> ServeLaunchPlan {
        try ServeArguments.plan(settings: settings, adminSocket: socket, readiness: readiness)
    }

    @Test func defaultsProduceLoopbackServerWithoutKeysOnTheCommandLine() throws {
        let plan = try plan(ServeSettings())
        #expect(
            plan.arguments.starts(with: ["serve", "-host", "127.0.0.1", "-port", "8000", "-admin-socket", socket]))
        #expect(plan.arguments.contains("-gpu-memory-utilization") && !plan.arguments.contains("-memory-limit"))
        #expect(plan.arguments.contains("-require-available-memory=true"))
        #expect(!plan.arguments.contains("-config") && !plan.arguments.contains("-api-key"))
    }

    @Test func everyOperatorOption() throws {
        var s = ServeSettings()
        s.modelDirs = ["/m/a", "/m/b"]
        s.host = "localhost"
        s.port = 9000
        s.memoryLimitGiB = 40
        s.swapLimitGiB = 0
        s.maxNumSeqs = 8
        s.kvBudgetGiB = 6.5
        s.maxModelLen = 4096
        s.maxQueue = 100
        s.idleTTLMinutes = 15
        s.requireAvailableMemory = false
        s.logLevel = .debug
        s.enginePython = "/py"
        s.cacheDir = "/cache"
        s.allowCIDRs = ["10.0.0.0/8"]
        let args = try plan(s).arguments
        let pairs: [(String, String)] = [
            ("-port", "9000"), ("-memory-limit", "40960MiB"), ("-swap-limit", "0"), ("-max-num-seqs", "8"),
            ("-kv-budget", "6656MiB"), ("-max-model-len", "4096"), ("-max-queue", "100"), ("-idle-ttl", "15m"),
            ("-log-level", "debug"), ("-engine-python", "/py"), ("-cache-dir", "/cache"), ("-allow-cidr", "10.0.0.0/8"),
        ]
        for (flag, value) in pairs {
            let index = try #require(args.firstIndex(of: flag), "\(flag)")
            #expect(args[index + 1] == value, "\(flag)")
        }
        #expect(args.contains("-require-available-memory=false") && !args.contains("-gpu-memory-utilization"))
        #expect(args.filter { $0 == "-models-dir" }.count == 2)
    }

    @Test func swapLimitIsLeftToTheGatewayUnlessSet() throws {
        #expect(!(try plan(ServeSettings()).arguments.contains("-swap-limit")))
        var s = ServeSettings()
        s.swapLimitGiB = 2
        let args = try plan(s).arguments
        let index = try #require(args.firstIndex(of: "-swap-limit"))
        #expect(args[index + 1] == "2048MiB")
    }

    @Test func savedLegacyDefaultSwapLimitBecomesAutomatic() throws {
        let legacy = try JSONDecoder().decode(ServeSettings.self, from: Data(#"{"swapLimitGiB":1}"#.utf8))
        #expect(legacy.swapLimitGiB == nil)
        let chosen = try JSONDecoder().decode(ServeSettings.self, from: Data(#"{"swapLimitGiB":4}"#.utf8))
        #expect(chosen.swapLimitGiB == 4)
        let off = try JSONDecoder().decode(ServeSettings.self, from: Data(#"{"swapLimitGiB":0}"#.utf8))
        #expect(off.swapLimitGiB == 0)
    }

    @Test func allowedHostsAreNotPassedWhenEmpty() throws {
        #expect(!(try plan(ServeSettings()).arguments.contains("-allowed-hosts")))
    }

    @Test func allowedHostsArePassedOneFlagPerNameAfterTheNetworkFlags() throws {
        var s = ServeSettings()
        s.allowCIDRs = ["10.0.0.0/8"]
        s.allowedHosts = ["host.docker.internal"]
        let one = try plan(s).arguments
        let index = try #require(one.firstIndex(of: "-allowed-hosts"))
        #expect(one[index + 1] == "host.docker.internal" && index > one.firstIndex(of: "-allow-cidr") ?? .max)
        s.allowedHosts = ["host.docker.internal", "mac.local", "192.168.1.5"]
        let several = try plan(s).arguments
        let tail = Array(several.suffix(6))
        #expect(
            tail == [
                "-allowed-hosts", "host.docker.internal", "-allowed-hosts", "mac.local", "-allowed-hosts",
                "192.168.1.5",
            ])
    }

    @Test func allowedHostsSurviveARoundTripAndOldSettingsDecodeWithout() throws {
        var s = ServeSettings()
        s.allowedHosts = ["a.test", "b.test"]
        let back = try JSONDecoder().decode(ServeSettings.self, from: JSONEncoder().encode(s))
        #expect(back == s)
        let old = try JSONDecoder().decode(ServeSettings.self, from: Data(#"{"port":9000}"#.utf8))
        #expect(old.allowedHosts.isEmpty && old.port == 9000)
    }

    @Test func allowedHostsAreTrimmedLowercasedAndDeduplicated() throws {
        let names = try ServeArguments.allowedHosts(
            from: " Host.Docker.Internal, mac.local\n192.168.1.5  host.docker.internal,,\t::1 FE80::1 ")
        #expect(names == ["host.docker.internal", "mac.local", "192.168.1.5", "::1", "fe80::1"])
        #expect(try ServeArguments.allowedHosts(from: " ,\n ").isEmpty)
    }

    @Test(arguments: [
        "http://host", "host:8080", "host/path", "*.local", "*", "-bad.test", "bad-.test", "a..b", "host.",
        "under_score",
        "[::1]", "münchen.test", "1.2.3.4:80", "a?b",
    ])
    func badAllowedHostsNameTheFirstBadValue(_ bad: String) {
        #expect(throws: ServeSettingsError.invalidAllowedHost(bad)) {
            try ServeArguments.allowedHosts(from: "good.test \(bad) other.test")
        }
        var s = ServeSettings()
        s.allowedHosts = [bad]
        #expect(throws: ServeSettingsError.invalidAllowedHost(bad)) { try plan(s) }
    }

    @Test(arguments: ["", "bad host", "h;rm", "http://h"])
    func badHosts(_ host: String) {
        var s = ServeSettings()
        s.host = host
        #expect(throws: ServeSettingsError.invalidHost) { try plan(s) }
    }

    @Test func numberValidation() {
        func broken(_ edit: (inout ServeSettings) -> Void) -> ServeSettingsError? {
            var s = ServeSettings()
            edit(&s)
            do { _ = try plan(s) } catch let error as ServeSettingsError { return error } catch { return nil }
            return nil
        }
        #expect(broken { $0.port = 0 } == .invalidPort)
        #expect(broken { $0.port = 70000 } == .invalidPort)
        #expect(broken { $0.maxNumSeqs = 0 } == .invalidNumber("Parallel sequences"))
        #expect(broken { $0.swapLimitGiB = -1 } == .invalidNumber("Swap limit"))
        #expect(broken { $0.memoryLimitGiB = 0 } == .invalidNumber("Memory limit"))
        #expect(broken { $0.memoryUtilization = 1.5 } == .invalidNumber("Memory utilization"))
        #expect(broken { $0.kvBudgetGiB = 0 } == .invalidNumber("KV budget"))
        #expect(broken { $0.maxModelLen = 0 } == .invalidNumber("Context length"))
        #expect(broken { $0.allowCIDRs = ["10.0.0.0"] } == .invalidCIDR("10.0.0.0"))
        #expect(broken { $0.allowCIDRs = ["10.0.0.0/40"] } == .invalidCIDR("10.0.0.0/40"))
        #expect(
            ServeArguments.isCIDR("fe80::/10") && ServeArguments.isCIDR("192.168.0.0/16")
                && !ServeArguments.isCIDR("x/8"))
    }

    @Test func loopbackNeedsNothing() {
        for host in ["127.0.0.1", "::1", "localhost", "LOCALHOST"] {
            var s = ServeSettings()
            s.host = host
            #expect(ServeArguments.exposureRequirements(s, readiness: NetworkReadiness()).isEmpty)
        }
    }

    @Test func exposedHostNeedsCertificateAndToken() throws {
        var s = ServeSettings()
        s.host = "0.0.0.0"
        #expect(throws: ServeSettingsError.self) { try plan(s) }
        #expect(throws: ServeSettingsError.self) { try plan(s, readiness: NetworkReadiness(localCAReady: true)) }
        #expect(throws: ServeSettingsError.self) { try plan(s, readiness: NetworkReadiness(usableTokens: 1)) }
        let ok = try plan(s, readiness: NetworkReadiness(localCAReady: true, usableTokens: 1))
        #expect(ok.arguments.starts(with: ["serve", "-host", "0.0.0.0"]))
        #expect(!ok.arguments.contains("-tls-cert"))
    }

    @MainActor @Test func unknownGatewayRefusalIsGenericWithItsOwnWordsAsDetail() {
        let failure = ServerController.failure("exited with code 1", lastLines: ["no usable token configured"])
        #expect(failure.text.contains("code 1") && !failure.text.contains("no usable token configured"))
        #expect(failure.detail == "no usable token configured")
    }

    @MainActor @Test func knownGatewayRefusalIsTranslated() {
        let failure = ServerController.failure(
            "exited with code 1", lastLines: ["a non-loopback server.host needs TLS: run `silica tls init`"])
        #expect(failure.text.contains("no certificate") && failure.detail?.contains("silica tls init") == true)
    }

    @Test func clientHostMapsWildcards() {
        var s = ServeSettings()
        s.host = "0.0.0.0"
        #expect(s.clientHost == "127.0.0.1")
        s.host = "mac.local"
        #expect(s.clientHost == "mac.local")
    }
}

@Suite(.english) struct LogAndLocatorTests {
    struct FakeChecker: ExecutableChecker {
        let executable: Set<String>
        func isExecutableFile(_ path: String) -> Bool { executable.contains(path) }
    }

    @Test func slogLineIsParsed() {
        let line = LogParser.parse(
            ChildOutput(
                stream: .stderr,
                line:
                    #"{"time":"2026-12-11T10:00:00Z","level":"WARN","msg":"swap eviction","model":"a","growth":123,"certificate_sha256":"ab"}"#
            ), id: 1)
        #expect(line.level == .warn && line.message == "swap eviction" && line.time == "2026-12-11T10:00:00Z")
        #expect(line.attributes == "certificate_sha256=ab growth=123 model=a")
    }

    @Test func plainLinesKeepTextAndStreamLevel() {
        #expect(LogParser.parse(ChildOutput(stream: .stdout, line: "hello"), id: 0).level == .info)
        #expect(LogParser.parse(ChildOutput(stream: .stderr, line: "panic: x"), id: 0).level == .warn)
        #expect(LogParser.parse(ChildOutput(stream: .stdout, line: "{broken"), id: 0).message == "{broken")
    }

    @MainActor @Test func filterSearchAndCapacity() {
        let log = ServerLog()
        func add(_ level: String, _ msg: String) {
            log.append(ChildOutput(stream: .stdout, line: #"{"level":"\#(level)","msg":"\#(msg)"}"#))
        }
        add("DEBUG", "d"); add("INFO", "i"); add("WARN", "w"); add("ERROR", "e")
        #expect(log.visible.map(\.message) == ["i", "w", "e"])
        log.minimumLevel = .error
        #expect(log.visible.map(\.message) == ["e"])
        log.minimumLevel = .debug
        log.searchText = "W"
        #expect(log.visible.map(\.message) == ["w"])
        log.searchText = ""
        for index in 0..<(ServerLog.capacity + 10) { log.append(ChildOutput(stream: .stdout, line: "n\(index)")) }
        #expect(log.lines.count == ServerLog.capacity && log.lines.last?.raw == "n\(ServerLog.capacity + 9)")
        log.clear()
        #expect(log.lines.isEmpty)
    }

    @Test func lineSplitterHandlesPartialLinesAndCRLF() {
        var splitter = LineSplitter()
        #expect(splitter.feed(Data("ab".utf8)).isEmpty)
        #expect(splitter.feed(Data("c\r\nde\nf".utf8)) == ["abc", "de"])
        #expect(splitter.flush() == "f" && splitter.flush() == nil)
        var utf8 = LineSplitter()
        let bytes = Array("é\n".utf8)
        #expect(utf8.feed(Data([bytes[0]])).isEmpty)
        #expect(utf8.feed(Data(bytes[1...])) == ["é"])
    }

    @Test func locatorOrder() throws {
        let checker = FakeChecker(executable: ["/app/Resources/silica", "/usr/local/bin/silica", "/custom/silica"])
        let locator = BinaryLocator(
            checker: checker, resourceDirectory: "/app/Resources", searchPath: ["/opt/bin", "/usr/local/bin"])
        #expect(try locator.locate(custom: "") == "/app/Resources/silica")
        #expect(try locator.locate(custom: "/custom/silica") == "/custom/silica")
        let pathOnly = BinaryLocator(
            checker: checker, resourceDirectory: nil, searchPath: ["/opt/bin", "/usr/local/bin"])
        #expect(try pathOnly.locate(custom: "") == "/usr/local/bin/silica")
    }

    @Test func locatorFailures() {
        let none = BinaryLocator(checker: FakeChecker(executable: []), resourceDirectory: "/r", searchPath: ["/b"])
        #expect(throws: BinaryLocatorError.notFound(searched: ["/r/silica", "/b/silica"])) {
            try none.locate(custom: "")
        }
        #expect(throws: BinaryLocatorError.customPathNotExecutable("/x/silica")) {
            try none.locate(custom: "/x/silica")
        }
    }
}

/// Runs real child processes (shell scripts), never a model or the gateway.
@MainActor
@Suite(.serialized, .english) struct ServerControllerTests {
    let directory: String
    let socket: String

    init() throws {
        directory = NSTemporaryDirectory() + "silica-fake-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        socket = directory + "/admin.sock"
    }

    func script(_ body: String) throws -> String {
        let path = directory + "/silica"
        try "#!/bin/sh\n\(body)\n".write(toFile: path, atomically: true, encoding: .utf8)
        chmod(path, 0o755)
        return path
    }

    /// Creates the "socket" marker as soon as it runs, like a gateway that is up.
    static let serving = """
        sock=""; prev=""
        for a in "$@"; do if [ "$prev" = "-admin-socket" ]; then sock="$a"; fi; prev="$a"; done
        echo '{"time":"t","level":"INFO","msg":"listening","port":8000}'
        echo 'plain stderr line' >&2
        touch "$sock"
        while :; do sleep 0.05; done
        """

    func controller(
        script path: String, settings: ServeSettings = ServeSettings(),
        readiness: NetworkReadiness = NetworkReadiness(),
        launcher: any ProcessLauncher = FoundationProcessLauncher(), grace: Double = 0.4, startTimeout: Double = 5,
        probe: (@Sendable () async -> Bool)? = nil
    ) -> ServerController {
        var configured = settings
        configured.binaryPath = path
        let socket = socket
        return ServerController(
            launcher: launcher, locator: BinaryLocator(), readiness: { readiness }, settings: { configured },
            adminSocket: { socket }, probe: probe ?? { FileManager.default.fileExists(atPath: socket) }, grace: grace,
            startTimeout: startTimeout)
    }

    func alive(_ pid: Int32) -> Bool { kill(pid, 0) == 0 }

    func cleanup() { try? FileManager.default.removeItem(atPath: directory) }

    @Test func startCapturesLogsAndStopLeavesNoProcess() async throws {
        defer { cleanup() }
        let server = controller(script: try script(Self.serving))
        #expect(await server.start())
        guard case .running(let pid) = server.state else {
            Issue.record("state \(server.state)")
            return
        }
        #expect(alive(pid))
        #expect(await waitUntil { server.log.lines.count >= 2 })
        #expect(server.log.lines.contains { $0.message == "listening" && $0.level == .info })
        #expect(server.log.lines.contains { $0.raw == "plain stderr line" && $0.stream == .stderr })
        await server.stop()
        #expect(server.state == .stopped)
        #expect(!alive(pid))
    }

    @Test func childThatIgnoresSIGTERMIsKilledAfterTheGracePeriod() async throws {
        defer { cleanup() }
        let server = controller(script: try script("trap '' TERM\n" + Self.serving), grace: 0.5)
        #expect(await server.start())
        guard case .running(let pid) = server.state else { Issue.record("state \(server.state)"); return }
        let began = Date()
        await server.stop()
        #expect(Date().timeIntervalSince(began) >= 0.45)
        #expect(!alive(pid) && server.state == .stopped)
    }

    @Test func wellBehavedChildIsNotKilledEarlyOrLate() async throws {
        defer { cleanup() }
        let server = controller(script: try script(Self.serving), grace: 30)
        #expect(await server.start())
        let began = Date()
        await server.stop()
        #expect(Date().timeIntervalSince(began) < 5)
    }

    @Test func quitTerminatesTheChild() async throws {
        defer { cleanup() }
        let server = controller(script: try script("trap '' TERM\n" + Self.serving), grace: 0.3)
        #expect(await server.start())
        guard case .running(let pid) = server.state else { Issue.record("state \(server.state)"); return }
        await server.shutdownForQuit()
        #expect(!alive(pid) && server.state == .stopped)
    }

    @Test func attachesInsteadOfStartingASecondServer() async throws {
        defer { cleanup() }
        FileManager.default.createFile(atPath: socket, contents: nil)
        let spy = SpyLauncher()
        let server = controller(script: try script(Self.serving), launcher: spy)
        #expect(await server.start())
        #expect(server.state == .attached && spy.launches == 0)
        await server.stop()
        #expect(server.state == .stopped && spy.launches == 0)
    }

    @Test func earlyExitIsReportedWithTheExitCode() async throws {
        defer { cleanup() }
        let server = controller(script: try script("echo boom >&2\nexit 3"))
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(message.contains("code 3"))
        #expect(await waitUntil { server.log.lines.contains { $0.raw == "boom" } })
    }

    @Test func serverThatNeverAnswersIsTerminated() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(
            script: try script("while :; do sleep 0.05; done"), launcher: spy, grace: 0.3, startTimeout: 0.6)
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(message.contains("did not answer"))
        let pid = try #require(spy.lastPID)
        #expect(await waitUntil { !alive(pid) })
    }

    @Test func stopDuringTheFirstProbeLeavesNothingRunning() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let socket = socket
        let server = controller(
            script: try script(Self.serving), launcher: spy,
            probe: {
                try? await Task.sleep(for: .milliseconds(300))
                return FileManager.default.fileExists(atPath: socket)
            })
        let starting = Task { await server.start() }
        #expect(await waitUntil { server.state == .starting })
        await server.stop()
        #expect(await starting.value == false)
        #expect(server.state == .stopped && spy.launches == 0)
        #expect(server.state.canStart)
    }

    @Test func stopWhileWaitingForReadinessTerminatesTheChild() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(
            script: try script("while :; do sleep 0.05; done"), launcher: spy, grace: 0.3, startTimeout: 5)
        let starting = Task { await server.start() }
        #expect(await waitUntil { spy.lastPID != nil })
        await server.stop()
        #expect(await starting.value == false)
        let pid = try #require(spy.lastPID)
        #expect(await waitUntil { !alive(pid) } && server.state == .stopped)
    }

    @Test func slowProbesCountAgainstTheStartTimeout() async throws {
        defer { cleanup() }
        let server = controller(
            script: try script("while :; do sleep 0.05; done"), grace: 0.3, startTimeout: 1,
            probe: {
                try? await Task.sleep(for: .milliseconds(500))
                return false
            })
        let began = Date()
        #expect(await server.start() == false)
        #expect(Date().timeIntervalSince(began) < 2.5)
        guard case .failed(let message) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(message.contains("did not answer") && message.contains("its log is empty"))
    }

    @Test func aTimeoutAfterSomeOutputDoesNotClaimTheLogIsEmpty() async throws {
        defer { cleanup() }
        let server = controller(
            script: try script("echo starting\nwhile :; do sleep 0.05; done"), grace: 0.3, startTimeout: 1,
            probe: { false })
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(message.contains("did not answer") && !message.contains("empty"))
    }

    @Test func probeThatNeverAnswersIsGivenUp() async {
        let began = Date()
        let answered = await AppModel.answers(within: 0.2) {
            try? await Task.sleep(for: .seconds(30))
            return true
        }
        #expect(!answered && Date().timeIntervalSince(began) < 2)
    }

    @Test func missingBinaryFailsWithoutLaunching() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(script: directory + "/nope", launcher: spy)
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("state"); return }
        #expect(message.contains("not an executable") && spy.launches == 0)
    }

    @Test func invalidSettingsAreRejectedBeforeLaunch() async throws {
        defer { cleanup() }
        var settings = ServeSettings()
        settings.port = 0
        let spy = SpyLauncher()
        let server = controller(script: try script(Self.serving), settings: settings, launcher: spy)
        #expect(await server.start() == false && spy.launches == 0)
        #expect(server.state == .failed(ServeSettingsError.invalidPort.errorDescription ?? ""))
        #expect(server.state.canStart)
    }

    @Test func nothingSecretIsPutOnTheCommandLine() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(script: try script(Self.serving), launcher: spy)
        #expect(await server.start())
        let args = try #require(spy.lastArguments)
        #expect(!args.contains("-config") && !args.contains("-api-key") && !args.contains("-admin-key"))
        await server.stop()
    }

    @Test func refusalOfTheGatewayIsShownToTheOperator() async throws {
        defer { cleanup() }
        let server = controller(script: try script("echo 'network bind needs a token' >&2\nexit 1"))
        #expect(await server.start() == false)
        guard case .failed(let message) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(!message.contains("network bind needs a token"))
        #expect(server.failureDetail == "network bind needs a token")
    }

    @Test func startWhileRunningIsIgnored() async throws {
        defer { cleanup() }
        let spy = SpyLauncher()
        let server = controller(script: try script(Self.serving), launcher: spy)
        #expect(await server.start())
        #expect(await server.start() == false)
        #expect(spy.launches == 1)
        await server.stop()
    }

    @Test func restartGivesANewProcess() async throws {
        defer { cleanup() }
        let server = controller(script: try script(Self.serving))
        #expect(await server.start())
        guard case .running(let first) = server.state else { Issue.record("state"); return }
        try? FileManager.default.removeItem(atPath: socket)
        await server.restart()
        guard case .running(let second) = server.state else { Issue.record("state \(server.state)"); return }
        #expect(first != second && !alive(first) && alive(second))
        await server.stop()
    }
}

/// Wraps the real launcher and records what was launched.
final class SpyLauncher: ProcessLauncher, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    private var arguments: [String]?
    private var pid: Int32?
    private var variables: [String: String]?

    var launches: Int { lock.withLock { count } }
    var lastEnvironment: [String: String]? { lock.withLock { variables } }
    var lastArguments: [String]? { lock.withLock { arguments } }
    var lastPID: Int32? { lock.withLock { pid } }

    func launch(executable: String, arguments: [String], environment: [String: String]) throws -> any RunningChild {
        let child = try FoundationProcessLauncher().launch(
            executable: executable, arguments: arguments, environment: environment)
        lock.withLock {
            count += 1
            self.arguments = arguments
            variables = environment
            pid = child.processID
        }
        return child
    }
}

@Suite(.serialized, .english) struct SupervisorTests {
    let directory: String

    init() throws {
        directory = NSTemporaryDirectory() + "silica-sup-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
    }

    func cleanup() { try? FileManager.default.removeItem(atPath: directory) }

    func alive(_ pid: Int32) -> Bool { kill(pid, 0) == 0 }

    func script(_ body: String) throws -> String {
        let path = directory + "/gateway"
        try "#!/bin/sh\n\(body)\n".write(toFile: path, atomically: true, encoding: .utf8)
        chmod(path, 0o755)
        // A process forked by a parallel test can briefly hold the just-written file open (ETXTBSY on exec).
        Thread.sleep(forTimeInterval: 0.1)
        return path
    }

    func readPID(_ name: String) async -> Int32? {
        let path = directory + "/" + name
        for _ in 0..<200 {
            if let text = try? String(contentsOfFile: path, encoding: .utf8),
                let pid = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines))
            {
                return pid
            }
            try? await Task.sleep(for: .milliseconds(25))
        }
        return nil
    }

    @Test func gatewayIsStoppedWhenTheAppDies() async throws {
        defer { cleanup() }
        let lifeline = Lifeline()
        let gateway = try script("echo $$ > \"\(directory)/pid\"\nwhile :; do sleep 0.05; done")
        let launcher = SupervisedProcessLauncher(lifeline: lifeline, graceSeconds: 1)
        let child = try launcher.launch(executable: gateway, arguments: [])
        let pid = try #require(await readPID("pid"))
        #expect(alive(pid) && child.isRunning)
        try await Task.sleep(for: .milliseconds(600))
        #expect(alive(pid) && child.isRunning, "the lifeline is still open, so the gateway must keep running")
        lifeline.close()
        _ = await child.waitUntilExit()
        #expect(!alive(pid))
    }

    /// The app's read end of the log pipe is gone (crash). A gateway with Go's SIGPIPE behaviour (default
    /// disposition, dies on EPIPE to fd 1 or 2) must still finish its work.
    @Test func gatewaySurvivesTheAppsLogPipeBreaking() async throws {
        defer { cleanup() }
        let lifeline = Lifeline()
        let gateway = try script(
            "perl -e '$| = 1; $SIG{PIPE} = \"DEFAULT\"; sleep 1; print STDOUT \"late line\\n\"; print STDERR \"late err\\n\"; "
                + "open(F, \">\(directory)/alive\"); print F \"yes\"; close(F)'")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: SupervisedProcessLauncher.shell)
        process.arguments = ["-c", SupervisedProcessLauncher.script, "silica-supervisor", "10", gateway]
        process.standardInput = lifeline.readEnd
        let out = Pipe()
        process.standardOutput = out
        process.standardError = out
        try process.run()
        try out.fileHandleForReading.close()
        process.waitUntilExit()
        #expect(FileManager.default.fileExists(atPath: directory + "/alive"))
        lifeline.close()
    }

    @Test func gatewayThatIgnoresSIGTERMIsKilledAfterTheGracePeriod() async throws {
        defer { cleanup() }
        let lifeline = Lifeline()
        let gateway = try script("trap '' TERM\necho $$ > \"\(directory)/pid\"\nwhile :; do sleep 0.05; done")
        let launcher = SupervisedProcessLauncher(lifeline: lifeline, graceSeconds: 0.5)
        let child = try launcher.launch(executable: gateway, arguments: [])
        let pid = try #require(await readPID("pid"))
        let started = Date()
        lifeline.close()
        _ = await child.waitUntilExit()
        #expect(!alive(pid))
        #expect(Date().timeIntervalSince(started) >= 0.4)
    }

    @Test func terminateIsForwardedAndKillIsImmediate() async throws {
        defer { cleanup() }
        let gateway = try script("trap '' TERM\necho $$ > \"\(directory)/pid\"\nwhile :; do sleep 0.05; done")
        let launcher = SupervisedProcessLauncher(graceSeconds: 30)
        let child = try launcher.launch(executable: gateway, arguments: [])
        let pid = try #require(await readPID("pid"))
        child.terminate()
        try await Task.sleep(for: .milliseconds(300))
        #expect(alive(pid), "the gateway ignores TERM, so it is still up inside the grace period")
        child.kill()
        _ = await child.waitUntilExit()
        #expect(!alive(pid))
    }

    @Test func exitCodeAndOutputOfTheGatewayPassThrough() async throws {
        defer { cleanup() }
        let gateway = try script("echo out-line\necho err-line >&2\nexit 7")
        let child = try SupervisedProcessLauncher().launch(executable: gateway, arguments: ["--flag"])
        var seen: [String] = []
        for await output in child.output { seen.append(output.line) }
        let exit = await child.waitUntilExit()
        #expect(exit == .code(7), "exit \(exit)")
        #expect(Set(seen) == ["out-line", "err-line"], "seen \(seen)")
    }

    @Test func argumentsReachTheGatewayUnchanged() async throws {
        defer { cleanup() }
        let gateway = try script("printf '%s|' \"$@\" > \"\(directory)/args\"")
        let child = try SupervisedProcessLauncher().launch(
            executable: gateway, arguments: ["serve", "-host", "a b", "-x=$HOME;ls"])
        _ = await child.waitUntilExit()
        let text = try String(contentsOfFile: directory + "/args", encoding: .utf8)
        #expect(text == "serve|-host|a b|-x=$HOME;ls|")
    }
}

@MainActor
@Suite(.english) struct ServerActionRuleTests {
    @Test func oneRuleForEveryEntryPoint() {
        #expect(!ServerAction.needsConfirmation(runningRequests: 0))
        #expect(ServerAction.needsConfirmation(runningRequests: 1))
    }

    @Test func mainWindowActionsAskWhileRequestsRun() async throws {
        let client = StubClient()
        client.onOverview = { try makeOverview(running: 2) }
        client.onModels = { [] }
        client.onEvents = { AsyncThrowingStream { $0.yield(.opened) } }
        client.onTokens = { TokenList(tokens: []) }
        let app = AppModel(
            settingsStore: InMemorySettingsStore(), secrets: InMemorySecretStore(),
            factory: RecordingFactory(client: client), dependencies: testDependencies())
        await app.connect()
        app.requestServerAction(.restart)
        #expect(app.serverPrompt == ServerActionPrompt(action: .restart, runningRequests: 2))
        app.cancelServerPrompt()
        #expect(app.serverPrompt == nil)
        app.disconnect()
    }
}
