import Foundation
import Observation

public struct CertificateFact: Equatable, Sendable, Identifiable {
    public var key: String
    public var value: String
    public var id: String { key }

    /// Heading for the keys `silica tls status` prints; nil for keys the app does not know.
    public var title: String? {
        switch key {
        case "ca_certificate": Loc.tr("CA certificate file")
        case "ca_sha256": Loc.tr("CA fingerprint (SHA-256)")
        case "ca_valid_until": Loc.tr("CA valid until")
        case "server_certificate": Loc.tr("Server certificate file")
        case "server_sha256": Loc.tr("Server certificate fingerprint (SHA-256)")
        case "server_valid_until": Loc.tr("Server certificate valid until")
        case "server_names": Loc.tr("Server certificate names")
        case "server_ips": Loc.tr("Server certificate addresses")
        default: nil
        }
    }

    /// Dates are shown in the user's format; everything else as printed.
    public var displayValue: String {
        guard key.hasSuffix("_valid_until"), let date = ISO8601DateFormatter().date(from: value) else { return value }
        return Fmt.dateTime(date)
    }
}

public struct CAInitResult: Equatable, Sendable {
    public var certificatePath: String
    public var fingerprint: String
    public var details: [String]
}

@MainActor
@Observable
public final class NetworkViewModel {
    public private(set) var status: NetworkStatus?
    public private(set) var readiness = NetworkReadiness()
    public private(set) var error: String?
    public private(set) var working = false
    public private(set) var lastInit: CAInitResult?
    public private(set) var statusText: String?
    /// `key: value` lines of `silica tls init` / `tls status`, in the order the gateway printed them.
    public private(set) var facts: [CertificateFact] = []
    public private(set) var hostChoices: [HostChoice] = []
    public var extraNames = ""
    public private(set) var message: String?

    private let settings: ServerSettingsViewModel
    private let client: @MainActor () -> any AdminClient
    private let files: any ModelFileAccess
    private let runner: any CommandRunner
    private let locator: BinaryLocator
    private let interfaces: any NetworkInterfaceProvider
    private let stateDirectory: @MainActor () -> String
    private let now: @Sendable () -> Date

    public init(
        settings: ServerSettingsViewModel, client: @escaping @MainActor () -> any AdminClient,
        files: any ModelFileAccess, runner: any CommandRunner, locator: BinaryLocator,
        interfaces: any NetworkInterfaceProvider, stateDirectory: @escaping @MainActor () -> String,
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.settings = settings
        self.client = client
        self.files = files
        self.runner = runner
        self.locator = locator
        self.interfaces = interfaces
        self.stateDirectory = stateDirectory
        self.now = now
        hostChoices = NetworkHosts.choices(interfaces)
        readiness = currentReadiness()
    }

    // MARK: - Mode

    public var isNetworkMode: Bool { !settings.draft.isLoopbackHost }
    public var host: String { settings.draft.host }

    public var requirements: [ExposureRequirement] {
        ServeArguments.exposureRequirements(settings.draft, readiness: readiness)
    }

    public var canEnableNetwork: Bool { requirements.allSatisfy(\.satisfied) }

    public func setThisMacOnly() {
        settings.draft.host = "127.0.0.1"
    }

    /// Switching on is allowed in the form; saving and starting are what the requirements gate.
    public func setNetwork(host: String) {
        settings.draft.host = host
    }

    public func choiceTitle(for address: String) -> String {
        hostChoices.first { $0.address == address }?.title ?? address
    }

    // MARK: - State on disk

    func currentReadiness() -> NetworkReadiness {
        Self.readiness(files: files, stateDirectory: stateDirectory(), now: now())
    }

    /// What a network bind needs, read from the state directory (the same files the gateway checks).
    public static func readiness(files: any ModelFileAccess, stateDirectory: String, now: Date) -> NetworkReadiness {
        let tls = (stateDirectory as NSString).appendingPathComponent("tls")
        func exists(_ name: String) -> Bool {
            ((try? files.read((tls as NSString).appendingPathComponent(name), maxBytes: 1)) ?? nil) != nil
        }
        return NetworkReadiness(
            localCAReady: exists("ca.crt") && exists("server.crt") && exists("server.key"),
            usableTokens: TokensFile.usableCount(files: files, stateDirectory: stateDirectory, now: now))
    }

    public func reload() async {
        readiness = currentReadiness()
        hostChoices = NetworkHosts.choices(interfaces)
        do {
            status = try await client().network()
            error = nil
        } catch is CancellationError {
            return
        } catch {
            status = nil
            // The gateway is not running (or too old): the files above still tell what is ready.
            self.error = nil
            if readiness.localCAReady, facts.isEmpty { await loadFactsQuietly() }
        }
    }

    /// Certificate details are a convenience: when the binary is missing or fails, the panel simply shows none.
    private func loadFactsQuietly() async {
        guard let binary = try? locator.locate(custom: settings.draft.binaryPath),
            let result = try? await runner.run(
                executable: binary, arguments: ["tls", "status", "--state-dir", stateDirectory()]),
            result.succeeded
        else { return }
        facts = Self.parseFacts(result.stdout)
    }

    // MARK: - URLs for clients

    public var baseURLs: [String] {
        if let status, !status.baseURLs.isEmpty { return status.baseURLs }
        let draft = settings.draft
        return NetworkHosts.baseURLs(host: draft.host, port: draft.port, provider: interfaces)
    }

    public func snippets(for baseURL: String) -> [ClientSnippet] {
        ClientSnippets.make(baseURL: baseURL)
    }

    // MARK: - Local CA (runs the gateway binary; the app never touches trust settings)

    public func initializeCA() async {
        await runTLS { binary, dir in
            var args = ["tls", "init", "--state-dir", dir]
            for item in Self.split(self.extraNames) {
                args += [Self.isIP(item) ? "--ip" : "--name", item]
            }
            let result = try await self.runner.run(executable: binary, arguments: args)
            guard result.succeeded else { throw AdminError.commandFailed(message: result.failureText) }
            self.lastInit = Self.parseInit(result.stdout)
            self.facts = Self.parseFacts(result.stdout)
        }
    }

    public func loadStatusText() async {
        await runTLS { binary, dir in
            let result = try await self.runner.run(
                executable: binary, arguments: ["tls", "status", "--state-dir", dir])
            guard result.succeeded else { throw AdminError.commandFailed(message: result.failureText) }
            self.statusText = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            self.facts = Self.parseFacts(result.stdout)
        }
    }

    static func parseFacts(_ output: String) -> [CertificateFact] {
        output.split(whereSeparator: \.isNewline).compactMap { raw in
            let line = raw.trimmingCharacters(in: .whitespaces)
            guard let colon = line.firstIndex(of: ":") else { return nil }
            let key = String(line[..<colon])
            guard !key.isEmpty, key.allSatisfy({ $0.isLowercase || $0 == "_" || $0.isNumber }) else { return nil }
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            return CertificateFact(key: key, value: value)
        }
    }

    /// The CA certificate as PEM, from `silica tls ca`.
    public func caPEM() async throws -> String {
        let binary = try locator.locate(custom: settings.draft.binaryPath)
        let result = try await runner.run(
            executable: binary, arguments: ["tls", "ca", "--state-dir", stateDirectory()])
        guard result.succeeded, result.stdout.contains("BEGIN CERTIFICATE") else {
            throw AdminError.commandFailed(message: result.failureText)
        }
        return result.stdout
    }

    private func runTLS(_ work: (String, String) async throws -> Void) async {
        working = true
        message = nil
        defer { working = false }
        do {
            let binary = try locator.locate(custom: settings.draft.binaryPath)
            try await work(binary, stateDirectory())
            error = nil
            await reload()
        } catch {
            self.error = ModelsViewModel.message(of: error)
        }
    }

    static func split(_ text: String) -> [String] {
        text.split(whereSeparator: { $0 == "," || $0 == " " || $0.isNewline }).map(String.init)
    }

    static func isIP(_ text: String) -> Bool {
        var v4 = in_addr()
        var v6 = in6_addr()
        return inet_pton(AF_INET, text, &v4) == 1 || inet_pton(AF_INET6, text, &v6) == 1
    }

    static func parseInit(_ output: String) -> CAInitResult {
        var path = ""
        var fingerprint = ""
        var details: [String] = []
        for raw in output.split(whereSeparator: \.isNewline) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("ca_certificate:") {
                path = line.dropFirst("ca_certificate:".count).trimmingCharacters(in: .whitespaces)
            } else if line.hasPrefix("ca_sha256:") {
                fingerprint = line.dropFirst("ca_sha256:".count).trimmingCharacters(in: .whitespaces)
            } else if !line.isEmpty {
                details.append(line)
            }
        }
        return CAInitResult(certificatePath: path, fingerprint: fingerprint, details: details)
    }
}
