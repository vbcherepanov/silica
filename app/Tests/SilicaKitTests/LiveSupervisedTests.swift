import Darwin
import Foundation
import Testing

@testable import SilicaKit

/// Starts the real gateway through the supervising launcher. Opt-in: needs SILICA_E2E_BIN (the silica binary),
/// SILICA_E2E_MODELS (a directory with one tiny model) and SILICA_E2E_DIR (an empty scratch directory).
private let env = ProcessInfo.processInfo.environment
private let enabled = env["SILICA_E2E_BIN"] != nil && env["SILICA_E2E_MODELS"] != nil && env["SILICA_E2E_DIR"] != nil

@Suite(.enabled(if: enabled), .serialized, .english) struct LiveSupervisedTests {
    let binary = env["SILICA_E2E_BIN"] ?? ""
    let models = env["SILICA_E2E_MODELS"] ?? ""
    let dir = env["SILICA_E2E_DIR"] ?? ""

    func arguments(socket: String, port: Int) -> [String] {
        ["serve", "--port", String(port), "--admin-socket", socket, "--models-dir", models, "--max-num-seqs", "2"]
    }

    func waitForAdmin(_ client: any AdminClient) async -> Bool {
        for _ in 0..<150 {
            if (try? await client.overview()) != nil { return true }
            try? await Task.sleep(for: .milliseconds(200))
        }
        return false
    }

    /// The gateway is the only child of the supervising shell.
    func childPID(of parent: Int32) -> Int32? {
        let pipe = Pipe()
        let pgrep = Process()
        pgrep.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        pgrep.arguments = ["-P", String(parent)]
        pgrep.standardOutput = pipe
        guard (try? pgrep.run()) != nil else { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        pgrep.waitUntilExit()
        return String(decoding: data, as: UTF8.self).split(separator: "\n").compactMap { Int32($0) }.first
    }

    func alive(_ pid: Int32) -> Bool { Darwin.kill(pid, 0) == 0 }

    func eventually(_ condition: () -> Bool) async -> Bool {
        for _ in 0..<100 {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(100))
        }
        return false
    }

    @Test func startServeTokensAndStop() async throws {
        let socket = "\(dir)/admin.sock"
        let child = try SupervisedProcessLauncher().launch(
            executable: binary, arguments: arguments(socket: socket, port: 18_431))
        let wrapper = child.processID
        let client = try DefaultAdminClientFactory().makeClient(for: .local(socketPath: socket))
        #expect(await waitForAdmin(client))
        let network = try await client.network()
        #expect(network.listen.loopback)
        let issued = try await client.createToken(TokenSpec(label: "e2e-token", cidrs: ["10.0.0.0/8"]))
        #expect(issued.token.reveal().hasPrefix("sk-silica-") && issued.info.label == "e2e-token")
        let list = try await client.tokens()
        #expect(list.tokens.contains { $0.id == issued.info.id && $0.state == .active })
        let offline = OfflineTokenBackend(
            files: FileSystemModelAccess(), runner: ProcessCommandRunner(), binary: { binary }, stateDirectory: dir,
            socketPath: socket)
        #expect(try await offline.list().tokens.contains { $0.id == issued.info.id })
        let rotated = try await client.rotateToken(id: issued.info.id, overlap: "10m")
        #expect(rotated.token.reveal() != issued.token.reveal())
        _ = try await client.revokeToken(id: issued.info.id)
        #expect(try await client.tokens().tokens.first { $0.id == issued.info.id }?.state == .revoked)
        child.terminate()
        _ = await child.waitUntilExit()
        #expect(await eventually { !alive(wrapper) })
        let stillAnswering = (try? await client.overview()) != nil
        #expect(!stillAnswering)
    }

    /// The supervisor must take the gateway down when the watched process disappears (the app crashed).
    @Test func gatewayDiesWhenTheWatchedProcessIsKilled() async throws {
        let socket = "\(dir)/orphan.sock"
        let lifeline = Lifeline()
        let launcher = SupervisedProcessLauncher(lifeline: lifeline)
        let child = try launcher.launch(executable: binary, arguments: arguments(socket: socket, port: 18_432))
        let client = try DefaultAdminClientFactory().makeClient(for: .local(socketPath: socket))
        #expect(await waitForAdmin(client))
        let gatewayPID = try #require(childPID(of: child.processID))
        #expect(alive(gatewayPID))
        lifeline.close()
        #expect(await eventually { !alive(child.processID) && !alive(gatewayPID) })
    }
}
