import Foundation
import SilicaTestSupport
import Testing

@testable import SilicaKit

private func stream(
    _ events: [AdminStreamEvent], thenFail error: (any Error)? = nil, thenHang: Bool = false
) -> AsyncThrowingStream<AdminStreamEvent, any Error> {
    AsyncThrowingStream { continuation in
        for event in events { continuation.yield(event) }
        if let error {
            continuation.finish(throwing: error)
        } else if !thenHang {
            continuation.finish()
        }
    }
}

private func runUntil(
    _ runner: EventStreamRunner, stopWhen predicate: @escaping @Sendable ([StreamUpdate]) -> Bool
) async -> [StreamUpdate] {
    let collector = Collector<StreamUpdate>()
    let task = Task {
        await runner.run { update in await collector.add(update) }
    }
    let deadline = Date().addingTimeInterval(5)
    while Date() < deadline {
        if predicate(await collector.values) { break }
        try? await Task.sleep(for: .milliseconds(2))
    }
    task.cancel()
    await task.value
    return await collector.values
}

@Suite(.english) struct EventStreamRunnerTests {
    let snapshot = try! decode(Snapshot.self, Fixtures.snapshot)

    @Test func backoffSequence() {
        let policy = EventStreamPolicy()
        #expect((1...7).map { policy.delay(afterFailures: $0) } == [0.5, 1, 2, 4, 8, 10, 10])
    }

    @Test func liveThenDropReconnectsWithBackoff() async {
        let client = StubClient()
        let attempts = Collector<Int>()
        let snapshot = snapshot
        client.onEvents = {
            let n = client.calls.filter { $0 == "events" }.count
            Task { await attempts.add(n) }
            return n < 3
                ? stream([.opened, .snapshot(snapshot)], thenFail: AdminError.transport(.connectionClosed))
                : stream([.opened, .snapshot(snapshot)], thenHang: true)
        }
        let sleeper = InstantSleeper()
        let runner = EventStreamRunner(client: client, sleep: sleeper.sleep)
        let updates = await runUntil(runner) { $0.filter { $0 == .status(.live) }.count >= 3 }
        let statuses = updates.compactMap { update -> StreamStatus? in
            if case .status(let status) = update { return status }
            return nil
        }
        #expect(Array(statuses.prefix(6)) == [.connecting, .live, .retrying, .live, .retrying, .live], "\(statuses)")
        #expect(sleeper.delays.prefix(2) == [0.5, 0.5])
        #expect(updates.contains(.snapshot(snapshot)))
        #expect(statuses.last == .idle)
    }

    @Test func repeatedFailuresSwitchToPollingAndKeepDataFresh() async throws {
        let client = StubClient()
        let snapshot = snapshot
        client.onEvents = { stream([], thenFail: AdminError.transport(.connectFailed("down"))) }
        client.onOverview = { snapshot.overview }
        client.onModels = { snapshot.models }
        let sleeper = InstantSleeper()
        let runner = EventStreamRunner(client: client, sleep: sleeper.sleep)
        let updates = await runUntil(runner) { $0.contains(.status(.polling)) && $0.contains(.snapshot(snapshot)) }
        #expect(updates.contains(.status(.retrying)))
        #expect(updates.contains(.status(.polling)))
        #expect(updates.contains(.snapshot(snapshot)))
        #expect(client.calls.contains("overview") && client.calls.contains("models"))
    }

    @Test func unauthorizedStopsRetrying() async {
        let client = StubClient()
        client.onEvents = { stream([], thenFail: AdminError.unauthorized(message: "no")) }
        let sleeper = InstantSleeper()
        let runner = EventStreamRunner(client: client, sleep: sleeper.sleep)
        let collector = Collector<StreamUpdate>()
        await runner.run { await collector.add($0) }
        let updates = await collector.values
        #expect(updates.contains(.failure(.unauthorized(message: "no"))))
        #expect(updates.last == .status(.idle))
        #expect(client.calls.filter { $0 == "events" }.count == 1)
        #expect(sleeper.delays.isEmpty)
    }

    @Test func unauthorizedWhilePollingStops() async {
        let client = StubClient()
        let calls = Collector<Int>()
        client.onEvents = { stream([], thenFail: AdminError.transport(.timeout)) }
        client.onOverview = {
            await calls.add(1)
            throw AdminError.unauthorized(message: "key revoked")
        }
        client.onModels = { throw AdminError.unauthorized(message: "key revoked") }
        let runner = EventStreamRunner(client: client, sleep: InstantSleeper().sleep)
        let collector = Collector<StreamUpdate>()
        await runner.run { await collector.add($0) }
        #expect(await collector.values.last == .status(.idle))
        #expect(await collector.values.contains(.failure(.unauthorized(message: "key revoked"))))
    }

    @Test func cancellationEndsInIdle() async {
        let client = StubClient()
        client.onEvents = { stream([.opened], thenHang: true) }
        let updates = await runUntil(EventStreamRunner(client: client, sleep: InstantSleeper().sleep)) {
            $0.contains(.status(.live))
        }
        #expect(updates.last == .status(.idle))
    }
}
