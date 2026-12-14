import Darwin
import Foundation
import SilicaTestSupport

// Usage: FakeAdminServer --socket PATH [--key KEY]
// Serves the admin API of a fake gateway on a Unix socket until SIGINT or SIGTERM.
var socketPath: String?
var key: String?
var arguments = CommandLine.arguments.dropFirst().makeIterator()
while let argument = arguments.next() {
    switch argument {
    case "--socket": socketPath = arguments.next()
    case "--key": key = arguments.next()
    default:
        FileHandle.standardError.write(Data("unknown argument \(argument)\n".utf8))
        exit(2)
    }
}
guard let socketPath else {
    FileHandle.standardError.write(Data("usage: FakeAdminServer --socket PATH [--key KEY]\n".utf8))
    exit(2)
}

let gateway = FakeGateway(options: .init(requiredKey: key))
let server = FakeUnixServer(path: socketPath) { gateway.handle($0) }
do {
    try server.start()
} catch {
    FileHandle.standardError.write(Data("cannot start: \(error)\n".utf8))
    exit(1)
}
FileHandle.standardOutput.write(Data("listening on \(socketPath)\n".utf8))

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)

let sources = [SIGINT, SIGTERM].map { number -> DispatchSourceSignal in
    let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
    source.setEventHandler { @Sendable [server] in
        server.stop()
        exit(0)
    }
    source.resume()
    return source
}
withExtendedLifetime(sources) { dispatchMain() }
