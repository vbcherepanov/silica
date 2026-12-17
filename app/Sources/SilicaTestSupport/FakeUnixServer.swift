import Darwin
import Foundation

public struct FakeRequest: Sendable, Equatable {
    public let method: String
    public let target: String
    public let headers: [String: String]
    public let body: Data

    public func header(_ name: String) -> String? { headers[name.lowercased()] }
}

/// One step of a scripted answer.
public enum FakeStep: Sendable {
    case send(Data)
    case pause(Double)
    /// Writes `next(0)`, `next(1)`, … every `interval` seconds until it returns nil or the client leaves.
    case stream(interval: Double, next: @Sendable (Int) -> Data?)
    /// Ends the answer; the server closes the connection.
    case close
}

public struct FakeReply: Sendable {
    public var steps: [FakeStep]

    public init(steps: [FakeStep]) {
        self.steps = steps
    }

    public static func json(_ status: Int = 200, _ body: String, headers: [String: String] = [:]) -> FakeReply {
        let data = Data(body.utf8)
        var head = "HTTP/1.1 \(status) \(reasonPhrase(status))\r\nContent-Type: application/json\r\n"
        for (name, value) in headers { head += "\(name): \(value)\r\n" }
        head += "Content-Length: \(data.count)\r\nConnection: close\r\n\r\n"
        return FakeReply(steps: [.send(Data(head.utf8) + data), .close])
    }

    public static func raw(_ data: Data) -> FakeReply {
        FakeReply(steps: [.send(data), .close])
    }

    static func reasonPhrase(_ status: Int) -> String {
        switch status {
        case 200: "OK"
        case 202: "Accepted"
        case 400: "Bad Request"
        case 401: "Unauthorized"
        case 404: "Not Found"
        case 409: "Conflict"
        case 429: "Too Many Requests"
        case 503: "Service Unavailable"
        default: "Status"
        }
    }
}

public enum FakeServerError: Error {
    case system(String)
}

/// HTTP/1.1 server on a Unix domain socket for tests and for the launch check. Blocking POSIX I/O on
/// plain threads; every connection is closed after one answer (`Connection: close`).
public final class FakeUnixServer: @unchecked Sendable {
    public typealias Handler = @Sendable (FakeRequest) -> FakeReply

    public let path: String
    private let handler: Handler
    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var clients: Set<Int32> = []
    private var stopped = false
    private var recorded: [FakeRequest] = []

    public init(path: String, handler: @escaping Handler) {
        self.path = path
        self.handler = handler
    }

    public var requests: [FakeRequest] {
        lock.withLock { recorded }
    }

    public func start() throws {
        unlink(path)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw FakeServerError.system("socket: \(String(cString: strerror(errno)))") }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else {
            close(fd)
            throw FakeServerError.system("socket path too long")
        }
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bound == 0, listen(fd, 16) == 0 else {
            let message = String(cString: strerror(errno))
            close(fd)
            throw FakeServerError.system("bind/listen: \(message)")
        }
        lock.withLock { listenFD = fd }
        Thread.detachNewThread { [self] in acceptLoop(fd) }
    }

    public func stop() {
        let listener: Int32 = lock.withLock {
            stopped = true
            // Each connection is closed by the thread that serves it, which this wakes. Closing it here as well would
            // close the number twice, and by then it may belong to a pipe of another test.
            for client in clients { shutdown(client, SHUT_RDWR) }
            defer { listenFD = -1 }
            return listenFD
        }
        if listener >= 0 {
            shutdown(listener, SHUT_RDWR)
            close(listener)
        }
        unlink(path)
    }

    private func acceptLoop(_ fd: Int32) {
        while true {
            let client = accept(fd, nil, nil)
            if client < 0 { return }
            let accepted = lock.withLock { () -> Bool in
                if stopped { return false }
                clients.insert(client)
                return true
            }
            if !accepted {
                close(client)
                return
            }
            var noSigPipe: Int32 = 1
            setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            Thread.detachNewThread { [self] in serve(client) }
        }
    }

    private func serve(_ fd: Int32) {
        defer {
            // Under the lock, so `stop` never shuts down a number that has already been given to someone else.
            lock.withLock {
                clients.remove(fd)
                close(fd)
            }
        }
        guard let request = readRequest(fd) else { return }
        lock.withLock { recorded.append(request) }
        for step in handler(request).steps {
            switch step {
            case .send(let data):
                if !writeAll(fd, data) { return }
            case .pause(let seconds):
                Thread.sleep(forTimeInterval: seconds)
            case .stream(let interval, let next):
                var index = 0
                while let data = next(index) {
                    if !writeAll(fd, data) { return }
                    index += 1
                    Thread.sleep(forTimeInterval: interval)
                }
            case .close:
                return
            }
        }
    }

    private func readRequest(_ fd: Int32) -> FakeRequest? {
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        let terminator = Data("\r\n\r\n".utf8)
        while buffer.range(of: terminator) == nil {
            let count = read(fd, &chunk, chunk.count)
            if count <= 0 || buffer.count > 128 * 1024 { return nil }
            buffer.append(chunk, count: count)
        }
        guard let split = buffer.range(of: terminator) else { return nil }
        let headText = String(decoding: buffer[..<split.lowerBound], as: UTF8.self)
        var body = Data(buffer[split.upperBound...])
        var lines = headText.components(separatedBy: "\r\n")
        let start = lines.removeFirst().split(separator: " ")
        guard start.count >= 2 else { return nil }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let name = line[..<colon].lowercased()
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let length = Int(headers["content-length"] ?? "0") ?? 0
        while body.count < length {
            let count = read(fd, &chunk, chunk.count)
            if count <= 0 { return nil }
            body.append(chunk, count: count)
        }
        return FakeRequest(method: String(start[0]), target: String(start[1]), headers: headers, body: body)
    }

    private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
        var offset = 0
        let total = data.count
        return data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return true }
            while offset < total {
                let written = write(fd, base.advanced(by: offset), total - offset)
                if written <= 0 { return false }
                offset += written
            }
            return true
        }
    }
}
