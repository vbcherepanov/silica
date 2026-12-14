import Foundation
import Testing

@testable import SilicaKit

private func parse(_ chunks: [String], expectsBody: Bool = true) throws -> (
    head: HTTPResponseHead?, body: String, ended: Bool
) {
    var parser = HTTPResponseParser(expectsBody: expectsBody)
    var head: HTTPResponseHead?
    var body = Data()
    var ended = false
    for chunk in chunks {
        for event in try parser.feed(Data(chunk.utf8)) {
            switch event {
            case .head(let value): head = value
            case .body(let data): body.append(data)
            case .end: ended = true
            }
        }
    }
    return (head, String(decoding: body, as: UTF8.self), ended)
}

@Suite(.english) struct HTTPParserTests {
    static let ok = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\nhello world"

    @Test func contentLengthInOneRead() throws {
        let result = try parse([Self.ok])
        #expect(result.head?.status == 200)
        #expect(result.head?.reason == "OK")
        #expect(result.head?.headers.value(for: "content-type") == "application/json")
        #expect(result.body == "hello world")
        #expect(result.ended)
    }

    @Test func contentLengthByteByByte() throws {
        let result = try parse(Self.ok.map { String($0) })
        #expect(result.body == "hello world")
        #expect(result.ended)
    }

    @Test func splitInsideHeaderTerminator() throws {
        let result = try parse(["HTTP/1.1 200 OK\r\nContent-Length: 2\r", "\n\r", "\nhi"])
        #expect(result.body == "hi" && result.ended)
    }

    @Test func zeroLengthAndNoBodyStatuses() throws {
        #expect(try parse(["HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"]).ended)
        #expect(try parse(["HTTP/1.1 204 No Content\r\n\r\n"]).ended)
        #expect(try parse(["HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n"], expectsBody: false).ended)
    }

    @Test func chunkedBody() throws {
        let wire = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n"
        let whole = try parse([wire])
        #expect(whole.body == "hello world" && whole.ended)
        let split = try parse(wire.map { String($0) })
        #expect(split.body == "hello world" && split.ended)
    }

    @Test func chunkedWithTrailersAndUppercaseHex() throws {
        let wire = "HTTP/1.1 200 OK\r\nTransfer-Encoding: Chunked\r\n\r\nA\r\n0123456789\r\n0\r\nX-Sum: 1\r\n\r\n"
        let result = try parse([wire])
        #expect(result.body == "0123456789" && result.ended)
    }

    @Test func closeDelimitedBodyEndsOnFinish() throws {
        var parser = HTTPResponseParser()
        var events = try parser.feed(Data("HTTP/1.1 200 OK\r\n\r\nabc".utf8))
        events += try parser.feed(Data("def".utf8))
        #expect(!parser.isComplete)
        events += try parser.finish()
        let body = events.reduce(into: Data()) { if case .body(let d) = $1 { $0.append(d) } }
        #expect(String(decoding: body, as: UTF8.self) == "abcdef")
        #expect(events.last == .end)
    }

    @Test func interimResponsesAreSkipped() throws {
        let result = try parse(["HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx"])
        #expect(result.head?.status == 200 && result.body == "x")
    }

    @Test func bytesAfterTheMessageAreIgnored() throws {
        var parser = HTTPResponseParser()
        _ = try parser.feed(Data("HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx".utf8))
        #expect(parser.isComplete)
        #expect(try parser.feed(Data("garbage".utf8)).isEmpty)
    }

    @Test func duplicateIdenticalContentLengthIsAccepted() throws {
        let result = try parse(["HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi"])
        #expect(result.body == "hi")
    }

    // MARK: malformed input

    @Test(arguments: [
        "HTTP/2 200 OK\r\n\r\n",
        "FOO 200 OK\r\n\r\n",
        "HTTP/1.1 20 OK\r\n\r\n",
        "HTTP/1.1 abc OK\r\n\r\n",
        "HTTP/1.1\r\n\r\n",
    ])
    func badStatusLine(_ wire: String) {
        #expect(throws: HTTPParseError.malformedStatusLine) { try parse([wire]) }
    }

    @Test(arguments: [
        "HTTP/1.1 200 OK\r\nNoColonHere\r\n\r\n",
        "HTTP/1.1 200 OK\r\n: empty-name\r\n\r\n",
        "HTTP/1.1 200 OK\r\nBad Name: x\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX: a\r\n folded\r\n\r\n",
        "HTTP/1.1 200 OK\nX: bare-lf\r\n\r\n",
    ])
    func badHeader(_ wire: String) {
        #expect(throws: HTTPParseError.self) { try parse([wire]) }
    }

    @Test(arguments: ["-1", "abc", "1e3", "", "5, 6", "99999999999999999999"])
    func badContentLength(_ value: String) {
        #expect(throws: HTTPParseError.invalidContentLength) {
            try parse(["HTTP/1.1 200 OK\r\nContent-Length: \(value)\r\n\r\n"])
        }
    }

    @Test func contentLengthWithChunkedIsRejected() {
        #expect(throws: HTTPParseError.conflictingFraming) {
            try parse(["HTTP/1.1 200 OK\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n"])
        }
    }

    @Test func unsupportedTransferEncoding() {
        #expect(throws: HTTPParseError.unsupportedTransferEncoding) {
            try parse(["HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"])
        }
    }

    @Test(arguments: ["zz\r\n", "\r\n", "11111111111111111\r\n", "-5\r\n"])
    func badChunkSize(_ line: String) {
        #expect(throws: HTTPParseError.invalidChunkSize) {
            try parse(["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\(line)"])
        }
    }

    @Test func chunkNotFollowedByCRLF() {
        #expect(throws: HTTPParseError.malformedChunk) {
            try parse(["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhiXX"])
        }
    }

    @Test func headerBlockTooLarge() {
        let big = "HTTP/1.1 200 OK\r\nX: " + String(repeating: "a", count: 70_000)
        #expect(throws: HTTPParseError.headersTooLarge) { try parse([big]) }
    }

    @Test func truncationIsDetectedOnFinish() throws {
        var parser = HTTPResponseParser()
        _ = try parser.feed(Data("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc".utf8))
        #expect(throws: HTTPParseError.truncatedBody) { try parser.finish() }

        var chunked = HTTPResponseParser()
        _ = try chunked.feed(Data("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel".utf8))
        #expect(throws: HTTPParseError.truncatedBody) { try chunked.finish() }

        var head = HTTPResponseParser()
        _ = try head.feed(Data("HTTP/1.1 200 OK\r\nContent-Le".utf8))
        #expect(throws: HTTPParseError.incompleteHead) { try head.finish() }
    }

    // MARK: request serialisation

    @Test func requestSerialisation() throws {
        var headers = HTTPHeaders()
        headers.add("Accept", "application/json")
        let request = HTTPRequest(
            method: .post, target: "/admin/api/models/a/unload", headers: headers, body: Data(#"{"force":true}"#.utf8))
        let text = String(decoding: try request.serialized(host: "localhost"), as: UTF8.self)
        #expect(text.hasPrefix("POST /admin/api/models/a/unload HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"))
        #expect(text.contains("Content-Length: 14\r\n\r\n{\"force\":true}"))
        let bodyless = try HTTPRequest(method: .post, target: "/x").serialized(host: "h")
        #expect(String(decoding: bodyless, as: UTF8.self).contains("Content-Length: 0\r\n"))
    }

    @Test func requestInjectionIsRejected() {
        #expect(throws: TransportError.self) { try HTTPRequest(method: .get, target: "/a b").serialized(host: "h") }
        #expect(throws: TransportError.self) {
            try HTTPRequest(method: .get, target: "/a\r\nX: y").serialized(host: "h")
        }
        #expect(throws: TransportError.self) { try HTTPRequest(method: .get, target: "relative").serialized(host: "h") }
        #expect(throws: TransportError.self) {
            try HTTPRequest(method: .get, target: "/").serialized(host: "h\r\nX: y")
        }
        let evil = HTTPRequest(method: .get, target: "/", headers: HTTPHeaders([("X-A", "b\r\nInjected: 1")]))
        #expect(throws: TransportError.self) { try evil.serialized(host: "h") }
        let override = HTTPRequest(method: .get, target: "/", headers: HTTPHeaders([("Content-Length", "5")]))
        #expect(throws: TransportError.self) { try override.serialized(host: "h") }
    }
}
