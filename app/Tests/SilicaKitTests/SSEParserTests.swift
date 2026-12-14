import Foundation
import Testing

@testable import SilicaKit

private func messages(_ chunks: [String]) throws -> [SSEMessage] {
    var parser = SSEParser()
    return try chunks.flatMap { try parser.feed(Data($0.utf8)) }
}

@Suite(.english) struct SSEParserTests {
    @Test func namedEventWithJSONData() throws {
        let result = try messages(["event: snapshot\ndata: {\"a\":1}\n\n"])
        #expect(result == [SSEMessage(event: "snapshot", data: #"{"a":1}"#)])
    }

    @Test func defaultEventNameAndMultilineData() throws {
        #expect(try messages(["data: one\ndata: two\n\n"]) == [SSEMessage(event: "message", data: "one\ntwo")])
    }

    @Test func allLineEndings() throws {
        #expect(try messages(["data: a\r\n\r\ndata: b\r\rdata: c\n\n"]).map(\.data) == ["a", "b", "c"])
    }

    @Test func crlfSplitAcrossReads() throws {
        #expect(try messages(["data: a\r", "\n\r", "\n"]).map(\.data) == ["a"])
    }

    @Test func byteByByteDelivery() throws {
        let wire = "event: model\ndata: {\"id\":\"x\"}\n\n: comment\nevent: snapshot\ndata: {}\n\n"
        let result = try messages(wire.map { String($0) })
        #expect(result.map(\.event) == ["model", "snapshot"])
    }

    @Test func multiByteCharacterSplitAcrossReads() throws {
        let bytes = Array("data: héllo\n\n".utf8)
        var parser = SSEParser()
        var out: [SSEMessage] = []
        for byte in bytes { out += try parser.feed(Data([byte])) }
        #expect(out.map(\.data) == ["héllo"])
    }

    @Test func commentsAndUnknownFieldsAreIgnored() throws {
        #expect(try messages([": keep-alive\n\nfoo: bar\ndata: x\n\n"]).map(\.data) == ["x"])
    }

    @Test func eventWithoutDataIsNotDispatchedAndResetsName() throws {
        let result = try messages(["event: lonely\n\ndata: x\n\n"])
        #expect(result == [SSEMessage(event: "message", data: "x")])
    }

    @Test func leadingSpaceRuleAndEmptyValues() throws {
        #expect(try messages(["data:no-space\n\ndata:  two\n\ndata\n\n"]).map(\.data) == ["no-space", " two", ""])
    }

    @Test func byteOrderMarkAtStartIsDropped() throws {
        var parser = SSEParser()
        let out = try parser.feed(Data([0xEF, 0xBB, 0xBF] + Array("data: x\n\n".utf8)))
        #expect(out.map(\.data) == ["x"])
    }

    @Test func idAndRetryAreTracked() throws {
        var parser = SSEParser()
        let out = try parser.feed(Data("retry: 1500\nid: 7\ndata: x\n\nretry: nope\n".utf8))
        #expect(parser.retryMs == 1500)
        #expect(out.first?.id == "7")
        #expect(parser.lastEventID == "7")
    }

    @Test func incompleteEventAtEndIsNotDelivered() throws {
        #expect(try messages(["data: half"]).isEmpty)
    }

    @Test func overlongLineIsAnError() {
        var parser = SSEParser()
        #expect(throws: SSEError.lineTooLong) {
            _ = try parser.feed(Data(repeating: 0x61, count: SSEParser.maxLineBytes + 1))
        }
    }
}
