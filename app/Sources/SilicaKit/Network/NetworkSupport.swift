import Foundation

public struct HostChoice: Equatable, Sendable, Identifiable {
    public var id: String { address }
    public var address: String
    public var title: String
}

/// Reads this Mac's interface addresses; behind a protocol so tests do not depend on the machine.
public protocol NetworkInterfaceProvider: Sendable {
    func ipv4Addresses() -> [(interface: String, address: String)]
    func hostName() -> String
}

public struct SystemNetworkInterfaces: NetworkInterfaceProvider {
    public init() {}

    public func ipv4Addresses() -> [(interface: String, address: String)] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return [] }
        defer { freeifaddrs(list) }
        var found: [(String, String)] = []
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            let flags = Int32(entry.pointee.ifa_flags)
            guard flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0, let address = entry.pointee.ifa_addr,
                address.pointee.sa_family == UInt8(AF_INET)
            else { continue }
            var buffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let status = getnameinfo(
                address, socklen_t(address.pointee.sa_len), &buffer, socklen_t(buffer.count), nil, 0, NI_NUMERICHOST)
            guard status == 0 else { continue }
            found.append((String(cString: entry.pointee.ifa_name), Self.string(from: buffer)))
        }
        return found
    }

    private static func string(from buffer: [CChar]) -> String {
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func hostName() -> String {
        ProcessInfo.processInfo.hostName
    }
}

public enum NetworkHosts {
    public static let allInterfaces = "0.0.0.0"

    /// "All interfaces" first, then every active address with its interface name.
    public static func choices(_ provider: any NetworkInterfaceProvider) -> [HostChoice] {
        [HostChoice(address: allInterfaces, title: Loc.tr("All network interfaces"))]
            + provider.ipv4Addresses().map { HostChoice(address: $0.address, title: "\($0.address) (\($0.interface))") }
    }

    /// Base URLs shown before the gateway can report its own: one per address a client could use.
    public static func baseURLs(host: String, port: Int, provider: any NetworkInterfaceProvider) -> [String] {
        let trimmed = host.trimmingCharacters(in: .whitespaces)
        if ServeSettings.isLoopback(trimmed) { return ["http://127.0.0.1:\(port)"] }
        let addresses =
            trimmed == allInterfaces || trimmed == "::" ? provider.ipv4Addresses().map(\.address) : [trimmed]
        var urls = addresses.map { "https://\($0):\(port)" }
        let name = provider.hostName()
        if !name.isEmpty, !name.contains(" ") { urls.insert("https://\(name):\(port)", at: 0) }
        return urls
    }
}

/// Copy-paste snippets for clients of the model API. They hold a placeholder, never a real token.
public struct ClientSnippet: Equatable, Sendable, Identifiable {
    public var id: String
    public var title: String
    public var text: String
}

public enum ClientSnippets {
    public static let tokenPlaceholder = "YOUR_SILICA_TOKEN"

    public static func make(baseURL: String, caFile: String = "silica-ca.crt", model: String = "MODEL_ID")
        -> [ClientSnippet]
    {
        let secure = baseURL.hasPrefix("https://")
        let curl =
            secure
            ? "curl --cacert \(caFile) \(baseURL)/v1/chat/completions -H \"Authorization: Bearer $SILICA_TOKEN\" -H \"Content-Type: application/json\" -d '{\"model\":\"\(model)\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
            : "curl \(baseURL)/v1/chat/completions -H \"Content-Type: application/json\" -d '{\"model\":\"\(model)\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
        let python =
            (secure ? "# export SSL_CERT_FILE=\(caFile)   (or REQUESTS_CA_BUNDLE)\n" : "")
            + "from openai import OpenAI\n\nclient = OpenAI(base_url=\"\(baseURL)/v1\", api_key=\"\(tokenPlaceholder)\")\n"
            + "reply = client.chat.completions.create(\n    model=\"\(model)\",\n    messages=[{\"role\": \"user\", \"content\": \"Hello\"}],\n)\nprint(reply.choices[0].message.content)"
        var snippets = [
            ClientSnippet(id: "curl", title: "curl", text: curl),
            ClientSnippet(id: "python", title: "Python (openai)", text: python),
        ]
        if secure {
            snippets.append(
                ClientSnippet(
                    id: "macos-trust", title: Loc.tr("Trust the CA on a Mac client"),
                    text: "security add-trusted-cert -d -r trustRoot -k ~/Library/Keychains/login.keychain-db \(caFile)"
                ))
        }
        return snippets
    }
}
