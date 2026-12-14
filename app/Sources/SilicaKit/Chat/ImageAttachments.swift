import Foundation
import ImageIO

/// Why a picture cannot be attached; the text is what the user reads.
public enum AttachmentError: Error, Equatable, LocalizedError {
    case notAnImage(name: String)
    case format(name: String, format: String)
    case bytes(name: String, size: Int, limit: Int)
    case pixels(name: String, pixels: Int, limit: Int)
    case count(limit: Int)
    case total(size: Int, limit: Int)

    public var errorDescription: String? {
        switch self {
        case .notAnImage(let name):
            Loc.format("“%1$@” is not a picture the server can read.", name)
        case .format(let name, let format):
            Loc.format("“%1$@” is %2$@, which this model does not accept.", name, format)
        case .bytes(let name, let size, let limit):
            Loc.format(
                "“%1$@” is %2$@, over the limit of %3$@ for one picture.", name, Fmt.bytes(size), Fmt.bytes(limit))
        case .pixels(let name, let pixels, let limit):
            Loc.format(
                "“%1$@” has %2$@ pixels, over the limit of %3$@.", name, Fmt.int(pixels), Fmt.int(limit))
        case .count(let limit):
            Loc.format("At most %1$lld pictures fit in one request.", limit)
        case .total(let size, let limit):
            Loc.format(
                "The pictures are too large to send together: %1$@, the limit is %2$@.", Fmt.bytes(size),
                Fmt.bytes(limit))
        }
    }
}

public enum ImageAttachments {
    /// What the gateway checks when the model reports nothing (docs/wire-protocol.md, "Extra command line options").
    public static let defaultMaxImages = 8
    public static let defaultMaxImageBytes = 20 * 1024 * 1024
    public static let defaultMaxImagePixels = 33_177_600
    /// All pictures of a request travel base64-encoded in one JSON body of at most 64 MiB; this keeps the raw size
    /// well under it.
    public static let maxTotalBytes = 40 * 1024 * 1024
    /// The formats the gateway recognises by their header.
    public static let knownFormats = ["png", "jpeg", "gif", "bmp", "webp"]

    public struct Header: Equatable, Sendable {
        public var format: String
        public var width: Int
        public var height: Int

        public var mimeType: String { "image/\(format)" }
    }

    /// Format and size from the file header, without decoding the picture.
    public static func inspect(_ data: Data) -> Header? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetCount(source) > 0,
            let type = CGImageSourceGetType(source) as String?,
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? Int,
            let height = properties[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        let format: String
        switch type {
        case "public.png": format = "png"
        case "public.jpeg": format = "jpeg"
        case "com.compuserve.gif": format = "gif"
        case "com.microsoft.bmp": format = "bmp"
        case "org.webmproject.webp": format = "webp"
        default: format = type.split(separator: ".").last.map(String.init) ?? type
        }
        return Header(format: format, width: width, height: height)
    }

    /// Checks a picture against the model's limits before anything is sent. `current` are the pictures already
    /// attached, which count against the number and the total size.
    public static func make(
        data: Data, name: String, limits: VisionLimits?, current: [ChatImage]
    ) throws -> ChatImage {
        guard let header = inspect(data) else { throw AttachmentError.notAnImage(name: name) }
        let listed = limits?.formats ?? []
        let accepted = (listed.isEmpty ? knownFormats : listed).map { $0 == "jpg" ? "jpeg" : $0 }
        guard knownFormats.contains(header.format), accepted.contains(header.format) else {
            throw AttachmentError.format(name: name, format: header.format.uppercased())
        }
        let maxImages = positive(limits?.maxImages) ?? defaultMaxImages
        guard current.count < maxImages else { throw AttachmentError.count(limit: maxImages) }
        let maxBytes = positive(limits?.maxImageBytes) ?? defaultMaxImageBytes
        guard data.count <= maxBytes else { throw AttachmentError.bytes(name: name, size: data.count, limit: maxBytes) }
        let maxPixels = positive(limits?.maxImagePixels) ?? defaultMaxImagePixels
        let pixels = header.width * header.height
        guard pixels <= maxPixels else { throw AttachmentError.pixels(name: name, pixels: pixels, limit: maxPixels) }
        let total = current.reduce(data.count) { $0 + $1.data.count }
        guard total <= maxTotalBytes else { throw AttachmentError.total(size: total, limit: maxTotalBytes) }
        return ChatImage(data: data, mimeType: header.mimeType, width: header.width, height: header.height, name: name)
    }

    private static func positive(_ value: Int?) -> Int? {
        guard let value, value > 0 else { return nil }
        return value
    }
}
