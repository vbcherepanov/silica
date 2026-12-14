import AppKit
import ImageIO
import SilicaKit
import SwiftUI
import UniformTypeIdentifiers

/// Small previews of attached pictures, made from the picture data.
enum Thumbnail {
    static func make(_ data: Data, side: Int) -> NSImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: side * 2,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        return NSImage(cgImage: image, size: NSSize(width: image.width / 2, height: image.height / 2))
    }
}

struct PictureThumbnail: View {
    let image: ChatImage
    var side: CGFloat = 56
    @State private var preview: NSImage?

    var body: some View {
        Group {
            if let preview {
                Image(nsImage: preview).resizable().scaledToFill()
            } else {
                Image(systemName: "photo").foregroundStyle(.secondary)
            }
        }
        .frame(width: side, height: side)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))
        .task(id: image.id) { preview = Thumbnail.make(image.data, side: Int(side)) }
        .accessibilityLabel(image.name)
        .help(
            Loc.format(
                "%1$@ · %2$@ × %3$@ · %4$@", image.name, Fmt.int(image.width), Fmt.int(image.height),
                Fmt.bytes(image.data.count)))
    }
}

/// Where pictures come from: the file dialog, drag and drop, and paste.
@MainActor
enum ImageIntake {
    static let imageTypes: [UTType] = [.png, .jpeg, .gif, .bmp, .webP, .heic, .tiff]

    static func chooseFiles() -> [URL] {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = imageTypes
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.prompt = Loc.tr("Attach")
        return panel.runModal() == .OK ? panel.urls : []
    }

    static func add(urls: [URL], to chat: ChatViewModel) {
        for url in urls {
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { continue }
            chat.addImage(data: data, name: url.lastPathComponent)
        }
    }

    /// Pasted or dropped items: files, or the picture itself (a screenshot has no file).
    static func add(providers: [NSItemProvider], to chat: ChatViewModel) {
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    guard let url else { return }
                    Task { @MainActor in add(urls: [url], to: chat) }
                }
            } else if let type = imageTypes.first(where: { provider.hasItemConformingToTypeIdentifier($0.identifier) })
            {
                provider.loadDataRepresentation(forTypeIdentifier: type.identifier) { data, _ in
                    guard let data else { return }
                    Task { @MainActor in chat.addImage(data: data, name: Loc.tr("Pasted picture")) }
                }
            }
        }
    }
}
