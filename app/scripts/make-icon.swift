// Renders the Silica application icon and builds Packaging/AppIcon.icns.
// Usage: swift scripts/make-icon.swift [output.icns] [preview.png]
// Motif: a silicon wafer (circle with a flat notch) cut into a grid of dies, light on a graphite-blue tile.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let canvas: CGFloat = 1024
let tileSide: CGFloat = 824
let tileOrigin: CGFloat = (canvas - tileSide) / 2

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("make-icon: \(message)\n".utf8))
    exit(1)
}

// Apple-style continuous-corner squircle approximated by a superellipse.
func squirclePath(in rect: CGRect, exponent: CGFloat = 5) -> CGPath {
    let path = CGMutablePath()
    let steps = 360
    let a = rect.width / 2, b = rect.height / 2
    for i in 0...steps {
        let t = CGFloat(i) / CGFloat(steps) * 2 * .pi
        let c = cos(t), s = sin(t)
        let x = rect.midX + a * (c < 0 ? -1 : 1) * pow(abs(c), 2 / exponent)
        let y = rect.midY + b * (s < 0 ? -1 : 1) * pow(abs(s), 2 / exponent)
        if i == 0 { path.move(to: CGPoint(x: x, y: y)) } else { path.addLine(to: CGPoint(x: x, y: y)) }
    }
    path.closeSubpath()
    return path
}

func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, components: [r / 255, g / 255, b / 255, a])!
}

// Draws the icon on a 1024-unit canvas; the caller scales the context.
func draw(into ctx: CGContext) {
    let tile = CGRect(x: tileOrigin, y: tileOrigin, width: tileSide, height: tileSide)
    let tilePath = squirclePath(in: tile)

    // Drop shadow under the tile.
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -12), blur: 24, color: color(0, 0, 0, 0.45))
    ctx.addPath(tilePath)
    ctx.setFillColor(color(20, 28, 48))
    ctx.fillPath()
    ctx.restoreGState()

    // Tile body: diagonal graphite to deep blue gradient.
    ctx.saveGState()
    ctx.addPath(tilePath)
    ctx.clip()
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let body = CGGradient(colorsSpace: space,
                          colors: [color(52, 66, 96), color(14, 22, 48)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(body, start: CGPoint(x: tile.minX, y: tile.maxY), end: CGPoint(x: tile.maxX, y: tile.minY), options: [])
    // Soft top highlight.
    let sheen = CGGradient(colorsSpace: space,
                           colors: [color(255, 255, 255, 0.14), color(255, 255, 255, 0)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(sheen, start: CGPoint(x: tile.midX, y: tile.maxY), end: CGPoint(x: tile.midX, y: tile.midY), options: [])
    ctx.restoreGState()

    // Hairline inner edge.
    ctx.saveGState()
    ctx.addPath(tilePath)
    ctx.setStrokeColor(color(255, 255, 255, 0.12))
    ctx.setLineWidth(3)
    ctx.strokePath()
    ctx.restoreGState()

    // Wafer: circle with a flat at the bottom.
    let center = CGPoint(x: canvas / 2, y: canvas / 2)
    let radius: CGFloat = 290
    let flatY = center.y - radius * 0.86
    let waferPath = CGMutablePath()
    let flatAngle = asin((flatY - center.y) / radius)
    waferPath.addArc(center: center, radius: radius, startAngle: flatAngle, endAngle: .pi - flatAngle, clockwise: false)
    waferPath.closeSubpath()

    ctx.saveGState()
    ctx.addPath(waferPath)
    ctx.setFillColor(color(190, 225, 255, 0.10))
    ctx.fillPath()
    ctx.restoreGState()

    // Dies: a grid of rounded squares, kept only when fully inside the wafer.
    let pitch: CGFloat = 92
    let gap: CGFloat = 12
    let die = pitch - gap
    let inset: CGFloat = 22
    let accent = CGGradient(colorsSpace: space,
                            colors: [color(214, 242, 255), color(120, 190, 240)] as CFArray, locations: [0, 1])!
    ctx.saveGState()
    let diePaths = CGMutablePath()
    let cols = Int((2 * radius) / pitch) + 2
    for row in -cols...cols {
        for col in -cols...cols {
            let rect = CGRect(x: center.x + (CGFloat(col) - 0.5) * pitch + gap / 2,
                              y: center.y + (CGFloat(row) - 0.5) * pitch + gap / 2,
                              width: die, height: die)
            let corners = [CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY),
                           CGPoint(x: rect.minX, y: rect.maxY), CGPoint(x: rect.maxX, y: rect.maxY)]
            let inside = corners.allSatisfy { hypot($0.x - center.x, $0.y - center.y) <= radius - inset }
            if inside && rect.minY >= flatY + inset {
                diePaths.addPath(CGPath(roundedRect: rect, cornerWidth: 10, cornerHeight: 10, transform: nil))
            }
        }
    }
    ctx.addPath(diePaths)
    ctx.clip()
    ctx.drawLinearGradient(accent, start: CGPoint(x: center.x - radius, y: center.y + radius),
                           end: CGPoint(x: center.x + radius, y: center.y - radius), options: [])
    ctx.restoreGState()

    // Wafer rim.
    ctx.saveGState()
    ctx.addPath(waferPath)
    ctx.setStrokeColor(color(214, 242, 255))
    ctx.setLineWidth(16)
    ctx.setLineJoin(.round)
    ctx.strokePath()
    ctx.restoreGState()
}

func render(pixels: Int) -> CGImage {
    guard let ctx = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { fail("cannot create a \(pixels) px context") }
    ctx.interpolationQuality = .high
    ctx.scaleBy(x: CGFloat(pixels) / canvas, y: CGFloat(pixels) / canvas)
    draw(into: ctx)
    guard let image = ctx.makeImage() else { fail("cannot render \(pixels) px") }
    return image
}

func writePNG(_ image: CGImage, to url: URL) {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        fail("cannot write \(url.path)")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { fail("cannot finalize \(url.path)") }
}

let fm = FileManager.default
let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0])
let appRoot = scriptURL.deletingLastPathComponent().deletingLastPathComponent()
let args = Array(CommandLine.arguments.dropFirst())
let icnsURL = args.indices.contains(0) ? URL(fileURLWithPath: args[0]) : appRoot.appendingPathComponent("Packaging/AppIcon.icns")

let work = fm.temporaryDirectory.appendingPathComponent("silica-icon-\(ProcessInfo.processInfo.processIdentifier)")
let iconset = work.appendingPathComponent("AppIcon.iconset")
try? fm.removeItem(at: work)
do { try fm.createDirectory(at: iconset, withIntermediateDirectories: true) } catch { fail("\(error)") }
defer { try? fm.removeItem(at: work) }

for base in [16, 32, 128, 256, 512] {
    writePNG(render(pixels: base), to: iconset.appendingPathComponent("icon_\(base)x\(base).png"))
    writePNG(render(pixels: base * 2), to: iconset.appendingPathComponent("icon_\(base)x\(base)@2x.png"))
}
if args.indices.contains(1) { writePNG(render(pixels: 512), to: URL(fileURLWithPath: args[1])) }

let iconutil = Process()
iconutil.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
iconutil.arguments = ["-c", "icns", iconset.path, "-o", icnsURL.path]
do { try iconutil.run() } catch { fail("cannot run iconutil: \(error)") }
iconutil.waitUntilExit()
guard iconutil.terminationStatus == 0 else { fail("iconutil failed with status \(iconutil.terminationStatus)") }
print("Wrote \(icnsURL.path)")
