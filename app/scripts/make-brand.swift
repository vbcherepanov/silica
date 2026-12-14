// Generates the silica brand kit into ../brand (or the directory given as the first argument).
// Usage: swift scripts/make-brand.swift [output-dir]
// One geometry feeds both the SVG files and the PNG renderer, so the two never drift apart.
// The wafer mark matches scripts/make-icon.swift (radius 290, flat at 0.86 r, rounded dies on a regular pitch).
// The wordmark is drawn from strokes (no font, no outlines to license): round caps, circles and one S built from
// two elliptical arcs.
import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("make-brand: \(message)\n".utf8))
    exit(1)
}

// MARK: Palette

enum Palette {
    static let graphite: UInt32 = 0x34425F
    static let deepBlue: UInt32 = 0x0E1630
    static let ice: UInt32 = 0xD6F2FF
    static let sky: UInt32 = 0x78BEF0
    static let azure: UInt32 = 0x4C9BE0
    static let azureLight: UInt32 = 0x5BA8EA
    static let cobalt: UInt32 = 0x2E6DB8
    static let mist: UInt32 = 0xA9C4E0
    static let paper: UInt32 = 0xEAF6FF
}

func hex(_ v: UInt32) -> String { String(format: "#%06X", v) }

func cg(_ v: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
            components: [CGFloat((v >> 16) & 255) / 255, CGFloat((v >> 8) & 255) / 255, CGFloat(v & 255) / 255, alpha])!
}

func num(_ v: CGFloat) -> String {
    var s = String(format: "%.2f", Double(v))
    while s.hasSuffix("0") { s.removeLast() }
    if s.hasSuffix(".") { s.removeLast() }
    return s == "-0" ? "0" : s
}

/// Colours of the mark: a gradient across the dies, a solid rim and an optional faint wafer tint.
struct Accent {
    let from: UInt32
    let to: UInt32
    let rim: UInt32
    let tint: (colour: UInt32, alpha: CGFloat)?

    static let onDark = Accent(from: Palette.ice, to: Palette.sky, rim: Palette.ice, tint: (0xBEE1FF, 0.10))
    static let onLight = Accent(from: Palette.azureLight, to: Palette.cobalt, rim: Palette.azure, tint: (Palette.azure, 0.10))
}

// MARK: Wafer mark (y grows downwards, origin at the wafer centre)

struct Mark {
    static let radius: CGFloat = 290
    static let rimWidth: CGFloat = 16
    static let flatRatio: CGFloat = 0.86
    static let dieCorner: CGFloat = 10
    static let outer: CGFloat = radius + rimWidth / 2

    let dies: [CGRect]
    let flatY = Mark.radius * Mark.flatRatio
    var flatHalf: CGFloat { (Mark.radius * Mark.radius - flatY * flatY).squareRoot() }

    init(pitch: CGFloat, gap: CGFloat, inset: CGFloat) {
        let flatY = Mark.radius * Mark.flatRatio
        let die = pitch - gap
        let span = Int(Mark.radius / pitch) + 1
        var found: [CGRect] = []
        for row in -span...span {
            for col in -span...span {
                let rect = CGRect(x: CGFloat(col) * pitch - die / 2, y: CGFloat(row) * pitch - die / 2, width: die, height: die)
                let corners = [CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY),
                               CGPoint(x: rect.minX, y: rect.maxY), CGPoint(x: rect.maxX, y: rect.maxY)]
                let inside = corners.allSatisfy { hypot($0.x, $0.y) <= Mark.radius - inset }
                if inside && rect.maxY <= flatY - inset { found.append(rect) }
            }
        }
        dies = found
    }

    /// Fine grid used from 128 px up; the coarse one keeps dies and gaps visible in a favicon.
    static let fine = Mark(pitch: 92, gap: 12, inset: 22)
    static let coarse = Mark(pitch: 116, gap: 24, inset: 30)

    /// Outline: the circle with the flat at the bottom.
    var rimD: String {
        "M\(num(flatHalf)) \(num(flatY))A\(num(Mark.radius)) \(num(Mark.radius)) 0 1 0 \(num(-flatHalf)) \(num(flatY))Z"
    }

    var rimCG: CGPath {
        let path = CGMutablePath()
        let start = atan2(flatY, flatHalf)
        let end = atan2(flatY, -flatHalf) - 2 * .pi
        let steps = 360
        for i in 0...steps {
            let a = start + (end - start) * CGFloat(i) / CGFloat(steps)
            let p = CGPoint(x: Mark.radius * cos(a), y: Mark.radius * sin(a))
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        path.closeSubpath()
        return path
    }

    func gradientDef(id: String, accent: Accent) -> String {
        let r = Mark.radius
        return "<linearGradient id=\"\(id)\" gradientUnits=\"userSpaceOnUse\" x1=\"\(num(-r))\" y1=\"\(num(-r))\" x2=\"\(num(r))\" y2=\"\(num(r))\">"
            + "<stop offset=\"0\" stop-color=\"\(hex(accent.from))\"/><stop offset=\"1\" stop-color=\"\(hex(accent.to))\"/></linearGradient>"
    }

    /// Elements of the mark in mark units. `mono` paints everything with currentColor.
    func svg(gradientID: String, accent: Accent, mono: Bool = false) -> String {
        var out = ""
        let dieFill = mono ? "currentColor" : "url(#\(gradientID))"
        let rimStroke = mono ? "currentColor" : hex(accent.rim)
        if !mono, let tint = accent.tint {
            out += "<path d=\"\(rimD)\" fill=\"\(hex(tint.colour))\" fill-opacity=\"\(num(tint.alpha))\"/>\n"
        }
        out += "<g fill=\"\(dieFill)\">\n"
        for d in dies {
            out += "<rect x=\"\(num(d.minX))\" y=\"\(num(d.minY))\" width=\"\(num(d.width))\" height=\"\(num(d.height))\" rx=\"\(num(Mark.dieCorner))\"/>\n"
        }
        out += "</g>\n<path d=\"\(rimD)\" fill=\"none\" stroke=\"\(rimStroke)\" stroke-width=\"\(num(Mark.rimWidth))\" stroke-linejoin=\"round\"/>\n"
        return out
    }
}

// MARK: Wordmark

enum Seg {
    case move(CGFloat, CGFloat)
    case line(CGFloat, CGFloat)
    /// Elliptical arc by parametric angle in degrees; a positive span runs clockwise on screen (y grows down).
    case arc(cx: CGFloat, cy: CGFloat, rx: CGFloat, ry: CGFloat, from: CGFloat, to: CGFloat)
}

func ellipsePoint(_ cx: CGFloat, _ cy: CGFloat, _ rx: CGFloat, _ ry: CGFloat, _ deg: CGFloat) -> CGPoint {
    let t = deg * .pi / 180
    return CGPoint(x: cx + rx * cos(t), y: cy + ry * sin(t))
}

func moveToArcStart(_ cx: CGFloat, _ cy: CGFloat, _ rx: CGFloat, _ ry: CGFloat, _ deg: CGFloat) -> Seg {
    let p = ellipsePoint(cx, cy, rx, ry, deg)
    return .move(p.x, p.y)
}

func svgPath(_ segs: [Seg]) -> String {
    var d = ""
    for seg in segs {
        switch seg {
        case let .move(x, y): d += "M\(num(x)) \(num(y))"
        case let .line(x, y): d += "L\(num(x)) \(num(y))"
        case let .arc(cx, cy, rx, ry, from, to):
            let span = to - from
            let chunks = Int((abs(span) / 120).rounded(.up))
            for i in 1...chunks {
                let p = ellipsePoint(cx, cy, rx, ry, from + span * CGFloat(i) / CGFloat(chunks))
                d += "A\(num(rx)) \(num(ry)) 0 0 \(span > 0 ? 1 : 0) \(num(p.x)) \(num(p.y))"
            }
        }
    }
    return d
}

func cgPath(_ segs: [Seg]) -> CGPath {
    let path = CGMutablePath()
    for seg in segs {
        switch seg {
        case let .move(x, y): path.move(to: CGPoint(x: x, y: y))
        case let .line(x, y): path.addLine(to: CGPoint(x: x, y: y))
        case let .arc(cx, cy, rx, ry, from, to):
            let steps = max(8, Int(abs(to - from) / 2))
            for i in 1...steps {
                path.addLine(to: ellipsePoint(cx, cy, rx, ry, from + (to - from) * CGFloat(i) / CGFloat(steps)))
            }
        }
    }
    return path
}

struct Wordmark {
    static let text = "silica"
    static let xHeight: CGFloat = 280
    static let stroke: CGFloat = 62
    static let dotRadius: CGFloat = 37

    var paths: [[Seg]] = []
    var dots: [CGPoint] = []
    var minX: CGFloat = 0
    var maxX: CGFloat = 0
    /// Ink bounds including the stroke; the baseline is y = 0.
    var minY: CGFloat { -1.5 * Wordmark.xHeight - Wordmark.stroke / 2 }
    var maxY: CGFloat { Wordmark.stroke / 2 }

    /// Lays the letters out starting with the left ink edge of the first letter at x = 0.
    init() {
        let h = Wordmark.xHeight, w = Wordmark.stroke
        let round: Set<Character> = ["s", "c", "a"]
        func extent(_ ch: Character) -> (CGFloat, CGFloat) {
            switch ch {
            case "s": return (-95, 95)
            case "c": return (-h / 2, h / 2 * cos(40 * .pi / 180))
            case "a": return (-h / 2, h / 2)
            default: return (0, 0)
            }
        }
        var cursor: CGFloat? = nil
        var previous: Character?
        for ch in Wordmark.text {
            let (left, right) = extent(ch)
            let origin: CGFloat
            if let c = cursor, let p = previous {
                let gap = round.contains(p) || round.contains(ch) ? w + 36 : w + 62
                origin = c + gap - left
            } else {
                origin = w / 2 - left
            }
            add(ch, at: origin)
            cursor = origin + right
            previous = ch
        }
        maxX = cursor! + w / 2
    }

    private mutating func add(_ ch: Character, at x: CGFloat) {
        let h = Wordmark.xHeight, r = h / 2
        switch ch {
        case "s":
            let rx: CGFloat = 95, ry = h / 4
            paths.append([moveToArcStart(x, -h + ry, rx, ry, -30),
                          .arc(cx: x, cy: -h + ry, rx: rx, ry: ry, from: -30, to: -270),
                          .arc(cx: x, cy: -h + 3 * ry, rx: rx, ry: ry, from: -90, to: 150)])
        case "c":
            paths.append([moveToArcStart(x, -r, r, r, -40), .arc(cx: x, cy: -r, rx: r, ry: r, from: -40, to: -320)])
        case "a":
            paths.append([moveToArcStart(x, -r, r, r, 0), .arc(cx: x, cy: -r, rx: r, ry: r, from: 0, to: 360),
                          .move(x + r, -h), .line(x + r, 0)])
        case "i":
            paths.append([.move(x, -h), .line(x, 0)])
            dots.append(CGPoint(x: x, y: -h - Wordmark.stroke / 2 - 34 - Wordmark.dotRadius))
        case "l":
            paths.append([.move(x, -1.5 * h), .line(x, 0)])
        default:
            fail("no glyph for \(ch)")
        }
    }

    func svg(colour: String, dx: CGFloat, dy: CGFloat) -> String {
        var out = "<g transform=\"translate(\(num(dx)) \(num(dy)))\" fill=\"\(colour)\" stroke=\"none\">\n"
        out += "<path d=\"\(paths.map(svgPath).joined())\" fill=\"none\" stroke=\"\(colour)\" stroke-width=\"\(num(Wordmark.stroke))\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n"
        for dot in dots { out += "<circle cx=\"\(num(dot.x))\" cy=\"\(num(dot.y))\" r=\"\(num(Wordmark.dotRadius))\"/>\n" }
        return out + "</g>\n"
    }
}

/// Horizontal lockup geometry: mark centred on the origin, wordmark to its right, ink vertically centred on the mark.
struct Lockup {
    let word = Wordmark()
    /// Clear space on every side: about one die.
    let margin: CGFloat = 80
    let gapToMark: CGFloat = 120
    var wordX: CGFloat { Mark.outer + gapToMark }
    var wordY: CGFloat { -(word.minY + word.maxY) / 2 }
    var minX: CGFloat { -Mark.outer }
    var maxX: CGFloat { wordX + word.maxX }
    var height: CGFloat { 2 * Mark.outer }
}

// MARK: SVG files

func svgDocument(viewBox: String, defs: String = "", body: String, title: String) -> String {
    """
    <?xml version="1.0" encoding="UTF-8"?>
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="\(viewBox)" role="img" aria-label="\(title)">
    <title>\(title)</title>
    \(defs.isEmpty ? "" : "<defs>\(defs)</defs>")
    \(body)</svg>

    """
}

func squareSVG(size: CGFloat) -> String {
    let mark = Mark.coarse
    let k = size * 0.38 / Mark.radius
    let defs = "<linearGradient id=\"bg\" x1=\"0\" y1=\"0\" x2=\"1\" y2=\"1\"><stop offset=\"0\" stop-color=\"\(hex(Palette.graphite))\"/><stop offset=\"1\" stop-color=\"\(hex(Palette.deepBlue))\"/></linearGradient>"
        + mark.gradientDef(id: "die", accent: .onDark)
    let body = "<rect width=\"\(num(size))\" height=\"\(num(size))\" rx=\"\(num(size * 0.22))\" fill=\"url(#bg)\"/>\n"
        + "<g transform=\"translate(\(num(size / 2)) \(num(size / 2))) scale(\(num(k)))\">\n" + mark.svg(gradientID: "die", accent: .onDark) + "</g>\n"
    return svgDocument(viewBox: "0 0 \(num(size)) \(num(size))", defs: defs, body: body, title: "silica")
}

func markSVGFile(mono: Bool) -> String {
    let c = Mark.outer + 12
    let m = Mark.fine
    return svgDocument(viewBox: "\(num(-c)) \(num(-c)) \(num(2 * c)) \(num(2 * c))",
                       defs: mono ? "" : m.gradientDef(id: "die", accent: .onLight),
                       body: m.svg(gradientID: "die", accent: .onLight, mono: mono), title: "silica")
}

func lockupSVGFile(dark: Bool) -> String {
    let l = Lockup()
    let accent: Accent = dark ? .onDark : .onLight
    let textColour = hex(dark ? Palette.paper : Palette.deepBlue)
    let m = Mark.fine
    let minX = l.minX - l.margin, minY = -Mark.outer - l.margin
    let body = m.svg(gradientID: "die", accent: accent) + l.word.svg(colour: textColour, dx: l.wordX, dy: l.wordY)
    return svgDocument(viewBox: "\(num(minX)) \(num(minY)) \(num(l.maxX + l.margin - minX)) \(num(l.height + 2 * l.margin))",
                       defs: m.gradientDef(id: "die", accent: accent), body: body, title: "silica")
}

// MARK: Raster rendering

func bitmap(_ width: Int, _ height: Int, _ draw: (CGContext) -> Void) -> CGImage {
    guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { fail("cannot create \(width)x\(height) context") }
    ctx.interpolationQuality = .high
    ctx.setAllowsAntialiasing(true)
    draw(ctx)
    guard let image = ctx.makeImage() else { fail("cannot render \(width)x\(height)") }
    return image
}

func pngData(_ image: CGImage) -> Data {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { fail("no PNG encoder") }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { fail("PNG encoding failed") }
    return data as Data
}

func drawBackground(_ ctx: CGContext, width: CGFloat, height: CGFloat) {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let body = CGGradient(colorsSpace: space, colors: [cg(Palette.graphite), cg(Palette.deepBlue)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(body, start: CGPoint(x: 0, y: height), end: CGPoint(x: width, y: 0), options: [])
    let sheen = CGGradient(colorsSpace: space, colors: [cg(0xFFFFFF, 0.12), cg(0xFFFFFF, 0)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(sheen, start: CGPoint(x: 0, y: height), end: CGPoint(x: 0, y: height * 0.45), options: [])
}

/// Draws the mark centred at `centre` (bitmap coordinates, y up) at `scale` pixels per mark unit.
func drawMark(_ ctx: CGContext, _ mark: Mark, centre: CGPoint, scale: CGFloat, accent: Accent) {
    ctx.saveGState()
    ctx.translateBy(x: centre.x, y: centre.y)
    ctx.scaleBy(x: scale, y: -scale)
    let rim = mark.rimCG
    if let tint = accent.tint {
        ctx.addPath(rim)
        ctx.setFillColor(cg(tint.colour, tint.alpha))
        ctx.fillPath()
    }
    ctx.saveGState()
    for d in mark.dies { ctx.addPath(CGPath(roundedRect: d, cornerWidth: Mark.dieCorner, cornerHeight: Mark.dieCorner, transform: nil)) }
    ctx.clip()
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let gradient = CGGradient(colorsSpace: space, colors: [cg(accent.from), cg(accent.to)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(gradient, start: CGPoint(x: -Mark.radius, y: -Mark.radius), end: CGPoint(x: Mark.radius, y: Mark.radius), options: [])
    ctx.restoreGState()
    ctx.addPath(rim)
    ctx.setStrokeColor(cg(accent.rim))
    ctx.setLineWidth(Mark.rimWidth)
    ctx.setLineJoin(.round)
    ctx.strokePath()
    ctx.restoreGState()
}

/// Draws the wordmark with its model origin (baseline, left ink edge) at `origin`.
func drawWordmark(_ ctx: CGContext, _ word: Wordmark, origin: CGPoint, scale: CGFloat, colour: UInt32) {
    ctx.saveGState()
    ctx.translateBy(x: origin.x, y: origin.y)
    ctx.scaleBy(x: scale, y: -scale)
    ctx.setStrokeColor(cg(colour))
    ctx.setFillColor(cg(colour))
    ctx.setLineWidth(Wordmark.stroke)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    for p in word.paths {
        ctx.addPath(cgPath(p))
        ctx.strokePath()
    }
    for dot in word.dots {
        ctx.fillEllipse(in: CGRect(x: dot.x - Wordmark.dotRadius, y: dot.y - Wordmark.dotRadius,
                                   width: 2 * Wordmark.dotRadius, height: 2 * Wordmark.dotRadius))
    }
    ctx.restoreGState()
}

/// Rounded tile with the mark (favicons) or a full-bleed square (touch and PWA icons).
func squareIcon(size: Int, tile: Bool, markRadiusRatio: CGFloat, mark: Mark) -> CGImage {
    let s = CGFloat(size)
    return bitmap(size, size) { ctx in
        ctx.saveGState()
        if tile { ctx.addPath(CGPath(roundedRect: CGRect(x: 0, y: 0, width: s, height: s), cornerWidth: s * 0.22, cornerHeight: s * 0.22, transform: nil)); ctx.clip() }
        drawBackground(ctx, width: s, height: s)
        ctx.restoreGState()
        drawMark(ctx, mark, centre: CGPoint(x: s / 2, y: s / 2), scale: s * markRadiusRatio / Mark.radius, accent: .onDark)
    }
}

func ogImage() -> CGImage {
    let width = 1200, height = 630
    let lockup = Lockup()
    let unitsWide = lockup.maxX - lockup.minX
    let scale: CGFloat = 860 / unitsWide
    return bitmap(width, height) { ctx in
        drawBackground(ctx, width: CGFloat(width), height: CGFloat(height))
        let left = (CGFloat(width) - 860) / 2
        let centre = CGPoint(x: left + Mark.outer * scale, y: 372)
        drawMark(ctx, Mark.fine, centre: centre, scale: scale, accent: .onDark)
        drawWordmark(ctx, lockup.word,
                     origin: CGPoint(x: centre.x + lockup.wordX * scale, y: centre.y - lockup.wordY * scale),
                     scale: scale, colour: Palette.paper)
        let font = CTFontCreateUIFontForLanguage(.system, 40, nil) ?? CTFontCreateWithName("Helvetica Neue" as CFString, 40, nil)
        let attributes: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): cg(Palette.mist),
            NSAttributedString.Key(kCTKernAttributeName as String): 0.6,
        ]
        let line = CTLineCreateWithAttributedString(NSAttributedString(string: "Local LLM server for Apple Silicon", attributes: attributes))
        let textWidth = CTLineGetTypographicBounds(line, nil, nil, nil)
        ctx.textPosition = CGPoint(x: (CGFloat(width) - CGFloat(textWidth)) / 2, y: 112)
        CTLineDraw(line, ctx)
    }
}

func icoData(_ images: [(size: Int, png: Data)]) -> Data {
    func le16(_ v: Int) -> [UInt8] { [UInt8(v & 255), UInt8((v >> 8) & 255)] }
    func le32(_ v: Int) -> [UInt8] { (0..<4).map { UInt8((v >> (8 * $0)) & 255) } }
    var out = Data(le16(0) + le16(1) + le16(images.count))
    var offset = 6 + 16 * images.count
    for image in images {
        out.append(contentsOf: [UInt8(image.size), UInt8(image.size), 0, 0] + le16(1) + le16(32) + le32(image.png.count) + le32(offset))
        offset += image.png.count
    }
    for image in images { out.append(image.png) }
    return out
}

// MARK: Main

let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0])
let appRoot = scriptURL.deletingLastPathComponent().deletingLastPathComponent()
let outDir = CommandLine.arguments.count > 1
    ? URL(fileURLWithPath: CommandLine.arguments[1])
    : appRoot.deletingLastPathComponent().appendingPathComponent("brand")
do { try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true) } catch { fail("\(error)") }

func write(_ name: String, _ text: String) {
    do { try text.write(to: outDir.appendingPathComponent(name), atomically: true, encoding: .utf8) } catch { fail("\(name): \(error)") }
    print("Wrote \(name)")
}

func write(_ name: String, _ data: Data) {
    do { try data.write(to: outDir.appendingPathComponent(name)) } catch { fail("\(name): \(error)") }
    print("Wrote \(name)")
}

write("logo-mark.svg", markSVGFile(mono: false))
write("logo-mark-mono.svg", markSVGFile(mono: true))
write("logo-horizontal.svg", lockupSVGFile(dark: false))
write("logo-horizontal-dark.svg", lockupSVGFile(dark: true))
write("favicon.svg", squareSVG(size: 64))
write("favicon-32.png", pngData(squareIcon(size: 32, tile: true, markRadiusRatio: 0.38, mark: .coarse)))
write("favicon.ico", icoData([16, 32, 48].map { ($0, pngData(squareIcon(size: $0, tile: true, markRadiusRatio: 0.38, mark: .coarse))) }))
write("apple-touch-icon.png", pngData(squareIcon(size: 180, tile: false, markRadiusRatio: 0.34, mark: .fine)))
write("icon-192.png", pngData(squareIcon(size: 192, tile: false, markRadiusRatio: 0.34, mark: .fine)))
write("icon-512.png", pngData(squareIcon(size: 512, tile: false, markRadiusRatio: 0.34, mark: .fine)))
write("og-image.png", pngData(ogImage()))
