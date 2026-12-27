import AppKit

/// Template images of the wafer mark for the status item. Drawn in code so they stay crisp at any scale and need no
/// resource bundle. Shapes differ per state, not only tone: a menu bar shows no colour.
@MainActor
enum MenuBarGlyph {
    enum Style: CaseIterable {
        /// Dashed rim, no dies.
        case stopped
        /// Rim and dies.
        case idle
        /// Solid wafer with the dies cut out.
        case generating
        /// Rim and dies with a warning badge.
        case error
    }

    static let side: CGFloat = 18
    private static let centre = CGPoint(x: 9, y: 9)
    private static let rimRadius: CGFloat = 7.8
    private static let rimWidth: CGFloat = 1.2
    private static let flatRatio: CGFloat = 0.86
    private static let diePitch: CGFloat = 3
    private static let dieSide: CGFloat = 2
    private static let dieCorner: CGFloat = 0.4
    private static var cache: [Style: NSImage] = [:]

    static func image(_ style: Style) -> NSImage {
        if let cached = cache[style] { return cached }
        let image = NSImage(size: NSSize(width: side, height: side), flipped: true) { _ in
            draw(style)
            return true
        }
        image.isTemplate = true
        cache[style] = image
        return image
    }

    /// Grid cells of the 3x3 die block, centred on the wafer (y grows downwards).
    static var dieRects: [CGRect] {
        (-1...1).flatMap { row in
            (-1...1).map { col in
                CGRect(
                    x: centre.x + CGFloat(col) * diePitch - dieSide / 2,
                    y: centre.y + CGFloat(row) * diePitch - dieSide / 2, width: dieSide, height: dieSide)
            }
        }
    }

    private static var waferPath: CGPath {
        let flatY = rimRadius * flatRatio
        let half = (rimRadius * rimRadius - flatY * flatY).squareRoot()
        let start = atan2(flatY, half)
        let end = atan2(flatY, -half) - 2 * .pi
        let path = CGMutablePath()
        let steps = 120
        for i in 0...steps {
            let a = start + (end - start) * CGFloat(i) / CGFloat(steps)
            let p = CGPoint(x: centre.x + rimRadius * cos(a), y: centre.y + rimRadius * sin(a))
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        path.closeSubpath()
        return path
    }

    private static func draw(_ style: Style) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.setFillColor(NSColor.black.cgColor)
        ctx.setStrokeColor(NSColor.black.cgColor)
        let dies = CGMutablePath()
        for rect in dieRects {
            dies.addPath(CGPath(roundedRect: rect, cornerWidth: dieCorner, cornerHeight: dieCorner, transform: nil))
        }
        switch style {
        case .stopped:
            ctx.addPath(waferPath)
            ctx.setLineWidth(rimWidth)
            ctx.setLineDash(phase: 0, lengths: [2.4, 1.8])
            ctx.strokePath()
        case .idle:
            drawRimAndDies(ctx, dies)
        case .generating:
            ctx.addPath(waferPath)
            ctx.fillPath()
            ctx.setBlendMode(.destinationOut)
            ctx.addPath(dies)
            ctx.fillPath()
        case .error:
            drawRimAndDies(ctx, dies)
            drawWarningBadge(ctx)
        }
    }

    private static func drawRimAndDies(_ ctx: CGContext, _ dies: CGPath) {
        ctx.addPath(waferPath)
        ctx.setLineWidth(rimWidth)
        ctx.strokePath()
        ctx.addPath(dies)
        ctx.fillPath()
    }

    /// Triangle with an exclamation mark in the lower-right corner, separated from the wafer by a transparent halo.
    private static func drawWarningBadge(_ ctx: CGContext) {
        let apex = CGPoint(x: 13.6, y: 9.4), left = CGPoint(x: 9.6, y: 16.6), right = CGPoint(x: 17.6, y: 16.6)
        let triangle = CGMutablePath()
        triangle.move(to: apex)
        triangle.addLine(to: right)
        triangle.addLine(to: left)
        triangle.closeSubpath()
        ctx.setBlendMode(.destinationOut)
        ctx.addPath(triangle)
        ctx.setLineWidth(2.4)
        ctx.setLineJoin(.round)
        ctx.drawPath(using: .fillStroke)
        ctx.setBlendMode(.normal)
        ctx.addPath(triangle)
        ctx.setLineWidth(0.8)
        ctx.drawPath(using: .fillStroke)
        ctx.setBlendMode(.destinationOut)
        ctx.fill(CGRect(x: 13.15, y: 11.9, width: 0.9, height: 2.6))
        ctx.fill(CGRect(x: 13.15, y: 15.1, width: 0.9, height: 0.9))
    }
}
