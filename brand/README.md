# silica brand kit

Mark: a silicon wafer (circle with a flat at the bottom) cut into a grid of rounded dies. Wordmark: `silica`, lowercase,
drawn from round-capped strokes (circles and straight stems), so it needs no font and no licence.

## Colours

| Name | Hex | Use |
|---|---|---|
| Deep blue | `#0E1630` | dark background end, wordmark on light |
| Graphite | `#34425F` | dark background start |
| Ice | `#D6F2FF` | mark rim and dies start on dark |
| Sky | `#78BEF0` | dies gradient end on dark |
| Azure | `#4C9BE0` | mark rim on light |
| Azure light / Cobalt | `#5BA8EA` / `#2E6DB8` | dies gradient on light |
| Paper | `#EAF6FF` | wordmark on dark |
| Mist | `#A9C4E0` | tagline on dark |

Dark background: linear gradient 135 degrees from Graphite to Deep blue.

## Rules

- Clear space: half the wafer diameter on every side of the mark or lockup.
- Minimum size: mark 16 px (use `favicon.svg` / `favicon.ico`, which have a coarser die grid); horizontal logo 96 px wide.
- Light backgrounds: `logo-mark.svg`, `logo-horizontal.svg`. Dark backgrounds: `logo-horizontal-dark.svg` or the tile
  icons. `logo-mark-mono.svg` paints with `currentColor`: set `color` on the parent element.
- Do not recolour the gradient, stretch, rotate, add effects or set the wordmark in another typeface.
- `icon-192.png`, `icon-512.png` and `apple-touch-icon.png` are full-bleed squares with the mark inside the maskable safe
  zone; the OS applies the corner mask.

## Files

| File | What |
|---|---|
| `logo-mark.svg` | wafer mark, works on light and dark |
| `logo-mark-mono.svg` | single colour (`currentColor`) |
| `logo-horizontal.svg` / `-dark.svg` | mark + wordmark for light / dark backgrounds (transparent) |
| `favicon.svg`, `favicon.ico` (16/32/48), `favicon-32.png` | rounded tile, coarse die grid |
| `apple-touch-icon.png` (180), `icon-192.png`, `icon-512.png` | touch and PWA icons |
| `og-image.png` | 1200x630 social card |

The macOS app icon is `app/Packaging/AppIcon.icns` (`app/scripts/make-icon.swift`). The menu-bar glyphs are drawn in code
by `app/Sources/SilicaApp/MenuBarGlyph.swift` as template images: dashed rim (stopped), rim and dies (idle), solid wafer
with dies cut out (generating), rim and dies with a warning badge (error).

## Regenerate

```sh
swift app/scripts/make-brand.swift   # writes this folder
swift app/scripts/make-icon.swift    # writes app/Packaging/AppIcon.icns
```

Both scripts use only CoreGraphics, CoreText and ImageIO. The SVG and PNG outputs share one geometry in `make-brand.swift`.
