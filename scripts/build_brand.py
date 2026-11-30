#!/usr/bin/env python3
"""Generate the KinOpt marks (SVG) in docs/assets/brand/. Dev only: needs fontTools (in the pixi env).

The mark shares the visual language of PhosKinTime-Vis (navy tile, drafting grid, copper gear), with
KinOpt's subject inside: three kinases feeding one phosphosite through edges whose widths stand for
the alpha weights, above a fitted time course through observations.
The wordmark is outlined from PKV Sans Bold (PhosKinTime-Vis, derived from Noto Sans, SIL OFL 1.1),
so it renders identically everywhere; the font itself is not copied into this repository.

Usage:
    pixi run -e dev python scripts/build_brand.py [--font PATH/TO/PKVSans-Bold.ttf]
Rasters (logo-512.png, apple-touch-icon.png, favicon.ico) are made from the SVGs with Inkscape when it
is on PATH.
"""
import argparse
import math
import shutil
import struct
import subprocess
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "brand"
DEFAULT_FONT = ROOT.parent / "phoskintime-vis" / "src" / "assets" / "fonts" / "PKVSans-Bold.ttf"
NAVY, NAVY_LINE, COPPER, COPPER_DARK = "#1f2a44", "#34415f", "#c4692f", "#8f4a22"
ORANGE, AMBER, RED, TEAL, BLUE = "#ff9f1c", "#ffbf69", "#e71d36", "#2ec4b6", "#3a8fd6"
# Second line of the wordmark: a neutral description (KinOpt lives at bibymaths/KinOpt).
SUBTITLE = "Kinase effects on phosphorylation"


def gear(cx, cy, outer, root, inner, teeth):
    """A gear ring as one path (outer toothed contour plus a circular hole, even-odd)."""
    step = 2 * math.pi / teeth
    pts = []
    for i in range(teeth):
        a = i * step - math.pi / 2
        for da, r in ((-0.30, root), (-0.19, outer), (0.19, outer), (0.30, root)):
            pts.append((cx + r * math.cos(a + da * step), cy + r * math.sin(a + da * step)))
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
    hole = f"M{cx - inner} {cy}a{inner} {inner} 0 1 0 {2 * inner} 0a{inner} {inner} 0 1 0 {-2 * inner} 0Z"
    return d + hole


def mark(prefix="m"):
    """The full mark on a 512 x 512 canvas (returns inner SVG)."""
    grid = "".join(f"M{v} 0V512M0 {v}H512" for v in (64, 256, 448))
    kinases = ((158, 168, BLUE, 24), (256, 132, TEAL, 30), (354, 168, BLUE, 24))
    site = (256, 252)
    widths = (18, 10, 5)  # alpha weights of the three edges
    edges = "".join(f'<path d="M{x} {y}L{site[0]} {site[1]}" stroke="#8fa3c7" stroke-width="{w}" stroke-linecap="round"/>'
                    for (x, y, _, _), w in zip(kinases, widths))
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>' for x, y, c, r in kinases)
    obs = ((136, 344), (174, 334), (212, 306), (262, 312), (312, 330), (362, 318), (404, 300))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="9"/>' for x, y in obs)
    return f"""<defs>
<linearGradient id="{prefix}-wave" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{ORANGE}"/><stop offset="0.55" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<clipPath id="{prefix}-in"><circle cx="256" cy="256" r="164"/></clipPath>
<clipPath id="{prefix}-tile"><rect width="512" height="512" rx="104"/></clipPath>
</defs>
<g clip-path="url(#{prefix}-tile)"><rect width="512" height="512" fill="{NAVY}"/><path d="{grid}M0 0L512 512M512 0L0 512" stroke="{NAVY_LINE}" stroke-width="3" fill="none"/></g>
<path d="{gear(256, 256, 232, 200, 172, 12)}" fill="{COPPER}" fill-rule="evenodd" stroke="{COPPER_DARK}" stroke-width="6" stroke-linejoin="round"/>
<circle cx="256" cy="256" r="172" fill="{NAVY}"/>
<g clip-path="url(#{prefix}-in)">
<g fill="{BLUE}"><rect x="150" y="372" width="34" height="58" rx="5" opacity="0.35"/><rect x="194" y="356" width="34" height="74" rx="5" opacity="0.45"/><rect x="238" y="340" width="34" height="90" rx="5" opacity="0.6"/><rect x="282" y="352" width="34" height="78" rx="5" opacity="0.45"/><rect x="326" y="366" width="34" height="64" rx="5" opacity="0.35"/></g>
<path d="M92 360C140 360 170 318 214 308C256 298 280 330 322 326C364 322 388 300 424 294" stroke="url(#{prefix}-wave)" stroke-width="22" fill="none" stroke-linecap="round"/>
<g fill="#ffffff" stroke="{NAVY}" stroke-width="4">{dots}</g>
{edges}
</g>
<g stroke="#ffffff" stroke-width="7">{nodes}</g>
<circle cx="{site[0]}" cy="{site[1]}" r="32" fill="{RED}" stroke="#ffffff" stroke-width="7"/>
<path d="M247 271V235h12a11.5 11.5 0 0 1 0 23h-12" fill="none" stroke="#ffffff" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>"""


def favicon():
    """Simplified mark that stays legible at 16 px: tile, copper ring, weighted edges, phosphosite."""
    return f"""<rect width="64" height="64" rx="14" fill="{NAVY}"/>
<path d="{gear(32, 32, 30, 25.5, 21.5, 8)}" fill="{COPPER}" fill-rule="evenodd"/>
<path d="M19 20L32 36M45 20L32 36" stroke="#8fa3c7" stroke-width="5" stroke-linecap="round"/>
<circle cx="19" cy="20" r="5" fill="{BLUE}"/><circle cx="45" cy="20" r="5" fill="{TEAL}"/>
<circle cx="32" cy="37" r="8" fill="{RED}" stroke="#fff" stroke-width="2.5"/>"""


def outline(font, text, size, x, y, fill):
    """Text as paths; returns (svg, advance width)."""
    glyphs, cmap, upm = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
    scale, pen_x, parts = size / upm, 0, []
    for ch in text:
        name = cmap[ord(ch)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        if pen.getCommands():
            parts.append(f'<path transform="translate({x + pen_x * scale:.2f} {y}) scale({scale:.5f} {-scale:.5f})" '
                         f'd="{pen.getCommands()}"/>')
        pen_x += glyphs[name].width
    return f'<g fill="{fill}">{"".join(parts)}</g>', pen_x * scale


def svg(view_w, view_h, body, label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} {view_h}" role="img" aria-label="{label}">{body}</svg>\n'


def wordmark(font, ink, accent, sub):
    a, wa = outline(font, "Kin", 96, 190, 108, ink)
    b, wb = outline(font, "Opt", 96, 190 + wa, 108, accent)
    c, wc = outline(font, SUBTITLE, 40, 193, 158, sub)
    icon = f'<g transform="scale({168 / 512})">{mark("w")}</g>'
    return svg(round(max(190 + wa + wb, 193 + wc) + 8), 168, icon + a + b + c, f"KinOpt: {SUBTITLE}")


def rasters():
    """PNG and ICO versions, if Inkscape and ImageMagick are available."""
    inkscape = shutil.which("inkscape")
    if not inkscape:
        print("inkscape not found: rasters not written")
        return
    for name, src, size in (("logo-512.png", "logo.svg", 512), ("apple-touch-icon.png", "logo.svg", 180),
                            ("favicon-16.png", "favicon.svg", 16), ("favicon-32.png", "favicon.svg", 32),
                            ("favicon-48.png", "favicon.svg", 48)):
        subprocess.run([inkscape, str(OUT / src), "-w", str(size), "-h", str(size), "-o", str(OUT / name)],
                       check=True, capture_output=True)
    # ICO container with PNG entries (16, 32, 48)
    images = [(s, (OUT / f"favicon-{s}.png").read_bytes()) for s in (16, 32, 48)]
    head = bytearray(6 + 16 * len(images))
    struct.pack_into("<HHH", head, 0, 0, 1, len(images))
    offset = len(head)
    for i, (s, data) in enumerate(images):
        struct.pack_into("<BBBBHHII", head, 6 + 16 * i, s, s, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    (OUT / "favicon.ico").write_bytes(bytes(head) + b"".join(d for _, d in images))
    for s in (16, 32, 48):
        (OUT / f"favicon-{s}.png").unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--font", type=Path, default=DEFAULT_FONT, help="PKV Sans Bold (from PhosKinTime-Vis)")
    args = ap.parse_args()
    font = TTFont(args.font)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logo.svg").write_text(svg(512, 512, mark(), "KinOpt"))
    (OUT / "favicon.svg").write_text(svg(64, 64, favicon(), "KinOpt"))
    (OUT / "wordmark-light.svg").write_text(wordmark(font, NAVY, "#12857b", "#a3531f"))
    (OUT / "wordmark-dark.svg").write_text(wordmark(font, "#f4f6fb", TEAL, "#e8935c"))
    rasters()
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
