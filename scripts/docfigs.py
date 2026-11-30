"""SVG figures of the docs site: the shared chart style, and diagrams of the
concepts the pages explain. scripts/sync_docs.py writes them to docs/assets/
and checks in CI that they are current.

Every figure is drawn from data, not by hand: the Q4 rule figure quantizes its
block with tools/mlb.py, and the others take their facts from the code (the
matrix classes, the release wrappers' ISA order) as noted where they do. They
use mlb's private names (_CLASS_OF, _q4_round, _q4_search, _sum32);
tests/test_docs.py pins the scale figure to mlb's own choice.
"""
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mlb  # noqa: E402

# Blue, orange, aqua and yellow: the first four categorical slots of a palette
# checked for color-vision deficiency (adjacent CVD ΔE >= 8.4) in light and
# dark mode; aqua and yellow are below 3:1 on white, so they always carry a
# label. .f* are tints of the same hues for boxes behind text. The figures
# follow the reader's system setting, as images cannot see the site's switch.
STYLE = (
    ".bg{fill:#fff;stroke:#e5e7eb}.t{fill:#1f2937}.m{fill:#6b7280}.g{stroke:#eceef1}"
    ".ax{stroke:#9ca3af}.s1{fill:#2a78d6}.s2{fill:#eb6834}.s3{fill:#1baf7a}.s4{fill:#eda100}"
    ".k1{stroke:#2a78d6}.k2{stroke:#eb6834}.k3{stroke:#1baf7a}.k4{stroke:#eda100}"
    ".sx{fill:#9ca3af}.k0{stroke:#c9ccd1}.f1{fill:#e4eefb}.f2{fill:#fde9e0}.f3{fill:#dcf4ea}.f4{fill:#fdf1d6}.f0{fill:#f3f4f6}"
    ".lb{fill:#fff}.ring{stroke:#fff}.cn{stroke:#c9ccd1}.ln{stroke:#9ca3af;fill:none}"
    ".box{fill:#fff;stroke:#c9ccd1}.on{fill:#fff}.ondk{fill:#1f2937}.ah{fill:#9ca3af}"
    ".h{paint-order:stroke;stroke:#fff;stroke-width:3px;stroke-linejoin:round}"
    ".r0{fill:#184f95}.r1{fill:#256abf}.r2{fill:#3987e5}.r3{fill:#6da7ec}.r4{fill:#9ec5f4}"
    ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}\n"
    "@media (prefers-color-scheme:dark){.bg{fill:#1f2023;stroke:#3a3b40}.t{fill:#e5e7eb}"
    ".m{fill:#9ca3af}.g{stroke:#2e3035}.ax{stroke:#6b7280}.s1{fill:#3987e5}.s2{fill:#d95926}"
    ".sx{fill:#6b7280}.k0{stroke:#4b4f57}.s3{fill:#199e70}.s4{fill:#c98500}.k1{stroke:#3987e5}.k2{stroke:#d95926}.k3{stroke:#199e70}"
    ".k4{stroke:#c98500}.f1{fill:#1d2d45}.f2{fill:#3b2519}.f3{fill:#16362b}.f4{fill:#382d12}"
    ".f0{fill:#2a2c31}.lb{fill:#1f2023}.ring{stroke:#1f2023}.cn{stroke:#4b4f57}"
    ".ln{stroke:#6b7280}.box{fill:#1f2023;stroke:#4b4f57}.ah{fill:#6b7280}.h{stroke:#1f2023}"
    ".r0{fill:#b7d3f6}.r1{fill:#86b6ef}.r2{fill:#5598e7}.r3{fill:#2a78d6}.r4{fill:#1c5cab}}"
)

ARROW = ('<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
         'orient="auto-start-reverse"><path class="ah" d="M0,0L8,4L0,8z"/></marker></defs>')


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_head(cid, W, H, title, subtitle, desc, legend=()):
    """Opening of a figure: card, title, subtitle and a legend of (class, label, mark)
    at the top right, mark "bar", "dot" or "box"."""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="{cid}-title {cid}-desc" font-family="system-ui, -apple-system, '
        'Segoe UI, Roboto, Helvetica, Arial, sans-serif">',
        f'<title id="{cid}-title">{esc(title)}</title>',
        f'<desc id="{cid}-desc">{esc(desc)}</desc>',
        f"<style>\n{STYLE}\n</style>",
        ARROW,
        f'<rect class="bg" x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8"/>',
        f'<text class="t" x="20" y="32" font-size="17" font-weight="600">{esc(title)}</text>',
        f'<text class="m" x="20" y="54" font-size="13">{esc(subtitle)}</text>',
    ]
    x = W - 20
    for cls, label, mark in reversed(legend):
        x -= 7.2 * len(label) + 30
        if mark == "dot":
            out.append(f'<circle class="{cls}" cx="{x + 6}" cy="74" r="5"/>')
        elif mark == "box":
            k = cls.replace("f", "k")
            out.append(f'<rect class="{cls} {k}" x="{x}" y="68" width="12" height="12" rx="3"/>')
        else:
            out.append(f'<rect class="{cls}" x="{x}" y="68" width="12" height="12" rx="3"/>')
        out.append(f'<text class="t" x="{x + 17}" y="79" font-size="13">{esc(label)}</text>')
    return out


def text(x, y, s, size=12, cls="t", anchor="start", weight=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}"{a}{w}{extra}>{esc(s)}</text>'


def rect(x, y, w, h, cls, rx=4, extra=""):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"{extra}/>'


def line(x1, y1, x2, y2, cls="ln", width=1, arrow=False, extra=""):
    m = ' marker-end="url(#ah)"' if arrow else ""
    return (f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke-width="{width}"{m}{extra}/>')


def hbar(cls, x0, y, w, h, r=4):
    """A bar from the baseline x0, square there, rounded at its data end."""
    r = min(r, w / 2, h / 2)
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}'
            f'a{r},{r} 0 0 1 {-r},{r}h{-(w - r):.1f}z"/>')


def grab(path, pattern, group=1):
    """The match of pattern in a repository file, or an error naming both."""
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        m = re.search(pattern, f.read(), re.M)
    if not m:
        raise RuntimeError(f"docfigs.py: no {pattern!r} in {path}; update the figure that reads it")
    return m.group(group)


def footnotes(out, H, lines):
    """Muted notes at the bottom of a figure, the last one 14 px above its edge."""
    for i, s in enumerate(lines):
        out.append(text(20, H - 14 - 15 * (len(lines) - 1 - i), s, 11, "m"))


def close(out):
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- Q4_0 block

def q4_block():
    """Byte layout of one Q4_0 block: 32 weights, 16 bytes of nibbles, one scale."""
    W, H, x0 = 760, 396, 56
    out = svg_head("q4b", W, H, "One Q4_0 block: 32 weights in 18 bytes",
                   "Byte j holds weight j in its low nibble and weight j + 16 in its high nibble",
                   "A block of 32 weights of one row. Weights 0 to 15 go to the low nibbles of bytes 0 to 15, "
                   "weights 16 to 31 to their high nibbles. One f16 scale d per block. Each weight is "
                   "d times (nibble minus 8). 16 bytes plus a 2-byte scale per 32 weights is 4.5 bits per weight.",
                   (("f1", "weights 0–15 · low nibble", "box"), ("f2", "weights 16–31 · high nibble", "box")))
    cw, cy, ch = 20, 108, 24
    out.append(text(x0, cy - 10, "32 consecutive weights of one row", 12, "m"))
    for j in range(32):
        f, k = ("f1", "k1") if j < 16 else ("f2", "k2")
        out.append(rect(x0 + j * cw + 1, cy, cw - 2, ch, f"{f} {k}", 3))
        out.append(text(x0 + j * cw + cw / 2, cy + 16, str(j), 11, "t", "middle"))
    bw, by, bh = 40, 222, 30
    for j in range(32):    # a thread from each weight to its nibble
        k = "k1" if j < 16 else "k2"
        b = j % 16
        tx = x0 + b * bw + (bw * 0.75 if j < 16 else bw * 0.25)
        out.append(line(x0 + j * cw + cw / 2, cy + ch, tx, by, k, 1, extra=' opacity="0.55"'))
    for b in range(16):
        x = x0 + b * bw
        out.append(rect(x + 1, by, bw / 2 - 1, bh, "f2 k2", 0))
        out.append(rect(x + bw / 2, by, bw / 2 - 1, bh, "f1 k1", 0))
        out.append(text(x + bw * 0.25 + 0.5, by + 19, str(b + 16), 11, "t", "middle"))
        out.append(text(x + bw * 0.75, by + 19, str(b), 11, "t", "middle"))
        out.append(text(x + bw / 2, by + bh + 14, f"byte {b}" if b in (0, 15) else str(b), 10, "m", "middle"))
    out.append(text(x0 + bw * 0.25, by + bh + 28, "high", 10, "m", "middle"))
    out.append(text(x0 + bw * 0.75, by + bh + 28, "low", 10, "m", "middle"))
    out.append(text(x0 + 16 * bw + 8, by + 13, "q array:", 11, "m"))
    out.append(text(x0 + 16 * bw + 8, by + 27, "16 bytes", 11, "m"))
    dy = 316
    out.append(rect(x0, dy, 76, 30, "f0 cn", 4, ' stroke-width="1"'))
    out.append(text(x0 + 38, dy + 20, "d (f16)", 12, "t", "middle", 600))
    out.append(text(x0 + 88, dy + 13, "d array: one scale per block,", 11, "m"))
    out.append(text(x0 + 88, dy + 27, "2 bytes (4 with --scales f32)", 11, "m"))
    out.append(text(x0 + 310, dy + 13, "weight = d × (nibble − 8)", 13, "t", weight=600))
    out.append(text(x0 + 310, dy + 30, "nibble 0…15 → −8…7", 12, "m"))
    out.append(text(20, H - 16, "16 + 2 bytes per 32 weights: 4.5 bits per weight (Q8_0: 32 + 2 bytes, 8.5 bits). "
                    "An .mlb matrix stores all its q bytes, then all its scales.", 11, "m"))
    return close(out)


# ------------------------------------------------------- Q4 rules, one block

# One block of 32 N(0, 1) weights (float32, exact): of 10,000 such blocks drawn
# with np.random.RandomState(2026).standard_normal((10000, 32)), the one whose
# x²-weighted error gain from the fit over rounding is closest to the median
# gain, 13.5%. Frozen here so the figure depends on tools/mlb.py alone.
RULE_BLOCK = [
    1.3784735202789307, -0.42840808629989624, 0.31526798009872437, 0.22821161150932312,
    -0.8554569482803345, 0.21669018268585205, 1.6993629932403564, 2.8866677284240723,
    0.0889405757188797, 0.4782054126262665, -0.08589601516723633, 1.2714439630508423,
    0.17268911004066467, 0.5323359370231628, 0.47243252396583557, -0.3709712624549866,
    1.914878487586975, 1.218019723892212, -1.3213094472885132, -0.21773004531860352,
    -0.5950336456298828, 0.6493209600448608, 0.5462523102760315, 0.9069897532463074,
    -0.2608533501625061, 0.7947153449058533, -0.09541251510381699, 0.29951539635658264,
    -0.7432442307472229, -0.34067896008491516, -0.05399332568049431, 1.0142261981964111]
RULE_MEDIAN_GAIN = 0.135


def weighted_error(x, lv, d):
    """Error of one block weighted by x², summed exactly."""
    return math.fsum(v * v * (v - q * d) ** 2 for v, q in zip(x, lv))


def fit_candidates(x):
    """[(d, levels)] of the fit's 13 candidates (mlb.Q4_STEPS), each d by least
    squares as tools/mlb.py fits it; mlb._q4_search keeps the one of least error."""
    b = np.asarray(x, np.float32)
    mx = b[np.abs(b).argmax()]
    y = b / mx
    out = []
    for s in mlb.Q4_STEPS:
        lv = np.clip(np.rint(y * -(8 + s)), -8, 7)
        w = b * b
        d = float(mlb._sum32((w * b * lv)[None])[0] / mlb._sum32((w * lv * lv)[None])[0])
        out.append((d, lv.tolist()))
    return out


def q4_rules():
    xs = [float(v) for v in RULE_BLOCK]
    b = np.asarray(xs, np.float32)[None]
    lr, dr = mlb._q4_round(b)
    lf, df = mlb._q4_search(b)
    lr, dr, lf, df = lr[0].tolist(), float(dr[0]), lf[0].tolist(), float(df[0])
    er, ef = weighted_error(xs, lr, dr), weighted_error(xs, lf, df)
    cands = [(abs(d), weighted_error(xs, lv, d)) for d, lv in fit_candidates(xs)]
    # the error at every scale, each weight rounded to its nearest level
    sign = math.copysign(1, dr)
    lo, hi = abs(dr) * 0.92, abs(dr) * 1.40
    curve = []
    for i in range(401):
        d = (lo + (hi - lo) * i / 400) * sign
        curve.append((abs(d), weighted_error(xs, [min(7, max(-8, round(v / d))) for v in xs], d)))
    W, H, left, right, top, bottom = 760, 452, 70, 40, 92, 100
    ymax = max(e for _, e in curve) * 1.05
    pw, ph = W - left - right, H - top - bottom
    X = lambda d: left + (d - lo) / (hi - lo) * pw                     # noqa: E731
    Y = lambda e: top + ph - e / ymax * ph                             # noqa: E731
    pct = f"{(ef / er - 1) * 100:+.0f}%".replace("-", "−")
    desc = (f"x²-weighted error of one block of 32 Gaussian weights against its scale d. Rounding takes "
            f"d = largest weight ÷ 8 = {abs(dr):.4f}, error {er:.3f}. The fit tries 13 mappings of the largest "
            f"weight and fits d to each by least squares; it keeps d = {abs(df):.4f}, error {ef:.3f} ({pct}).")
    out = svg_head("q4r", W, H, "Rounding against fitting the scale of one block",
                   f"Error of 32 Gaussian weights (weighted by x²) at each scale d; the block is the median "
                   f"of 10,000 by the fit's gain ({RULE_MEDIAN_GAIN * 100:.0f}%)", desc,
                   (("sx", "rounded", "dot"), ("s1", "fit candidates", "dot")))
    # axes and grid
    step = 0.5 if ymax > 2 else 0.1
    v = 0.0
    while v <= ymax:
        out.append(line(left, Y(v), W - right, Y(v), "g", 1))
        out.append(text(left - 8, Y(v) + 4, f"{v:.1f}", 11, "m", "end"))
        v = round(v + step, 6)
    dstep = 0.01
    t = math.ceil(lo / dstep) * dstep
    while t <= hi:
        out.append(line(X(t), top + ph, X(t), top + ph + 4, "ax", 1))
        out.append(text(X(t), top + ph + 18, f"{t:.2f}", 11, "m", "middle"))
        t = round(t + dstep, 6)
    out.append(line(left, top + ph, W - right, top + ph, "ax", 1))
    out.append(text(left + pw / 2, top + ph + 38, "scale d (absolute value)", 12, "m", "middle"))
    out.append(text(20, top - 12, "x²-weighted error", 12, "m"))
    pts = " ".join(f"{X(d):.1f},{Y(e):.1f}" for d, e in curve)
    out.append(f'<polyline class="ln" points="{pts}" stroke-width="1.5" stroke-linejoin="round"/>')
    for d, e in cands:
        out.append(f'<circle class="s1 ring" cx="{X(d):.1f}" cy="{Y(e):.1f}" r="4" stroke-width="1.5" '
                   'opacity="0.55"/>')
    out.append(f'<circle class="sx ring" cx="{X(abs(dr)):.1f}" cy="{Y(er):.1f}" r="6" stroke-width="2"/>')
    out.append(f'<circle class="s1 ring" cx="{X(abs(df)):.1f}" cy="{Y(ef):.1f}" r="6" stroke-width="2"/>')
    out.append(text(X(abs(dr)), Y(er) - 14, f"rounded: {er:.3f}", 12, "t h", "middle"))
    out.append(text(X(abs(df)) + 10, Y(ef) + 22, f"fitted: error {ef:.3f} ({pct})", 12, "t h", weight=600))
    out.append(text(20, H - 30, "The curve rounds every weight to the nearest level of each d. Rounding takes "
                    "d = largest weight ÷ 8; the fit tries 13", 11, "m"))
    out.append(text(20, H - 15, "mappings of the largest weight, fits d to each, keeps the lowest (--q4-rule fit). "
                    "flat weights the error by sqrt(s2 + x²) instead.", 11, "m"))
    return close(out)


# ------------------------------------------------------------- weight packing

def packing():
    W, H = 760, 500
    G, S = 4, 8      # rows per group, 4-byte steps per Q8_0 block
    rows = ("s1", "s2", "s3", "s4")
    oncls = ("on", "on", "on", "ondk")    # white on blue, orange and aqua; dark on yellow
    out = svg_head("pk", W, H, "Weight packing: G rows interleaved in 4-byte steps",
                   "Q8_0, G = 4 (SSE2, SSE4.1, NEON); G is 8 for AVX2 and AVX-VNNI, 16 for AVX-512 VNNI",
                   "Row-major order stores row 0's 32 bytes, then row 1's. The packed order stores step 0 "
                   "(bytes 0 to 3) of rows 0 to 3, then step 1 of rows 0 to 3, and so on. One 16-byte load "
                   "then holds 4 bytes of each of the 4 rows, and one dot instruction against 4 activation "
                   "bytes broadcast to every lane adds to all 4 rows' sums.",
                   tuple((rows[r], f"row {r}", "bar") for r in range(G)))
    x0, cw, ch = 60, 20, 22

    def strip(y, order, label, sub):
        out.append(text(20, y - 22, label, 13, "t", weight=600))
        out.append(text(20 + 7.4 * len(label) + 12, y - 22, sub, 11, "m"))
        for i, (r, s) in enumerate(order):
            out.append(rect(x0 + i * cw + 1, y, cw - 2, ch, rows[r], 3))
            out.append(text(x0 + i * cw + cw / 2, y + 15, str(s), 11, oncls[r], "middle"))
        out.append(line(x0, y + ch + 8, x0 + len(order) * cw, y + ch + 8, "ln", 1, True))
        out.append(text(x0 + len(order) * cw + 6, y + ch + 12, "memory", 11, "m"))

    ya, yb = 116, 202
    strip(ya, [(r, s) for r in range(G) for s in range(S)], "Row-major (the file)",
          "each row's block in turn; the digit is the 4-byte step")
    strip(yb, [(r, s) for s in range(S) for r in range(G)], "Packed (in memory, at load)",
          "step s of every row in the group, then step s + 1")
    # brace over the first load
    out.append(f'<path class="ln" d="M{x0 + 1},{yb - 6}v-5h{G * cw - 2}v5" stroke-width="1.2"/>')
    out.append(text(x0 + G * cw + 8, yb - 8, "one 16-byte load: 4 bytes of each row", 11, "m"))
    # one instruction
    yc = 296
    out.append(text(20, yc - 14, "One dot instruction advances all G rows", 13, "t", weight=600))
    lx, lw = 60, 76
    for r in range(G):
        out.append(rect(lx + r * (lw + 4), yc, lw, 26, rows[r], 4))
        out.append(text(lx + r * (lw + 4) + lw / 2, yc + 17, f"row {r} · 4 B", 10, oncls[r], "middle"))
    out.append(text(lx + 2 * (lw + 4) - 2, yc + 44, "×", 16, "m", "middle"))
    for r in range(G):
        out.append(rect(lx + r * (lw + 4), yc + 54, lw, 26, "f0 cn", 4, ' stroke-width="1"'))
        out.append(text(lx + r * (lw + 4) + lw / 2, yc + 71, "x[c…c+3]", 10, "t", "middle"))
    out.append(text(lx + G * (lw + 4) + 6, yc + 71, "activation bytes, broadcast", 11, "m"))
    out.append(line(lx + G * (lw + 4) + 10, yc + 13, lx + G * (lw + 4) + 60, yc + 13, "ln", 1.2, True))
    ix = lx + G * (lw + 4) + 66
    out.append(text(ix, yc + 9, "vpdpbusd (VNNI) · sdot (NEON dotprod)", 11, "t"))
    out.append(text(ix, yc + 23, "pmaddubsw + pmaddwd (SSE4.1, AVX2)", 11, "t"))
    ys = yc + 104
    for r in range(G):
        out.append(rect(lx + r * (lw + 4), ys, lw, 26, rows[r], 4, ' opacity="0.9"'))
        out.append(text(lx + r * (lw + 4) + lw / 2, ys + 17, f"sum, row {r}", 10, oncls[r], "middle"))
    for r in range(G):
        cx = lx + r * (lw + 4) + lw / 2
        out.append(line(cx, yc + 82, cx, ys - 3, "ln", 1, True))
    out.append(text(lx + G * (lw + 4) + 6, ys + 12, "one int32 sum per row, in its own 32-bit lane;", 11, "m"))
    out.append(text(lx + G * (lw + 4) + 6, ys + 26, "the group's block scales sit together, so scaling", 11, "m"))
    out.append(text(lx + G * (lw + 4) + 6, ys + 40, "them is one vector multiply-add", 11, "m"))
    out.append(text(20, H - 30, "Same layout, other inner loops: SSE2 (no 8-bit multiply) splits each 16-bit lane "
                    "into its two bytes for pmaddwd;", 11, "m"))
    out.append(text(20, H - 15, "NEON without dotprod multiplies with vmull_s8, folds with vpadalq_s16 and adds "
                    "each row's partial sums once per block.", 11, "m"))
    return close(out)


# --------------------------------------------------- one layer, matrix classes

def layer_flow():
    W, H = 760, 474
    cls_of = mlb._CLASS_OF
    q8_first = ("v", "o", "down")     # the classes the user guide keeps in Q8 first
    out = svg_head("ly", W, H, "One token through a Llama-style layer, by matrix class",
                   "Each matrix product is an integer matvec on Q8 activations; tags are the --q8 class names",
                   "Embedding row (class emb) to the residual stream x. Attention: RMSNorm, quantize to Q8, "
                   "Wq and Wk (class qk) and Wv (class v), RoPE, attention over the KV cache, quantize, Wo "
                   "(class o), added to x. Feed-forward: RMSNorm, quantize, W1 and W3 (class up), SiLU and "
                   "multiply, quantize, W2 (class down), added to x. After the last layer: RMSNorm, quantize, "
                   "Wcls (class cls) to the logits. v, o and down are the classes kept in Q8 by --q8 v,o,down.",
                   (("f0", "matrix · --q8 class", "box"), ("f1", "kept by --q8 v,o,down", "box")))

    def op(x, y, w, label, h=30):
        out.append(rect(x, y, w, h, "box", 6, ' stroke-width="1"'))
        out.append(text(x + w / 2, y + h / 2 + 4, label, 11, "t", "middle"))
        return x + w

    def mat(x, y, w, names, h=30):
        c = cls_of[names[0]]
        f, k = ("f1", "k1") if c in q8_first else ("f0", "cn")
        label = ", ".join({"wq": "Wq", "wk": "Wk", "wv": "Wv", "wo": "Wo", "w1": "W1", "w3": "W3", "w2": "W2",
                           "wcls": "Wcls", "tok_emb": "tok_emb"}[n] for n in names)
        out.append(rect(x, y, w, h, f"{f} {k}", 6, ' stroke-width="1.2"'))
        out.append(text(x + 8, y + h / 2 + 4, label, 11, "t", weight=600))
        out.append(text(x + w - 8, y + h / 2 + 4, c, 11, "m", "end", extra=' font-style="italic"'))
        return x + w

    def arrow(x1, x2, y):
        out.append(line(x1 + 1, y, x2 - 3, y, "ln", 1.2, True))

    XL, XR, XT = 44, 700, 724      # residual stream: left start, the + node, the turn on the right

    def residual_row(y, label, steps):
        """steps: list of (kind, width, payload); kind op|mat|pair. Residual line above the path."""
        yres, ypath = y, y + 46
        out.append(line(XL, yres, XR - 8, yres, "ax", 1.5))
        out.append(line(70, yres, 70, ypath + 15, "ln", 1.2))
        out.append(text(80, yres + 20, label, 12, "m", weight=600))
        x = 70
        cy = ypath + 15
        for i, (kind, w, payload) in enumerate(steps):
            nx = x + (14 if i else 0)
            if i:
                arrow(x, nx, cy)
            if kind == "op":
                x = op(nx, ypath, w, payload)
            elif kind == "mat":
                x = mat(nx, ypath, w, payload)
            else:     # two matrices stacked, fed by the same input
                mat(nx, ypath - 19, w, payload[0])
                mat(nx, ypath + 19, w, payload[1])
                out.append(line(nx - 6, ypath - 4, nx - 6, ypath + 34, "ln", 1.2))
                x = nx + w
        # back up to the residual stream
        out.append(line(x, cy, XR, cy, "ln", 1.2))
        out.append(line(XR, cy, XR, yres + 9, "ln", 1.2, True))
        out.append(f'<circle class="box" cx="{XR}" cy="{yres}" r="8" stroke-width="1.2"/>')
        out.append(text(XR, yres + 4, "+", 13, "t", "middle", 600))

    def turn(y_from, y_to, x_to):
        """From the + node at y_from round the right side and back to x_to at y_to."""
        yb = y_to - 12
        out.append(f'<path class="ln" d="M{XR + 8},{y_from}H{XT}V{yb}H{x_to}V{y_to - 2}" stroke-width="1.5" '
                   'marker-end="url(#ah)"/>')
        out.append(text(XT - 6, y_from - 6, "x", 12, "m", "end"))

    # embedding
    ye = 88
    mat(XL, ye, 150, ["tok_emb"], 28)
    out.append(text(XL + 160, ye + 18, "a row lookup: the token's row becomes the residual stream x", 11, "m"))
    out.append(line(XL + 16, ye + 28, XL + 16, 148, "ln", 1.5, True))
    residual_row(150, "Attention", [
        ("op", 64, "RMSNorm"), ("op", 58, "quantize"), ("pair", 94, (["wq", "wk"], ["wv"])),
        ("op", 70, "RoPE (q, k)"), ("op", 114, "attention · KV cache"), ("op", 58, "quantize"), ("mat", 70, ["wo"])])
    turn(150, 272, XL + 16)
    residual_row(272, "Feed-forward", [
        ("op", 64, "RMSNorm"), ("op", 58, "quantize"), ("pair", 100, (["w1"], ["w3"])),
        ("op", 92, "SiLU(W1)·W3"), ("op", 58, "quantize"), ("mat", 76, ["w2"])])
    out.append('<path class="ln" d="M24,144v228" stroke-width="1"/>')
    out.append(text(14, 258, "× n_layers", 11, "m", "middle", extra=' transform="rotate(-90 14 258)"'))
    # classifier
    yc = 400
    turn(272, yc, XL + 16)
    x = op(XL, yc, 64, "RMSNorm")
    arrow(x, x + 14, yc + 15)
    x = op(x + 14, yc, 58, "quantize")
    arrow(x, x + 14, yc + 15)
    x = mat(x + 14, yc, 90, ["wcls"])
    arrow(x, x + 14, yc + 15)
    out.append(text(x + 18, yc + 19, "logits", 12, "t", weight=600))
    out.append(text(20, H - 16, "quantize: activations to Q8_0. A matvec multiplies them by int8 or 4-bit weights, "
                    "sums each 32-weight block in int32, scales it by d_w · d_x.", 11, "m"))
    return close(out)


# ------------------------------------------------------------------ ISA ladder

# Per rung, CPUs on which that rung is the first one the CPU supports (so the
# one the wrappers start): a CPU with more features takes a higher rung. The
# order must be the wrappers' own (checked against package_release.sh).
X86 = [("avx512vnni", "avx512_vnni", "Intel Ice Lake, Tiger Lake, Cascade Lake and later Xeons;",
        "AMD Zen 4 and later"),
       ("avxvnni", "avx_vnni", "Intel Alder Lake and later client CPUs without AVX-512", ""),
       ("avx2", "avx2", "Intel Haswell to Comet Lake, Skylake-SP; AMD Zen 1 to 3,", "Excavator"),
       ("sse41", "sse4_1", "Intel Penryn to Ivy Bridge; AMD Bulldozer to Steamroller", ""),
       ("sse2", "sse2", "older x86-64: Core 2 before Penryn, Athlon 64, Phenom", "")]
ARM = [("neon_i8mm", "asimddp i8mm", "Cortex-A510/A710/X2 and later, Neoverse N2/V1/V2,",
        "Apple M2 and later, Graviton 3 and later"),
       ("sve", "asimddp sve", "SVE and dotprod without i8mm (rare: SVE CPUs with",
        "i8mm take neon_i8mm); packed kernels from neon_dotprod"),
       ("neon_dotprod", "asimddp", "Cortex-A55/A76/A78, Neoverse N1 (Graviton 2), Apple M1,",
        "Raspberry Pi 5"),
       ("neon", "asimd", "Cortex-A53/A72 (Raspberry Pi 3, 4), A64FX (no dotprod);",
        "ARMv7 NEON boards: the armv7hf archive, neon then scalar")]


def wrapper_order():
    """The ISA lists scripts/package_release.sh gives the Linux wrappers."""
    with open(os.path.join(ROOT, "scripts", "package_release.sh"), encoding="utf-8") as f:
        s = f.read()
    x86 = re.search(r'^linux linux-x86_64 "" "([^"]+)"', s, re.M).group(1).split()
    arm = re.search(r'^linux linux-aarch64 \S+ "([^"]+)"', s, re.M).group(1).split()
    return x86, arm


def isa_ladder():
    x86_order, arm_order = wrapper_order()
    if [r[0] for r in X86] != x86_order or [r[0] for r in ARM] != arm_order:
        raise RuntimeError(f"docfigs.py: the ISA ladder does not follow scripts/package_release.sh "
                           f"({x86_order}, {arm_order})")
    W, H = 760, 566
    out = svg_head("isa", W, H, "Which build runs: from the fastest down",
                   "The release's ml_run, ml_server, ml_bench and ml_tok start the first build the CPU supports",
                   "x86-64, fastest first: " + ", ".join(f"{b} ({f})" for b, f, *_ in X86)
                   + ". AArch64: " + ", ".join(f"{b} ({f})" for b, f, *_ in ARM)
                   + ". A build on a CPU without its features exits with code 3 and names the missing one.")

    def ladder(x, rungs, title, flag_note):
        out.append(text(x, 92, title, 14, "t", weight=600))
        out.append(text(x, 108, flag_note, 11, "m"))
        y, rh, gap = 122, 58, 18
        for i, (b, flag, l1, l2) in enumerate(rungs):
            out.append(rect(x, y, 340, rh, "box", 6, ' stroke-width="1"'))
            out.append(rect(x, y, 6, rh, f"r{i}", 3))
            out.append(text(x + 16, y + 22, b, 14, "t mono", weight=600))
            out.append(text(x + 330, y + 22, flag, 11, "m mono", "end"))
            out.append(text(x + 16, y + 39, l1, 11, "m"))
            if l2:
                out.append(text(x + 16, y + 52, l2, 11, "m"))
            if i < len(rungs) - 1:
                out.append(line(x + 40, y + rh + 1, x + 40, y + rh + gap - 2, "ln", 1.2, True))
                out.append(text(x + 48, y + rh + 13, "not supported", 10, "m"))
            y += rh + gap
        return y

    ladder(20, X86, "x86-64 (Linux and Windows archives)", "right: the /proc/cpuinfo flags it needs; "
           "below: CPUs that stop here")
    ladder(400, ARM, "AArch64 (linux-aarch64 archive)", "right: the /proc/cpuinfo flags it needs; "
           "below: CPUs that stop here")
    out.append(text(20, H - 30, "KRAFLA_ISA=avx2 (for example) picks a build by hand. Started on a CPU without "
                    "its features, a build exits with code 3", 11, "m"))
    out.append(text(20, H - 15, "and names the missing one instead of crashing. Building from source: "
                    "make ISA=… with any of these, or scalar.", 11, "m"))
    return close(out)


# --------------------------------------------------------- server KV cache

def kv_reuse():
    """server/engine.c srv_generate: the cache keeps the tokens fed so far (the
    prompt, then each reply token as it is fed back; the stop token is sampled,
    never fed). A request reuses the longest common prefix with them, but runs
    its last prompt token for the logits; with linear-attention layers a
    prefix shorter than the cache is not reused (the state cannot be cut back)."""
    W, H = 760, 452
    out = svg_head("kv", W, H, "The server's KV cache between requests",
                   "A request skips the longest prefix it shares with the tokens already in the cache",
                   "Request 1: system and user tokens, then the reply; the cache keeps all of them but the "
                   "stop token. Request 2, the next turn: the same tokens plus the reply re-encoded, the "
                   "turn's end and a new user message; the shared prefix is skipped, the rest runs. "
                   "Request 2 after an earlier message was edited: models with attention only skip the "
                   "prefix up to the edit; Qwen3.5, with linear-attention layers, runs every token.",
                   (("sx", "skipped (in the cache)", "bar"), ("s1", "runs", "bar"), ("s2", "reply", "bar")))
    x0, cw, ch = 172, 17, 20
    sys_, u1, r1, eot, u2, hdr = 5, 7, 6, 1, 6, 2

    def strip(y, label, sub, cells, note=None):
        out.append(text(20, y + 14, label, 13, "t", weight=600))
        if sub:
            out.append(text(20, y + 30, sub, 11, "m"))
        x = x0
        for kind, n, tag in cells:
            cls = {"skip": "sx", "run": "s1", "reply": "s2"}[kind]
            for i in range(n):
                out.append(rect(x + i * cw + 1, y, cw - 2, ch, cls, 3))
            if tag:      # a tag "<label" spans this run and the next, as one message
                span = n * cw + (cells[cells.index((kind, n, tag)) + 1][1] * cw if tag.startswith("<") else 0)
                out.append(text(x + span / 2, y - 5, tag.lstrip("<"), 10, "m", "middle"))
            x += n * cw + (0 if tag.startswith("<") else 6)
        if note:
            out.append(text(x0, y + ch + 16, note, 11, "m"))
        return x

    y = 108
    end = strip(y, "Request 1", "an empty cache", [("run", sys_, "system"), ("run", u1, "user 1"),
                                                   ("reply", r1, "reply 1")],
                "the cache keeps the prompt and the reply; the stop token is sampled, never fed back")
    out.append(text(end + 4, y + 14, "→ stop", 11, "m"))
    y += 84
    strip(y, "Request 2", "the next turn", [("skip", sys_, "system"), ("skip", u1, "user 1"),
                                            ("skip", r1, "reply 1"), ("run", eot, "end"),
                                            ("run", u2, "user 2"), ("run", hdr, "asst.")],
          "only the new tokens run; the last prompt token always runs, for its logits")
    y += 84
    strip(y, "Request 2", "user 1 edited (attention)", [("skip", sys_, "system"), ("skip", 3, "<user 1′"),
                                                        ("run", u1 - 3, ""), ("run", r1, "reply 1"),
                                                        ("run", eot, ""), ("run", u2, "user 2"), ("run", hdr, "")],
          "the prefix up to the edit is skipped; the cached positions after it are overwritten")
    y += 84
    strip(y, "Request 2", "the same, Qwen3.5", [("run", sys_, "system"), ("run", u1, "user 1′"),
                                                ("run", r1, "reply 1"), ("run", eot, ""), ("run", u2, "user 2"),
                                                ("run", hdr, "")],
          "its linear-attention state cannot be cut back: every token runs (a plain next turn still skips)")
    out.append(text(20, H - 14, "Schematic token counts. The reply is re-encoded from the request's text, so it is "
                    "skipped only where its tokens match the ones generated.", 11, "m"))
    return close(out)


# ------------------------------------------------------ prefill tiles of tokens

def prefill_tiles():
    """Tile sizes from the kernels (kernels/x86_pack.h PK_TILE, the AVX-512 VNNI
    six-token tiles, PK_TILE in the NEON kernels): checked by tile_sizes()."""
    tiles = tile_sizes()
    W, H, G, T = 760, 410, 6, 8
    out = svg_head("pf", W, H, "Decode against prefill: tokens per weight load",
                   "Each square is one packed weight vector times one token; a colored run is one load",
                   f"Decoding one token loads each packed weight vector for that token alone. Prefill loads it "
                   f"once for a tile of tokens: {tiles['x86']} on x86 builds, {tiles['avx512vnni']} with AVX-512 "
                   f"VNNI, {tiles['neon']} with plain NEON and {tiles['dotprod']} with NEON dotprod, i8mm and SVE.")
    cw, ch = 30, 24

    def grid(x0, y0, title, sub, tile):
        out.append(text(x0, y0 - 30, title, 13, "t", weight=600))
        out.append(text(x0, y0 - 14, sub, 11, "m"))
        for t in range(T):
            out.append(text(x0 + 70 + t * cw + cw / 2, y0 + 12, f"t{t}", 10, "m", "middle"))
        for r in range(G):
            y = y0 + 22 + r * (ch + 6)
            out.append(text(x0 + 62, y + 16, f"w{r}", 11, "m", "end"))
            for t0 in range(0, T, tile):
                n = min(tile, T - t0)
                cls = "s1" if tile == 1 else ("s1", "s2")[(t0 // tile) % 2]
                out.append(rect(x0 + 70 + t0 * cw + 1, y, n * cw - 2, ch, cls, 4, ' opacity="0.85"'))
                for t in range(t0, t0 + n):
                    cx = x0 + 70 + t * cw + cw / 2
                    out.append(f'<circle class="on" cx="{cx:.1f}" cy="{y + ch / 2:.1f}" r="2.5"/>')
        loads = G * ((T + tile - 1) // tile)
        out.append(text(x0 + 70, y0 + 22 + G * (ch + 6) + 14, f"{loads} loads for {G * T} products", 12, "t",
                        weight=600))

    grid(30, 128, "Decode: token by token", "every token loads every weight vector again", 1)
    grid(400, 128, f"Prefill: tiles of {tiles['x86']} tokens (x86)", "one load feeds the whole tile", tiles["x86"])
    out.append(text(20, H - 44, f"Tile sizes: {tiles['x86']} tokens on the x86 builds, {tiles['avx512vnni']} with "
                    f"AVX-512 VNNI, {tiles['neon']} with plain NEON, {tiles['dotprod']} with NEON dotprod, i8mm and "
                    "SVE. Prompts run", 11, "m"))
    out.append(text(20, H - 29, "in batches of up to 128 tokens; more products per load makes the kernel bound by "
                    "arithmetic, not memory.", 11, "m"))
    out.append(text(20, H - 14, "Per token the arithmetic is the decoder's, in the same order: batched and "
                    "token-by-token logits are bit-identical.", 11, "m"))
    return close(out)


def tile_sizes():
    """Tokens per tile, read from the kernels. SVE builds take neon_dotprod's
    packed kernels (config/ml_config.h binds no SVE matmul)."""
    x86 = int(grab("kernels/x86_pack.h", r"^#define PK_TILE (\d+)"))
    avx512 = int(grab("kernels/avx512vnni/k_avx512vnni.c", r"^#define TILE (\d+)"))
    neon = int(grab("kernels/neon/k_neon.c", r"^#define PK_TILE (\d+)"))
    dot = int(grab("kernels/neon_dotprod/k_neon_dotprod.c", r"^#define PK_TILE (\d+)"))
    i8 = int(grab("kernels/neon_i8mm/k_neon_i8mm.c", r"^#define PK_TILE (\d+)"))
    if i8 != dot:
        raise RuntimeError(f"docfigs.py: i8mm tiles ({i8}) differ from dotprod's ({dot})")
    with open(os.path.join(ROOT, "config", "ml_config.h"), encoding="utf-8") as f:
        if "matmul_q8_pk_sve" in f.read():
            raise RuntimeError("docfigs.py: SVE has its own packed matmul now; read its tile size")
    return {"x86": x86, "avx512vnni": avx512, "neon": neon, "dotprod": dot}


# -------------------------------------------------------- threads, same bits

def threads():
    """ops/ops.c: rows are split in contiguous chunks, aligned to the pack group,
    one per thread; each output row is computed whole by one thread, by the same
    kernel code, so its sums do not depend on the thread count."""
    small = int(grab("ops/ops.c", r"^#define PARALLEL_MIN_WEIGHTS \(1 << (\d+)\)"))
    W, H, R, G = 760, 268, 32, 4
    out = svg_head("th", W, H, "Why -t 1 and -t 4 give the same bits",
                   "Threads split a matrix by rows; each output row is computed whole by one thread",
                   "-t 1 and -t 4: matrix rows are split into contiguous chunks, multiples of the pack group, one "
                   "per thread. Each output row is computed whole by one thread with the same kernel code, so "
                   f"no sum depends on the thread count. Products below 2^{small} multiply-adds run on the "
                   "calling thread.",
                   tuple((("s1", "s2", "s3", "s4")[t], f"thread {t}", "bar") for t in range(4)))
    x0, cw, ch = 150, 16, 26

    def row_strip(y, nt, label):
        out.append(text(20, y + 17, label, 13, "t", weight=600))
        chunk = -(-R // nt)
        chunk = -(-chunk // G) * G
        for r in range(R):
            out.append(rect(x0 + r * cw + 1, y, cw - 2, ch, ("s1", "s2", "s3", "s4")[r // chunk], 3))
        for t in range(nt):
            r0, r1 = t * chunk, min(R, (t + 1) * chunk)
            if r0 < R:
                out.append(text(x0 + (r0 + r1) / 2 * cw, y + ch + 14, f"rows {r0}–{r1 - 1}", 10, "m", "middle"))

    row_strip(100, 1, "-t 1")
    row_strip(160, 4, "-t 4")
    out.append(text(x0 + R * cw + 8, 117, "output rows y[r]", 11, "m"))
    footnotes(out, H, [f"No output element is shared between threads, so -t changes who computes a row, not how. "
                       f"Products below 2^{small} multiply-adds",
                       "run on the calling thread; attention splits by head (in a batch, by position and head group). "
                       "Builds for different ISAs may differ slightly."])
    return close(out)


# ------------------------------------------------------------- .mlb file map

# Llama 3.2 1B (meta-llama/Llama-3.2-1B-Instruct config.json): its Q4 file with
# f16 scales is the user guide's 663 MiB.
LLAMA32_1B = dict(dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, hidden_dim=8192, vocab=128256,
                  shared_classifier=1)


def mlb_layout(cfg, wtype="q4", scales="f16"):
    """[(name, offset, nbytes)] of every array write_mlb would write for cfg,
    from the shapes alone (tests/test_docs.py checks it against write_mlb)."""
    hd = mlb.head_dim(cfg)
    qd, kvd = cfg["n_heads"] * hd, cfg["n_kv_heads"] * hd
    z = lambda *shape: np.broadcast_to(np.float32(0), shape)          # noqa: E731
    shapes = {"attn_norm": (cfg["dim"],), "wq": (qd, cfg["dim"]), "wk": (kvd, cfg["dim"]),
              "wv": (kvd, cfg["dim"]), "wo": (cfg["dim"], qd), "ffn_norm": (cfg["dim"],),
              "w1": (cfg["hidden_dim"], cfg["dim"]), "w2": (cfg["dim"], cfg["hidden_dim"]),
              "w3": (cfg["hidden_dim"], cfg["dim"])}
    w = {"tok_emb": z(cfg["vocab"], cfg["dim"]), "final_norm": z(cfg["dim"]),
         "layers": [{k: z(*v) for k, v in shapes.items()} for _ in range(cfg["n_layers"])]}
    if not cfg.get("shared_classifier"):
        w["wcls"] = z(cfg["vocab"], cfg["dim"])
    mask = mlb.q8_mask(cfg.get("q8", ())) if wtype == "q4" else 0
    sb = 2 if scales == "f16" else 4
    off = mlb.HEADER_SIZE
    out = []

    def put(name, n):
        nonlocal off
        out.append((name, off, n))
        off += n + (-n % mlb.ALIGN)

    for name, kind, arr in mlb._order(cfg, w):
        if kind == "f":
            put(name, 4 * arr.size)
            continue
        t = mlb.matrix_type(name.split(".")[-1], mlb.WTYPES[wtype], mask, bool(cfg.get("shared_classifier")))
        put(name + ".q", arr.size if t == mlb.WTYPES["q8"] else arr.size // 2)
        put(name + ".d", arr.size // mlb.QK * sb)
    return out


def mlb_map():
    lay = mlb_layout(LLAMA32_1B)
    total = lay[-1][1] + lay[-1][2]
    MiB = 2 ** 20
    l0 = [v for v in lay if v[0].startswith("layers.0.")]
    lay_layer = l0[-1][1] + l0[-1][2] - l0[0][1]
    W, H = 760, 336
    out = svg_head("mm", W, H, "An .mlb file, to scale: Llama 3.2 1B in Q4_0",
                   f"{total / MiB:.0f} MiB: a 256-byte header, then every array in order, each padded to 64 bytes",
                   f"Llama 3.2 1B Q4_0 with f16 scales, {total / MiB:.0f} MiB: the 256-byte header, the embedding "
                   f"(quants then scales), 16 layers of {lay_layer / MiB:.1f} MiB each, the final norm; the "
                   "classifier is the "
                   "embedding. Below, one layer to scale: wq, wk, wv, wo, then w1, w2, w3, each as quants then scales.")
    x0, x1 = 20, W - 20
    sx = (x1 - x0) / total

    def seg(y, a, n, cls, label=None, h=30):
        out.append(rect(x0 + a * sx, y, max(n * sx - 1, 1), h, cls, 2))
        if label and n * sx > 7 * len(label) + 6:
            out.append(text(x0 + (a + n / 2) * sx, y + h / 2 + 4, label, 11, "on" if cls[:1] == "s" else "t",
                            "middle"))

    y = 112
    emb_q = next(v for v in lay if v[0] == "tok_emb.q")
    emb_d = next(v for v in lay if v[0] == "tok_emb.d")
    seg(y, emb_q[1], emb_q[2], "s1")
    seg(y, emb_d[1], emb_d[2], "s2")
    L = LLAMA32_1B["n_layers"]
    for i in range(L):
        a = next(v[1] for v in lay if v[0] == f"layers.{i}.attn_norm")
        b = next(v[1] + v[2] for v in lay if v[0] == f"layers.{i}.w3.d")
        seg(y, a, b - a, "f1 k1", str(i) if (b - a) * sx > 14 else None)
    out.append(text(x0, y - 8, f"tok_emb {(emb_q[2] + emb_d[2]) / MiB:.0f} MiB", 11, "m"))
    first = next(v[1] for v in lay if v[0] == "layers.0.attn_norm")
    out.append(text(x0 + first * sx, y - 8, f"layers 0–{L - 1}, {(lay[-1][1] - first) / L / MiB:.1f} MiB each; "
                    "then final_norm", 11, "m"))
    # one layer zoomed
    la = [v for v in lay if v[0].startswith("layers.0.")]
    a0, a1 = la[0][1], la[-1][1] + la[-1][2]
    zy = 196
    out.append(f'<path class="ln" d="M{x0 + a0 * sx:.1f},{y + 31}L{x0},{zy - 6}M{x0 + a1 * sx:.1f},{y + 31}'
               f'L{x1},{zy - 6}" stroke-width="1"/>')
    zx = (x1 - x0) / (a1 - a0)
    for name, off, n in la:
        key = name.split(".")[2]
        cls = "s2" if name.endswith(".d") else ("sx" if key.endswith("norm") else "s1")
        out.append(rect(x0 + (off - a0) * zx, zy, max(n * zx - 1, 1), 34, cls, 2))
        if name.endswith(".q") and n * zx > 30:
            out.append(text(x0 + (off - a0 + n / 2) * zx, zy + 21, key, 12, "on", "middle", 600))
    out.append(text(x0, zy + 52, f"layer 0 to scale, {(a1 - a0) / MiB:.1f} MiB: attn_norm, wq, wk, wv, wo, "
                    "ffn_norm, w1, w2, w3", 11, "m"))
    out.append(rect(x0, zy + 66, 12, 12, "s1", 3))
    out.append(text(x0 + 17, zy + 77, "quants (q): 16 bytes per 32 weights", 12, "t"))
    out.append(rect(x0 + 260, zy + 66, 12, 12, "s2", 3))
    out.append(text(x0 + 277, zy + 77, "scales (d): 2 bytes per 32 weights", 12, "t"))
    out.append(rect(x0 + 520, zy + 66, 12, 12, "sx", 3))
    out.append(text(x0 + 537, zy + 77, "norms: f32 (too thin to see)", 12, "t"))
    out.append(text(20, H - 29, "Each matrix is two arrays, all its quants and then all its scales; the loader maps "
                    "the file and checks that every", 11, "m"))
    out.append(text(20, H - 14, "array the header implies fits. A tied classifier (as here) is not stored a second "
                    "time.", 11, "m"))
    return close(out)


# ---------------------------------------------------------------- tokenizer

# Qwen2.5's tokenizer (Qwen/Qwen2.5-0.5B-Instruct tokenizer.json) on this text:
# the ids are build/*/ml_tok's, the tokenizers library's and a Python run of the
# same merges'. Every piece starts as bytes (Qwen2.5 does not set ignore_merges);
# all but "Krafla" merge down to a single token.
TOK_TEXT = "<|im_start|>user\nKrafla runs 1B models"
TOK_PIECES = [("<|im_start|>", 151644, "added"), ("user", 872, "one"), ("\n", 198, "one"),
              ("Krafla", None, "merge"), (" runs", 8473, "one"), (" ", 220, "one"), ("1", 16, "one"),
              ("B", 33, "one"), (" models", 4119, "one")]
TOK_MERGES = [["K", "r", "a", "f", "l", "a"], ["K", "ra", "f", "l", "a"], ["K", "ra", "fl", "a"]]
TOK_MERGED = list(zip(TOK_MERGES[-1], (42, 956, 1489, 64)))


def tokenizer():
    W, H = 760, 478
    out = svg_head("tk", W, H, "How text becomes tokens (byte-level BPE)",
                   "Qwen2.5's tokenizer: added tokens, then the pre-split, then merges inside each piece",
                   "The text '<|im_start|>user, newline, Krafla runs 1B models'. Step 1 cuts out the added "
                   "token <|im_start|>. Step 2 splits the rest by the pre-tokenizer regex: user, newline, "
                   "Krafla, ' runs', ' ', 1, B, ' models' (one digit per piece for Qwen). Step 3: each piece "
                   "starts as bytes and merges, lowest-ranked pair first; all but Krafla end as one token, "
                   "Krafla as K ra fl a. Ids 151644 872 198 42 956 1489 64 8473 220 16 33 4119.")

    def show(s):
        return s.replace("\n", "\\n").replace(" ", "·")

    def chip(x, y, label, cls, w=None, sub=None):
        w = w or max(26, 7.6 * len(label) + 14)
        out.append(rect(x, y, w, 26, cls, 5, ' stroke-width="1"'))
        out.append(text(x + w / 2, y + 17, label, 12, "t mono", "middle"))
        if sub is not None:
            out.append(text(x + w / 2, y + 42, str(sub), 11, "m", "middle"))
        return x + w + 6

    def step(y, n, title, sub):
        out.append(text(20, y + 17, f"{n}", 15, "t", weight=700))
        out.append(text(40, y + 12, title, 13, "t", weight=600))
        out.append(text(40, y + 28, sub, 11, "m"))

    x0 = 220
    y = 88
    out.append(text(20, y + 17, "text", 13, "m", weight=600))
    chip(x0, y, show(TOK_TEXT), "box")
    y = 138
    step(y, 1, "Added tokens", "cut out first, as is")
    x = chip(x0, y, TOK_PIECES[0][0], "f2 k2")
    chip(x, y, show("".join(p for p, _, _ in TOK_PIECES[1:])), "box")
    y = 188
    step(y, 2, "Pre-split", "regex; Qwen's: one digit each")
    x = x0
    for piece, _, kind in TOK_PIECES[1:]:
        x = chip(x, y, show(piece), "f1 k1" if kind == "one" else "f3 k3")
    y = 238
    step(y, 3, "Merges", "lowest-ranked pair first")
    x = x0
    for i, syms in enumerate(TOK_MERGES):
        xx = x
        for sym in syms:
            xx = chip(xx, y + i * 34, sym, "f3 k3", w=max(24, 9 * len(sym) + 12)) - 2
        if i < len(TOK_MERGES) - 1:
            out.append(line(x - 14, y + i * 34 + 26, x - 14, y + i * 34 + 36, "ln", 1.2, True))
    out.append(text(x0 + 250, y + 17, "Every piece starts as bytes and merges; the others", 11, "m"))
    out.append(text(x0 + 250, y + 31, "end as one token each. “Krafla” is not in the", 11, "m"))
    out.append(text(x0 + 250, y + 45, "vocabulary: its six bytes stop at four tokens.", 11, "m"))
    y = 372
    out.append(text(20, y - 10, "token ids", 13, "m", weight=600))
    x = 20
    for piece, tid, kind in TOK_PIECES:
        if kind == "merge":
            for sym, t in TOK_MERGED:
                x = chip(x, y, sym, "f3 k3", w=max(24, 9 * len(sym) + 12), sub=t)
        else:
            x = chip(x, y, show(piece), "f2 k2" if kind == "added" else "f1 k1", sub=tid)
    footnotes(out, H, ["· marks a space and \\n a newline; ids from Krafla's ml_tok. Llama 3 looks a whole piece "
                       "up before merging (ignore_merges);",
                       "SmolLM2 splits with GPT-2's regex; SentencePiece tokenizers (Llama 2, TinyLlama) mark "
                       "spaces with ▁ and skip the regex."])
    return close(out)


# ----------------------------------------------------- source layers, includes

LAYERS = ("app", "server", "model", "ops", "config", "kernels", "core")
LAYER_NOTE = {"app": "executables", "server": "HTTP, OpenAI API", "model": "loader, forward pass",
              "ops": "matvec, attention", "config": "kernel binding", "kernels": "per ISA",
              "core": "types, arena, threads"}


def include_graph():
    """{(from layer, to layer): first file} of the #include "dir/..." lines in the C sources."""
    edges = {}
    for d in LAYERS:
        for root, dirs, files in os.walk(os.path.join(ROOT, d)):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith((".c", ".h")):
                    continue
                path = os.path.join(root, fn)
                with open(path, encoding="utf-8", errors="replace") as f:
                    for m in re.finditer(r'^\s*#\s*include\s+"([a-z_]+)/', f.read(), re.M):
                        t = m.group(1)
                        if t in LAYERS and t != d:
                            edges.setdefault((d, t), os.path.relpath(path, ROOT))
    return edges


def layers():
    edges = include_graph()
    n = len(LAYERS)
    W, H = 760, 444
    up = sorted((a, b, f) for (a, b), f in edges.items() if LAYERS.index(b) < LAYERS.index(a))
    out = svg_head("lyr", W, H, "Which source layer includes which",
                   "From each directory's #include lines; read across: the row includes the column",
                   "Layers from top to bottom: " + ", ".join(LAYERS) + ". Includes downward: "
                   + "; ".join(f"{a} to {b}" for (a, b) in sorted(edges) if (a, b, edges[(a, b)]) not in up)
                   + ". Upward: " + "; ".join(f"{a} to {b} ({f})" for a, b, f in up) + ".",
                   (("s1", "downward", "dot"), ("s2", "upward", "dot")))
    left, top, cw = 206, 120, 55
    for j, b in enumerate(LAYERS):
        out.append(text(left + j * cw + cw / 2, top - 12, b, 12, "t mono", "middle", 600))
    for i, a in enumerate(LAYERS):
        y = top + i * 34
        out.append(text(20, y + 21, a, 13, "t mono", weight=600))
        out.append(text(92, y + 21, LAYER_NOTE[a], 11, "m"))
        for j, b in enumerate(LAYERS):
            x = left + j * cw
            out.append(rect(x + 2, y + 2, cw - 4, 30, "f0" if i != j else "lb", 4))
            if (a, b) in edges:
                cls = "s2" if j < i else "s1"
                out.append(f'<circle class="{cls} ring" cx="{x + cw / 2:.1f}" cy="{y + 17:.1f}" r="7" '
                           'stroke-width="2"/>')
    out.append(text(left + n * cw + 14, top + 8, "upward includes:", 12, "t", weight=600))
    for k, (a, b, f) in enumerate(up):
        out.append(text(left + n * cw + 14, top + 28 + k * 30, f"{a} → {b}", 12, "t mono"))
        out.append(text(left + n * cw + 14, top + 42 + k * 30, f, 11, "m"))
    footnotes(out, H, ["Right of the diagonal, a layer includes one beneath it; config/ml_config.h binds each "
                       "kernel name to the best ISA's (model/sampler.c",
                       "calls one scalar kernel directly). The upward ones take types (ops from model/mlb.h), the "
                       "build's ISA name (core) and kernel",
                       "bindings (kernels' generic matmul loop): none calls code in a higher layer. tools/ is Python "
                       "and links to none of this."])
    return close(out)


# ------------------------------------------------- Qwen3.5 linear attention

# Qwen/Qwen3.5-0.8B config.json (text_config): layer_types, then the sizes the
# runtime's buffers take (model/transformer.c: the KV cache of the attention
# layers; per linear layer, lin_channels * (lin_conv - 1) convolution floats and
# lin_nv * dk * dv state floats).
QWEN35_08B = dict(layer_types="LLLA" * 6, n_kv_heads=2, head_dim=256, lin_k_heads=16, lin_v_heads=16,
                  lin_dk=128, lin_dv=128, lin_conv=4)


def qwen35_memory(c, ctx, kv_bytes=4):
    """(KV cache bytes of the attention layers at ctx positions, state bytes of the linear layers)."""
    n_attn = c["layer_types"].count("A")
    n_lin = c["layer_types"].count("L")
    kv = n_attn * 2 * c["n_kv_heads"] * c["head_dim"] * ctx * kv_bytes
    channels = 2 * c["lin_k_heads"] * c["lin_dk"] + c["lin_v_heads"] * c["lin_dv"]
    state = n_lin * (channels * (c["lin_conv"] - 1) + c["lin_v_heads"] * c["lin_dk"] * c["lin_dv"]) * 4
    return kv, state


def linear_attention():
    c = QWEN35_08B
    MiB = 2 ** 20
    W, H = 760, 430
    kv4k, state = qwen35_memory(c, 4096)
    kv32k, _ = qwen35_memory(c, 32768)
    n_attn, n_lin = c["layer_types"].count("A"), c["layer_types"].count("L")
    out = svg_head("la", W, H, "Qwen3.5: three linear-attention layers per attention layer",
                   "Qwen3.5 0.8B: the attention layers' KV cache grows with the context; the linear layers' "
                   "state does not",
                   f"Qwen3.5 0.8B's {len(c['layer_types'])} layers: linear, linear, linear, attention, "
                   f"{n_attn} times. At 4096 positions the {n_attn} attention layers' F32 KV cache takes "
                   f"{kv4k / MiB:.0f} MiB and grows with the context ({kv32k / MiB:.0f} MiB at 32768); the "
                   f"{n_lin} linear layers' state is {state / MiB:.1f} MiB at any length.",
                   (("s3", "linear attention", "bar"), ("s1", "attention", "bar")))
    x0, cw = 76, 24
    out.append(text(20, 112, "layers", 12, "m", weight=600))
    for i, t in enumerate(c["layer_types"]):
        cls = "s3" if t == "L" else "s1"
        out.append(rect(x0 + i * cw + 1, 96, cw - 3, 26, cls, 3))
        out.append(text(x0 + i * cw + cw / 2 - 0.5, 113, t, 11, "on" if t == "A" else "ondk", "middle", 600))
    out.append(text(x0 + len(c["layer_types"]) * cw + 8, 113, f"{len(c['layer_types'])} layers", 11, "m"))
    # memory against context
    left, top, pw, ph = 80, 170, 470, 180
    xmax = 32768
    ymax = 800
    X = lambda t: left + t / xmax * pw                                   # noqa: E731
    Y = lambda b: top + ph - b / MiB / ymax * ph                         # noqa: E731
    for v in range(0, ymax + 1, 200):
        out.append(line(left, Y(v * MiB), left + pw, Y(v * MiB), "g", 1))
        out.append(text(left - 8, Y(v * MiB) + 4, f"{v}", 11, "m", "end"))
    for t in (0, 8192, 16384, 24576, 32768):
        out.append(text(X(t), top + ph + 18, f"{t // 1024}K" if t else "0", 11, "m", "middle"))
    out.append(line(left, top + ph, left + pw, top + ph, "ax", 1))
    out.append(text(left + pw / 2, top + ph + 36, "context (positions)", 12, "m", "middle"))
    out.append(text(20, top - 12, "MiB per sequence", 12, "m"))
    out.append(f'<path class="k1" d="M{X(0):.1f},{Y(0):.1f}L{X(xmax):.1f},{Y(kv32k):.1f}" stroke-width="2" '
               'fill="none"/>')
    out.append(f'<path class="k3" d="M{X(0):.1f},{Y(state):.1f}L{X(xmax):.1f},{Y(state):.1f}" stroke-width="2" '
               'fill="none"/>')
    out.append(f'<circle class="s1 ring" cx="{X(4096):.1f}" cy="{Y(kv4k):.1f}" r="5" stroke-width="2"/>')
    out.append(text(X(4096) + 10, Y(kv4k) + 16, f"{kv4k / MiB:.0f} MiB at 4096", 11, "t h"))
    out.append(text(X(xmax) + 8, Y(kv32k) + 4, f"KV cache, {n_attn} layers: {kv32k / MiB:.0f} MiB", 11, "t"))
    out.append(text(X(xmax) + 8, Y(state) - 4, f"state, {n_lin} layers: {state / MiB:.1f} MiB", 11, "t"))
    kvd = c["n_kv_heads"] * c["head_dim"]
    q8 = kvd * 4 / (kvd + 4 * c["n_kv_heads"])      # int8 per value plus a float scale per KV head
    footnotes(out, H, [f"F32 cache (the default); --kv f16 halves it and --kv q8 cuts it {q8:.1f}× here (head_dim "
                       f"{c['head_dim']}). A linear layer's work per token stays",
                       "the same too: it updates a fixed dk × dv state per value head instead of reading every "
                       "earlier position."])
    return close(out)


# ------------------------------------------------------------ CI workflows

# (lane, trigger, push filter, [(workflow file, note)]) as the figure draws them;
# check_workflows() holds them to .github/workflows. A new workflow fails it:
# add the workflow here, then run scripts/sync_docs.py.
WORKFLOW_LANES = (
    ("pull request", "pull_request", None, [("ci.yml", None), ("pr-footer.yml", "")]),
    ("push to main", "push", "branches", [("ci.yml", "the same jobs"), ("auto-release.yml", "when ML_VERSION is new"),
                                          ("wiki.yml", "when README, docs/ or its script change"),
                                          ("indexnow.yml", "when docs/ change")]),
    ("tag v*", "push", "tags", [("release.yml", "binaries, archives and notes")]),
    ("by hand", "workflow_dispatch", None, [("hf-models.yml", "convert, measure, upload"), ("bench.yml", ""),
                                            ("compare.yml", "")]),
)
WORKFLOW_CALLS = {"auto-release.yml": "release.yml", "release.yml": "zenodo-doi.yml",
                  "hf-models.yml": "hf-collection.yml"}


def workflow_info():
    """{file: {"name", "triggers", "push" (its filter keys), "calls", "jobs" (names)}} from .github/workflows."""
    d = os.path.join(ROOT, ".github", "workflows")
    info = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".yml"):
            continue
        path = f".github/workflows/{fn}"
        on = grab(path, r"^on:\n((?:[ \t].*\n|\n)*)")
        push = re.search(r"^  push:\n((?:    .*\n)*)", on, re.M)
        calls = re.findall(r"uses: \./\.github/workflows/([\w.-]+)", open(os.path.join(d, fn)).read())
        if len(calls) > 1:
            raise RuntimeError(f"docfigs.py: {path} calls {calls}; the figure draws one call per workflow")
        jobs = grab(path, r"^jobs:\n((?:[ \t].*\n|\n)*)")
        info[fn] = {"name": grab(path, r"^name: (.+)$").strip(),
                    "triggers": set(re.findall(r"^  ([a-z_]+):", on, re.M)),
                    "push": set(re.findall(r"^    ([a-z_-]+):", push.group(1), re.M)) if push else set(),
                    "calls": calls[0] if calls else None,
                    "jobs": re.findall(r"^  [\w-]+:\n    name: (.+)$", jobs, re.M)}
    return info


def check_workflows(info):
    """Raises unless WORKFLOW_LANES and WORKFLOW_CALLS match the workflow files."""
    hint = "update WORKFLOW_LANES / WORKFLOW_CALLS in scripts/docfigs.py, then run scripts/sync_docs.py"
    drawn = {fn for *_, items in WORKFLOW_LANES for fn, _ in items} | set(WORKFLOW_CALLS.values())
    if drawn != set(info):
        raise RuntimeError(f"docfigs.py: the workflow figure draws {sorted(drawn)}, .github/workflows has "
                           f"{sorted(info)}: {hint}")
    for fn, w in info.items():
        if WORKFLOW_CALLS.get(fn) != w["calls"]:
            raise RuntimeError(f"docfigs.py: {fn} calls {w['calls']}, the figure says {WORKFLOW_CALLS.get(fn)}: {hint}")
    for lane, trigger, filt, items in WORKFLOW_LANES:
        for fn, _ in items:
            if trigger not in info[fn]["triggers"] or (filt and filt not in info[fn]["push"]):
                raise RuntimeError(f"docfigs.py: {fn} has no {trigger}{' ' + filt if filt else ''} trigger for "
                                   f"the '{lane}' lane: {hint}")


def workflows():
    info = workflow_info()
    check_workflows(info)
    note = lambda fn, n: n if n is not None else f"{len(info[fn]['jobs'])} jobs: " + ", ".join(info[fn]["jobs"])  # noqa: E731
    W, H = 760, 518
    out = svg_head("wf", W, H, "What runs on GitHub Actions, and when",
                   "From .github/workflows: each lane is a trigger; arrows are workflows that call another",
                   "; ".join(f"{lane}: " + ", ".join(info[f]["name"] for f, _ in items) for lane, _, _, items in
                             WORKFLOW_LANES)
                   + ". Auto release calls Release, which calls Zenodo DOI; Hugging Face models calls Hugging Face "
                   "collection.")
    lane_h, top = 96, 80
    for li, (lane, _, _, items) in enumerate(WORKFLOW_LANES):
        y = top + li * lane_h
        out.append(rect(12, y, W - 24, lane_h - 8, "f0", 6))
        out.append(text(24, y + 19, lane, 12, "t", weight=600))
        x = 24
        for fn, _ in items:
            chain = [(fn, "box")]
            while WORKFLOW_CALLS.get(chain[-1][0]):      # the workflows it calls, after it
                chain.append((WORKFLOW_CALLS[chain[-1][0]], "f1 k1"))
            for k, (f, cls) in enumerate(chain):
                name = info[f]["name"]
                w = max(56, 7.2 * len(name) + 20)
                if k:
                    out.append(line(x - 14, y + 44, x - 2, y + 44, "ln", 1.2, True))
                out.append(rect(x, y + 28, w, 32, cls, 6, ' stroke-width="1"'))
                out.append(text(x + w / 2, y + 48, name, 12, "t", "middle", 600))
                x += w + 16
        notes = [f"{info[f]['name']}: {note(f, n)}" for f, n in items if n != ""]
        if notes:
            out.append(text(24, y + 78, " · ".join(notes), 10, "m"))
    footnotes(out, H, ["Most workflows can also be started by hand. GitHub Pages builds the site from docs/ on main "
                       "by itself, outside these files.",
                       "Release builds and runs the binaries for every platform and ISA and publishes them; Zenodo "
                       "DOI adds Zenodo's DOI to the notes.",
                       "Blue boxes are called by the workflow before them (workflow_call)."])
    return close(out)


FIGURES = {
    "q4-block.svg": q4_block,
    "q4-rules.svg": q4_rules,
    "packing.svg": packing,
    "layer-flow.svg": layer_flow,
    "isa-ladder.svg": isa_ladder,
    "kv-reuse.svg": kv_reuse,
    "prefill-tiles.svg": prefill_tiles,
    "threads.svg": threads,
    "mlb-map.svg": mlb_map,
    "tokenizer.svg": tokenizer,
    "layers.svg": layers,
    "linear-attention.svg": linear_attention,
    "workflows.svg": workflows,
}


