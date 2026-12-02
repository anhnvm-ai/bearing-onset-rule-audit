"""J73 -- Fig. 1 of the resubmitted manuscript redrawn as 3D blocks with icons (request of 2026-12-01).

Same content, same size (IEEE Access text width x 2.45 in) and same style as J67's fig1_framework: Arial 8 pt, PDF
with fonttype 42 plus a 300 dpi PNG. J67 is left unchanged; this script writes figures/fig1_framework_v2.(pdf|png).
The five stages are drawn as blocks with a depth face and a top face, a coloured header bar with a line icon, and
the factor numbers 1-5 of the caption as badges. Varied stages have a slate header, the stages held fixed or derived
a gray one. No text is bold. After drawing, every text box is checked to lie inside its block and to overlap no
other text, icon or badge; the script stops if one does.

    python scripts/J73_fig1_framework_3d.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "access_resub" / "figures"
TW = 177.53 / 25.4                       # \textwidth of ieeeaccess.cls, inches
INK, INK2, AXIS, NEUTRAL, SURFACE = "#0b0b0b", "#52514e", "#c3c2b7", "#f0efec", "#ffffff"
VARIED = {"head": "#2E4A62", "top": "#5C7891", "side": "#1E3345", "body": "#F7F9FB", "body_side": "#D5DCE3",
          "edge": "#2E4A62"}
FIXED = {"head": "#7A8D98", "top": "#A5B3BB", "side": "#58676F", "body": NEUTRAL, "body_side": "#D3D1CB",
         "edge": "#7A8D98"}
BASE = 8.0
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": BASE,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial", "mathtext.default": "it"})

# grid of 100 x 35 units on a TW x 2.45 in figure: one unit is 0.07 in in both directions
Y0, TOP, HB, DX, DY, LH = 6.6, 31.4, 4.4, 1.0, 1.4, 2.2
X0, GAP = 0.3, 2.75
WIDTHS = [11.8, 14.6, 26.5, 15.8, 18.4]      # the last depth face and badge end before x = 99.5
BOXES = [  # header, icon, factor number or None, [(inline factor number or None, text)], varied
    ("Data", "bearing", None, [(None, "4 datasets,"), (None, "33 bearings"), (None, ""), (None, "RMS and"),
                               (None, "kurtosis"), (None, "per record")], False),
    ("Onset rule", "threshold", 1, [(None, "10 rules and"), (None, "67 designs:"), (None, ""),
                                    (None, "RMS detectors,"), (None, "control charts,"), (None, "percentile rules")], True),
    ("Implementation", "sliders", None, [(2, "baseline protocol: length of"), (None, "Phase I, start of alarms"),
                                         (None, "(six protocols)"), (3, "false-alarm rate: conventional"),
                                         (None, "settings or matched at 5%"), (4, "non-firing trajectories:"),
                                         (None, "excluded or labeled healthy,"), (None, "record or bearing weights")], True),
    ("Labels", "labels", None, [(None, "onset fraction u,"), (None, r"its $\beta_1 - 1$ with length"), (None, ""),
                                (None, "positive rate,"), (None, "label agreement,"), (None, "RUL-target"),
                                (None, r"distance $D_j$")], False),
    ("RUL evaluation", "rul", 5, [(None, "target: labeler's own"), (None, "or a common"), (None, "reference;"),
                                  (None, "scored records:"), (None, r"$S$, $S3$ or $S^{\mathrm{fix}}$"), (None, ""),
                                  (None, "9 models;"), (None, "C-rank, C-common")], True),
]


def block(ax, x, w, pal):
    """Front face (body and header bar), top face and depth face of one stage."""
    lw = 0.6
    ax.add_patch(Polygon([(x + w, Y0), (x + w + DX, Y0 + DY), (x + w + DX, TOP - HB + DY), (x + w, TOP - HB)],
                         closed=True, facecolor=pal["body_side"], edgecolor=pal["edge"], lw=lw, zorder=1))
    ax.add_patch(Polygon([(x + w, TOP - HB), (x + w + DX, TOP - HB + DY), (x + w + DX, TOP + DY), (x + w, TOP)],
                         closed=True, facecolor=pal["side"], edgecolor=pal["edge"], lw=lw, zorder=1))
    ax.add_patch(Polygon([(x, TOP), (x + DX, TOP + DY), (x + w + DX, TOP + DY), (x + w, TOP)],
                         closed=True, facecolor=pal["top"], edgecolor=pal["edge"], lw=lw, zorder=1))
    ax.add_patch(Rectangle((x, Y0), w, TOP - HB - Y0, facecolor=pal["body"], edgecolor=pal["edge"], lw=lw, zorder=2))
    ax.add_patch(Rectangle((x, TOP - HB), w, HB, facecolor=pal["head"], edgecolor=pal["edge"], lw=lw, zorder=2))


def icon(ax, kind, cx, cy):
    """White line icons of about 3 x 3 units, drawn inside a header bar."""
    c, lw, z = SURFACE, 0.8, 4
    if kind == "bearing":                    # two rings with the rolling elements between them
        ax.add_patch(Circle((cx, cy), 1.45, fill=False, edgecolor=c, lw=lw, zorder=z))
        ax.add_patch(Circle((cx, cy), 0.62, fill=False, edgecolor=c, lw=lw, zorder=z))
        for k in range(8):
            a = k * math.pi / 4
            ax.add_patch(Circle((cx + 1.03 * math.cos(a), cy + 1.03 * math.sin(a)), 0.2,
                                facecolor=c, edgecolor="none", zorder=z))
    elif kind == "threshold":                # a health indicator crossing a dashed limit, with the alarm
        ax.plot([cx - 1.5, cx + 1.5], [cy + 0.1, cy + 0.1], color=c, lw=0.7, ls=(0, (2, 1.5)), zorder=z)
        xs = [cx - 1.5, cx - 0.9, cx - 0.4, cx + 0.2, cx + 0.7, cx + 1.4]
        ys = [cy - 1.0, cy - 0.85, cy - 0.95, cy - 0.55, cy + 0.2, cy + 1.3]
        ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round", zorder=z)
        ax.add_patch(Circle((cx + 0.63, cy + 0.1), 0.3, facecolor=c, edgecolor="none", zorder=z))
    elif kind == "sliders":                  # three settings, each with its own position
        for dy, knob in ((0.95, -0.5), (0.0, 0.7), (-0.95, -0.05)):
            ax.plot([cx - 1.5, cx + 1.5], [cy + dy, cy + dy], color=c, lw=lw, solid_capstyle="round", zorder=z)
            ax.add_patch(Circle((cx + knob, cy + dy), 0.34, facecolor=c, edgecolor="none", zorder=z))
    elif kind == "labels":                   # a record bar split at the onset: healthy, then degraded
        ax.add_patch(Rectangle((cx - 1.55, cy - 0.75), 3.1, 1.1, fill=False, edgecolor=c, lw=lw, zorder=z))
        ax.add_patch(Rectangle((cx + 0.25, cy - 0.75), 1.3, 1.1, facecolor=c, edgecolor="none", zorder=z))
        ax.add_patch(Polygon([(cx + 0.25, cy + 0.65), (cx - 0.15, cy + 1.35), (cx + 0.65, cy + 1.35)],
                             closed=True, facecolor=c, edgecolor="none", zorder=z))
    elif kind == "rul":                      # remaining useful life falling to zero, with predictions
        ax.plot([cx - 1.5, cx - 1.5, cx + 1.5], [cy + 1.45, cy - 1.15, cy - 1.15], color=c, lw=0.6, zorder=z)
        ax.plot([cx - 1.2, cx + 1.35], [cy + 1.1, cy - 1.0], color=c, lw=lw, solid_capstyle="round", zorder=z)
        for px, py in ((cx - 0.6, cy + 0.95), (cx + 0.1, cy - 0.05), (cx + 0.75, cy - 0.15)):
            ax.add_patch(Circle((px, py), 0.22, facecolor=c, edgecolor="none", zorder=z))


def badge(ax, x, y, k, r):
    ax.add_patch(Circle((x, y), r, facecolor=INK, edgecolor=SURFACE, lw=0.6, zorder=6))
    return ax.text(x, y - 0.05, str(k), fontsize=BASE - 1.5, color=SURFACE, ha="center", va="center", zorder=7)


def main() -> int:
    fig = plt.figure(figsize=(TW, 2.45), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 35)
    ax.axis("off")
    xs = [X0]
    for w in WIDTHS[:-1]:
        xs.append(xs[-1] + w + DX + GAP - DX)
    texts, keepout = [], []                  # (text, container) to check; boxes that no text may touch
    for x, w, (head, ic, num, lines, varied) in zip(xs, WIDTHS, BOXES):
        pal = VARIED if varied else FIXED
        block(ax, x, w, pal)
        icx, icy = x + 0.6 + 1.55, TOP - HB / 2
        icon(ax, ic, icx, icy)
        keepout.append(Bbox([[icx - 1.6, icy - 1.6], [icx + 1.6, icy + 1.6]]))
        t = ax.text(x + 4.4, TOP - HB / 2, head, fontsize=BASE + 0.5, color=SURFACE, va="center", zorder=5)
        texts.append((t, Bbox([[x + 0.2, TOP - HB], [x + w - 0.2, TOP]])))
        if num:
            bx, by = x + w - 0.3, TOP + DY
            badge(ax, bx, by, num, 1.05)
            keepout.append(Bbox([[bx - 1.1, by - 1.1], [bx + 1.1, by + 1.1]]))
        indent = 3.0 if any(k for k, _ in lines) else 1.0
        body = Bbox([[x + 0.3, Y0 + 0.3], [x + w - 0.3, TOP - HB - 0.3]])
        for i, (k, text) in enumerate(lines):
            yy = TOP - HB - 2.0 - i * LH
            if k:
                badge(ax, x + 1.6, yy, k, 0.95)
            if text:
                texts.append((ax.text(x + indent, yy, text, fontsize=BASE, color=INK2, va="center", zorder=5), body))
    ymid = Y0 + (TOP - HB - Y0) / 2
    for x, w, xn in zip(xs[:-1], WIDTHS[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((x + w + DX + 0.1, ymid), (xn - 0.1, ymid), arrowstyle="-|>", mutation_scale=8,
                                     color=INK2, lw=1.0, shrinkA=0, shrinkB=0, zorder=3))
    ax.add_patch(FancyBboxPatch((X0, 0.6), 99.0, 3.8, boxstyle="round,pad=0,rounding_size=0.8", facecolor=NEUTRAL,
                                edgecolor=AXIS, lw=0.5, zorder=1))
    # a small report icon at the left end of the banner
    ax.add_patch(Polygon([(1.6, 1.25), (1.6, 3.75), (3.0, 3.75), (3.6, 3.15), (3.6, 1.25)], closed=True,
                         facecolor=SURFACE, edgecolor=INK2, lw=0.6, zorder=2))
    for yy in (2.95, 2.45, 1.95):
        ax.plot([2.0, 3.2], [yy, yy], color=INK2, lw=0.5, zorder=3)
    keepout.append(Bbox([[1.5, 1.1], [3.7, 3.9]]))
    t = ax.text(51.5, 2.5, "Reported: the four items of ORD-4 (Table 4), with released code, labels, configurations "
                "and a dated analysis plan", fontsize=BASE, color=INK2, ha="center", va="center", zorder=3)
    texts.append((t, Bbox([[4.2, 0.6], [99.0, 4.4]])))

    # every text inside its container, no text over another text, an icon or a badge, and nothing past the edge
    right = xs[-1] + WIDTHS[-1] + DX
    if right > 99.5 or xs[-1] + WIDTHS[-1] - 0.3 + 1.1 > 99.5:
        print(f"FAIL: the last block ends at x = {right:.2f}, beyond the figure")
        return 1
    fig.canvas.draw()
    inv = ax.transData.inverted()
    boxes = [(Bbox(inv.transform(t.get_window_extent())), c, t.get_text()) for t, c in texts]
    bad = []
    for b, c, s in boxes:
        if not (c.x0 <= b.x0 and b.x1 <= c.x1 and c.y0 <= b.y0 and b.y1 <= c.y1):
            bad.append(f"outside its block: {s!r} {b.bounds} not in {c.bounds}")
        bad += [f"over an icon or badge: {s!r}" for k in keepout if b.overlaps(k)]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][0].overlaps(boxes[j][0]):
                bad.append(f"texts overlap: {boxes[i][2]!r} / {boxes[j][2]!r}")
    if bad:
        print("FAIL\n  " + "\n  ".join(bad))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_framework_v2.{ext}", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    print(f"checked {len(boxes)} texts: none outside its block or overlapping; wrote figures/fig1_framework_v2.pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
