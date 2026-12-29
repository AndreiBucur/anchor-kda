"""Generate the manuscript schematics in vector PDF and GitHub PNG formats."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "paper/figures"
INK, MUTE, BLUE, RUST = "#122e45", "#495e70", "#007667", "#ab4126"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def canvas(height):
    fig = plt.figure(figsize=(476 / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 476), ylim=(0, height))
    ax.axis("off")
    return ax


def label(x, y, s, c=INK, size=8, bold=False, align="center"):
    ax.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        color=c,
        fontsize=size,
        fontweight="bold" if bold else "normal",
    )


def arrow(x, y, x1, y1, c, style="-"):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=9,
            lw=1.35,
            color=c,
            linestyle=style,
            shrinkA=0,
            shrinkB=0,
        )
    )


def save(name):
    for fmt in ("pdf", "png"):
        ax.figure.savefig(OUT / (name + "." + fmt), dpi=240, metadata={"Creator": "AnchorKDA"})
    plt.close(ax.figure)


ax = canvas(94)
for i, (title, foot) in enumerate(
    [
        ("A   Baseline", "No copy"),
        ("B   Signed", "Copy + direct gradient"),
        ("C   Detached", "Copy + stop-gradient"),
    ]
):
    x = 160 * i
    ax.add_patch(
        FancyBboxPatch(
            (x + 1, 1),
            154,
            92,
            boxstyle="round,pad=0,rounding_size=4",
            facecolor="#f2f6f8",
            linewidth=0,
        )
    )
    label(x + 10, 81, title, size=9, bold=True, align="left")
    for dx, s in [(30, "First"), (126, "Later")]:
        ax.add_patch(
            FancyBboxPatch(
                (x + dx - 20, 34),
                40,
                28,
                boxstyle="round,pad=0,rounding_size=3",
                fc="white",
                ec="#a5b6c1",
                lw=0.8,
            )
        )
        label(x + dx, 48, s + "\nKDA", size=7.6)
    if i:
        arrow(x + 51, 54, x + 105, 54, BLUE)
        label(x + 78, 64, "gated value", BLUE, 7.2)
        arrow(x + 105, 41, x + (51 if i == 1 else 77), 41, RUST, "--")
        if i == 2:
            ax.plot([x + 75, x + 75], [36, 46], lw=2, color=RUST)
        label(x + 78, 30, "gradient" if i == 1 else "blocked", RUST, 7.2)
    else:
        label(x + 78, 48, "no skip", MUTE, 7.4)
    label(x + 78, 12, foot, INK, 7.8, True)
save("mechanism")

ax = canvas(73)
for i, (title, dx, dy, foot) in enumerate(
    [
        ("Ordinary", 49, 0, "original gradient"),
        ("Full", 60, 29, "feedback enabled"),
        ("Direction only", 44.11, 21.32, "keep ordinary length"),
        ("Norm only", 66.64, 0, "keep ordinary angle"),
    ]
):
    x = 119 * i
    if i:
        ax.plot([x, x], [4, 69], lw=0.7, c="#cfdae0")
    label(x + 59, 65, title, size=8.5, bold=True)
    ax.plot([x + 24, x + 73], [24, 24], lw=1, c="#8295a1", ls=":")
    ax.plot([x + 24, x + 84], [24, 53], lw=1, c="#8295a1", ls=":")
    arrow(x + 24, 24, x + 24 + dx, 24 + dy, BLUE if dy else RUST)
    ax.scatter(x + 24, 24, s=8, c=INK)
    label(x + 59, 8, foot, MUTE, 7.6)
save("direction")
