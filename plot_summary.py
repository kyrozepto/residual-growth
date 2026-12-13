"""Redraw aggregate figures from the original report tables. No raw-run inference."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#81929c",
        "ytick.major.size": 0,
    }
)
blue, orange = "#155575", "#a34821"


def rows(name):
    lines = (
        (
            (root / "reports" if (root / "reports").is_dir() else root.parent)
            / (name + "-results.md")
        )
        .read_text(encoding="utf8")
        .splitlines()
    )
    return [
        [v.strip().replace("−", "-") for v in line.strip("|").split("|")]
        for line in lines
        if line.startswith("| ")
    ]


def save(fig, name):
    fig.savefig(root / (name + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


a = rows("boost-composition")
keys = [
    "Boost vs continuous rank 4 with shuffle",
    "Continuous selection vs continuous shuffle",
    "Sequential merge with shuffle vs continuous shuffle",
    "Fixed rank 12 vs continuous rank 4, both shuffled",
    "Frozen additive branches",
    "Joint expansion",
    "Half-weight merge",
    "Independent averaging",
]
labels = [
    "Boosting",
    "Continuous + selection",
    "Merge + shuffle",
    "Fixed rank 12",
    "Frozen branches",
    "Joint expansion",
    "Half-weight merge",
    "Independent average",
]
fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.55), sharey=True)
for j, ax in enumerate(axes, 1):
    ax.axvline(0, color="#71808c", lw=0.7)
    ax.axhline(3.5, color="#adb8c0", lw=0.6)
    for i, k in enumerate(keys):
        value = float(next(row[j] for row in a if row[0] == k).split("%")[0])
        y = 7 - i
        ax.barh(y, value, height=0.5, color=blue if value > 0 else orange)
        ax.text(
            value + (0.22 if value > 0 else -0.22),
            y,
            f"{value:+.2f}",
            ha="left" if value > 0 else "right",
            va="center",
            fontsize=8,
        )
    ax.set(
        yticks=range(7, -1, -1),
        yticklabels=labels,
        xlim=(-9, 10.5),
        xticks=[-8, -4, 0, 4, 8],
    )
    ax.set_title(["OpenWebMath", "arXiv"][j - 1], fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
save(fig, "composition")
fig, ax = plt.subplots(figsize=(6.35, 2.17))
ax.axvline(0, color="#606e76", lw=0.8)
ax.axhline(3.5, color="#adb8c0", lw=0.6)
names = []
for j, (study, prefix) in enumerate([("growth", "Growth"), ("selection", "Residual")]):
    paired = [
        r for r in rows("a100-" + study) if r[0] in ("32 s", "48 seconds", "96 updates")
    ]
    assert len(paired) == 4
    for i, r in enumerate(paired):
        y = 7 - 4 * j - i
        names.append(f"{prefix} vs. {r[1].lower()}  ·  {r[0].replace('seconds', 's')}")
        lo, hi = map(float, r[-1].strip("[]").split(","))
        v = float(r[-2])
        assert lo <= v <= hi
        color = blue if j == 0 else orange
        ax.plot([lo, hi], [y, y], lw=1.6, color=color)
        ax.plot(v, y, "o", ms=4, color=color)
        ax.text(0.54, y, r[-2] + "%", va="center", ha="right", fontsize=8)
ax.set(
    yticks=range(7, -1, -1),
    yticklabels=names,
    xlim=(-1.06, 0.56),
    ylim=(-0.6, 7.6),
    xticks=[-1, -0.75, -0.5, -0.25, 0, 0.25],
)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
save(fig, "paired")
t = rows("a100-selection")
fig, ax = plt.subplots(figsize=(6.3, 1.25))
for i, k in enumerate(["Shuffle", "High loss", "Residual"]):
    r = next(r for r in t if r[0] == k)
    elapsed, score = float(r[2]), float(r[-1])
    ax.barh(2 - i, elapsed - score, color=blue, height=0.6)
    ax.barh(2 - i, score, left=elapsed - score, color=orange, height=0.6)
    ax.text(1, 2 - i, r[3] + " updates", color="white", va="center")
    if score > 1:
        ax.text(
            elapsed - score / 2,
            2 - i,
            f"{score:.2f} s",
            color="white",
            ha="center",
            va="center",
            fontsize=8,
        )
ax.set(
    yticks=[2, 1, 0],
    yticklabels=["Shuffle", "High loss", "Residual"],
    xlim=(0, 49),
    xticks=range(0, 49, 8),
)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} s"))
save(fig, "budget")
