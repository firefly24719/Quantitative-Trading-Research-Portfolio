"""Build the static visuals in this portfolio from the checked-in chart data."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DATA = json.loads((ASSETS / "chart_data.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 180,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(ASSETS / name, bbox_inches="tight")
    plt.close(fig)


def fusion() -> None:
    d = DATA["fusion_common_matrix"]
    p = DATA["public_submission"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.45, 1]})
    axes[0].bar(d["labels"], d["values"], color=["#5470c6", "#91cc75", "#fac858", "#73c0de"])
    axes[0].set_title("Shared prediction matrix")
    axes[0].set_ylabel("Weighted zero-mean R²")
    axes[0].tick_params(axis="x", rotation=28)
    axes[0].grid(axis="y", alpha=.25)
    axes[1].bar(p["labels"], p["values"], color=["#5470c6", "#ee6666"])
    axes[1].set_title("Complete public submissions")
    axes[1].set_ylabel("Board score")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("Complementarity and deployment outcome", fontsize=15, fontweight="bold")
    fig.text(.5, .01, "The panels use different evaluation objects. The left matrix included an examined tail; the right values are complete package observations.", ha="center", fontsize=8.5)
    save(fig, "fusion_complementarity.png")


def p2() -> None:
    d = DATA["p2_early"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1))
    base, reweighted, corrected = d["values"]
    increments = np.array([reweighted - base, corrected - reweighted]) * 1e5
    later = DATA["p2_later"]
    early_bars = axes[0].bar(["Refit existing\nweights", "Add residual after\nreweighting"], increments,
                             color=["#5470c6", "#14856b"], width=.55)
    later_delta = (later["values"][1] - later["values"][0]) * 1e5
    later_bars = axes[1].bar(["Frozen residual\nrecipe"], [later_delta], color="#14856b", width=.4)
    for ax, bars, title in zip(axes, [early_bars, later_bars],
                              ["Early outer-window ablation", "Later outer-window comparison"]):
        ax.bar_label(bars, fmt="+%.2f", padding=5, fontsize=10)
        ax.set_ylim(0, 8.5)
        ax.set_ylabel("Weighted zero-mean ΔR² (×10⁻⁵)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.25)
    axes[1].set_xlim(-.7, .7)
    fig.suptitle("Reweighting accounted for 62% of the early residual experiment’s gain",
                 fontsize=13, fontweight="bold")
    fig.text(.5, .01, "The later recipe uses a separate comparison and a different base forecast.",
             ha="center", fontsize=9)
    save(fig, "p2_decomposition.png")


def candidates() -> None:
    d = DATA["candidate_slot_deltas"]
    labels = ["491-col factors", "24 formula factors", "Recent Ridge", "Low-rank"]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharex=True, sharey=True)
    axes[0].barh(y, d["early"][:4], color=["#91cc75" if v >= 0 else "#ee6666" for v in d["early"][:4]])
    axes[0].axvline(0, color="#333", lw=.8)
    axes[0].set_title("500000..599999")
    axes[0].set_xlabel("Blend ΔR²")
    axes[0].grid(axis="x", alpha=.25)
    later_x = [v if v is not None else np.nan for v in d["later"][:4]]
    axes[1].barh(y, later_x, color=["#91cc75" if (v is not None and v >= 0) else "#ee6666" for v in later_x])
    axes[1].axvline(0, color="#333", lw=.8)
    axes[1].set_title("600000..699999")
    axes[1].set_xlabel("Blend ΔR²")
    axes[1].annotate("Not tested", (0, 2), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=8, color="#506070")
    axes[0].set_xlim(-0.00034, 0.00025)
    axes[0].set_xticks([-0.0003, -0.0002, -0.0001, 0, 0.0001, 0.0002])
    axes[1].grid(axis="x", alpha=.25)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle("Low-rank and formula-factor gains reversed in the next window", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Both panels use the same historical blend. Cross-fitted residuals are reported separately (later ΔR² = −0.09057311).", ha="center", fontsize=8.5)
    save(fig, "candidate_decisions.png")


def private_board() -> None:
    d = DATA["private_board"]
    x = np.arange(len(d["dates"]))
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    ax.plot(x, d["score"], marker="o", color="#5470c6", lw=2, label="Weighted zero-mean R²")
    ax.set_ylabel("Cumulative package score")
    ax.set_xticks(x, d["dates"], rotation=35, ha="right")
    ax.grid(axis="y", alpha=.25)
    ax2 = ax.twinx()
    ax2.plot(x, d["rank"], marker="s", color="#ee6666", lw=1.8, label="Rank")
    ax2.set_ylabel("Rank (lower is better)")
    ax2.invert_yaxis()
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="lower left")
    ax.set_title("Recorded private-board snapshots", fontweight="bold")
    fig.text(.5, .01, "Cumulative snapshots of the submitted package, not independent daily tests. Oct 1 was team-member supplied.", ha="center", fontsize=8.5)
    save(fig, "private_board_snapshots.png")


def timeline() -> None:
    rows = DATA["timeline"]
    fig, ax = plt.subplots(figsize=(11.2, 6.7))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    positions = [(0.16 + .23 * (i % 4), .71 if i < 4 else .28) for i in range(len(rows))]
    ax.plot([.12, .88], [.71, .71], color="#5470c6", lw=2, zorder=0)
    ax.plot([.12, .88], [.28, .28], color="#5470c6", lw=2, zorder=0)
    for i, (date, title, text) in enumerate(rows):
        x, y = positions[i]
        ax.scatter([x], [y], s=90, color="#ee6666", zorder=3)
        card = f"{date}\n{title}\n{textwrap.fill(text, width=24)}"
        ax.text(x, y + (.02 if i < 4 else -.02), card, ha="center", va="center", fontsize=7.2,
                linespacing=1.32, zorder=4,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#d8e0ec", alpha=.96))
    ax.set_title("Research evolution", fontsize=15, fontweight="bold", pad=18)
    save(fig, "research_timeline.png")


def validation() -> None:
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.6, 1]})
    fits, tests, holdout = "#5470c6", "#14856b", "#bd701f"

    def band(ax, row, start, stop, color):
        ax.barh(row, stop - start, left=start, height=.56, color=color)

    forward, rounds, tabm = axes
    for row, origin in zip((2, 1, 0), (400000, 500000, 600000)):
        band(forward, row, 0, origin - 100, fits)
        band(forward, row, origin, origin + 100000, tests)
    forward.set_yticks([2, 1, 0], ["400k origin", "500k origin", "600k origin"])
    forward.set_title("Expanding windows  |  shared historical predictions", loc="left")

    # The purged intervals are 30 observed steps wide. Their gaps are too narrow
    # to show at this scale, so this band displays only the fold boundaries.
    band(rounds, 0, 0, 375071, fits)
    band(rounds, 0, 375071, 562590, tests)
    band(rounds, 0, 562590, 937590, fits)
    band(rounds, 0, 937590, 1105920, holdout)
    rounds.set_yticks([0], ["Fold 2 example"])
    rounds.set_title("Symmetric purged folds  |  LightGBM round selection", loc="left")

    band(tabm, 0, 0, 999900, fits)
    band(tabm, 0, 1000000, 1105920, tests)
    tabm.set_yticks([0], ["90/10 split"])
    tabm.set_title("Fixed train/validation split  |  TabM checkpoints", loc="left")
    tabm.set_xlim(0, 1105920)
    tabm.set_xticks([0, 200000, 400000, 600000, 800000, 1000000],
                   ["0", "200k", "400k", "600k", "800k", "1M"])
    tabm.set_xlabel("Time ID")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=fits, label="Fit"), Patch(color=tests, label="Validation"),
                        Patch(color=holdout, label="Later LightGBM check")],
               loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(ASSETS / "validation_contracts.png", bbox_inches="tight")
    plt.close(fig)


def architecture() -> None:
    text = '''<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="430" viewBox="0 0 1180 430">
<style>.box{fill:#f5f7fb;stroke:#355c9a;stroke-width:2}.title{font:700 22px Arial;fill:#183b67}.body{font:16px Arial;fill:#243447}.small{font:13px Arial;fill:#506070}.arrow{stroke:#ee6666;stroke-width:3;marker-end:url(#m)}</style>
<defs><marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#ee6666"/></marker></defs>
<rect x="30" y="145" width="190" height="110" rx="12" class="box"/><text x="125" y="178" text-anchor="middle" class="title">One time step</text><text x="125" y="207" text-anchor="middle" class="body">raw323 + asset_id</text><text x="125" y="232" text-anchor="middle" class="small">ordered cross-section</text>
<line x1="220" y1="200" x2="285" y2="85" class="arrow"/><line x1="220" y1="200" x2="285" y2="215" class="arrow"/><line x1="220" y1="200" x2="285" y2="345" class="arrow"/>
<rect x="285" y="35" width="250" height="100" rx="12" class="box"/><text x="410" y="68" text-anchor="middle" class="title">V00-468 LightGBM</text><text x="410" y="98" text-anchor="middle" class="body">48 sources × 3 history views</text><text x="410" y="120" text-anchor="middle" class="small">three seeds, 363 rounds</text>
<rect x="285" y="165" width="250" height="100" rx="12" class="box"/><text x="410" y="198" text-anchor="middle" class="title">Per-asset Ridge</text><text x="410" y="228" text-anchor="middle" class="body">raw323, α = 10⁷</text><text x="410" y="250" text-anchor="middle" class="small">asset-specific scaling</text>
<rect x="285" y="295" width="250" height="100" rx="12" class="box"/><text x="410" y="328" text-anchor="middle" class="title">TabM</text><text x="410" y="358" text-anchor="middle" class="body">325 numeric + embedding</text><text x="410" y="380" text-anchor="middle" class="small">four seeds, best checkpoints</text>
<line x1="535" y1="85" x2="625" y2="200" class="arrow"/><line x1="535" y1="215" x2="625" y2="215" class="arrow"/><line x1="535" y1="345" x2="625" y2="230" class="arrow"/>
<rect x="625" y="145" width="245" height="110" rx="12" class="box"/><text x="747" y="178" text-anchor="middle" class="title">Fixed ensemble</text><text x="747" y="210" text-anchor="middle" class="body">0.459686L + 0.659220R</text><text x="747" y="234" text-anchor="middle" class="body">+ 0.2T</text>
<line x1="870" y1="200" x2="940" y2="200" class="arrow"/>
<rect x="940" y="145" width="210" height="110" rx="12" class="box"/><text x="1045" y="178" text-anchor="middle" class="title">Output</text><text x="1045" y="210" text-anchor="middle" class="body">one prediction per row</text><text x="1045" y="234" text-anchor="middle" class="small">finite, ordered outputs</text>
<text x="590" y="420" text-anchor="middle" class="small">Model.predict() processes one time step per call and retains asset history across calls.</text>
</svg>'''
    (ASSETS / "final_inference_architecture.svg").write_text(text, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.8, 4.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    boxes = [
        (0.3, 1.6, 1.8, 1.2, "One time step", "raw323 + asset_id\nordered cross-section"),
        (2.8, 3.1, 2.5, 1.0, "V00-468 LightGBM", "48 sources × 3 history views\n3 seeds, 363 rounds"),
        (2.8, 1.7, 2.5, 1.0, "Per-asset Ridge", "raw323, alpha = 10^7\nasset-specific scaling"),
        (2.8, 0.3, 2.5, 1.0, "TabM", "325 numeric + embedding\n4 seeds, best checkpoints"),
        (6.2, 1.6, 2.45, 1.2, "Fixed ensemble", "0.459686 L + 0.659220 R\n+ 0.2 T"),
        (9.6, 1.6, 2.0, 1.2, "Output", "one prediction per row\nfinite ordered output"),
    ]
    for x, y, w, h, title, body in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor="#f5f7fb", edgecolor="#355c9a", linewidth=1.8, joinstyle="round"))
        ax.text(x + w / 2, y + h * .68, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#183b67")
        ax.text(x + w / 2, y + h * .34, body, ha="center", va="center", fontsize=8.2, color="#243447")
    for x1, y1, x2, y2 in [(2.1, 2.2, 2.8, 3.6), (2.1, 2.2, 2.8, 2.2), (2.1, 2.2, 2.8, .8), (5.3, 3.6, 6.2, 2.2), (5.3, 2.2, 6.2, 2.2), (5.3, .8, 6.2, 2.2), (8.65, 2.2, 9.6, 2.2)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "color": "#ee6666", "lw": 1.8})
    ax.text(6, .02, "Model.predict() processes one time step per call and retains asset history across calls.",
            ha="center", va="bottom", fontsize=8.5, color="#506070")
    fig.savefig(ASSETS / "final_inference_architecture.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fusion()
    p2()
    candidates()
    private_board()
    timeline()
    validation()
    architecture()
    print("built portfolio assets in", ASSETS)
