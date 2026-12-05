"""Generate paper figures directly from the frozen English dataset."""
from pathlib import Path
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "dataset_595" / "data"
ORDER = ["human_true", "human_false", "ai_true", "ai_false"]
LABELS = ["Human-true", "Human-false", "AI-true", "AI-false"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
LINES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")


def main():
    frame = pd.read_csv(DATA / "benchmark.csv", dtype={"veracity": str})
    assert len(frame) == 10480
    assert frame.class_name.value_counts().eq(2620).all()
    frame["unique_first_100"] = frame.text.map(
        lambda text: len(set(WORD.findall(text.lower())[:100])))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 10.5, "axes.labelsize": 10.5, "axes.titlesize": 11,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.30, 2.75))
    bins = np.arange(100, 951, 50)
    for name, color, linestyle, marker in zip(ORDER, COLORS, LINES, MARKERS):
        values = frame.loc[frame.class_name.eq(name), "word_count"]
        axes[0].hist(values, bins=bins, density=True, histtype="step", linewidth=1.4,
                     color=color, linestyle=linestyle)
        variety = frame.loc[frame.class_name.eq(name), "unique_first_100"]
        counts = variety.value_counts().sort_index()
        axes[1].step(counts.index, counts.cumsum() / len(variety), where="post",
                     color=color, linestyle=linestyle, linewidth=1.25,
                     marker=marker, markersize=2.5, markevery=6)
    axes[0].set(xlabel="Word count", ylabel="Density", xlim=(100, 950))
    axes[0].set_title("(a) Article lengths", loc="left", pad=7)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].grid(axis="y", alpha=.16, linewidth=.5)
    axes[1].set(xlabel="Unique words in first 100 words", ylabel="Cumulative share",
                xlim=(30, 100), ylim=(0, 1.02))
    axes[1].set_title("(b) Word variety", loc="left", pad=7)
    axes[1].grid(alpha=.12, linewidth=.5)
    legend = [Line2D([0], [0], color=c, lw=1.4, ls=ls, marker=m, markersize=4, label=label)
              for c, ls, m, label in zip(COLORS, LINES, MARKERS, LABELS)]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, -.015),
               ncol=4, frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=.09, right=.985, bottom=.25, top=.87, wspace=.42)
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "dataset_overview.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(figures / "dataset_overview.png", dpi=300, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    frame[["sample_id", "class_name", "word_count", "unique_first_100"]].to_csv(
        figures / "article_statistics.csv", index=False)
    summary = {"main_articles": len(frame),
               "word_count_medians": frame.groupby("class_name").word_count.median().to_dict(),
               "unique_first_100_medians": frame.groupby("class_name").unique_first_100.median().to_dict(),
               "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [DATA / "benchmark.csv"]}}
    (figures / "figure_data.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
