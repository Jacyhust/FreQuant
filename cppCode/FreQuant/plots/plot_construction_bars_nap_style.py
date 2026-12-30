#!/usr/bin/env python3
"""Plot insertion and RNN-Descent construction comparisons as separate PDFs."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/paper"
OUT = ROOT / "figures/construction"
TIMES_FONT = Path(
    os.environ.get(
        "FREQUANT_TIMES_FONT",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    )
)
FONT_FAMILY = "Times New Roman" if TIMES_FONT.is_file() else "DejaVu Serif"

DATASETS = [
    ("DBP", "dbpedia1m"),
    ("GIST", "gist1m"),
    ("Tiny", "tiny5m"),
    ("SIFT", "sift10m"),
    ("MNIST", "mnist"),
]
METHODS = ["FreQuant", "SQ4-SDC", "PQ4-SDC"]
LABELS = {"FreQuant": "FreQuant", "SQ4-SDC": "SQ4", "PQ4-SDC": "PQ4"}
COLORS = {"FreQuant": "#c43c35", "SQ4-SDC": "#3974b9", "PQ4-SDC": "#3f8a58"}
HATCHES = {"FreQuant": "//", "SQ4-SDC": "\\\\", "PQ4-SDC": "xx"}


def configure_matplotlib() -> None:
    if TIMES_FONT.is_file():
        font_manager.fontManager.addfont(str(TIMES_FONT))
    matplotlib.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.serif": [FONT_FAMILY],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 2.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def insertion_metrics(dataset: str) -> dict[str, dict[str, float]]:
    rows = read_csv(RESULTS / "insertion" / f"{dataset}.csv")
    ef_values = sorted({int(row["efS"]) for row in rows if row["method"] == "fp32"})
    fp32_recall = {
        int(row["efS"]): float(row["recall"])
        for row in rows
        if row["method"] == "fp32" and row["search_distance"] == "fp32"
    }
    fp32_row = next(
        row
        for row in rows
        if row["method"] == "fp32"
        and row["search_distance"] == "fp32"
        and int(row["efS"]) == ef_values[0]
    )
    fp32_build = float(fp32_row["build_sec"])
    metrics: dict[str, dict[str, float]] = {}
    for method in METHODS:
        method_rows = [
            row
            for row in rows
            if row["method"] == method and row["search_distance"] == "fp32"
        ]
        if {int(row["efS"]) for row in method_rows} != set(ef_values):
            raise ValueError(f"{dataset}/{method}: incomplete fp32-control sweep")
        first = next(row for row in method_rows if int(row["efS"]) == ef_values[0])
        build = float(first["build_sec"])
        prep = float(first["offline_prep_sec"])
        recall_delta = np.mean(
            [float(row["recall"]) - fp32_recall[int(row["efS"])] for row in method_rows]
        )
        metrics[method] = {
            "build_speedup": fp32_build / build,
            "oneshot_speedup": fp32_build / (prep + build),
            "recall_delta": float(recall_delta),
        }
    return metrics


def rnn_metrics(dataset: str) -> dict[str, dict[str, float]]:
    rows = read_csv(RESULTS / "rnndescent" / f"{dataset}.csv")
    by_method = {row["method"]: row for row in rows}
    fp32 = by_method["fp32"]
    fp32_build = float(fp32["build_sec"])
    fp32_pairs = float(fp32["build_dist_calls"])
    fp32_recall = float(fp32["sampled_knn_recall"])
    metrics: dict[str, dict[str, float]] = {}
    for method in METHODS:
        row = by_method[method]
        metrics[method] = {
            "build_speedup": fp32_build / float(row["build_sec"]),
            "pair_ratio": float(row["build_dist_calls"]) / fp32_pairs,
            "recall_delta": float(row["sampled_knn_recall"]) - fp32_recall,
        }
    return metrics


def plot_grouped_bars(
    values: dict[str, dict[str, float]],
    metric: str,
    ylabel: str,
    output_name: str,
    ylim: tuple[float, float],
    baseline: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.3))
    x = np.arange(len(DATASETS), dtype=np.float32)
    width = 0.23
    offsets = (-width, 0.0, width)

    for method, offset in zip(METHODS, offsets):
        heights = [values[key][method][metric] for _, key in DATASETS]
        ax.bar(
            x + offset,
            heights,
            width=width,
            color=COLORS[method],
            edgecolor="black",
            linewidth=1.4,
            hatch=HATCHES[method],
            zorder=3,
        )

    ax.axhline(baseline, color="black", linestyle="--", linewidth=1.5, zorder=2)
    ax.set_xlim(-0.55, len(DATASETS) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_xticks(x, [label for label, _ in DATASETS])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="both", labelsize=25, length=8, width=2.0)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.7, zorder=0)
    ax.text(
        0.0,
        1.015,
        ylabel,
        transform=ax.transAxes,
        fontsize=25,
        ha="left",
        va="bottom",
    )
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.16, top=0.86)
    fig.savefig(OUT / output_name, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def plot_legend() -> None:
    handles = [
        Patch(
            facecolor=COLORS[method],
            edgecolor="black",
            linewidth=1.2,
            hatch=HATCHES[method],
            label=LABELS[method],
        )
        for method in METHODS
    ]
    fig, ax = plt.subplots(figsize=(5.5, 0.66))
    ax.axis("off")
    legend = ax.legend(
        handles=handles,
        ncol=3,
        loc="center",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        fontsize=17,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    for text in legend.get_texts():
        text.set_fontfamily(FONT_FAMILY)
    fig.savefig(
        OUT / "construction_legend_nap.pdf",
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.01,
    )
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    insertion = {key: insertion_metrics(key) for _, key in DATASETS}
    rnn = {key: rnn_metrics(key) for _, key in DATASETS}

    plot_grouped_bars(
        insertion,
        "build_speedup",
        "Build speedup",
        "insertion_build_speedup_nap.pdf",
        (0.0, 6.5),
        1.0,
    )
    plot_grouped_bars(
        insertion,
        "oneshot_speedup",
        "One-shot speedup",
        "insertion_oneshot_speedup_nap.pdf",
        (0.0, 3.2),
        1.0,
    )
    plot_grouped_bars(
        insertion,
        "recall_delta",
        "Mean recall delta",
        "insertion_recall_delta_nap.pdf",
        (-0.125, 0.025),
        0.0,
    )
    plot_grouped_bars(
        rnn,
        "build_speedup",
        "Build speedup",
        "rnn_build_speedup_nap.pdf",
        (0.0, 1.9),
        1.0,
    )
    plot_grouped_bars(
        rnn,
        "pair_ratio",
        "Distance-pair ratio",
        "rnn_pair_ratio_nap.pdf",
        (0.0, 1.3),
        1.0,
    )
    plot_grouped_bars(
        rnn,
        "recall_delta",
        "Recall@16 delta",
        "rnn_recall_delta_nap.pdf",
        (-0.04, 0.025),
        0.0,
    )
    plot_legend()


if __name__ == "__main__":
    main()
