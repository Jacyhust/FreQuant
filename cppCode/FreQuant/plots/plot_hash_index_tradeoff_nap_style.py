#!/usr/bin/env python3
"""Generate NAP-style FreQuant hash-index trade-off panels."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    ROOT / "results/paper/hash/gist1m_sift10m.csv",
    ROOT / "results/paper/hash/mnist.csv",
]
OUT = ROOT / "figures/hash"
TIMES_FONT = Path(
    os.environ.get(
        "FREQUANT_TIMES_FONT",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    )
)
FONT_FAMILY = "Times New Roman" if TIMES_FONT.is_file() else "DejaVu Serif"

DATASETS = {"MNIST": "mnist", "GIST1M": "gist1m", "SIFT10M": "sift10m"}
EXPECTED_K = set(range(4, 11))
EXPECTED_L = {20, 40, 80, 160, 320}

COLORS = {
    4: "#1f77b4",
    5: "#ff7f0e",
    6: "#2ca02c",
    7: "#d62728",
    8: "#17becf",
    9: "#7f7f7f",
    10: "#bcbd22",
}
MARKERS = {4: "o", 5: "s", 6: "^", 7: "D", 8: "v", 9: "P", 10: "X"}
LINESTYLES = {4: "-", 5: "--", 6: "-.", 7: ":", 8: "-", 9: "--", 10: "-."}


def configure_matplotlib() -> None:
    if TIMES_FONT.is_file():
        font_manager.fontManager.addfont(str(TIMES_FONT))
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = FONT_FAMILY
    matplotlib.rcParams["font.serif"] = [FONT_FAMILY]
    matplotlib.rcParams["xtick.direction"] = "in"
    matplotlib.rcParams["ytick.direction"] = "in"


def load_rows() -> dict[str, list[dict[str, float | int]]]:
    grouped = {display: [] for display in DATASETS}
    for input_path in INPUTS:
        with input_path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                source = raw["dataset_prefix"].lower()
                if "mnist" in source:
                    display = "MNIST"
                elif "gist" in source:
                    display = "GIST1M"
                elif "sift" in source:
                    display = "SIFT10M"
                else:
                    continue
                if int(raw["B"]) != 4 or int(raw["low_bits"]) != 2:
                    continue
                grouped[display].append(
                    {
                        "K": int(raw["K"]),
                        "L": int(raw["L"]),
                        "candidate_rate": float(raw["candidate_rate"]),
                        "qps": float(raw["qps"]),
                        "recall": float(raw["recall_at_k"]),
                    }
                )

    for dataset, rows in grouped.items():
        observed_k = {int(row["K"]) for row in rows}
        if observed_k != EXPECTED_K:
            raise ValueError(f"{dataset}: K={sorted(observed_k)}, expected {sorted(EXPECTED_K)}")
        for key in EXPECTED_K:
            observed_l = {int(row["L"]) for row in rows if row["K"] == key}
            if observed_l != EXPECTED_L:
                raise ValueError(
                    f"{dataset}: K={key} has L={sorted(observed_l)}, expected {sorted(EXPECTED_L)}"
                )
    return grouped


def plot_panel(dataset: str, stem: str, rows: list[dict[str, float | int]], x_key: str) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.35))
    plt.rc("font", family=FONT_FAMILY, size=18)

    for key in sorted(EXPECTED_K):
        points = sorted(
            [row for row in rows if row["K"] == key],
            key=lambda row: float(row[x_key]),
        )
        ax.plot(
            [max(float(row[x_key]), 1e-12) for row in points],
            [float(row["recall"]) for row in points],
            color=COLORS[key],
            ls=LINESTYLES[key],
            linewidth=2.0,
            marker=MARKERS[key],
            markeredgecolor="black",
            markeredgewidth=1.2,
            markersize=6,
            zorder=5,
        )

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Candidate rate" if x_key == "candidate_rate" else "QPS", fontsize=21)
    ax.set_ylabel("Recall@10", fontsize=19, labelpad=4)
    ax.tick_params(axis="both", which="major", length=7, width=1.6, direction="in")
    ax.tick_params(axis="both", which="minor", length=4, width=1.2, direction="in")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(FONT_FAMILY)
        tick.set_fontsize(18)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.grid(False)

    fig.subplots_adjust(top=0.98, bottom=0.23, right=0.98, left=0.22)
    metric = "candidate" if x_key == "candidate_rate" else "qps"
    output = OUT / f"hash_recall_{metric}_{stem}_nap.pdf"
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0, dpi=300)
    plt.close(fig)
    print(f"{dataset} {metric}: {output}")


def plot_legend() -> None:
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[key],
            ls=LINESTYLES[key],
            linewidth=2.0,
            marker=MARKERS[key],
            markeredgecolor="black",
            markeredgewidth=1.2,
            markersize=6,
            label=f"K={key}",
        )
        for key in sorted(EXPECTED_K)
    ]
    fig = plt.figure(figsize=(4.2, 0.52))
    ax = fig.add_subplot(111)
    ax.axis("off")
    legend = ax.legend(
        handles=handles,
        ncol=7,
        fontsize=9.5,
        facecolor="white",
        edgecolor="black",
        loc="center",
        frameon=True,
        handlelength=1.0,
        columnspacing=0.25,
        handletextpad=0.16,
        borderpad=0.2,
    )
    for label in legend.get_texts():
        label.set_fontfamily(FONT_FAMILY)
    output = OUT / "hash_index_legend_nap.pdf"
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"Legend: {output}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    grouped = load_rows()
    for dataset, stem in DATASETS.items():
        plot_panel(dataset, stem, grouped[dataset], "candidate_rate")
        plot_panel(dataset, stem, grouped[dataset], "qps")
    plot_legend()


if __name__ == "__main__":
    main()
