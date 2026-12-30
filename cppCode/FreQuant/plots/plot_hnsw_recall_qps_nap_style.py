#!/usr/bin/env python3
"""Generate NAP/LSH-APG-style HNSW recall-QPS panel PDFs."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/paper/insertion"
OUT = ROOT / "figures/traversal"
TIMES_FONT = Path(
    os.environ.get(
        "FREQUANT_TIMES_FONT",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    )
)
FONT_FAMILY = "Times New Roman" if TIMES_FONT.is_file() else "DejaVu Serif"

DATASETS = [
    (
        "MNIST",
        "hnsw_recall_qps_mnist_nap.pdf",
        RESULTS / "mnist.csv",
    ),
    (
        "DBpedia1M",
        "hnsw_recall_qps_dbpedia1m_nap.pdf",
        RESULTS / "dbpedia1m.csv",
    ),
    (
        "GIST1M",
        "hnsw_recall_qps_gist1m_nap.pdf",
        RESULTS / "gist1m.csv",
    ),
    (
        "Tiny5M",
        "hnsw_recall_qps_tiny5m_1m_nap.pdf",
        RESULTS / "tiny5m.csv",
    ),
    (
        "SIFT10M",
        "hnsw_recall_qps_sift10m_1m_nap.pdf",
        RESULTS / "sift10m.csv",
    ),
]

METHODS = ["fp32", "FreQuant", "SQ4-SDC", "PQ4-SDC"]
LABELS = {
    "fp32": "FP32",
    "FreQuant": "FreQuant",
    "SQ4-SDC": "SQ4",
    "PQ4-SDC": "PQ4",
}
COLORS = {
    "fp32": "black",
    "FreQuant": "red",
    "SQ4-SDC": "blue",
    "PQ4-SDC": "green",
}
LINESTYLES = {
    "fp32": "-",
    "FreQuant": "-",
    "SQ4-SDC": "--",
    "PQ4-SDC": ":",
}
MARKERS = {
    "fp32": "o",
    "FreQuant": "s",
    "SQ4-SDC": "^",
    "PQ4-SDC": "D",
}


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
    matplotlib.rcParams["figure.figsize"] = (5, 4)


def load_rows(path: Path, search_distance: str) -> list[dict[str, float | str | int]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed = []
    for row in rows:
        method = row["method"]
        row_distance = row["search_distance"]
        if method == "fp32":
            if row_distance != "fp32":
                continue
        elif row_distance != search_distance:
            continue
        parsed.append(
            {
                "efS": int(row["efS"]),
                "method": method,
                "qps_k": float(
                    row["end_to_end_qps"] if search_distance == "native" else row["qps"]
                )
                / 1000.0,
                "recall": float(row["recall"]),
            }
        )
    return parsed


def tick_label(value: float, _pos: int) -> str:
    if value >= 1:
        return f"{value:g}"
    return f"{value:.2g}"


def plot_panel(
    dataset: str,
    output_name: str,
    csv_path: Path,
    search_distance: str,
) -> None:
    rows = load_rows(csv_path, search_distance)
    expected_efs = {100, 200, 400, 800, 1000, 2000}
    for method in METHODS:
        observed_efs = {row["efS"] for row in rows if row["method"] == method}
        if observed_efs != expected_efs:
            raise ValueError(
                f"{dataset}: {method} has efSearch={sorted(observed_efs)}, "
                f"expected {sorted(expected_efs)}"
            )

    fig, ax = plt.subplots(figsize=(5, 4))
    plt.rc("font", family=FONT_FAMILY, size=22)

    for method in METHODS:
        points = sorted(
            [row for row in rows if row["method"] == method],
            key=lambda row: row["qps_k"],
        )
        ax.plot(
            [row["qps_k"] for row in points],
            [row["recall"] for row in points],
            color=COLORS[method],
            ls=LINESTYLES[method],
            linewidth=2.2,
            marker=MARKERS[method],
            markeredgecolor="black",
            markeredgewidth=1.3,
            markersize=7,
            label=LABELS[method],
            zorder=10 if method == "FreQuant" else 5,
        )

    qps_values = [float(row["qps_k"]) for row in rows]
    recall_values = [float(row["recall"]) for row in rows]
    y_min, y_max = min(recall_values), max(recall_values)
    y_pad = max(0.012, (y_max - y_min) * 0.14)

    ax.set_xscale("log")
    ax.set_xlim(min(qps_values) * 0.82, max(qps_values) * 1.18)
    ax.set_ylim(max(0.0, y_min - y_pad), min(1.0, y_max + y_pad))
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=6))
    ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda _value, _pos: ""))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.minorticks_off()

    ax.set_xlabel("QPS (x10^3)", family=FONT_FAMILY, fontsize=27)
    ax.set_ylabel("Recall@10", family=FONT_FAMILY, fontsize=24, labelpad=4)
    ax.tick_params(axis="both", which="major", length=7, width=1.6, direction="in")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(FONT_FAMILY)
        tick.set_fontsize(26)

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    ax.grid(False)
    fig.subplots_adjust(top=0.96, bottom=0.20, right=0.96, left=0.22, hspace=0, wspace=0)
    fig.savefig(OUT / output_name, format="pdf", bbox_inches="tight", pad_inches=0, dpi=300)
    plt.close(fig)
    print(f"{dataset} ({search_distance}): {OUT / output_name}")


def plot_legend() -> None:
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[method],
            ls=LINESTYLES[method],
            linewidth=2.2,
            marker=MARKERS[method],
            markeredgecolor="black",
            markeredgewidth=1.4,
            markersize=8,
            label=LABELS[method],
        )
        for method in METHODS
    ]
    fig = plt.figure(figsize=(6.6, 0.68))
    ax = fig.add_subplot(111)
    ax.axis("off")
    legend = ax.legend(
        handles=handles,
        ncol=4,
        fontsize=17,
        facecolor="white",
        edgecolor="black",
        loc="center",
        frameon=True,
        handlelength=1.5,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    for text in legend.get_texts():
        text.set_fontfamily(FONT_FAMILY)
    fig.savefig(OUT / "hnsw_recall_qps_legend_nap.pdf", format="pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"Legend: {OUT / 'hnsw_recall_qps_legend_nap.pdf'}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    for dataset, output_name, csv_path in DATASETS:
        plot_panel(dataset, output_name, csv_path, "native")
        control_name = output_name.replace("_nap.pdf", "_fp32control_nap.pdf")
        plot_panel(dataset, control_name, csv_path, "fp32")
    plot_legend()


if __name__ == "__main__":
    main()
