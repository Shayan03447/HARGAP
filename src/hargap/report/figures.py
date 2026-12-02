"""Static dissertation figures (PNG + SVG) built from seed-averaged per-subject scores.

Design rules: one y-axis per panel, small multiples per dataset, thin marks,
recessive grid, sans-serif text in neutral inks, identity never by colour
alone (legend + direct labels). Colours are the first slots of the validated
reference categorical palette (blue = P1 / mean, orange = P2), and a single
blue ramp for magnitude (confusion matrices). Every figure has a CSV table
alongside it in RESULTS/tables.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES_1 = "#257de0"  # blue
SERIES_2 = "#f47230"  # orange
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

ARCH_LABEL = {"cnn": "1D-CNN", "lstm": "LSTM", "cnnlstm": "DeepConvLSTM", "attn": "Attn CNN-LSTM"}
DATASET_LABEL = {"ucihar": "UCI-HAR", "mhealth": "MHEALTH", "pamap2": "PAMAP2"}
MIT_LABEL = {"m1": "M1 per-subject z", "m2": "M2 augmentation", "m3": "M3 = M1 + M2"}


def set_matplotlib_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "lines.linewidth": 2,
    })


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def plot_rq1_gap(cells: Dict[Tuple[str, str], Tuple[pd.Series, pd.Series]], output_path,
                 architectures: Sequence[str] = ("cnn", "cnnlstm", "attn", "lstm")) -> Optional[Path]:
    """
    Dumbbell per architecture, one panel per dataset: mean P1 (blue) and mean P2
    (orange) per-subject macro-F1, joined by a grey line; faint dots are the
    individual subjects' seed-averaged P2 scores (the spread P2 exposes).
    `cells[(dataset, arch)] = (p1_scores, p2_scores)` indexed by subject.
    """
    if not cells:
        return None
    set_matplotlib_style()
    datasets = [d for d in ("ucihar", "mhealth", "pamap2") if any(k[0] == d for k in cells)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.3 * len(datasets) + 0.6, 3.4), sharey=True, squeeze=False)
    rng = np.random.RandomState(0)
    for ax, d in zip(axes[0], datasets):
        archs = [a for a in architectures if (d, a) in cells]
        for i, a in enumerate(archs):
            p1, p2 = cells[(d, a)]
            jitter = rng.uniform(-0.12, 0.12, size=len(p2))
            ax.scatter(np.full(len(p2), i) + jitter, p2.values, s=10, color=SERIES_2, alpha=0.35,
                       linewidths=0, zorder=2)
            ax.plot([i, i], [p1.mean(), p2.mean()], color=AXIS, linewidth=2, zorder=1)
            ax.scatter([i], [p1.mean()], s=48, color=SERIES_1, edgecolors="white", linewidths=1.5, zorder=3)
            ax.scatter([i], [p2.mean()], s=48, color=SERIES_2, edgecolors="white", linewidths=1.5, zorder=3)
            gap = 100 * (p1.mean() - p2.mean())
            ax.annotate(f"gap {gap:.1f} pp", (i, p2.mean()), xytext=(7, -2), textcoords="offset points",
                        fontsize=7.5, color=INK_2, va="top")
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels([ARCH_LABEL.get(a, a) for a in archs], rotation=25, ha="right")
        ax.set_xlim(-0.6, len(archs) - 0.4)
        ax.set_title(DATASET_LABEL.get(d, d), color=INK, loc="left")
    axes[0][0].set_ylabel("Macro-F1 (mean over 3 seeds)")
    axes[0][0].set_ylim(0, 1.02)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=SERIES_1, markersize=7, label="P1 record-wise (mean)"),
               plt.Line2D([], [], marker="o", linestyle="", color=SERIES_2, markersize=7, label="P2 LOSO (mean)"),
               plt.Line2D([], [], marker="o", linestyle="", color=SERIES_2, alpha=0.35, markersize=4, label="P2, one subject")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    _save(fig, output_path)
    return Path(output_path)


def plot_rq3_gains(gains: Dict[Tuple[str, str], pd.Series], cis: Dict[Tuple[str, str], Tuple[float, float]],
                   output_path, threshold_pp: float = 2.0) -> Optional[Path]:
    """
    Mitigation gain over baseline under P2 (percentage points, CNN), one panel per
    dataset: faint dots = per-subject gains, solid dot = mean with bootstrap 95% CI.
    Zero line and the pre-specified +2 pp threshold are marked.
    `gains[(dataset, mitigation)]` = per-subject gain in pp.
    """
    if not gains:
        return None
    set_matplotlib_style()
    datasets = [d for d in ("ucihar", "mhealth", "pamap2") if any(k[0] == d for k in gains)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.0 * len(datasets) + 0.6, 3.2), sharey=True, squeeze=False)
    rng = np.random.RandomState(1)
    for ax, d in zip(axes[0], datasets):
        mits = [m for m in ("m1", "m2", "m3") if (d, m) in gains]
        ax.axhline(0, color=AXIS, linewidth=1, zorder=0)
        ax.axhline(threshold_pp, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        for i, m in enumerate(mits):
            g = gains[(d, m)]
            ax.scatter(np.full(len(g), i) + rng.uniform(-0.12, 0.12, len(g)), g.values, s=10,
                       color=SERIES_1, alpha=0.3, linewidths=0, zorder=2)
            lo, hi = cis[(d, m)]
            ax.plot([i, i], [lo, hi], color=SERIES_1, linewidth=2, zorder=3)
            ax.scatter([i], [g.mean()], s=48, color=SERIES_1, edgecolors="white", linewidths=1.5, zorder=4)
            ax.annotate(f"{g.mean():+.1f}", (i, g.mean()), xytext=(8, 0), textcoords="offset points",
                        fontsize=7.5, color=INK_2, va="center")
        ax.set_xticks(range(len(mits)))
        ax.set_xticklabels([MIT_LABEL.get(m, m) for m in mits], rotation=20, ha="right")
        ax.set_xlim(-0.6, len(mits) - 0.4)
        ax.set_title(f"{DATASET_LABEL.get(d, d)} (1D-CNN, P2)", color=INK, loc="left")
    axes[0][0].set_ylabel("Gain over baseline (pp)")
    axes[0][-1].annotate(f"+{threshold_pp:g} pp threshold", xy=(1.0, threshold_pp), xycoords=("axes fraction", "data"),
                         xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
    handles = [plt.Line2D([], [], marker="o", linestyle="-", color=SERIES_1, markersize=7, label="Mean gain, 95% bootstrap CI"),
               plt.Line2D([], [], marker="o", linestyle="", color=SERIES_1, alpha=0.3, markersize=4, label="One subject")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    _save(fig, output_path)
    return Path(output_path)


def plot_confusion_heatmap(cm: np.ndarray, class_names: List[str], output_path, title: str = "LOSO confusion matrix"):
    """Row-normalised confusion matrix (recall per true class), single blue ramp."""
    set_matplotlib_style()
    cm = np.asarray(cm, dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-8)
    k = cm.shape[0]
    fig, ax = plt.subplots(figsize=(0.42 * k + 2.2, 0.42 * k + 1.6))
    im = ax.imshow(cm_norm, cmap=BLUE_RAMP, vmin=0, vmax=1)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Share of true class")
    cb.outline.set_visible(False)
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted activity"); ax.set_ylabel("True activity")
    ax.set_title(title, color=INK, loc="left")
    for i in range(k):
        for j in range(k):
            if cm_norm[i, j] >= 0.01:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm_norm[i, j] > 0.55 else INK)
    _save(fig, output_path)
