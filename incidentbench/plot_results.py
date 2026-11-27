"""Publication-ready SID-1 benchmark plot styled with ChenLiu-1996/figures4papers conventions.

Follows the `scientific-figure-making` skill house style:
- 1x4 layout: [NDCG | Recall | F1 | dedicated frameless legend panel] (ImmunoStruct comparison bar pattern)
- `PALETTE` semantic colors (neutral grays for sparse/dense retrievers, greens for rerankers,
  brand blues/teal/violet for agentic LLMs, warm red band for HotpotQA/SciFact saturation zone)
- Bold spines (`axes.linewidth = 2.5`), top/right spines removed, Helvetica/Arial/DejaVu Sans stack
- SID-1 uplift visual grammar: dashed retrieval-only baseline (`Vector only @10`) with
  translucent base and solid upper uplift bar for agentic LLMs
- High-DPI PNG (600 DPI) + editable-text vector SVG & PDF (`svg.fonttype = 'none'`)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# figures4papers semantic PALETTE (scientific-figure-making/references/api.md)
PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#9E9E9E",
    "neutral_dark": "#767676",
    "ink_dark": "#272727",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "highlight": "#FFD700",
}


@dataclass(frozen=True)
class FigureStyle:
    """Publication typography and spine configuration (figures4papers convention)."""

    font_size: int = 18
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Helvetica", "Arial", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    """Configure matplotlib rcParams to match figures4papers house style."""
    cfg = style if style is not None else FigureStyle()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(cfg.font_family),
            "font.size": cfg.font_size,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": cfg.axes_linewidth,
            "axes.edgecolor": PALETTE["ink_dark"],
            "axes.labelcolor": PALETTE["ink_dark"],
            "xtick.color": PALETTE["ink_dark"],
            "ytick.color": PALETTE["ink_dark"],
            "xtick.major.width": cfg.axes_linewidth * 0.8,
            "ytick.major.width": cfg.axes_linewidth * 0.8,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "text.usetex": cfg.use_tex,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def plot_benchmark_comparison(
    eval_summary_path: Path,
    out_prefix: Path,
    show_saturation_band: bool = False,
) -> list[Path]:
    """Render a 1x4 publication-grade benchmark comparison chart in figures4papers style."""
    apply_publication_style(FigureStyle(font_size=18, axes_linewidth=2.5))

    summary: dict[str, Any] = json.loads(eval_summary_path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = summary["models"]

    vec_entry = next(m for m in models if m["model_key"] == "vector_only_10")
    vec_metrics = vec_entry["metrics"]

    non_agentic_order = [
        "vector_only_10",
        "bm25_10",
        "hybrid_rrf_10",
        "rerank_zerank2_10",
        "rerank_cohere35_10",
        "rerank_voyage3_10",
    ]
    non_agentic = [m for k in non_agentic_order for m in models if m["model_key"] == k]
    agentic = sorted(
        [m for m in models if m["kind"] == "agentic"],
        key=lambda m: float(m["metrics"]["ndcg"]),
    )
    ordered = non_agentic + agentic

    # Semantic color assignment strictly adhering to figures4papers PALETTE:
    # - Neutral grays: first-stage sparse/dense/hybrid retrievers
    # - Green ramp: single-step neural rerankers (incremental single-step gains)
    # - Teal / brand blues / violet: multi-turn agentic LLMs (key methods)
    color_map: dict[str, str] = {
        "vector_only_10": PALETTE["neutral_light"],
        "bm25_10": PALETTE["neutral_mid"],
        "hybrid_rrf_10": PALETTE["neutral_dark"],
        "rerank_zerank2_10": PALETTE["green_1"],
        "rerank_cohere35_10": PALETTE["green_2"],
        "rerank_voyage3_10": PALETTE["green_3"],
        "claude_haiku": PALETTE["teal"],
        "claude_sonnet": PALETTE["violet"],
        "deepseek_v4_1_flash_1x": PALETTE["blue_main"],
        "deepseek_v4_1_flash_high": "#255C99",
        "deepseek_v4_1_flash_4x": PALETTE["blue_main"],
        "claude_opus": PALETTE["red_strong"],
    }
    present_keys = {m["model_key"] for m in ordered}
    if "deepseek_v4_1_flash_4x" in present_keys and "deepseek_v4_1_flash_1x" in present_keys:
        color_map["deepseek_v4_1_flash_1x"] = PALETTE["blue_secondary"]

    # Insert a clean visual gap between single-step retrievers and agentic LLMs
    x_positions: list[float] = []
    for idx, m in enumerate(ordered):
        offset = 0.55 if idx >= len(non_agentic) else 0.0
        x_positions.append(float(idx) + offset)
    x_arr = np.asarray(x_positions, dtype=np.float64)
    divider_x = float(len(non_agentic) - 1) + 0.775

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(24.5, 6.8),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 0.78], "wspace": 0.24},
    )
    metric_axes = axes[:3]
    legend_ax = axes[3]

    metric_specs = [
        ("ndcg", "NDCG", show_saturation_band),
        ("recall", "Recall", False),
        ("f1", "F1 Score", False),
    ]

    for ax, (metric_key, metric_label, show_sat_band) in zip(metric_axes, metric_specs):
        baseline_val = float(vec_metrics[metric_key])

        if show_sat_band:
            ax.axhspan(0.94, 1.00, color=PALETTE["red_1"], alpha=0.85, zorder=0)
            ax.axhline(0.94, color=PALETTE["red_2"], linestyle=":", linewidth=1.2, zorder=1)
            ax.text(
                x_arr[0] - 0.35,
                0.97,
                "HotpotQA / SciFact saturation (0.95–1.00)",
                ha="left",
                va="center",
                fontsize=12.0,
                color=PALETTE["red_strong"],
                style="italic",
                zorder=5,
            )

        ax.yaxis.grid(True, linestyle=":", color="#E2E4E8", linewidth=1.0, zorder=0)
        ax.set_axisbelow(True)

        for idx, m in enumerate(ordered):
            val = float(m["metrics"][metric_key])
            color = color_map.get(m["model_key"], PALETTE["blue_main"])
            is_agentic = m["kind"] == "agentic"
            x_val = float(x_arr[idx])

            if is_agentic and val > baseline_val:
                # Translucent base up to Vector-only baseline + solid uplift bar above dashed line
                ax.bar(
                    x_val,
                    baseline_val,
                    width=0.74,
                    color=color,
                    alpha=0.28,
                    edgecolor=color,
                    linewidth=1.2,
                    zorder=2,
                )
                ax.bar(
                    x_val,
                    val - baseline_val,
                    bottom=baseline_val,
                    width=0.74,
                    color=color,
                    alpha=0.96,
                    edgecolor=PALETTE["ink_dark"],
                    linewidth=1.2,
                    zorder=3,
                )
            else:
                ax.bar(
                    x_val,
                    val,
                    width=0.74,
                    color=color,
                    alpha=0.95,
                    edgecolor=PALETTE["ink_dark"],
                    linewidth=1.0,
                    zorder=2,
                )

            ax.text(
                x_val,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=12.5,
                fontweight="bold" if is_agentic else "normal",
                color=PALETTE["ink_dark"],
                zorder=6,
            )

        # Dashed retrieval-only baseline line (Vector only @10)
        ax.axhline(
            baseline_val,
            color=PALETTE["ink_dark"],
            linestyle=(0, (6, 4)),
            linewidth=2.0,
            zorder=4,
        )

        # Clean vertical group separator
        ax.axvline(divider_x, color="#CBD5E1", linestyle="-", linewidth=1.6, zorder=1)

        # Group captions beneath the x-axis (clean ImmunoStruct no-xticks style!)
        left_mid = (x_arr[0] + x_arr[len(non_agentic) - 1]) / 2.0
        right_mid = (x_arr[len(non_agentic)] + x_arr[-1]) / 2.0
        ax.set_xticks([left_mid, right_mid])
        ax.set_xticklabels(["Single-Step\nRetrieval", "Agentic\nLLMs"], fontsize=14.5, fontweight="bold")
        ax.tick_params(axis="x", length=0, pad=10)

        ax.set_ylabel(metric_label, fontsize=22, fontweight="bold", labelpad=8)
        ax.set_xlim(float(x_arr[0]) - 0.65, float(x_arr[-1]) + 0.65)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=15)

    # Dedicated Column 4: Frameless publication legend panel (figures4papers signature!)
    legend_ax.set_axis_off()
    legend_handles: list[Any] = []
    legend_labels: list[str] = []

    for m in ordered:
        color = color_map.get(m["model_key"], PALETTE["blue_main"])
        patch = mpatches.Patch(
            facecolor=color,
            edgecolor=PALETTE["ink_dark"],
            linewidth=1.1,
            label=m["label"],
        )
        legend_handles.append(patch)
        legend_labels.append(m["label"])

    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=PALETTE["ink_dark"],
            linestyle=(0, (6, 4)),
            linewidth=2.2,
            label="Vector only @10 baseline",
        )
    )
    legend_labels.append("Vector only @10 baseline")

    legend_handles.append(
        mpatches.Patch(
            facecolor=PALETTE["blue_main"],
            alpha=0.28,
            edgecolor=PALETTE["blue_main"],
            linewidth=1.2,
            label="Base / solid = agentic uplift",
        )
    )
    legend_labels.append("Faded base / solid = uplift")

    legend_ax.legend(
        legend_handles,
        legend_labels,
        loc="center left",
        frameon=False,
        fontsize=14.5,
        handlelength=1.6,
        handleheight=1.1,
        labelspacing=0.62,
    )

    n_q = int(summary["n_questions"])
    n_c = int(summary["n_corpus_docs"])
    emb = summary["embedding_model"]
    fig.suptitle(
        f"IncidentBench: Multi-Hop Retrieval Benchmark (n={n_q} questions, {n_c} docs) — Shared Backend: {emb}",
        fontsize=20,
        fontweight="bold",
        color=PALETTE["ink_dark"],
        y=0.985,
    )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.15, wspace=0.25)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for ext, dpi_val in (("png", 600), ("svg", 300), ("pdf", 300)):
        target = out_prefix.with_suffix(f".{ext}")
        fig.savefig(target, dpi=dpi_val, bbox_inches="tight", pad_inches=0.18)
        saved_paths.append(target)
    plt.close(fig)
    print(f"[Plot] Saved {[str(p) for p in saved_paths]}", flush=True)
    return saved_paths


def plot_hardening_comparison(
    before_summary_path: Path,
    after_summary_path: Path,
    out_prefix: Path,
) -> list[Path]:
    """Render a 1x3 figures4papers grouped-bar chart comparing per-event NDCG before (590) vs after (801) hardening."""
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.3))
    before = json.loads(before_summary_path.read_text(encoding="utf-8"))
    after = json.loads(after_summary_path.read_text(encoding="utf-8"))

    def ev_map(summary_obj: dict[str, Any], key: str) -> dict[str, float]:
        for m in summary_obj["models"]:
            if m["model_key"] == key:
                return {str(k): float(v) for k, v in m["ndcg_by_event"].items()}
        return {}

    short_names = {
        "aws_us_east_1_2025": "AWS\nEast-1",
        "cloudflare_outages_2025_2026": "Cloudflare\nOutages",
        "axios_npm_2026": "Axios\nnpm",
        "chalk_debug_npm_2025": "Chalk\nnpm",
        "react2shell_cve_2025_55182": "React2\nShell",
        "shai_hulud_npm_2025_2026": "Shai-\nHulud",
        "oai_hf_incident_2026": "OpenAI–HF\n(Control)",
    }
    events = [
        "aws_us_east_1_2025",
        "cloudflare_outages_2025_2026",
        "axios_npm_2026",
        "chalk_debug_npm_2025",
        "react2shell_cve_2025_55182",
        "shai_hulud_npm_2025_2026",
        "oai_hf_incident_2026",
    ]

    panels = [
        ("vector_only_10", "Vector only @10 (Qwen3-8B)"),
        ("rerank_voyage3_10", "Rerank @10 (voyage-3)"),
        ("deepseek_v4_1_flash_1x", "Agentic DeepSeek-V4.1 (1x)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(22.0, 5.8), sharey=True)
    x = np.arange(len(events), dtype=np.float64)
    w = 0.36

    for ax_idx, (ax, (m_key, title)) in enumerate(zip(axes, panels)):
        b_vals = [ev_map(before, m_key).get(e, 0.0) for e in events]
        a_vals = [ev_map(after, m_key).get(e, 0.0) for e in events]
        ax.yaxis.grid(True, linestyle=":", color="#E2E4E8", linewidth=1.0, zorder=0)
        ax.set_axisbelow(True)
        ax.bar(x - w / 2, b_vals, width=w, color=PALETTE["neutral_light"], edgecolor=PALETTE["ink_dark"], linewidth=1.0, label=f"Before ({before['n_corpus_docs']} docs)", zorder=2)
        ax.bar(x + w / 2, a_vals, width=w, color=PALETTE["blue_main"], edgecolor=PALETTE["ink_dark"], linewidth=1.0, label=f"Hardened ({after['n_corpus_docs']} docs)", zorder=3)
        for xi, bv, av in zip(x, b_vals, a_vals):
            delta = av - bv
            if abs(delta) >= 0.02:
                ax.text(
                    float(xi) + w / 2,
                    av + 0.018,
                    f"{delta:+.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                    color=PALETTE["red_strong"] if delta < 0 else PALETTE["ink_dark"],
                )
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names[e] for e in events], fontsize=11.5, fontweight="bold")
        ax.set_ylim(0.0, 1.08)
        if ax_idx == 0:
            ax.set_ylabel("NDCG", fontsize=20, fontweight="bold")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
        frameon=False,
        fontsize=14.5,
    )
    fig.suptitle(
        "Per-Event Hardening Impact: Adding +211 Same-Vendor Sibling Distractors (590 to 801 Docs)",
        fontsize=18,
        fontweight="bold",
        color=PALETTE["ink_dark"],
        y=0.99,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.79, bottom=0.18, wspace=0.12)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext, dpi_val in (("png", 600), ("svg", 300), ("pdf", 300)):
        target = out_prefix.with_suffix(f".{ext}")
        fig.savefig(target, dpi=dpi_val, bbox_inches="tight", pad_inches=0.16)
        saved.append(target)
    plt.close(fig)
    print(f"[Plot] Saved hardening comparison {[str(p) for p in saved]}", flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SID-1 style chart using figures4papers publication conventions.")
    parser.add_argument("--summary", type=Path, default=Path("results/eval_summary.json"))
    parser.add_argument("--out-prefix", type=Path, default=Path("figures/benchmark_comparison"))
    parser.add_argument("--before-summary", type=Path, default=None, help="Optional pre-hardening eval_summary.json for before/after plot")
    args = parser.parse_args()
    plot_benchmark_comparison(args.summary, args.out_prefix)
    if args.before_summary is not None and args.before_summary.exists():
        plot_hardening_comparison(
            args.before_summary,
            args.summary,
            args.out_prefix.parent / "per_event_hardening",
        )


if __name__ == "__main__":
    main()
