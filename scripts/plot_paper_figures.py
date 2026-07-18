"""Create deterministic, publication-ready method and result figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_vit_probe import decode_pair_and_mvs, group_mask, mv_patch_map  # noqa: E402


COLORS = {
    "dynamic": "#D55E00",
    "cache": "#0072B2",
    "refresh": "#009E73",
    "missing": "#E6E6E6",
    "ink": "#202020",
    "muted": "#6B6B6B",
    "grid": "#C8C8C8",
}


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def arrow(ax, start, end, color=None, lw=1.4):
    ax.add_patch(
        patches.FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=lw,
            color=color or COLORS["ink"],
            shrinkA=2,
            shrinkB=2,
        )
    )


def block(ax, xy, width, height, text, edge, fill="white", fontsize=8.5):
    item = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.08",
        linewidth=1.2,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(item)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)


def token_grid(ax, x, y, mask, mode, cell=0.16):
    rows, cols = mask.shape
    for row in range(rows):
        for col in range(cols):
            active = bool(mask[row, col])
            px = x + col * cell
            py = y + (rows - 1 - row) * cell
            if mode == "selected":
                if active:
                    face, edge, alpha = COLORS["dynamic"], COLORS["dynamic"], 0.95
                else:
                    face, edge, alpha = "white", COLORS["missing"], 1.0
            elif mode == "mixed":
                face = COLORS["dynamic"] if active else COLORS["cache"]
                edge, alpha = face, 0.92 if active else 0.72
            elif mode == "refresh":
                face, edge, alpha = COLORS["refresh"], COLORS["refresh"], 0.78
            else:
                raise ValueError(mode)
            ax.add_patch(
                patches.Rectangle(
                    (px, py), cell * 0.82, cell * 0.82,
                    facecolor=face, edgecolor=edge, linewidth=0.55, alpha=alpha,
                )
            )


def plot_method(output_dir: Path):
    video = ROOT.parent / "Codec/data/generalization_videos/ucf101_test10/01_applyeyemakeup.mp4"
    _, image, vectors, _ = decode_pair_and_mvs(video, 11)
    motion = mv_patch_map(vectors, image.size, (12, 18))
    selected = group_mask(motion, 2.0).numpy().reshape(6, 9)
    grouped_motion = motion.reshape(6, 2, 9, 2).max(axis=(1, 3))

    fig, ax = plt.subplots(figsize=(12.0, 4.25))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    ax.text(0.15, 5.35, "(a) Current P frame", weight="bold")
    ax.imshow(np.asarray(image), extent=(0.15, 2.7, 1.45, 4.95), aspect="auto")
    ax.add_patch(patches.Rectangle((0.15, 1.45), 2.55, 3.5, fill=False, edgecolor=COLORS["ink"], linewidth=0.8))

    ax.text(3.1, 5.35, "(b) Codec motion", weight="bold")
    vmax = max(float(grouped_motion.max()), 2.0)
    ax.imshow(grouped_motion, extent=(3.1, 4.9, 2.2, 4.35), cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    for row in range(7):
        yy = 2.2 + row * 2.15 / 6
        ax.plot([3.1, 4.9], [yy, yy], color="white", lw=0.45, alpha=0.9)
    for col in range(10):
        xx = 3.1 + col * 1.8 / 9
        ax.plot([xx, xx], [2.2, 4.35], color="white", lw=0.45, alpha=0.9)
    ax.text(4.0, 1.88, "MV threshold", ha="center", color=COLORS["muted"], fontsize=8)
    arrow(ax, (2.73, 3.2), (3.02, 3.2))

    ax.plot([5.35, 5.35], [0.45, 5.25], color=COLORS["grid"], lw=0.8)

    # CodecSight row.
    ax.text(5.75, 5.35, "(c) CodecSight", weight="bold")
    token_grid(ax, 5.8, 3.75, selected, "selected")
    ax.text(6.52, 3.46, "drop static tokens", ha="center", color=COLORS["muted"], fontsize=8)
    arrow(ax, (7.35, 4.22), (7.78, 4.22))
    block(ax, (7.85, 3.62), 1.65, 1.18, "32 ViT blocks", COLORS["dynamic"], "#FFF4EF")
    arrow(ax, (9.55, 4.22), (10.02, 4.22))
    token_grid(ax, 10.08, 3.75, selected, "selected")
    ax.text(10.8, 3.46, "sparse output", ha="center", color=COLORS["muted"], fontsize=8)
    ax.text(12.0, 4.23, "Static context is absent", va="center", color=COLORS["dynamic"], fontsize=9)

    # Proposed row.
    ax.text(5.75, 2.65, "(d) Ours: recursive reuse + full refresh", weight="bold")
    token_grid(ax, 5.8, 0.95, selected, "mixed")
    ax.text(6.52, 0.67, "dynamic + cached", ha="center", color=COLORS["muted"], fontsize=8)
    arrow(ax, (7.35, 1.42), (7.7, 1.42))
    block(ax, (7.78, 0.77), 2.05, 1.32, "Blocks 0–30\nDynamic Q / Full KV", COLORS["cache"], "#EFF7FC")
    arrow(ax, (9.88, 1.42), (10.22, 1.42))
    block(ax, (10.3, 0.77), 1.7, 1.32, "Block 31\nFull attention", COLORS["refresh"], "#EFF9F5")
    arrow(ax, (12.05, 1.42), (12.43, 1.42))
    token_grid(ax, 12.5, 0.95, selected, "refresh")
    ax.text(13.22, 0.67, "refreshed full tokens", ha="center", color=COLORS["muted"], fontsize=8)
    arrow(ax, (13.98, 1.42), (14.42, 1.42))
    ax.text(14.52, 1.42, "LLM", va="center", weight="bold")

    # Shared motion-mask arrows.
    arrow(ax, (4.92, 3.25), (5.68, 4.2), color=COLORS["muted"], lw=1.0)
    arrow(ax, (4.92, 3.15), (5.68, 1.45), color=COLORS["muted"], lw=1.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"method_overview.{suffix}", dpi=300)
    plt.close(fig)


def plot_results(output_dir: Path):
    chain = json.loads((ROOT / "outputs/chain_reuse.json").read_text(encoding="utf-8"))
    scaling = json.loads((ROOT / "outputs/optimized_reuse_scaling.json").read_text(encoding="utf-8"))
    records = chain["records"]
    frames = np.arange(1, 5)

    def mean_metric(section, metric):
        return np.array([
            np.mean([record["steps"][index][section][metric] for record in records])
            for index in range(4)
        ])

    oracle = mean_metric("oracle_one_step_all_tokens", "mean_cosine")
    recursive = mean_metric("recursive_all_tokens", "mean_cosine")
    ours_dynamic = mean_metric("recursive_dynamic_tokens", "mean_cosine")
    codec_dynamic = mean_metric("codecsight_dynamic_tokens", "mean_cosine")
    patches_count = np.array([item["patches"] for item in scaling["records"]])
    actual = np.array([item["measured_speedup"] for item in scaling["records"]])
    bound = np.array([item["bound"]["compute_upper_bound_speedup"] for item in scaling["records"]])

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.75))
    ax = axes[0]
    ax.plot(frames, oracle, marker="o", color="#666666", label="One-step oracle")
    ax.plot(frames, recursive, marker="s", color=COLORS["cache"], label="Recursive reuse")
    ax.fill_between(frames, recursive, oracle, color=COLORS["cache"], alpha=0.12)
    ax.set_title("(a) Chain drift")
    ax.set_xlabel("P frame")
    ax.set_ylabel("Cosine to Full ViT")
    ax.set_xticks(frames)
    ax.set_ylim(0.82, 0.97)
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    ax = axes[1]
    ax.plot(frames, ours_dynamic, marker="o", color=COLORS["refresh"], label="Ours")
    ax.plot(frames, codec_dynamic, marker="^", color=COLORS["dynamic"], label="CodecSight")
    ax.set_title("(b) Dynamic-token fidelity")
    ax.set_xlabel("P frame")
    ax.set_ylabel("Cosine to Full ViT")
    ax.set_xticks(frames)
    ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=False, loc="center right", fontsize=7.5)

    ax = axes[2]
    ax.plot(patches_count, bound, marker="o", linestyle="--", color="#777777", label="MAC upper bound")
    ax.plot(patches_count, actual, marker="s", color=COLORS["refresh"], label="Measured")
    for x, y in zip(patches_count, actual):
        ax.annotate(f"{y:.2f}×", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_title("(c) ViT speedup scaling")
    ax.set_xlabel("Number of patches")
    ax.set_ylabel("Speedup")
    ax.set_xticks(patches_count)
    ax.set_ylim(0.8, 6.8)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    for ax in axes:
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"result_summary.{suffix}", dpi=300)
    plt.close(fig)


def main():
    setup_style()
    output_dir = ROOT / "figures"
    plot_method(output_dir)
    plot_results(output_dir)
    print(output_dir.resolve())


if __name__ == "__main__":
    main()
