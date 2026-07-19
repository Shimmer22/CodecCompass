"""Create static PNG/PDF figures for the token-to-KV correlation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "outputs/token_kv_correlation.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--representative", default="10_benchpress_f10_ipppp:4")
    return parser.parse_args()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 220,
        }
    )


def save(fig, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_layer_correlation(data: dict, output_dir: Path) -> None:
    layers = data["summary"]["layers"]
    x = np.array([item["layer"] for item in layers])
    visual = np.array([item["visual_to_kv"]["spearman_transition_mean"] for item in layers])
    visual_std = np.array([item["visual_to_kv"]["spearman_transition_std"] for item in layers])
    motion = np.array([item["motion_to_kv"]["spearman_transition_mean"] for item in layers])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(x, visual, marker="o", markersize=3, linewidth=1.6, label="Full ViT token change → KV change")
    ax.fill_between(x, visual - visual_std, visual + visual_std, alpha=0.16)
    ax.plot(x, motion, marker="s", markersize=2.8, linewidth=1.2, label="Codec motion → KV change")
    ax.axhline(0, color="0.45", linewidth=0.8)
    ax.set(xlabel="LLM layer", ylabel="Mean per-transition Spearman ρ", title="Which signal predicts per-token visual KV change?")
    ax.set_xticks(np.arange(0, len(x), 4))
    ax.legend(frameon=False, ncol=2, loc="best")
    ax.grid(axis="y", alpha=0.18)
    save(fig, output_dir, "layer_correlation")


def choose_record(data: dict, requested: str) -> dict:
    clip, frame = requested.rsplit(":", 1)
    for item in data["records"]:
        if item["clip"] == clip and item["frame_index"] == int(frame):
            return item
    return data["records"][-1]


def plot_token_maps(data: dict, output_dir: Path, requested: str) -> None:
    record = choose_record(data, requested)
    h, w = record["grid_hw"]
    layers = len(record["kv_change"])
    shown_layers = [0, layers // 2, layers - 1]
    arrays = [np.asarray(record["motion_score"]).reshape(h, w), np.asarray(record["visual_change"]).reshape(h, w)]
    titles = ["Codec motion (pixels)", "Full ViT token Δ"]
    arrays.extend(np.asarray(record["kv_change"])[layer].reshape(h, w) for layer in shown_layers)
    titles.extend(f"KV Δ, layer {layer}" for layer in shown_layers)
    fig, axes = plt.subplots(1, 5, figsize=(12.0, 2.55), constrained_layout=True)
    for index, (ax, array, title) in enumerate(zip(axes, arrays, titles)):
        cmap = "magma" if index == 0 else "viridis"
        image = ax.imshow(array, cmap=cmap, aspect="equal")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"{record['clip']}, P-frame {record['frame_index']}: same spatial token grid", y=1.05)
    save(fig, output_dir, "token_change_maps")


def plot_dynamic_static(data: dict, output_dir: Path) -> None:
    threshold = str(data["main_threshold_px"])
    records = data["records"]
    layers = len(records[0]["kv_change"])
    shown_layers = [0, layers // 2, layers - 1]
    visual_dynamic, visual_static = [], []
    for item in records:
        mask = np.asarray(item["dynamic_masks"][threshold], dtype=bool)
        values = np.asarray(item["visual_change"])
        visual_dynamic.extend(values[mask])
        visual_static.extend(values[~mask])
    kv_groups = []
    kv_labels = []
    for layer in shown_layers:
        static_values, dynamic_values = [], []
        for item in records:
            mask = np.asarray(item["dynamic_masks"][threshold], dtype=bool)
            values = np.asarray(item["kv_change"])[layer]
            static_values.extend(values[~mask])
            dynamic_values.extend(values[mask])
        kv_groups.extend((static_values, dynamic_values))
        kv_labels.extend((f"L{layer}\nstatic", f"L{layer}\ndynamic"))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55), constrained_layout=True)
    for ax, groups, labels, title in (
        (axes[0], [visual_static, visual_dynamic], ["Static", "Dynamic"], "Full ViT token Δ"),
        (axes[1], kv_groups, kv_labels, "LLM visual KV Δ"),
    ):
        parts = ax.violinplot(groups, showmedians=True, showextrema=False)
        for index, body in enumerate(parts["bodies"]):
            body.set_alpha(0.58)
            body.set_facecolor("C1" if index % 2 else "C0")
        parts["cmedians"].set_color("0.15")
        parts["cmedians"].set_linewidth(1.1)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Relative temporal change")
    axes[1].set_ylabel("Relative temporal change")
    fig.suptitle(f"Codec dynamic/static groups at {threshold} px")
    save(fig, output_dir, "dynamic_static_distributions")


def plot_topk(data: dict, output_dir: Path) -> None:
    layers = data["summary"]["layers"]
    fractions = data["topk_fractions"]
    fig, axes = plt.subplots(1, len(fractions), figsize=(7.6, 3.1), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, fraction in zip(axes, fractions):
        key = str(fraction)
        x = np.arange(len(layers))
        visual = [item["topk"][key]["visual_overlap_mean"] for item in layers]
        motion = [item["topk"][key]["motion_overlap_mean"] for item in layers]
        ax.plot(x, visual, label="ViT Δ", linewidth=1.6)
        ax.plot(x, motion, label="Codec motion", linewidth=1.2)
        ax.axhline(fraction, color="0.4", linestyle="--", linewidth=0.9, label="Random")
        ax.set(title=f"Top {int(fraction * 100)}%", xlabel="LLM layer", ylim=(0, 1))
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("KV-important token overlap")
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle("Can an upstream signal identify the largest KV changes?", y=1.08)
    save(fig, output_dir, "topk_overlap")


def main() -> None:
    args = parse_args()
    setup_style()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    plot_layer_correlation(data, args.output_dir)
    plot_token_maps(data, args.output_dir, args.representative)
    plot_dynamic_static(data, args.output_dir)
    plot_topk(data, args.output_dir)
    print(f"Wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
