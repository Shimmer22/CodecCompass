"""Plot storage/quality tradeoffs for mixed-precision KV residual policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
LABELS = {
    "int8_dense": "INT8 all",
    "int4_dense": "INT4 all",
    "int2_dense": "INT2 all",
    "vit_int8_high33_int2_low": "ViT: INT8/INT2",
    "oracle_int8_high33_int2_low": "Oracle: INT8/INT2",
    "motion_int8_high33_int2_low": "MV: INT8/INT2",
    "vit_int4_high50_int2_low": "ViT: INT4/INT2",
    "vit_int4_high75_reuse_low": "ViT: INT4/reuse",
    "vit_int8_high50_reuse_low": "ViT: INT8/reuse",
}
SHORT_LABELS = {
    "int8_dense": "I8",
    "int4_dense": "I4",
    "int2_dense": "I2",
    "vit_int8_high33_int2_low": "V8/2",
    "oracle_int8_high33_int2_low": "O8/2",
    "motion_int8_high33_int2_low": "M8/2",
    "vit_int4_high50_int2_low": "V4/2",
    "vit_int4_high75_reuse_low": "V4/R",
    "vit_int8_high50_reuse_low": "V8/R",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "outputs/memory_policy_probe.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    return parser.parse_args()


def setup_style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 220})


def save(fig, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(rows: list[dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), constrained_layout=True)
    selectors = {"none": ("o", "C0"), "vit": ("s", "C1"), "oracle": ("^", "C2"), "motion": ("D", "C3")}
    l2_offsets = {
        "int4_dense": (6, 5),
        "vit_int8_high33_int2_low": (6, 18),
        "oracle_int8_high33_int2_low": (6, 5),
        "motion_int8_high33_int2_low": (6, 5),
        "vit_int8_high50_reuse_low": (6, -18),
    }
    kl_offsets = {
        "int4_dense": (6, -14),
        "vit_int8_high33_int2_low": (6, -16),
        "oracle_int8_high33_int2_low": (6, 5),
        "motion_int8_high33_int2_low": (6, 7),
        "vit_int8_high50_reuse_low": (6, 6),
    }
    for row in rows:
        marker, color = selectors[row["selector"]]
        label = SHORT_LABELS[row["name"]]
        axes[0].scatter(row["compression_ratio"], row["mean_relative_l2"], marker=marker, color=color, s=46)
        axes[0].annotate(label, (row["compression_ratio"], row["mean_relative_l2"]), xytext=l2_offsets.get(row["name"], (4, 4)), textcoords="offset points", fontsize=7.5)
        axes[1].scatter(row["compression_ratio"], max(row["mean_continuation_kl"], 1e-9), marker=marker, color=color, s=46)
        axes[1].annotate(label, (row["compression_ratio"], max(row["mean_continuation_kl"], 1e-9)), xytext=kl_offsets.get(row["name"], (4, 4)), textcoords="offset points", fontsize=7.5)
    axes[0].set(xlabel="Compression ratio (×)", ylabel="Mean relative L2", title="KV reconstruction")
    axes[1].set(xlabel="Compression ratio (×)", ylabel="Mean one-step KL", title="Language-model readout")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle("Mixed-precision visual-KV residual policies")
    save(fig, output_dir, "memory_policy_tradeoff")


def plot_selector(rows: list[dict], output_dir: Path) -> None:
    selected = [row for row in rows if row["name"] in ("vit_int8_high33_int2_low", "oracle_int8_high33_int2_low", "motion_int8_high33_int2_low", "int4_dense")]
    labels = [LABELS[row["name"]] for row in selected]
    x = np.arange(len(selected))
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), constrained_layout=True)
    colors = [{"none": "C0", "vit": "C1", "oracle": "C2", "motion": "C3"}[row["selector"]] for row in selected]
    axes[0].bar(x, [row["mean_relative_l2"] for row in selected], color=colors)
    axes[1].bar(x, [row["mean_continuation_kl"] for row in selected], color=colors)
    axes[1].set_yscale("log")
    for ax, ylabel in zip(axes, ("Mean relative L2", "Mean one-step KL")):
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle("Selector A/B near a four-bit average payload")
    save(fig, output_dir, "memory_policy_selector_ab")


def main() -> None:
    args = parse_args()
    setup_style()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    plot_tradeoff(data["summary"], args.output_dir)
    plot_selector(data["summary"], args.output_dir)
    print(f"Wrote memory-policy figures to {args.output_dir}")


if __name__ == "__main__":
    main()
