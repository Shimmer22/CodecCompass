"""Plot speed, distribution, and memory for the combined end-to-end A/B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "outputs/combined_end_to_end.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    return parser.parse_args()


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 220})


def save(fig, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_summary(data, output_dir):
    records = data["records"]
    summary = data["summary"]
    baseline_parts = [summary["mean_full_vit_ms"], summary["mean_baseline_prefill_ms"], np.mean([x["timing_ms"]["baseline_decode"] for x in records])]
    combined_parts = [summary["mean_reuse_vit_ms"], summary["mean_combined_prefill_ms"], summary["mean_kv_encode_ms"], np.mean([x["timing_ms"]["combined_decode"] for x in records])]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), constrained_layout=True)
    bottom = 0
    for value, label, color in zip(baseline_parts, ("ViT", "LLM prefill", "Decode"), ("C0", "C1", "C3")):
        axes[0].bar(0, value, bottom=bottom, label=label, color=color)
        bottom += value
    bottom = 0
    for value, label, color in zip(combined_parts, ("ViT", "LLM prefill", "KV encode", "Decode"), ("C0", "C1", "C2", "C3")):
        axes[0].bar(1, value, bottom=bottom, label=label, color=color)
        bottom += value
    axes[0].set_xticks([0, 1], ["Full + BF16", "Combined"])
    axes[0].set_ylabel("Mean latency per P-frame (ms)")
    axes[0].set_title(f"Model-pipeline latency ({summary['model_pipeline_speedup']:.3f}×)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), frameon=False, fontsize=7)

    x = np.arange(len(records))
    axes[1].plot(x, [r["first_token"]["vit_only_vs_full"]["kl"] for r in records], marker="o", markersize=3, label="First token: ViT only")
    axes[1].plot(x, [r["second_token"]["combined_vs_full"]["kl"] for r in records], marker="s", markersize=3, label="Second token: combined")
    axes[1].plot(x, [r["second_token"]["memory_incremental"]["kl"] for r in records], marker="^", markersize=3, label="Memory incremental")
    axes[1].set_yscale("log")
    axes[1].set(xlabel="P-frame sample", ylabel="Full → candidate KL", title="Output-distribution drift")
    axes[1].legend(frameon=False, fontsize=7)

    dense_mib = summary["dense_visual_kv_bytes"] / 2**20
    combined_mib = summary["combined_visual_kv_bytes"] / 2**20
    axes[2].bar([0, 1], [dense_mib, combined_mib], color=["C0", "C2"])
    axes[2].set_xticks([0, 1], ["Full BF16", "Combined"])
    axes[2].set_ylabel("Persistent visual KV (MiB)")
    axes[2].set_title(f"Four GOPs: {summary['visual_kv_compression_ratio']:.2f}×")
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
    save(fig, output_dir, "combined_end_to_end_summary")


def main():
    args = parse_args()
    setup_style()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    plot_summary(data, args.output_dir)
    print(f"Wrote combined end-to-end figures to {args.output_dir}")


if __name__ == "__main__":
    main()
