"""Compare the full CodecCompass pipeline at 216 and 1728 spatial patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CLIP = "01_applyeyemakeup_f10_ipppp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=HERE / "outputs/combined_end_to_end.json")
    parser.add_argument("--large", type=Path, default=HERE / "outputs/large_image/combined_1728.json")
    parser.add_argument("--scaling", type=Path, default=ROOT / "outputs/optimized_reuse_scaling.json")
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures/large_image")
    return parser.parse_args()


def mean(records: list[dict], path: tuple[str, ...]) -> float:
    values = []
    for record in records:
        item = record
        for key in path:
            item = item[key]
        values.append(float(item))
    return float(np.mean(values))


def summarize_run(data: dict, clip: str, patches: int) -> dict:
    records = [record for record in data["records"] if record["clip"] == clip]
    gop = next(item for item in data["gops"] if item["clip"] == clip)
    baseline_total = sum(float(item["timing_ms"]["baseline_total"]) for item in records)
    combined_total = sum(float(item["timing_ms"]["combined_total"]) for item in records)
    full_vit = mean(records, ("timing_ms", "full_vit"))
    reuse_vit = mean(records, ("timing_ms", "reuse_vit"))
    summary = {
        "patches": patches,
        "llm_visual_tokens": int(gop.get("llm_visual_tokens_per_frame", patches // 4)),
        "p_frames": len(records),
        "dynamic_ratio": mean(records, ("dynamic_ratio",)),
        "full_vit_ms": full_vit,
        "reuse_vit_ms": reuse_vit,
        "vit_speedup": full_vit / reuse_vit,
        "baseline_pipeline_ms": baseline_total / len(records),
        "combined_pipeline_ms": combined_total / len(records),
        "pipeline_speedup": baseline_total / combined_total,
        "combined_mean_kl": mean(records, ("second_token", "combined_vs_full", "kl")),
        "memory_incremental_mean_kl": mean(records, ("second_token", "memory_incremental", "kl")),
        "dense_visual_kv_mib": float(gop["dense_visual_kv_bytes"]) / 2**20,
        "combined_visual_kv_mib": float(gop["combined_visual_kv_bytes"]) / 2**20,
        "kv_compression_ratio": float(gop["compression_ratio"]),
        "vit_runtime_cache_mib": float(gop["vit_reuse_runtime_cache_bytes"]) / 2**20,
    }
    if records and "vit_mac_upper_bound" in records[0]:
        summary["mean_vit_mac_upper_bound"] = mean(records, ("vit_mac_upper_bound",))
    return summary


def main() -> None:
    args = parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    large = json.loads(args.large.read_text(encoding="utf-8"))
    scaling = json.loads(args.scaling.read_text(encoding="utf-8"))
    low = summarize_run(baseline, args.clip, 216)
    high = summarize_run(large, args.clip, 1728)
    controlled = next(item for item in scaling["records"] if int(item["patches"]) == 1728)
    result = {
        "clip": args.clip,
        "comparison": [low, high],
        "controlled_1728_patch_probe": {
            "measured_speedup": float(controlled["measured_speedup"]),
            "mac_upper_bound": float(controlled["bound"]["compute_upper_bound_speedup"]),
            "dynamic_ratio": float(controlled["keep_ratio"]),
        },
        "note": "216 and 1728 end-to-end points use the same I+4P clip; the older controlled point repeats temporal inputs and is shown only as an operator cross-check.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "large_image_system_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    labels = ["216 patches", "1728 patches"]
    x = np.arange(2)
    width = 0.34

    ax = axes[0, 0]
    ax.bar(x - width / 2, [low["full_vit_ms"], high["full_vit_ms"]], width, label="Full ViT", color="#6b7280")
    ax.bar(x + width / 2, [low["reuse_vit_ms"], high["reuse_vit_ms"]], width, label="Reuse ViT", color="#059669")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Latency (ms / P-frame)")
    ax.set_title("(a) ViT latency")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    speed_labels = ["Controlled\nViT", "Spatial\nViT", "Full\npipeline"]
    speedups = [float(controlled["measured_speedup"]), high["vit_speedup"], high["pipeline_speedup"]]
    bounds = [float(controlled["bound"]["compute_upper_bound_speedup"]), high["mean_vit_mac_upper_bound"], np.nan]
    bars = ax.bar(speed_labels, speedups, color=["#10b981", "#059669", "#2563eb"])
    ax.scatter([0, 1], bounds[:2], marker="o", color="#4b5563", label="MAC upper bound", zorder=3)
    for index, (bar, value) in enumerate(zip(bars, speedups)):
        label = f"{value:.3f}×" if index == 2 else f"{value:.2f}×"
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15, label, ha="center", fontsize=9)
    ax.set_ylabel("Speedup")
    ax.set_title("(b) 1728-patch speedup")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.bar(x - width / 2, [low["dense_visual_kv_mib"], high["dense_visual_kv_mib"]], width, label="Dense BF16", color="#6b7280")
    ax.bar(x + width / 2, [low["combined_visual_kv_mib"], high["combined_visual_kv_mib"]], width, label="Memory Reduce", color="#7c3aed")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Persistent visual KV (MiB / GOP)")
    ax.set_title("(c) Persistent KV capacity")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    ax.bar(x - width / 2, [low["combined_mean_kl"], high["combined_mean_kl"]], width, label="Combined vs Full", color="#d97706")
    ax.bar(x + width / 2, [low["memory_incremental_mean_kl"], high["memory_incremental_mean_kl"]], width, label="Memory incremental", color="#7c3aed")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean second-token KL (log scale)")
    ax.set_title("(d) Output-distribution error")
    ax.legend(frameon=False)

    fig.suptitle("CodecCompass on a real 8× larger spatial token grid", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.output_dir / "large_image_system_summary.png", dpi=180, bbox_inches="tight")
    fig.savefig(args.output_dir / "large_image_system_summary.pdf", bbox_inches="tight")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
