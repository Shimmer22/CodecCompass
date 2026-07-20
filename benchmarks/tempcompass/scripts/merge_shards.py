"""Merge completed main-run shards and recompute one canonical summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
sys.path.insert(0, str(HERE))

from run_benchmark import summarize  # noqa: E402


def main() -> None:
    shard_dir = BENCHMARK / "outputs" / "main_shards"
    shards = sorted(shard_dir.glob("*.json"))
    if not shards:
        raise FileNotFoundError(f"No shards under {shard_dir}")
    records = []
    equivalence = []
    configurations = []
    for path in shards:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise RuntimeError(f"Incomplete shard: {path}")
        records.extend(payload["records"])
        equivalence.append(payload["equivalence_gate"])
        configurations.append(payload["configuration"])
    ids = [record["sample_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate sample ids across shards")
    manifest = json.loads((BENCHMARK / "manifests" / "main_120.json").read_text(encoding="utf-8"))
    expected = {sample["sample_id"] for sample in manifest["samples"]}
    actual = set(ids)
    payload = {
        "status": "complete" if actual == expected else "partial",
        "expected_samples": len(expected),
        "completed_samples": len(actual),
        "missing_sample_ids": sorted(expected - actual),
        "configurations": configurations,
        "equivalence_gates": equivalence,
        "records": sorted(records, key=lambda item: item["sample_id"]),
        "summary": summarize(records),
    }
    destination = BENCHMARK / "outputs" / "main_120.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(destination), "status": payload["status"], "summary": payload["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
