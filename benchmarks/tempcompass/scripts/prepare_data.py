"""Create deterministic TempCompass smoke/main manifests and fetch their videos."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
MANIFESTS = ROOT / "manifests"
REPO_ID = "lccshunli/TempCompass"
ANNOTATION = "eval_tempcompass.json"
ANSWER_RE = re.compile(r"<answer>([A-D])</answer>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--main-size", type=int, default=120)
    parser.add_argument("--smoke-size", type=int, default=8)
    parser.add_argument("--skip-videos", action="store_true")
    return parser.parse_args()


def fetch(filename: str) -> Path:
    return Path(
        hf_hub_download(
            REPO_ID,
            filename,
            repo_type="dataset",
            local_dir=DATA,
        )
    )


def normalize(record: dict) -> dict:
    match = ANSWER_RE.fullmatch(record["solution"].strip())
    if match is None:
        raise ValueError(f"Unrecognized answer encoding: {record['solution']!r}")
    return {
        "sample_id": f"{record['video_id']}:{record['problem_id']}",
        "video_id": record["video_id"],
        "video_file": f"videos/{record['video_id']}.mp4",
        "problem_id": int(record["problem_id"]),
        "dimension": record["dim"],
        "question": record["problem"],
        "options": record["options"],
        "answer": match.group(1),
        "option_count": len(record["options"]),
    }


def stratified_unique(records: list[dict], size: int, seed: int) -> list[dict]:
    """Round-robin dimensions while using at most one question per video."""

    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["dimension"]].append(record)
    for rows in groups.values():
        rng.shuffle(rows)

    dimensions = sorted(groups)
    selected: list[dict] = []
    used_videos: set[str] = set()
    cursors = {dimension: 0 for dimension in dimensions}
    while len(selected) < size:
        made_progress = False
        for dimension in dimensions:
            rows = groups[dimension]
            while cursors[dimension] < len(rows):
                candidate = rows[cursors[dimension]]
                cursors[dimension] += 1
                if candidate["video_id"] in used_videos:
                    continue
                selected.append(candidate)
                used_videos.add(candidate["video_id"])
                made_progress = True
                break
            if len(selected) == size:
                break
        if not made_progress:
            raise RuntimeError(f"Could select only {len(selected)} unique videos for requested size {size}")
    return selected


def write_manifest(name: str, records: list[dict], seed: int) -> Path:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "TempCompass",
        "source": REPO_ID,
        "seed": seed,
        "sampling": "dimension round-robin; at most one question per video",
        "frames": 8,
        "samples": records,
        "summary": {
            "questions": len(records),
            "videos": len({record["video_id"] for record in records}),
            "by_dimension": dict(Counter(record["dimension"] for record in records)),
            "by_option_count": dict(Counter(str(record["option_count"]) for record in records)),
            "by_answer": dict(Counter(record["answer"] for record in records)),
        },
    }
    destination = MANIFESTS / name
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def main() -> None:
    args = parse_args()
    annotation_path = fetch(ANNOTATION)
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    records = [normalize(record) for record in raw if record.get("data_type") == "video"]
    main_records = stratified_unique(records, args.main_size, args.seed)
    smoke_records = stratified_unique(main_records, args.smoke_size, args.seed + 1)
    main_path = write_manifest("main_120.json", main_records, args.seed)
    smoke_path = write_manifest("smoke_8.json", smoke_records, args.seed + 1)

    if not args.skip_videos:
        for index, video_id in enumerate(sorted({record["video_id"] for record in main_records}), 1):
            print(f"[{index:03d}/{len(main_records):03d}] {video_id}", flush=True)
            fetch(f"videos/{video_id}.mp4")

    print(json.dumps({"main": str(main_path), "smoke": str(smoke_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
