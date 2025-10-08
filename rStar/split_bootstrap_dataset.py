#!/usr/bin/env python3
"""Split an rStar bootstrap dataset JSON into smaller shards.

Example:
    python split_bootstrap_dataset.py \
        --input /scratch/euijin1/hf/datasets/numia_prompt_dpo1_bootstrap.json \
        --chunk-size 900 \
        --output-dir /scratch/euijin1/hf/datasets/numia_prompt_dpo1_bootstrap_splits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to the source JSON file")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=900,
        help="Number of prompts per shard (default: 900)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write the shards into",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional basename prefix for shards (defaults to input filename)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written without creating files",
    )
    return parser.parse_args()


def load_records(path: Path) -> Tuple[List[dict], str | None]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    wrap_key = None
    if isinstance(payload, dict):
        if "example" in payload:
            wrap_key = "example"
            payload = payload[wrap_key]
        else:
            raise ValueError("Unsupported dict schema; expected an 'example' key")
    if not isinstance(payload, list):
        raise TypeError("Dataset must be a list of records")
    return payload, wrap_key


def chunk(iterable: Sequence[dict], size: int) -> Iterable[Sequence[dict]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    for start in range(0, len(iterable), size):
        yield iterable[start : start + size]


def write_shard(
    records: Sequence[dict],
    destination: Path,
    base_name: str,
    index: int,
    total: int,
    wrap_key: str | None,
    dry_run: bool,
) -> Path:
    shard_name = f"{base_name}_part{index:03d}.json"
    target = destination / shard_name
    if dry_run:
        print(f"[DRY] {target} <- {len(records)} records")
        return target
    destination.mkdir(parents=True, exist_ok=True)
    payload: dict | list = list(records)
    if wrap_key:
        payload = {wrap_key: payload}
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[INFO] Wrote {len(records)} records to {target}")
    return target


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    records, wrap_key = load_records(input_path)
    base_name = args.prefix if args.prefix else input_path.stem

    shards = list(chunk(records, args.chunk_size))
    total = len(shards)
    if total == 0:
        print("[WARN] No records found; nothing to split")
        return 0

    for index, shard_records in enumerate(shards):
        write_shard(shard_records, output_dir, base_name, index, total, wrap_key, args.dry_run)

    if not args.dry_run:
        manifest = {
            "source": str(input_path),
            "chunk_size": args.chunk_size,
            "num_shards": total,
            "shards": [
                {
                    "file": f"{base_name}_part{idx:03d}.json",
                    "num_records": len(shard),
                }
                for idx, shard in enumerate(shards)
            ],
        }
        manifest_path = output_dir / f"{base_name}_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        print(f"[INFO] Wrote manifest to {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
