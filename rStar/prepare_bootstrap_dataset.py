#!/usr/bin/env python3
"""Convert cached Numia prompt data into rStar bootstrap JSON format.

The script mirrors the in-repo eval data schema that `main.py` expects:
`[{"index": int, "question": str, "answer": str}, ...]`.

Usage example:
    python prepare_bootstrap_dataset.py \
        --input /scratch/euijin1/hf/datasets/numia_prompt_dpo1/data \
        --output /scratch/euijin1/hf/datasets/numia_prompt_dpo1_bootstrap.json

Run inside the `rstar2` conda environment so the `datasets` library is
available. The input can be a directory with parquet shards or a single file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import os
from pathlib import Path


def default_output_path() -> Path:
    scratch_root = Path(os.environ.get("SCRATCH", ""))
    if not scratch_root:
        scratch_root = Path("/scratch/euijin1")
    return scratch_root / "hf" / "datasets" / "numia_prompt_dpo1_bootstrap.json"


def parse_args() -> argparse.Namespace:
    default_output = default_output_path()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Directory or parquet file containing Numia prompt data",
    )
    parser.add_argument(
        "--output",
        default=str(default_output),
        help=f"Destination JSON file (defaults to {default_output})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output file",
    )
    return parser.parse_args()


def resolve_parquet_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix != ".parquet":
            raise ValueError(f"Expected a parquet file, got {path}")
        return [path]
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise ValueError(f"No parquet files found under {path}")
        return files
    raise ValueError(f"Input path not found: {path}")


def load_examples(parquet_files: list[Path]):
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - import guard
        raise SystemExit(
            "Hugging Face 'datasets' package is required. Activate the rstar2 "
            "environment or `pip install datasets`."
        ) from exc

    data_files = {"train": [str(p) for p in parquet_files]}
    ds = load_dataset("parquet", data_files=data_files, split="train")
    ds = ds.filter(lambda ex: bool(ex.get("problem", "").strip()) and bool(ex.get("gt", "").strip()))
    return ds


def normalise_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip())
    return collapsed


def convert(ds) -> list[dict]:
    records = []
    for idx, example in enumerate(ds):
        question = normalise_text(example["problem"])
        answer = normalise_text(example["gt"])
        records.append({"index": idx, "question": question, "answer": answer})
    return records


def write_output(records: list[dict], output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {output_path}. Pass --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    try:
        parquet_files = resolve_parquet_files(input_path)
    except ValueError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    ds = load_examples(parquet_files)
    records = convert(ds)

    try:
        write_output(records, output_path, args.overwrite)
    except FileExistsError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    print(f"[INFO] Wrote {len(records)} items to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
