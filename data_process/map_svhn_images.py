#!/usr/bin/env python3

import argparse
import csv
import shutil
from pathlib import Path


SCENARIOS = [
    "number_4",
    "number_6",
    "number_8",
    "number_9",
    "number_13",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild the SVHN portion of number_* images from data/CrossCult-KIBench/image_match_list/*.csv."
    )
    parser.add_argument(
        "--raw-data-root",
        default="data/raw_data",
        help="Root directory containing downloaded raw datasets.",
    )
    parser.add_argument(
        "--match-dir",
        default="data/CrossCult-KIBench/image_match_list",
        help="Directory containing per-scenario mapping CSV files.",
    )
    parser.add_argument(
        "--output-root",
        default="data/CrossCult-KIBench",
        help="Root of the released benchmark data; CSV data/images paths are written under images/ here.",
    )
    return parser.parse_args()


def resolve_source_path(raw_data_root: Path, source_path: str) -> Path:
    return raw_data_root / Path(source_path)


def resolve_output_path(output_root: Path, processed_path: str) -> Path:
    processed = Path(processed_path)
    if processed.parts[:2] == ("data", "images"):
        return output_root / "images" / Path(*processed.parts[2:])
    return output_root / processed


def main() -> int:
    args = parse_args()
    raw_data_root = Path(args.raw_data_root)
    match_dir = Path(args.match_dir)
    output_root = Path(args.output_root)

    total = 0
    for scenario in SCENARIOS:
        csv_path = match_dir / f"{scenario}.csv"
        copied = 0

        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["source_dataset"] != "SVHN":
                    continue

                src = resolve_source_path(raw_data_root, row["source_path"])
                dst = resolve_output_path(output_root, row["processed_path"])
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
                total += 1

        print(f"{scenario}: copied {copied} SVHN files")

    print(f"total_svhn_copied={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
