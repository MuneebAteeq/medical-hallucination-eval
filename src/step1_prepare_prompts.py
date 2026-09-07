from __future__ import annotations

import argparse
import json
from pathlib import Path

from mimic_case_builder import (
    DEFAULT_MAX_CASES,
    DEFAULT_PREPARED_OUTPUT,
    build_mimic_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare diagnosis prompts from real MIMIC-IV admissions and "
            "MIMIC-IV discharge/radiology notes."
        )
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=DEFAULT_MAX_CASES,
        help="Number of admissions to prepare. Default: 10.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PREPARED_OUTPUT,
        help="Path to the prepared-prompts JSONL output.",
    )
    return parser.parse_args()


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    cases = build_mimic_cases(max_cases=args.max_cases)
    append_jsonl(args.output, cases)

    print(f"Prepared {len(cases)} MIMIC-IV prompts.")
    print(f"Saved to: {args.output}")
    print("Change the case count later with --max-cases N")


if __name__ == "__main__":
    main()
