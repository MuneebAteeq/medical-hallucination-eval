from __future__ import annotations

import argparse
import json
from pathlib import Path

from mimic_case_builder import (
    DEFAULT_MAX_CASES,
    DEFAULT_PREPARED_OUTPUT,
    DEFAULT_SELECTION_SEED,
    DEFAULT_WINDOW_HOURS,
    audit_visible_input,
    build_mimic_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare diagnosis prompts from real MIMIC-IV admissions and "
            "MIMIC-IV discharge/radiology notes. Picks one admission per "
            "patient, reproducibly, and refuses to save a case whose prompt "
            "contains outcome information."
        )
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=DEFAULT_MAX_CASES,
        help=f"Number of patients (one admission each). Default: {DEFAULT_MAX_CASES}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SELECTION_SEED,
        help=(
            "Sampling seed. The same seed always selects the same admissions; "
            f"report it in the paper. Default: {DEFAULT_SELECTION_SEED}."
        ),
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=DEFAULT_WINDOW_HOURS,
        help=(
            "The model sees the structured record (labs, medications, imaging, "
            "transfers...) from the first N hours after arrival. "
            f"Default: {DEFAULT_WINDOW_HOURS}."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PREPARED_OUTPUT,
        help="Path to the prepared-prompts JSONL output.",
    )
    return parser.parse_args()


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    cases = build_mimic_cases(
        max_cases=args.max_cases,
        seed=args.seed,
        window_hours=args.window_hours,
    )

    leaking = {}
    review_count = 0
    for case in cases:
        audit = audit_visible_input(case)
        if audit["blocking"]:
            leaking[case["case_id"]] = audit["blocking"]
        review_count += len(audit["review"])
        case["source_metadata"]["leakage_audit"] = audit

    if leaking:
        for case_id, findings in leaking.items():
            print(f"LEAK in {case_id}: {'; '.join(findings)}")
        raise SystemExit(
            f"{len(leaking)} case(s) would show outcome information to the "
            "model. Nothing was written."
        )

    write_jsonl(args.output, cases)

    patients = {case["visible_input"]["subject_id"] for case in cases}
    print(
        f"Prepared {len(cases)} MIMIC-IV prompts from {len(patients)} patients "
        f"(seed {args.seed}, first {args.window_hours} hours of each stay)."
    )
    print("Leakage audit: 0 outcome fields in any prompt.")
    if review_count:
        print(
            f"{review_count} phrase(s) worth a human look are listed under "
            "source_metadata.leakage_audit.review in the output."
        )
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
