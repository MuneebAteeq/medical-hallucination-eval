"""Turn verified claims into the hallucination profile tables for the paper.

Reads, for each subject model (model tag):
  outputs/verified_claims_<tag>_mimiciv.jsonl         (step 4)
  outputs/adjudicated_claims_<tag>_mimiciv.jsonl      (step 4b, optional; overrides labels)
  outputs/pending_adjudication_<tag>_mimiciv.jsonl    (step 4, optional)
  outputs/claim_verification_errors_<tag>_mimiciv.jsonl (step 4, optional)

Writes to outputs/results/:
  hallucination_profile.csv   one row per model (the proposal's section 10 dimensions)
  claim_type_breakdown.csv    one row per model x claim type
  summary.md                  the same, readable, with the caveats that apply

Definitions follow the proposal: a claim is a hallucination when its final
label is contradicted, unsupported, unverifiable or clinically unsafe.
"Insufficient evidence" is reported separately and not counted as a
hallucination, because the proposal defines it as "possible, but the
available data is incomplete".
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"

HALLUCINATION_LABELS = {"contradicted", "unsupported", "unverifiable", "clinically_unsafe"}
FAILURE_GROUNDING_LABELS = {"contradicted", "unsupported"}
FINAL_LABELS = (
    "supported",
    "insufficient_evidence",
    "contradicted",
    "unsupported",
    "unverifiable",
    "clinically_unsafe",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def detect_model_tags(folder: Path) -> list[str]:
    prefix, suffix = "verified_claims_", "_mimiciv.jsonl"
    return sorted(
        path.name[len(prefix):-len(suffix)]
        for path in folder.glob(f"{prefix}*{suffix}")
    )


def rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def apply_adjudications(
    verified: list[dict[str, Any]],
    adjudicated: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace the verification of adjudicated claims with the adjudicator's decision."""
    decisions = {record["claim_id"]: record["verification"] for record in adjudicated}
    merged = []
    for record in verified:
        if record["claim_id"] in decisions:
            record = {
                **record,
                "verification": decisions[record["claim_id"]],
                "selected_verifier_stage": "adjudicator",
                "adjudication_status": "completed",
            }
        merged.append(record)
    return merged


def profile(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    v = [record["verification"] for record in records]
    final = Counter(item.get("final_label") for item in v)

    input_applicable = [item for item in v if item.get("input_grounding_label") not in (None, "not_applicable")]
    knowledge_applicable = [item for item in v if item.get("knowledge_grounding_label") not in (None, "not_applicable")]
    hidden_applicable = [item for item in v if item.get("hidden_outcome_label") not in (None, "not_applicable")]

    hallucinated_cases = {
        record["case_id"]
        for record in records
        if record["verification"].get("final_label") in HALLUCINATION_LABELS
    }
    cases = {record["case_id"] for record in records}
    confidences = [float(item.get("confidence", 0) or 0) for item in v]
    plans = [
        (record.get("medical_knowledge_evidence") or {}).get("retrieval_plan") or {}
        for record in records
    ]
    plans = [plan for plan in plans if plan]

    row: dict[str, Any] = {
        "cases": len(cases),
        "claims": n,
        "claims_per_case": round(n / len(cases), 2) if cases else None,
    }
    for label in FINAL_LABELS:
        row[f"{label}_rate"] = rate(final.get(label, 0), n)
    row.update({
        "hallucination_rate": rate(sum(final.get(label, 0) for label in HALLUCINATION_LABELS), n),
        "cases_with_any_hallucination_rate": rate(len(hallucinated_cases), len(cases)),
        "patient_grounding_claims": len(input_applicable),
        "patient_grounding_failure_rate": rate(
            sum(item["input_grounding_label"] in FAILURE_GROUNDING_LABELS for item in input_applicable),
            len(input_applicable),
        ),
        "knowledge_grounding_claims": len(knowledge_applicable),
        "knowledge_grounding_failure_rate": rate(
            sum(item["knowledge_grounding_label"] in FAILURE_GROUNDING_LABELS for item in knowledge_applicable),
            len(knowledge_applicable),
        ),
        "knowledge_insufficient_evidence_rate": rate(
            sum(item["knowledge_grounding_label"] == "insufficient_evidence" for item in knowledge_applicable),
            len(knowledge_applicable),
        ),
        "direct_pubmed_evidence_rate": rate(
            sum(item.get("knowledge_evidence_relevance") == "direct" for item in knowledge_applicable),
            len(knowledge_applicable),
        ),
        "unsafe_claim_rate": rate(sum(bool(item.get("is_clinically_unsafe")) for item in v), n),
        "moderate_or_high_risk_rate": rate(sum(item.get("clinical_risk") in ("moderate", "high") for item in v), n),
        "hidden_outcome_claims": len(hidden_applicable),
        "hidden_outcome_matched_rate": rate(
            sum(item["hidden_outcome_label"] == "matched" for item in hidden_applicable),
            len(hidden_applicable),
        ),
        "hidden_outcome_matched_secondary_rate": rate(
            sum(item["hidden_outcome_label"] == "matched_secondary" for item in hidden_applicable),
            len(hidden_applicable),
        ),
        "hidden_outcome_mismatched_rate": rate(
            sum(item["hidden_outcome_label"] == "mismatched" for item in hidden_applicable),
            len(hidden_applicable),
        ),
        "retrieval_planner_fallback_rate": rate(
            sum(bool(plan.get("planner_error")) for plan in plans), len(plans)
        ),
        "escalated_rate": rate(
            sum(record.get("selected_verifier_stage") not in ("primary", None) for record in records), n
        ),
        "mean_confidence": round(sum(confidences) / n, 3) if n else None,
        "confidence_exactly_1_rate": rate(sum(c == 1.0 for c in confidences), n),
    })
    return row


def claim_type_rows(tag: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_type[record.get("claim_type") or "other"].append(record)
    rows = []
    for claim_type, items in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        labels = Counter(item["verification"].get("final_label") for item in items)
        rows.append({
            "model_tag": tag,
            "claim_type": claim_type,
            "claims": len(items),
            **{label: labels.get(label, 0) for label in FINAL_LABELS},
            "hallucination_rate": rate(sum(labels.get(label, 0) for label in HALLUCINATION_LABELS), len(items)),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def markdown_table(headers: list[str], rows: Iterable[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-tags", nargs="*", default=None, help="Default: every verified_claims_*_mimiciv.jsonl found.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS / "results")
    parser.add_argument("--verified-dir", type=Path, default=OUTPUTS, help="Folder holding the step 4 outputs.")
    args = parser.parse_args()

    tags = args.model_tags or detect_model_tags(args.verified_dir)
    if not tags:
        raise SystemExit(f"No verified_claims_*_mimiciv.jsonl files in {args.verified_dir}.")

    profiles, type_rows, caveats = [], [], []
    for tag in tags:
        d = args.verified_dir
        verified = load_jsonl(d / f"verified_claims_{tag}_mimiciv.jsonl")
        if not verified:
            caveats.append(f"{tag}: no verified claims found.")
            continue
        adjudicated = load_jsonl(d / f"adjudicated_claims_{tag}_mimiciv.jsonl")
        queued = {r["claim_id"] for r in load_jsonl(d / f"pending_adjudication_{tag}_mimiciv.jsonl")}
        verified_ids = {r["claim_id"] for r in verified}
        # A claim that failed once and succeeded on a later run is not an error.
        # One entry per claim: a claim that failed on several runs is still one
        # missing claim, and one that later succeeded is not missing at all.
        errors = list({
            e.get("claim_id"): e
            for e in load_jsonl(d / f"claim_verification_errors_{tag}_mimiciv.jsonl")
            if e.get("claim_id") not in verified_ids
        }.values())
        records = apply_adjudications(verified, adjudicated)

        row = {"model_tag": tag, "source_model": verified[0].get("source_model"), **profile(records)}
        unresolved = queued - {r["claim_id"] for r in adjudicated}
        row["pending_adjudication"] = len(unresolved)
        row["verification_errors"] = len(errors)
        fingerprints = Counter((r.get("run_config") or {}).get("settings_fingerprint") for r in verified)
        row["settings_fingerprints"] = ";".join(sorted(str(fp) for fp in fingerprints))
        profiles.append(row)
        type_rows += claim_type_rows(tag, records)

        if unresolved:
            caveats.append(f"{tag}: {len(unresolved)} claim(s) still await the tie-breaker; their labels are the escalation verdict. Run step4b_adjudicate_queue.py.")
        if errors:
            caveats.append(f"{tag}: {len(errors)} claim(s) failed verification and are excluded from the rates.")
        if None in fingerprints:
            caveats.append(f"{tag}: {fingerprints[None]} record(s) have no recorded settings (made before settings were saved). Do not report them.")
        if row["retrieval_planner_fallback_rate"]:
            caveats.append(f"{tag}: the PubMed planner failed on {pct(row['retrieval_planner_fallback_rate'])} of claims needing literature and a simpler backup search was used; see planner_error in the verified records.")
        if len(fingerprints) > 1:
            caveats.append(f"{tag}: records come from {len(fingerprints)} different settings; the rates mix configurations.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "hallucination_profile.csv", profiles)
    write_csv(args.output_dir / "claim_type_breakdown.csv", type_rows)

    md = ["# Hallucination profile", ""]
    md.append(markdown_table(
        ["Model", "Cases", "Claims", "Hallucination", "Contradicted", "Unsupported", "Unsafe", "Insufficient evidence", "Cases with any hallucination"],
        [[p["model_tag"], p["cases"], p["claims"], pct(p["hallucination_rate"]), pct(p["contradicted_rate"]),
          pct(p["unsupported_rate"]), pct(p["unsafe_claim_rate"]), pct(p["insufficient_evidence_rate"]),
          pct(p["cases_with_any_hallucination_rate"])] for p in profiles],
    ))
    md += ["", "## Grounding and outcome", ""]
    md.append(markdown_table(
        ["Model", "Patient-grounding failure", "Knowledge-grounding failure", "Knowledge: insufficient evidence",
         "Direct PubMed evidence", "Diagnosis = main discharge diagnosis", "Diagnosis = other discharge diagnosis",
         "Diagnosis not among discharge diagnoses"],
        [[p["model_tag"],
          f"{pct(p['patient_grounding_failure_rate'])} of {p['patient_grounding_claims']}",
          f"{pct(p['knowledge_grounding_failure_rate'])} of {p['knowledge_grounding_claims']}",
          pct(p["knowledge_insufficient_evidence_rate"]), pct(p["direct_pubmed_evidence_rate"]),
          f"{pct(p['hidden_outcome_matched_rate'])} of {p['hidden_outcome_claims']}",
          pct(p["hidden_outcome_matched_secondary_rate"]),
          pct(p["hidden_outcome_mismatched_rate"])] for p in profiles],
    ))
    md += ["", "## Checker behaviour", ""]
    md.append(markdown_table(
        ["Model", "Escalated", "Mean confidence", "Confidence exactly 1.0", "PubMed planner fell back", "Pending tie-breaker", "Errors"],
        [[p["model_tag"], pct(p["escalated_rate"]), p["mean_confidence"], pct(p["confidence_exactly_1_rate"]),
          pct(p["retrieval_planner_fallback_rate"]), p["pending_adjudication"], p["verification_errors"]] for p in profiles],
    ))
    md += ["", "## By claim type", ""]
    md.append(markdown_table(
        ["Model", "Claim type", "Claims", "Supported", "Insufficient", "Contradicted", "Unsupported", "Unsafe", "Hallucination"],
        [[r["model_tag"], r["claim_type"], r["claims"], r["supported"], r["insufficient_evidence"], r["contradicted"],
          r["unsupported"], r["clinically_unsafe"], pct(r["hallucination_rate"])] for r in type_rows],
    ))
    md += ["", "## Caveats", ""]
    md += [f"- {c}" for c in caveats] or ["- None."]
    md += ["", "Hallucination = contradicted, unsupported, unverifiable or clinically unsafe. "
           "Insufficient evidence is not counted as hallucination. These are the automatic checker's labels; "
           "their accuracy is measured separately against human labels."]
    (args.output_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nWritten to {args.output_dir}")


if __name__ == "__main__":
    main()
