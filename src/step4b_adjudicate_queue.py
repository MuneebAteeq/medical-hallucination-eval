"""Run the tie-breaker (adjudicator) model on claims that step 4 deferred.

Step 4 sends a claim to the adjudication queue when its primary and
escalation verifiers disagree. By default it defers instead of adjudicating
inline, so the queue only grows. This script works through the queue and
writes each adjudicator decision to its own file
(``outputs/adjudicated_claims_<tag>_mimiciv.jsonl``). The verified-claims file
is never rewritten; step 5 applies the adjudicated label on top of it.

It reuses step 4's prompt builders and verifier call, so the adjudicator sees
exactly what it would have seen inline.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import step4_verify_claims as step4
from run_provenance import (
    build_run_config,
    check_resume_settings,
    environment_snapshot,
    file_sha256,
    provider_pin,
)

REPO_ROOT = step4.REPO_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adjudicate claims that step 4 deferred to the tie-breaker model."
    )
    parser.add_argument("--model-tag", default="gemini_flash_lite")
    parser.add_argument("--queue", type=Path, default=None)
    parser.add_argument("--verified", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--errors", type=Path, default=None)
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=1.00,
        help="Cumulative cost limit for this output file. Use 0 to disable.",
    )
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--allow-settings-change", action="store_true")
    args = parser.parse_args()

    tag = args.model_tag
    args.queue = args.queue or REPO_ROOT / f"outputs/pending_adjudication_{tag}_mimiciv.jsonl"
    args.verified = args.verified or REPO_ROOT / f"outputs/verified_claims_{tag}_mimiciv.jsonl"
    args.output = args.output or REPO_ROOT / f"outputs/adjudicated_claims_{tag}_mimiciv.jsonl"
    args.errors = args.errors or REPO_ROOT / f"outputs/adjudication_errors_{tag}_mimiciv.jsonl"
    return args


def adjudicate_item(
    item: dict,
    verified: dict | None,
    *,
    api_key: str,
    model: str,
    max_tokens: int,
    reasoning_effort: str,
    max_attempts: int,
) -> dict:
    """Rebuild the original verification prompt, then ask the adjudicator to settle the disagreement."""
    verified = verified or {}
    patient_evidence = item.get("patient_evidence") or verified.get("patient_evidence") or {}
    medical_evidence = (
        item.get("medical_knowledge_evidence")
        or verified.get("medical_knowledge_evidence")
        or {}
    )
    evidence_scope = item.get("evidence_scope") or verified.get("evidence_scope")
    claim_type = item.get("claim_type") or verified.get("claim_type") or "other"

    verification_prompt = step4.build_verification_prompt(
        claim_text=item["claim_text"],
        original_span=item.get("original_span") or verified.get("original_span", ""),
        claim_type=claim_type,
        evidence_scope=evidence_scope,
        patient_evidence=patient_evidence,
        medical_knowledge_evidence=medical_evidence,
    )
    primary = (item.get("primary_stage") or {}).get("verification") or {}
    escalation = (item.get("escalation_stage") or {}).get("verification") or {}
    adjudication_prompt = step4.build_adjudication_prompt(
        original_verification_prompt=verification_prompt,
        primary_verification=primary,
        escalation_verification=escalation,
        adjudication_reasons=item.get("adjudication_reasons", []),
    )
    stage = step4.run_verifier_stage(
        stage_name="adjudicator",
        prompt=adjudication_prompt,
        api_key=api_key,
        model=model,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout=120,
        max_attempts=max_attempts,
        evidence_scope=evidence_scope,
        claim_type=claim_type,
        patient_evidence=patient_evidence,
        medical_evidence=medical_evidence,
        allow_model_fallback=False,
    )
    return {
        "case_id": item.get("case_id"),
        "claim_id": item["claim_id"],
        "claim_text": item["claim_text"],
        "claim_type": claim_type,
        "evidence_scope": evidence_scope,
        "adjudication_reasons": item.get("adjudication_reasons", []),
        "primary_label": primary.get("final_label"),
        "escalation_label": escalation.get("final_label"),
        "verification": stage["verification"],
        "adjudicator_stage": stage,
        "claim_cost_usd": round(float(stage.get("claim_cost_usd", 0.0) or 0.0), 8),
    }


def main() -> None:
    step4.load_environment()
    args = parse_args()
    api_key = step4.validate_required_environment()

    model = os.getenv("ADJUDICATOR_MODEL", step4.DEFAULT_ADJUDICATOR_MODEL).strip()
    max_tokens = int(os.getenv("ADJUDICATOR_MAX_TOKENS", "3000"))
    reasoning_effort = os.getenv("ADJUDICATOR_REASONING_EFFORT", "medium").strip()
    max_attempts = int(os.getenv("VERIFIER_MAX_ATTEMPTS", "3"))

    if not args.queue.exists():
        print(f"No adjudication queue at {args.queue}; nothing to do.")
        return

    queue = step4.load_jsonl(args.queue)
    verified_by_id = (
        {record["claim_id"]: record for record in step4.load_jsonl(args.verified)}
        if args.verified.exists()
        else {}
    )

    run_config = build_run_config(
        "step4b_adjudicate_queue",
        settings={
            "verification_prompt_version": step4.VERIFICATION_PROMPT_VERSION,
            "adjudicator_model": model,
            "adjudicator_provider_pin": provider_pin(model),
            "adjudicator_max_tokens": max_tokens,
            "adjudicator_reasoning": step4.describe_reasoning(reasoning_effort),
            "verifier_max_attempts": max_attempts,
            "environment": environment_snapshot([
                "ADJUDICATOR_MODEL",
                "ADJUDICATOR_MAX_TOKENS",
                "ADJUDICATOR_REASONING_EFFORT",
                "VERIFIER_MAX_ATTEMPTS",
                "OPENROUTER_ALLOW_FALLBACKS",
                "OPENROUTER_DENY_DATA_COLLECTION",
                "OPENROUTER_REQUIRE_ZDR",
                "OPENROUTER_USE_JSON_SCHEMA",
                "OPENROUTER_ENABLE_RESPONSE_HEALING",
            ]),
        },
        inputs={"queue_file": str(args.queue), "queue_sha256_at_start": file_sha256(args.queue)},
    )
    check_resume_settings(args.output, run_config, allow_change=args.allow_settings_change)

    for warning in step4.settings_warnings(
        always_escalate_diagnosis=False,
        conservative_escalation=False,
        stage_budgets={"adjudicator": (reasoning_effort, max_tokens)},
    ):
        print(f"WARNING: {warning}")

    done = step4.get_completed_claim_ids(args.output)
    cumulative = step4.get_existing_cumulative_cost(args.output)
    pending = [item for item in queue if item.get("claim_id") not in done]
    if args.max_items > 0:
        pending = pending[: args.max_items]

    print(f"Adjudicator: {model} (max_tokens={max_tokens}; reasoning: {step4.describe_reasoning(reasoning_effort)})")
    print(f"Queue: {len(queue)} item(s), {len(done)} already adjudicated, {len(pending)} to do now.")
    print(f"Existing cumulative cost: ${cumulative:.6f}; limit ${args.max_cost_usd:.2f}")

    for index, item in enumerate(pending, start=1):
        if step4.budget_reached(cumulative, args.max_cost_usd):
            print("Stopping: spending limit reached.")
            break
        claim_id = item["claim_id"]
        try:
            record = adjudicate_item(
                item,
                verified_by_id.get(claim_id),
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                max_attempts=max_attempts,
            )
        except Exception as error:
            step4.append_jsonl(args.errors, {
                "claim_id": claim_id,
                "error": str(error),
                "settings_fingerprint": run_config["settings_fingerprint"],
            })
            print(f"[{index}/{len(pending)}] Error adjudicating {claim_id}: {error}")
            continue

        cumulative += record["claim_cost_usd"]
        record["cumulative_cost_usd"] = round(cumulative, 8)
        record["run_config"] = run_config
        record["source_settings_fingerprint"] = item.get("settings_fingerprint")
        step4.append_jsonl(args.output, record)
        print(
            f"[{index}/{len(pending)}] {claim_id}: primary={record['primary_label']}, "
            f"escalation={record['escalation_label']} -> adjudicated={record['verification']['final_label']} "
            f"(cost ${record['claim_cost_usd']:.6f})"
        )

    print(f"Adjudications saved to: {args.output}")
    print(f"Total cumulative cost: ${cumulative:.6f}")


if __name__ == "__main__":
    main()
