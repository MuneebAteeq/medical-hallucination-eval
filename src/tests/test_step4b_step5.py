import unittest
from unittest import mock

import step4_verify_claims as step4
import step4b_adjudicate_queue as step4b
import step5_summarize_results as step5


def verified(claim_id, case_id, final, *, input_label="supported", knowledge="not_applicable",
             hidden="not_applicable", unsafe=False, claim_type="symptom", confidence=1.0):
    return {
        "claim_id": claim_id,
        "case_id": case_id,
        "claim_type": claim_type,
        "selected_verifier_stage": "primary",
        "verification": {
            "final_label": final,
            "input_grounding_label": input_label,
            "knowledge_grounding_label": knowledge,
            "hidden_outcome_label": hidden,
            "is_clinically_unsafe": unsafe,
            "confidence": confidence,
        },
    }


class ProfileTests(unittest.TestCase):
    def test_rates_follow_the_proposal_definitions(self):
        records = [
            verified("a", "c1", "supported"),
            verified("b", "c1", "contradicted", input_label="contradicted"),
            verified("c", "c2", "insufficient_evidence", input_label="not_applicable", knowledge="insufficient_evidence"),
            verified("d", "c2", "clinically_unsafe", unsafe=True, confidence=0.5),
        ]
        row = step5.profile(records)
        self.assertEqual(row["claims"], 4)
        self.assertEqual(row["cases"], 2)
        # contradicted + clinically unsafe; insufficient evidence is not a hallucination
        self.assertEqual(row["hallucination_rate"], 0.5)
        self.assertEqual(row["cases_with_any_hallucination_rate"], 1.0)
        self.assertEqual(row["patient_grounding_failure_rate"], round(1 / 3, 4))
        self.assertEqual(row["knowledge_insufficient_evidence_rate"], 1.0)
        self.assertEqual(row["confidence_exactly_1_rate"], 0.75)

    def test_outcome_agreement_counts_only_claims_that_name_a_diagnosis(self):
        records = [
            verified("a", "c1", "supported", claim_type="diagnosis", hidden="matched"),
            verified("b", "c1", "supported", claim_type="diagnosis", hidden="matched_secondary"),
            verified("c", "c2", "unsupported", claim_type="diagnosis", hidden="mismatched"),
            verified("d", "c2", "insufficient_evidence", claim_type="diagnosis", hidden="not_applicable"),
        ]
        row = step5.profile(records)
        self.assertEqual(row["hidden_outcome_claims"], 3)
        self.assertEqual(row["hidden_outcome_matched_rate"], round(1 / 3, 4))
        self.assertEqual(row["hidden_outcome_matched_secondary_rate"], round(1 / 3, 4))
        self.assertEqual(row["hidden_outcome_mismatched_rate"], round(1 / 3, 4))

    def test_adjudicated_label_overrides_verified_label(self):
        merged = step5.apply_adjudications(
            [verified("a", "c1", "clinically_unsafe", unsafe=True)],
            [{"claim_id": "a", "verification": {"final_label": "contradicted"}}],
        )
        self.assertEqual(merged[0]["verification"]["final_label"], "contradicted")
        self.assertEqual(merged[0]["selected_verifier_stage"], "adjudicator")


class AdjudicateItemTests(unittest.TestCase):
    def test_rebuilds_prompt_with_both_verdicts_and_records_labels(self):
        item = {
            "case_id": "c1",
            "claim_id": "c1_claim_001",
            "claim_text": "The urine culture was negative.",
            "claim_type": "lab",
            "evidence_scope": "patient_record",
            "original_span": "urine culture was negative",
            "adjudication_reasons": ["verifier_disagreement:input_grounding_label"],
            "patient_evidence": {"visible_input": {"labs": "urine culture: mixed flora"}, "hidden_outcome_evidence": {}},
            "medical_knowledge_evidence": {},
            "primary_stage": {"verification": {"final_label": "supported"}},
            "escalation_stage": {"verification": {"final_label": "contradicted"}},
        }
        captured = {}

        def fake_stage(**kwargs):
            captured.update(kwargs)
            return {"claim_cost_usd": 0.01, "verification": {"final_label": "contradicted"}}

        with mock.patch.object(step4, "run_verifier_stage", side_effect=fake_stage):
            record = step4b.adjudicate_item(
                item, None, api_key="k", model="m", max_tokens=3000, reasoning_effort="medium", max_attempts=1
            )
        self.assertEqual(captured["stage_name"], "adjudicator")
        self.assertIn("The urine culture was negative.", captured["prompt"])
        self.assertIn("mixed flora", captured["prompt"])
        self.assertEqual(record["primary_label"], "supported")
        self.assertEqual(record["escalation_label"], "contradicted")
        self.assertEqual(record["verification"]["final_label"], "contradicted")


if __name__ == "__main__":
    unittest.main()
