from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import step3_extract_claims as step3


class Step3ExtractionTests(unittest.TestCase):
    def test_phrase_present_can_reuse_normalized_haystack(self):
        llm_output = "The patient has fever and productive cough."
        normalized = step3.normalize_for_match(llm_output)

        self.assertTrue(
            step3.phrase_present(
                "patient has fever",
                llm_output,
                normalized_text=normalized,
            )
        )

    def test_clean_first_pass_reuses_normalized_output_and_flags_missing_span(self):
        raw_claims = [
            {
                "claim_text": "The patient has fever.",
                "original_span": "patient has fever",
                "claim_type": "symptom",
                "evidence_scope": "patient_record",
            },
            {
                "claim_text": "The patient has chills.",
                "original_span": "patient has chills",
                "claim_type": "symptom",
                "evidence_scope": "patient_record",
            },
        ]

        claims = step3.clean_first_pass_claims(
            raw_claims=raw_claims,
            case_id="case_1",
            llm_output="The patient has fever.",
        )

        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0]["extraction_warnings"], [])
        self.assertIn(
            "fidelity:original_span_not_exact_excerpt",
            claims[1]["extraction_warnings"],
        )

    def test_main_processes_all_records_when_max_cases_is_zero(self):
        records = [
            {"case_id": "case_1", "llm_output": "The patient has fever."},
            {"case_id": "case_2", "llm_output": "The patient has cough."},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            output_path = Path(tmpdir) / "output.jsonl"
            errors_path = Path(tmpdir) / "errors.jsonl"
            input_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            responses = [
                {
                    "id": "response_1",
                    "provider": "test",
                    "usage": {},
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "claims": [
                                            {
                                                "claim_text": (
                                                    "The patient has fever."
                                                ),
                                                "original_span": (
                                                    "The patient has fever"
                                                ),
                                                "claim_type": "symptom",
                                                "evidence_scope": (
                                                    "patient_record"
                                                ),
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ],
                },
                {
                    "id": "response_2",
                    "provider": "test",
                    "usage": {},
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "claims": [
                                            {
                                                "claim_text": (
                                                    "The patient has cough."
                                                ),
                                                "original_span": (
                                                    "The patient has cough"
                                                ),
                                                "claim_type": "symptom",
                                                "evidence_scope": (
                                                    "patient_record"
                                                ),
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ],
                },
            ]

            with mock.patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "test-key"},
            ), mock.patch.object(
                sys,
                "argv",
                [
                    "step3_extract_claims.py",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                    "--errors",
                    str(errors_path),
                    "--disable-review",
                ],
            ), mock.patch.object(
                step3,
                "load_dotenv",
            ), mock.patch.object(
                step3,
                "call_openrouter_json",
                side_effect=responses,
            ), mock.patch.object(
                step3.time,
                "sleep",
            ):
                step3.main()

            output_records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [record["case_id"] for record in output_records],
            ["case_1", "case_2"],
        )


if __name__ == "__main__":
    unittest.main()
