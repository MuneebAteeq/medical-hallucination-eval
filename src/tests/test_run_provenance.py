import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import run_provenance as rp


class ResumeGuardTests(unittest.TestCase):
    def write(self, path, fingerprints):
        path.write_text(
            "".join(json.dumps({"run_config": {"settings_fingerprint": fp}} if fp else {}) + "\n" for fp in fingerprints),
            encoding="utf-8",
        )

    def test_same_settings_resume_is_allowed(self):
        config = rp.build_run_config("t", {"a": 1})
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.jsonl"
            self.write(out, [config["settings_fingerprint"]])
            rp.check_resume_settings(out, config, allow_change=False)

    def test_different_or_missing_settings_are_refused(self):
        config = rp.build_run_config("t", {"a": 1})
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.jsonl"
            for existing in (["x"], [None]):
                self.write(out, existing)
                with self.assertRaises(SystemExit):
                    rp.check_resume_settings(out, config, allow_change=False)
                rp.check_resume_settings(out, config, allow_change=True)

    def test_fingerprint_ignores_key_order_but_not_values(self):
        self.assertEqual(rp.settings_fingerprint({"a": 1, "b": 2}), rp.settings_fingerprint({"b": 2, "a": 1}))
        self.assertNotEqual(rp.settings_fingerprint({"a": 1}), rp.settings_fingerprint({"a": 2}))

    def test_secrets_never_recorded(self):
        snapshot = rp.environment_snapshot(["OPENROUTER_API_KEY", "NCBI_EMAIL", "PRIMARY_VERIFIER_MODEL"])
        self.assertEqual(list(snapshot), ["PRIMARY_VERIFIER_MODEL"])


class ProviderPinTests(unittest.TestCase):
    def test_pinned_model_is_routed_to_one_provider_without_fallback(self):
        with unittest.mock.patch.object(rp, "load_provider_pins", return_value={"m/pinned": "deepinfra/fp8"}):
            routing = rp.openrouter_provider_routing("m/pinned")
            self.assertEqual(routing["order"], ["deepinfra/fp8"])
            self.assertFalse(routing["allow_fallbacks"])
            self.assertNotIn("order", rp.openrouter_provider_routing("m/other"))

    def test_pins_file_is_valid_and_covers_current_models(self):
        pins = rp.load_provider_pins()
        self.assertTrue(pins)
        self.assertTrue(all(isinstance(tag, str) and tag for tag in pins.values()))


class Step4FingerprintTests(unittest.TestCase):
    def settings(self, adjudicator_tokens):
        return {
            "primary_model": "p", "escalation_model": "e", "adjudicator_model": "a",
            "primary_max_tokens": 3000, "adjudicator_max_tokens": adjudicator_tokens, "adjudicator_reasoning": "medium",
            "provider_pins": {"p": "x", "e": "x", "a": "alibaba"}, "cli": {"retrieval_planner_model": "p"},
            "environment": {"ADJUDICATOR_MAX_TOKENS": str(adjudicator_tokens), "PRIMARY_VERIFIER_MAX_TOKENS": "3000"},
        }

    def test_adjudicator_change_does_not_change_deferred_step4_fingerprint(self):
        import step4_verify_claims as step4
        fp = lambda tokens, inline: rp.settings_fingerprint(
            step4.step4_settings_for_fingerprint(self.settings(tokens), inline_adjudication=inline, adjudicator_model="a"))
        self.assertEqual(fp(3000, False), fp(8000, False))
        self.assertNotEqual(fp(3000, True), fp(8000, True))


if __name__ == "__main__":
    unittest.main()
