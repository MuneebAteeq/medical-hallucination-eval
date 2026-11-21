import argparse
import os
import json
import time
from pathlib import Path

import requests

from http_deadline import request_with_deadline
from run_provenance import (
    build_run_config,
    check_resume_settings,
    environment_snapshot,
    file_sha256,
    openrouter_provider_routing,
)

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

INPUT_FILE = PROJECT_ROOT / "outputs/prepared_prompts_mimiciv.jsonl"

DEFAULT_MODEL_NAME = "google/gemini-3.1-flash-lite"
DEFAULT_MODEL_TAG = "gemini_flash_lite"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate diagnosis outputs from a subject LLM via OpenRouter. "
            "Use --model-tag to keep each subject model's outputs in its "
            "own file, so runs for different models can't collide or "
            "resume into each other."
        )
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=(
            "OpenRouter model id to generate outputs with. "
            f"Default: {DEFAULT_MODEL_NAME}."
        ),
    )
    parser.add_argument(
        "--model-tag",
        default=DEFAULT_MODEL_TAG,
        help=(
            "Short filesystem-safe label identifying this subject model's "
            "run. Drives the output/error file names (e.g. "
            "outputs/llm_outputs_<tag>_mimiciv.jsonl) so different models "
            f"never share a file. Default: {DEFAULT_MODEL_TAG}."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_FILE,
        help="Prepared-prompts JSONL produced by step1.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=GENERATION_PARAMS["max_tokens"],
        help=(
            "Answer length limit. Models that reason before answering need "
            "more room, because reasoning tokens count against it. "
            f"Default: {GENERATION_PARAMS['max_tokens']}."
        ),
    )
    parser.add_argument(
        "--allow-settings-change",
        action="store_true",
        help=(
            "Resume into an output file whose existing records were made "
            "with different settings. Off by default: mixing settings in "
            "one results file makes them impossible to report."
        ),
    )
    return parser.parse_args()


def load_environment() -> None:
    if load_dotenv is not None:
        load_dotenv()
        return

    if not ENV_FILE.exists():
        return

    with ENV_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def load_jsonl(path: Path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}")

    return records


def append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_completed_case_ids(path: Path):
    if not path.exists():
        return set()

    completed = set()

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
                completed.add(record["case_id"])
            except Exception:
                continue

    return completed


# Recorded alongside every output so a results file always states the
# decoding settings that produced it.
GENERATION_PARAMS = {
    "temperature": 0.2,
    "max_tokens": 800,
    "reasoning_enabled": True,
}


class TruncatedOutputError(RuntimeError):
    """The model hit max_tokens, so its answer is incomplete and must not be scored."""


def call_openrouter(prompt: str, api_key: str, model_name: str, provider: dict, params: dict):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "reasoning": {
            "enabled": params["reasoning_enabled"],
        },
        "temperature": params["temperature"],
        "max_tokens": params["max_tokens"],
        "provider": provider,
    }

    response = request_with_deadline(
        "POST",
        OPENROUTER_URL,
        deadline_seconds=900,
        headers=headers,
        data=json.dumps(payload),
        # (connect, read): models that reason first can take several minutes
        # before sending the first byte of their answer.
        timeout=(15, 600),
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"OpenRouter error {response.status_code}: {response.text}"
        )

    return response.json()


def main():
    load_environment()
    args = parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        raise EnvironmentError(
            "Missing OPENROUTER_API_KEY. Set it before running the script."
        )

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input file not found: {args.input}\n"
            "Run step1_prepare_prompts.py first."
        )

    model_name = args.model
    model_tag = args.model_tag
    output_file = (
        PROJECT_ROOT / f"outputs/llm_outputs_{model_tag}_mimiciv.jsonl"
    )
    errors_file = (
        PROJECT_ROOT / f"outputs/llm_errors_{model_tag}_mimiciv.jsonl"
    )

    cases = load_jsonl(args.input)
    provider = openrouter_provider_routing(model_name)
    params = {**GENERATION_PARAMS, "max_tokens": args.max_tokens}
    visible_input_versions = sorted({
        str((case.get("source_metadata") or {}).get("visible_input_version", "unrecorded"))
        for case in cases
    })
    run_config = build_run_config(
        "step2_generate_llm_outputs",
        settings={
            "model": model_name,
            "generation_params": params,
            "openrouter_provider": provider,
            "environment": environment_snapshot(
                ["OPENROUTER_DENY_DATA_COLLECTION", "OPENROUTER_REQUIRE_ZDR"]
            ),
            # The prompts are this step's fixed input, so a different prompts
            # file counts as a different configuration.
            "prepared_prompts_sha256": file_sha256(args.input),
        },
        inputs={
            "prepared_prompts_file": str(args.input),
            "visible_input_versions": visible_input_versions,
        },
    )
    check_resume_settings(
        output_file,
        run_config,
        allow_change=args.allow_settings_change,
    )
    completed_case_ids = get_completed_case_ids(output_file)

    print(f"Loaded {len(cases)} prepared prompts.")
    print(f"Already completed: {len(completed_case_ids)}")
    print(f"Using model: {model_name} (tag: {model_tag})")
    print(f"Output file: {output_file}")
    print(f"Provider rules: {provider or 'none'}")
    print(f"Settings fingerprint: {run_config['settings_fingerprint']}")

    for index, case in enumerate(cases, start=1):
        case_id = case["case_id"]

        if case_id in completed_case_ids:
            print(f"[{index}/{len(cases)}] Skipping {case_id}, already completed.")
            continue

        prompt = case["prompt"]

        print(f"[{index}/{len(cases)}] Generating output for {case_id}...")

        try:
            raw_response = call_openrouter(prompt, api_key, model_name, provider, params)

            choice = raw_response["choices"][0]
            message = choice["message"]

            if choice.get("finish_reason") == "length" or not (message.get("content") or "").strip():
                raise TruncatedOutputError(
                    f"Output cut off or empty (finish_reason={choice.get('finish_reason')!r}, "
                    f"max_tokens={params['max_tokens']}). Not saved, because "
                    "an incomplete answer would be scored as if it were complete."
                )

            output_record = {
                "case_id": case_id,
                "model": model_name,
                "model_tag": model_tag,
                "generation_params": params,
                "run_config": run_config,
                "openrouter_provider": raw_response.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "visible_input": case.get("visible_input"),
                "hidden_evidence": case.get("hidden_evidence"),
                "prompt": prompt,
                "llm_output": message.get("content"),
                "reasoning": message.get("reasoning"),
                "reasoning_details": message.get("reasoning_details"),
                "usage": raw_response.get("usage"),
                "raw_model_response_id": raw_response.get("id"),
            }

            append_jsonl(output_file, output_record)

            print(f"Saved output for {case_id}")

            # Small delay to reduce rate-limit problems (OpenRouter enforces
            # per-minute limits even on paid models).
            time.sleep(0.5)

        except Exception as error:
            error_record = {
                "case_id": case_id,
                "model": model_name,
                "model_tag": model_tag,
                "error": str(error),
                "settings_fingerprint": run_config["settings_fingerprint"],
            }

            append_jsonl(
                errors_file,
                error_record,
            )

            print(f"Error for {case_id}: {error}")
            time.sleep(5)

    print("Step 2 completed.")
    print(f"Outputs saved to: {output_file}")


if __name__ == "__main__":
    main()
