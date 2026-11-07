"""Record which code and settings produced each output file.

Every record written by steps 2-4 carries a ``run_config`` block, so any
number in the paper can be traced back to the exact models, token limits and
code version that produced it. Resuming a run with different settings is
refused by default, because it would silently mix two configurations in one
results file.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Never written into output files.
SECRET_ENV_NAMES = frozenset({"OPENROUTER_API_KEY", "NCBI_API_KEY", "NCBI_EMAIL"})


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def code_version() -> dict[str, Any]:
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "uncommitted_changes_in_src": bool(
            _git("status", "--porcelain", "--untracked-files=no", "--", "src")
        ),
    }


def environment_snapshot(names: Iterable[str]) -> dict[str, str | None]:
    """Raw values of the given environment settings; None means unset (code default applies)."""
    return {
        name: os.getenv(name)
        for name in sorted(set(names))
        if name not in SECRET_ENV_NAMES
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def settings_fingerprint(settings: dict[str, Any]) -> str:
    encoded = json.dumps(settings, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_run_config(
    step: str,
    settings: dict[str, Any],
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``settings`` decide the results and are fingerprinted; ``inputs`` are recorded only."""
    return {
        "step": step,
        "settings": settings,
        "settings_fingerprint": settings_fingerprint(settings),
        "inputs": inputs or {},
        "code_version": code_version(),
        "run_started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def existing_fingerprints(path: Path) -> dict[str | None, int]:
    """Count records per settings fingerprint in an output file (None = written before settings were recorded)."""
    counts: dict[str | None, int] = {}
    if not Path(path).exists():
        return counts
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            fingerprint = (record.get("run_config") or {}).get("settings_fingerprint")
            counts[fingerprint] = counts.get(fingerprint, 0) + 1
    return counts


def check_resume_settings(
    output_path: Path,
    run_config: dict[str, Any],
    *,
    allow_change: bool,
) -> None:
    """Stop if the output file already holds records made with different settings."""
    counts = existing_fingerprints(output_path)
    current = run_config["settings_fingerprint"]
    others = {fp: n for fp, n in counts.items() if fp != current}
    if not others:
        return

    described = ", ".join(
        f"{n} record(s) with {'no recorded settings' if fp is None else 'settings ' + fp}"
        for fp, n in others.items()
    )
    message = (
        f"{output_path} already contains {described}; this run uses settings "
        f"{current}. Resuming would mix two configurations in one results file. "
        "Use a new --output (or --model-tag), move the old file away, or pass "
        "--allow-settings-change if you really intend to mix them."
    )
    if allow_change:
        print(f"WARNING: {message}")
        return
    raise SystemExit(message)


def openrouter_privacy_preferences() -> dict[str, Any]:
    """Provider routing rules that keep patient text away from providers that store or train on it."""
    preferences: dict[str, Any] = {}
    if _env_bool("OPENROUTER_DENY_DATA_COLLECTION", True):
        preferences["data_collection"] = "deny"
    if _env_bool("OPENROUTER_REQUIRE_ZDR", False):
        preferences["zdr"] = True
    return preferences


PROVIDER_PINS_FILE = Path(__file__).resolve().parent / "provider_pins.json"


def load_provider_pins() -> dict[str, str]:
    if not PROVIDER_PINS_FILE.exists():
        return {}
    pins = json.loads(PROVIDER_PINS_FILE.read_text(encoding="utf-8"))
    return {model: tag for model, tag in pins.items() if not model.startswith("_")}


def provider_pin(model: str) -> str | None:
    return load_provider_pins().get(model)


def openrouter_provider_routing(model: str) -> dict[str, Any]:
    """Privacy rules plus, when the model is pinned, the one provider allowed to serve it."""
    routing = openrouter_privacy_preferences()
    pin = provider_pin(model)
    if pin:
        routing["order"] = [pin]
        routing["allow_fallbacks"] = False
    return routing


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}
