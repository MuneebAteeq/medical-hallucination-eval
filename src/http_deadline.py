"""HTTP request with an overall wall-clock deadline.

`requests` timeouts only limit silence between received bytes. A provider that
keeps a connection alive with blank bytes, or a connection that died while the
computer slept, can therefore block a read indefinitely. Here each request runs
in a helper thread and the caller waits at most `deadline_seconds` for a
complete response; a request over the deadline is abandoned (its daemon thread
is left to finish or die) and the caller can retry.
"""
from __future__ import annotations

import threading
from typing import Any

import requests


def request_with_deadline(
    method: str,
    url: str,
    *,
    deadline_seconds: float,
    **kwargs: Any,
) -> requests.Response:
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            response = requests.request(method, url, **kwargs)
            response.content  # read the whole body inside the helper thread
            outcome["response"] = response
        except BaseException as error:  # handed back to the caller below
            outcome["error"] = error

    worker = threading.Thread(target=work, name="http-request", daemon=True)
    worker.start()
    worker.join(deadline_seconds)
    if worker.is_alive():
        raise requests.Timeout(
            f"no complete response within {deadline_seconds:.0f}s "
            "(request abandoned; provider stalled)"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["response"]
