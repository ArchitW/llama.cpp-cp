"""Tiny check harness shared by the test scripts (no pytest dependency)."""

from __future__ import annotations

import sys
import time

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: object = "") -> bool:
    print(("PASS " if condition else "FAIL ") + name + ("" if condition or not detail else f" :: {detail}"))
    if not condition:
        FAILURES.append(name)
    return condition


def wait_until(predicate, timeout: float = 15.0, process_events=None) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if process_events is not None:
            process_events()
        if predicate():
            return True
        time.sleep(0.01)
    if process_events is not None:
        process_events()
    return predicate()


def finish() -> None:
    print("\nFAILURES:", FAILURES or "none")
    sys.exit(1 if FAILURES else 0)
