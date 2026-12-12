"""Apply the registered external Python scalar-equality checks in a WASI guest."""

import json
import re
import guest as isolate

CHUNK = 5
PRELUDE = """import random, functools, collections, string, math, datetime, heapq, itertools, bisect
from typing import *
from functools import *
from collections import *
from itertools import *
from heapq import *
from bisect import *
from string import *
from operator import *
from math import *
inf = float("inf")
"""


def source_check(source, method, cases):
    if not cases:
        raise ValueError("Grading requires at least one test case")
    if not re.fullmatch(r"[A-Za-z_]\w*", method):
        raise ValueError("Invalid registered method")
    adapter = f"\ndef _graded_call(**args):\n    return Solution().{method}(**args)\n"
    # Keep any candidate future imports valid by compiling the prelude and submission separately.
    body = (
        PRELUDE
        + "\nexec(compile("
        + repr(isolate.extract(source))
        + ", '<submission>', 'exec'))\n"
        + adapter
    )
    for start in range(0, len(cases), CHUNK):
        batch = cases[start : start + CHUNK]
        calls = [([], record["kwargs"]) for record in batch]
        try:
            values = isolate.invoke(body, "_graded_call", calls)
        except ValueError as exc:
            # The pinned bridge reports guest exits/traps and malformed return streams.
            # Hash mismatch, missing runtime, unsupported backend, and unexpected errors abort evaluation.
            if not (
                isinstance(exc, json.JSONDecodeError)
                or str(exc).startswith(
                    ("guest exit ", "guest resource limit or trap:", "Incomplete guest outputs")
                )
            ):
                raise
            return dict(
                passed=False,
                checks=start,
                total=len(cases),
                first_failure=None,
                outcome="guest_error",
                affected_chunk_start=start,
            )
        if len(values) != len(batch):
            raise RuntimeError("Incomplete grader transport")
        for offset, ((ok, got), row) in enumerate(zip(values, batch)):
            # Use the release's Python scalar equality predicate, retaining e.g. 1 == True.
            if not ok or got != row["value"]:
                return dict(
                    passed=False,
                    checks=start + offset + 1,
                    total=len(cases),
                    first_failure=start + offset,
                    outcome="wrong_return_or_exception",
                )
    return dict(
        passed=True, checks=len(cases), total=len(cases), first_failure=None, outcome="pass"
    )
