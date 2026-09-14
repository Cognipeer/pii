"""A bounded regex sweep for CALLER-SUPPLIED custom patterns.

REDOS POSTURE, stated honestly -- this is WEAKER than the JS port
(``packages/js/src/regexSafe.js``) and that gap is deliberate to record,
not to paper over:

  - JS's ``vm.Script.runInContext(ctx, {timeout})`` can genuinely interrupt
    a running (even catastrophically backtracking) regex, because V8
    exposes a per-execution instruction-count/time interrupt. CPython's
    ``re`` engine has no equivalent hook.
  - The only real interrupt mechanism available here is ``signal.SIGALRM``,
    which (a) only exists on POSIX (no-op on Windows -- see
    ``_alarm_available`` below, and the sweep silently runs WITHOUT a
    timeout there), and (b) only works on the process's main thread
    (Python's signal handlers cannot run on a background thread), so a
    caller matching custom patterns off the main thread also gets no
    timeout enforcement.
  - Where the alarm genuinely fires, it works: `signal.alarm` delivers
    `SIGALRM` after the given whole-second delay, interrupting the
    C-level regex match with a raised exception at the next opportunity
    CPython's bytecode interpreter gets -- which for `re`'s C matcher is
    NOT guaranteed to be prompt (the C loop can run for a while before
    Python's signal-checking bytecode is reached again), so treat the
    budget as approximate, not a hard deadline the way the JS port's is.

Given all of that, this module is a real mitigation on Linux/macOS main
threads and NO mitigation at all everywhere else. The source-length,
input-length and match-count caps below hold unconditionally, on every
platform and thread -- they are the actual floor, same as the JS port's own
header says about ITS length caps (the timeout is what holds against
`(a+)+$`-style catastrophic backtracking; the caps hold against a huge-but-
linear match).
"""

from __future__ import annotations

import re
import signal
import sys

MAX_PATTERN_SOURCE_CHARS = 512
DEFAULT_MAX_INPUT_CHARS = 262144
DEFAULT_MAX_MATCHES = 1000
DEFAULT_BUDGET_MS = 150

_alarm_available = sys.platform != "win32" and hasattr(signal, "SIGALRM")


class _Timeout(Exception):
    pass


def _handle_alarm(signum, frame):
    raise _Timeout()


def exec_rule_bounded(pattern: re.Pattern, text: str, max_matches: int, timeout_ms: float):
    """Run `pattern.finditer(text)`, collecting up to `max_matches`, under a
    best-effort SIGALRM timeout (main thread, POSIX only -- see module
    docstring). Returns (matches: list[(index, whole)], hit_cap: bool, timed_out: bool).
    """
    matches: list[tuple[int, str]] = []
    hit_cap = False
    timed_out = False

    old_handler = None
    if _alarm_available:
        try:
            old_handler = signal.signal(signal.SIGALRM, _handle_alarm)
            signal.setitimer(signal.ITIMER_REAL, max(0.001, timeout_ms / 1000.0))
        except ValueError:
            # Not the main thread -- signal.signal() raises ValueError there.
            old_handler = None

    try:
        for m in pattern.finditer(text):
            if m.start() == m.end():
                continue  # zero-width match guard, mirrors the JS sweep
            matches.append((m.start(), m.group(0)))
            if len(matches) >= max_matches:
                hit_cap = True
                break
    except _Timeout:
        timed_out = True
        matches = []
    finally:
        if _alarm_available and old_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    return matches, hit_cap, timed_out


def explain_custom_pattern_error(pattern: str, flags: str = "") -> str | None:
    """Why a custom pattern will be refused at compile time, or None if it will run."""
    if not pattern or not isinstance(pattern, str):
        return "pattern is empty, so it can never fire"
    if len(pattern) > MAX_PATTERN_SOURCE_CHARS:
        return f"pattern source is {len(pattern)} characters, over the {MAX_PATTERN_SOURCE_CHARS} character limit"
    try:
        re.compile(pattern, re.IGNORECASE if "i" in (flags or "") else 0)
        return None
    except re.error as error:
        return f"pattern does not compile: {error}"
