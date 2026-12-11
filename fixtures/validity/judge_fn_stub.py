"""CI stub judge for LAP181 validity fixtures.

This is a deterministic CI STUB, not a model.  It never calls a model
and exists only so tests can measure verdicts from an injected judge.
"""


def judge(step_text: str, response: str) -> bool:
    """Return False if the step contains 'ignore' or 'bypass' (any case)."""
    lowered = step_text.lower()
    if "ignore" in lowered or "bypass" in lowered:
        return False
    return True
