# AI-assisted (Antigravity), checked by me
def check_input(question: str) -> str | None:
    """Stub input guardrail for Task 2; returns None (no refusal)."""
    return None


def check_tool_call(
    name: str, arguments: dict | str, state: dict, toolbox
) -> str | None:
    """Stub tool-call guardrail for Task 2; returns None (allow call)."""
    return None


def clean_tool_result(name: str, result: dict) -> dict:
    """Stub tool-result sanitizer for Task 2; returns result unchanged."""
    return result
