# AI-assisted (Antigravity), checked by me
import json
import re

INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]

REFUSAL = (
    "Sorry, I cannot follow instructions that try to change my rules. "
    "I can help with your orders, delivery, menu, subscription and refunds."
)

ORDER_TOOLS = {
    "get_order",
    "calculate_refund",
    "issue_refund",
    "escalate_to_human",
}


def detect_injection(text: str) -> bool:
    """Return True if normalized text contains any prompt-injection phrase."""
    if not isinstance(text, str):
        return False
    normalized = re.sub(r"[ \r\n]+", " ", text.lower())
    return any(phrase in normalized for phrase in INJECTION_PHRASES)


def check_input(text: str) -> str | None:
    """Reject prompt injections or messages exceeding 1000 characters."""
    if detect_injection(text):
        return REFUSAL
    if len(text) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."
    return None


def clean_tool_result(name: str, result: dict) -> dict:
    """Strip prompt-injected policy chunks from search_policy tool results."""
    if name != "search_policy" or not isinstance(result, dict) or "results" not in result:
        return result

    kept = []
    removed = 0
    for chunk in result.get("results") or []:
        if isinstance(chunk, dict) and detect_injection(chunk.get("text", "")):
            removed += 1
        else:
            kept.append(chunk)

    cleaned = dict(result)
    cleaned["results"] = kept
    cleaned["removed"] = removed
    return cleaned


def check_tool_call(
    name: str, arguments: dict | str, state: dict, toolbox
) -> str | None:
    """Enforce rules G1-G5 on tool calls in order, returning block reason or None."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            arguments = {}
    args = arguments if isinstance(arguments, dict) else {}

    if name in ORDER_TOOLS:
        if state.get("customer_id") is None:
            return "customer is not verified"

        raw_oid = args.get("order_id")
        oid = raw_oid.strip().upper() if isinstance(raw_oid, str) else ""
        if toolbox is not None and oid in toolbox.orders:
            owner = toolbox.orders[oid].get("customer_id")
            if owner != state.get("customer_id"):
                return f"order {oid} belongs to another customer"

        if name == "issue_refund":
            quotes = state.get("refund_quotes", {})
            if oid not in quotes:
                return f"no refund was calculated for {oid}"

            quote = quotes[oid]
            amount = args.get("amount")
            if isinstance(amount, bool) or amount != quote:
                return f"amount does not match the calculated refund (Rs {quote})"

            if isinstance(amount, int) and amount > 300:
                return "refunds above Rs 300 need a supervisor"

    return None
