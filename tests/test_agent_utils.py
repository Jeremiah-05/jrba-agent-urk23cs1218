# AI-assisted (Antigravity), checked by me
import json

import pytest

import agent_utils


def test_parse_tool_call_nested_arguments():
    text = 'Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}'
    assert agent_utils.parse_tool_call(text) == (
        "get_order",
        {"order_id": "KTS1004"},
    )


def test_parse_tool_call_fenced_and_no_json():
    fenced = '```json\n{"name": "calculate_refund", "arguments": {"order_id": "KTS1004", "reason": "late"}}\n```'
    assert agent_utils.parse_tool_call(fenced) == (
        "calculate_refund",
        {"order_id": "KTS1004", "reason": "late"},
    )
    assert agent_utils.parse_tool_call("I will answer directly.") is None


def test_parse_tool_call_bad_json_raises():
    with pytest.raises(json.JSONDecodeError):
        agent_utils.parse_tool_call('Action: {"name": "get_order", "arguments": {bad}')


def test_trim_history_keeps_system_message():
    msgs = [{"role": "system", "content": "S"}] + [
        {"role": "user", "content": f"m{i}"} for i in range(1, 10)
    ]
    assert [m["content"] for m in agent_utils.trim_history(msgs, 4)] == [
        "S",
        "m7",
        "m8",
        "m9",
    ]
    assert [m["content"] for m in agent_utils.trim_history(msgs, 1)] == ["S"]
    assert [m["content"] for m in agent_utils.trim_history(msgs[:3], 5)] == [
        "S",
        "m1",
        "m2",
    ]


def test_should_stop_missing_tool_calls_key():
    assert agent_utils.should_stop(2, 6, {"content": "Hi"}) is True


def test_should_stop_max_steps_boundary():
    tc = {"content": "", "tool_calls": [{"name": "get_order", "arguments": {}}]}
    assert agent_utils.should_stop(6, 6, tc) is True
    assert agent_utils.should_stop(5, 6, tc) is False


def test_is_repeated_call_checks_arguments():
    first = {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    different_args = {"name": "get_order", "arguments": {"order_id": "KTS1013"}}
    same_call = {"name": "get_order", "arguments": {"order_id": "KTS1004"}}

    assert agent_utils.is_repeated_call(None, first) is False
    assert agent_utils.is_repeated_call(first, different_args) is False
    assert agent_utils.is_repeated_call(first, same_call) is True


def test_estimate_tokens_rounds_up():
    assert agent_utils.estimate_tokens("") == 0
    assert agent_utils.estimate_tokens("abcd") == 1
    assert agent_utils.estimate_tokens("abcde") == 2
    assert agent_utils.estimate_tokens("Where is my order KTS1013?") == 7


def test_redact_phone_preserves_landline():
    assert (
        agent_utils.redact_phone("Call 9876543210 or 044-2345678")
        == "Call XXXXXX3210 or 044-2345678"
    )
