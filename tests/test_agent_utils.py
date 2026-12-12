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
