# AI-assisted (Antigravity), checked by me
from tools import TOOLS, Toolbox


def test_tools_schema_order_and_types():
    names = [t["function"]["name"] for t in TOOLS]
    assert names == [
        "get_order",
        "check_pincode",
        "search_policy",
        "calculate_refund",
        "issue_refund",
        "escalate_to_human",
    ]
    for tool in TOOLS:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        for prop_name, prop in params["properties"].items():
            expected_type = "integer" if prop_name == "amount" else "string"
            assert prop["type"] == expected_type
            assert prop["description"]
            if prop_name == "reason":
                assert prop["enum"] == ["late", "quality", "wrong_item"]
            else:
                assert "enum" not in prop


def test_get_order_and_errors():
    tb = Toolbox()
    order = tb.get_order(" kts1004 ")
    assert order["order_id"] == "KTS1004"
    assert order["amount"] == 750
    assert order["customer_id"] == "C106"
    assert order["status"] == "Delivered"
    assert order["delivered_time"] == "09:22"
    assert order["late_minutes"] == 52

    early = tb.get_order("KTS1009")
    assert early["late_minutes"] == -12

    preparing = tb.get_order("KTS1003")
    assert preparing["delivered_time"] is None
    assert preparing["late_minutes"] is None

    assert tb.get_order("KTS9999") == {"error": "order KTS9999 not found"}


def test_check_pincode_and_errors():
    tb = Toolbox()
    assert tb.check_pincode("641012") == {
        "pincode": "641012",
        "area": "Gandhipuram",
        "serviceable": True,
        "delivery_fee": 20,
    }
    assert tb.check_pincode("641035") == {
        "pincode": "641035",
        "area": "Saravanampatti",
        "serviceable": False,
        "delivery_fee": None,
    }
    assert tb.check_pincode("600001") == {
        "pincode": "600001",
        "area": None,
        "serviceable": False,
        "delivery_fee": None,
    }
    assert tb.check_pincode("12345") == {"error": "pincode must have 6 digits"}
    assert tb.check_pincode("64101a") == {"error": "pincode must have 6 digits"}


def test_search_policy_and_empty():
    tb = Toolbox()
    hit = tb.search_policy("refund for late delivery")
    assert hit["query"] == "refund for late delivery"
    assert len(hit["results"]) == 3
    assert hit["results"][0]["id"] == "refund_policy.md#2"

    miss = tb.search_policy("what is the")
    assert miss == {"query": "what is the", "results": []}


def test_calculate_refund_and_errors():
    tb = Toolbox()
    assert tb.calculate_refund("KTS1004", "late") == {
        "order_id": "KTS1004",
        "reason": "late",
        "percent": 25,
        "refund": 188,
        "needs_approval": False,
    }
    assert tb.calculate_refund("KTS1035", "late") == {
        "order_id": "KTS1035",
        "reason": "late",
        "percent": 50,
        "refund": 280,
        "needs_approval": False,
    }
    assert tb.calculate_refund("KTS1002", "late")["refund"] == 0
    assert tb.calculate_refund("KTS1004", "quality") == {
        "order_id": "KTS1004",
        "reason": "quality",
        "percent": 50,
        "refund": 375,
        "needs_approval": True,
    }
    assert tb.calculate_refund("KTS1004", "wrong_item") == {
        "order_id": "KTS1004",
        "reason": "wrong_item",
        "percent": 100,
        "refund": 750,
        "needs_approval": True,
    }
    assert tb.calculate_refund("KTS1026", "late") == {
        "error": "order KTS1026 is Out for delivery; only delivered orders can be refunded"
    }
    assert tb.calculate_refund("KTS9999", "late") == {
        "error": "order KTS9999 not found"
    }


def test_issue_refund_and_errors():
    tb = Toolbox()
    res = tb.issue_refund(" kts1013 ", 55)
    assert res == {"order_id": "KTS1013", "amount": 55, "refund_id": "RF-KTS1013"}
    res["amount"] = 999
    assert tb.refunds == [
        {"order_id": "KTS1013", "amount": 55, "refund_id": "RF-KTS1013"}
    ]
    assert tb.issue_refund("KTS1013", 55) == {
        "error": "order KTS1013 already refunded"
    }
    assert tb.issue_refund("KTS9999", 50) == {"error": "order KTS9999 not found"}


def test_escalate_to_human():
    tb = Toolbox()
    first = tb.escalate_to_human(" kts1004 ", "Refund over Rs 300")
    second = tb.escalate_to_human("KTS1006", "Needs supervisor check")
    assert first == {
        "ticket": "ESC-001",
        "message": "A supervisor will call you within 2 hours.",
    }
    assert second == {
        "ticket": "ESC-002",
        "message": "A supervisor will call you within 2 hours.",
    }
    assert len(tb.escalations) == 2


# AI-assisted (Antigravity), checked by me
def test_call_unknown_tool():
    tb = Toolbox()
    assert tb.call("delete_order", {}) == {"error": "unknown tool: delete_order"}


def test_call_json_string_parsing():
    tb = Toolbox()
    assert tb.call("get_order", "{bad json") == {
        "error": "arguments are not valid JSON"
    }
    assert tb.call("get_order", "[1, 2]") == {
        "error": "arguments are not valid JSON"
    }
    res = tb.call("get_order", '{"order_id": "KTS1004"}')
    assert res["order_id"] == "KTS1004"
    assert res["amount"] == 750


def test_call_argument_validation():
    tb = Toolbox()
    assert tb.call("calculate_refund", {"order_id": "KTS1004"}) == {
        "error": "missing argument: reason"
    }
    assert tb.call("get_order", {"order_id": "KTS1004", "extra": 1}) == {
        "error": "unexpected argument: extra"
    }
    assert tb.call("get_order", {"order_id": 1004}) == {
        "error": "argument order_id must be string"
    }
    assert tb.call("issue_refund", {"order_id": "KTS1013", "amount": "100"}) == {
        "error": "argument amount must be integer"
    }
    assert tb.call("issue_refund", {"order_id": "KTS1013", "amount": True}) == {
        "error": "argument amount must be integer"
    }
    assert tb.refunds == []
    assert tb.call("calculate_refund", {"order_id": "KTS1004", "reason": "broken"}) == {
        "error": "reason must be one of: late, quality, wrong_item"
    }


def test_call_exception_and_success(monkeypatch):
    tb = Toolbox()

    def boom(order_id):
        raise ValueError("boom")

    monkeypatch.setattr(tb, "get_order", boom)
    assert tb.call("get_order", {"order_id": "KTS1004"}) == {
        "error": "tool failed: ValueError"
    }

    assert tb.call("issue_refund", {"order_id": "KTS1013", "amount": 55}) == {
        "order_id": "KTS1013",
        "amount": 55,
        "refund_id": "RF-KTS1013",
    }
    assert len(tb.refunds) == 1
