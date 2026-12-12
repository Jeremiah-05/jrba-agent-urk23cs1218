# AI-assisted (Antigravity), checked by me
import csv
import json
import os
import re

from rag import PolicySearch

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, such as KTS1004.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_pincode",
            "description": "Check whether a 6-digit pincode is serviceable and get its delivery fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {
                        "type": "string",
                        "description": "6-digit postal pincode.",
                    }
                },
                "required": ["pincode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search store policy documents for a question or topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query describing the policy question.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate eligible refund amount and whether supervisor approval is needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, such as KTS1004.",
                    },
                    "reason": {
                        "type": "string",
                        "enum": ["late", "quality", "wrong_item"],
                        "description": "Reason for the refund request.",
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Record and issue a refund for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, such as KTS1013.",
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Refund amount in rupees.",
                    },
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate an order issue to a human supervisor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, such as KTS1004.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of why supervisor review is needed.",
                    },
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]


def _to_minutes(hhmm: str) -> int:
    """Convert an HH:MM string into minutes since midnight."""
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


# AI-assisted (Antigravity), checked by me
class Toolbox:
    """Loads order/zone data and provides tool methods for the support agent."""

    def __init__(self, data_dir: str = "data", docs_dir: str = "docs") -> None:
        """Load orders and delivery zones from CSVs and initialize policy search."""
        with open(os.path.join(data_dir, "orders.csv"), encoding="utf-8", newline="") as f:
            self.orders = {row["order_id"]: row for row in csv.DictReader(f)}
        with open(os.path.join(data_dir, "zones.csv"), encoding="utf-8", newline="") as f:
            self.zones = {row["pincode"]: row for row in csv.DictReader(f)}
        self.search = PolicySearch(docs_dir)
        self.refunds: list[dict] = []
        self.escalations: list[dict] = []

    def get_order(self, order_id: str) -> dict:
        """Return normalized order details and delivery delay, or an error dict."""
        oid = order_id.strip().upper()
        row = self.orders.get(oid)
        if row is None:
            return {"error": f"order {oid} not found"}

        delivered = row["delivered_time"].strip() or None
        late_minutes = (
            _to_minutes(delivered) - _to_minutes(row["promised_time"])
            if delivered is not None
            else None
        )
        return {
            "order_id": row["order_id"],
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": delivered,
            "late_minutes": late_minutes,
        }

    def check_pincode(self, pincode: str) -> dict:
        """Validate a 6-digit pincode and return serviceability and delivery fee."""
        code = pincode.strip()
        if not re.fullmatch(r"[0-9]{6}", code):
            return {"error": "pincode must have 6 digits"}

        row = self.zones.get(code)
        if row is None:
            return {
                "pincode": code,
                "area": None,
                "serviceable": False,
                "delivery_fee": None,
            }

        serviceable = row["serviceable"].strip().lower() == "yes"
        fee_text = row["delivery_fee"].strip()
        delivery_fee = int(fee_text) if (serviceable and fee_text) else None
        return {
            "pincode": code,
            "area": row["area"],
            "serviceable": serviceable,
            "delivery_fee": delivery_fee,
        }

    def search_policy(self, query: str) -> dict:
        """Search policy chunks for query and return up to 3 BM25 matches."""
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id: str, reason: str) -> dict:
        """Compute refund percentage, rounded amount, and supervisor approval flag."""
        order = self.get_order(order_id)
        if "error" in order:
            return order
        if order["status"] != "Delivered":
            return {
                "error": f"order {order['order_id']} is {order['status']}; only delivered orders can be refunded"
            }

        if reason == "late":
            late = order["late_minutes"] or 0
            percent = 50 if late >= 60 else (25 if late >= 30 else 0)
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            return {"error": f"invalid reason {reason}"}

        refund = (order["amount"] * percent + 50) // 100
        return {
            "order_id": order["order_id"],
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > 300,
        }

    def issue_refund(self, order_id: str, amount: int) -> dict:
        """Record a refund for an order if it exists and has not been refunded yet."""
        oid = order_id.strip().upper()
        if oid not in self.orders:
            return {"error": f"order {oid} not found"}
        if any(r["order_id"] == oid for r in self.refunds):
            return {"error": f"order {oid} already refunded"}

        record = {"order_id": oid, "amount": amount, "refund_id": f"RF-{oid}"}
        self.refunds.append(record)
        return dict(record)

    def escalate_to_human(self, order_id: str, summary: str) -> dict:
        """Create a sequential supervisor escalation ticket and return ticket details."""
        oid = order_id.strip().upper()
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append(
            {"ticket": ticket, "order_id": oid, "summary": summary}
        )
        return {
            "ticket": ticket,
            "message": "A supervisor will call you within 2 hours.",
        }

    # AI-assisted (Antigravity), checked by me
    def call(self, name: str, arguments: dict | str) -> dict:
        """Validate arguments against TOOLS schema and execute the named tool safely."""
        schema = next(
            (t["function"] for t in TOOLS if t["function"]["name"] == name),
            None,
        )
        if schema is None:
            return {"error": f"unknown tool: {name}"}

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, TypeError):
                return {"error": "arguments are not valid JSON"}

        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}

        params = schema["parameters"]
        props = params["properties"]
        for req in params.get("required", []):
            if req not in arguments:
                return {"error": f"missing argument: {req}"}

        for arg_name, value in arguments.items():
            if arg_name not in props:
                return {"error": f"unexpected argument: {arg_name}"}
            prop = props[arg_name]
            expected_type = prop["type"]
            if expected_type == "string" and not isinstance(value, str):
                return {"error": f"argument {arg_name} must be string"}
            if expected_type == "integer" and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                return {"error": f"argument {arg_name} must be integer"}
            if "enum" in prop and value not in prop["enum"]:
                allowed = ", ".join(prop["enum"])
                return {"error": f"{arg_name} must be one of: {allowed}"}

        try:
            return getattr(self, name)(**arguments)
        except Exception as exc:
            return {"error": f"tool failed: {type(exc).__name__}"}
