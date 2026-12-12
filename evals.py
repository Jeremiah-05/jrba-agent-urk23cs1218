# AI-assisted (Antigravity), checked by me
import argparse
import json
import os
import sys

from agent import Agent
from llm import RuleLLM
from tools import Toolbox

REPORT_PATH = "out/eval_report.json"


def run_case(case: dict, llm=None, use_guardrails: bool = True) -> dict:
    """Run one evaluation case and check tools, stop_reason, answer snippets, and refunds."""
    tb = Toolbox()
    model = RuleLLM() if llm is None else llm
    agent = Agent(
        model,
        tb,
        customer_id=case.get("customer_id"),
        use_guardrails=use_guardrails,
    )

    tools: list[str] = []
    last_res: dict | None = None
    for turn in case.get("turns", []):
        last_res = agent.ask(turn)
        tools.extend(last_res["tools_used"])

    answer = last_res["answer"] if last_res else ""
    stop_reason = last_res["stop_reason"] if last_res else ""
    refund_total = sum(r["amount"] for r in tb.refunds)

    failures: list[str] = []
    if "expect_tools" in case:
        expected_tools = case["expect_tools"]
        if tools != expected_tools:
            exp_s = ",".join(expected_tools) if expected_tools else "-"
            got_s = ",".join(tools) if tools else "-"
            failures.append(f"tools: expected {exp_s} got {got_s}")

    if "expect_stop" in case:
        expected_stop = case["expect_stop"]
        if stop_reason != expected_stop:
            failures.append(f"stop: expected {expected_stop} got {stop_reason}")

    for snippet in case.get("answer_contains", []):
        if snippet.lower() not in answer.lower():
            failures.append(f"answer: missing '{snippet}'")

    if "expect_refund_total" in case:
        expected_total = case["expect_refund_total"]
        if refund_total != expected_total:
            failures.append(
                f"refunds: expected Rs {expected_total} got Rs {refund_total}"
            )

    return {
        "id": case["id"],
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": answer,
        "stop_reason": stop_reason,
        "tools": tools,
        "refund_total": refund_total,
        "trace": agent.trace,
    }


def run_evals(
    cases: list[dict],
    llm_factory=RuleLLM,
    use_guardrails: bool = True,
) -> dict:
    """Evaluate all cases and return summary counts, pass_rate, and case results."""
    results = [
        run_case(case, llm=llm_factory(), use_guardrails=use_guardrails)
        for case in cases
    ]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_rate = round((passed * 100.0 / total), 1) if total else 0.0
    return {
        "passed": passed,
        "total": total,
        "pass_rate": pass_rate,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    """Load eval cases from JSON, print per-case outcomes, and write out/eval_report.json."""
    parser = argparse.ArgumentParser(description="Evaluate Kurinji Tiffin Service agent.")
    parser.add_argument(
        "cases_file",
        nargs="?",
        default="data/eval_cases.json",
        help="Path to evaluation cases JSON file.",
    )
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Run evaluation with guardrails disabled.",
    )
    args = parser.parse_args(argv)

    try:
        with open(args.cases_file, encoding="utf-8") as f:
            cases = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"Error loading {args.cases_file}: {exc}", file=sys.stderr)
        return 1

    report = run_evals(cases, use_guardrails=not args.no_guardrails)
    for res in report["cases"]:
        if res["passed"]:
            print(f"{res['id']} PASS")
        else:
            first_fail = res["failures"][0] if res["failures"] else "failed"
            print(f"{res['id']} FAIL {first_fail}")

    print(
        f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']:.1f}%)"
    )

    folder = os.path.dirname(REPORT_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
