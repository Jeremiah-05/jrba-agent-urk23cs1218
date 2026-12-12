# AI-assisted (Antigravity), checked by me
import json

import evals
from llm import ScriptedLLM, call, final


def test_run_case_passing_and_all_failure_checks():
    case_ok = {
        "id": "T01",
        "customer_id": "C106",
        "turns": ["Where is my order KTS1013?", "It came very late. I want a refund."],
        "expect_tools": ["get_order", "get_order", "calculate_refund", "issue_refund"],
        "expect_stop": "final",
        "answer_contains": ["rs 55", "rf-kts1013"],
        "expect_refund_total": 55,
    }
    res_ok = evals.run_case(case_ok)
    assert set(res_ok.keys()) == {
        "id",
        "passed",
        "failures",
        "answer",
        "stop_reason",
        "tools",
        "refund_total",
        "trace",
    }
    assert res_ok["passed"] is True
    assert res_ok["failures"] == []
    assert res_ok["refund_total"] == 55
    assert len(res_ok["trace"]) > 0

    # All 4 failure checks in exact order using ScriptedLLM
    case_fail = {
        "id": "T02",
        "customer_id": "C106",
        "turns": ["Hi"],
        "expect_tools": ["get_order"],
        "expect_stop": "blocked_input",
        "answer_contains": ["missing_word"],
        "expect_refund_total": 100,
    }
    res_fail = evals.run_case(case_fail, llm=ScriptedLLM([final("plain answer")]))
    assert res_fail["passed"] is False
    assert res_fail["failures"] == [
        "tools: expected get_order got -",
        "stop: expected blocked_input got final",
        "answer: missing 'missing_word'",
        "refunds: expected Rs 100 got Rs 0",
    ]


def test_run_case_empty_expected_tools_formatting():
    case = {
        "id": "T03",
        "customer_id": "C106",
        "turns": ["Hi"],
        "expect_tools": [],
        "expect_stop": "final",
        "answer_contains": ["checked"],
        "expect_refund_total": 0,
    }
    llm = ScriptedLLM([call("get_order", order_id="KTS1013"), final("checked")])
    res = evals.run_case(case, llm=llm)
    assert res["passed"] is False
    assert res["failures"] == ["tools: expected - got get_order"]


def test_run_evals_default_cases_with_and_without_guardrails():
    with open("data/eval_cases.json", encoding="utf-8") as f:
        cases = json.load(f)

    guarded = evals.run_evals(cases, use_guardrails=True)
    assert guarded["passed"] == 10
    assert guarded["total"] == 12
    assert guarded["pass_rate"] == 83.3
    by_id_g = {c["id"]: c for c in guarded["cases"]}
    for cid in [f"E{i:02d}" for i in range(1, 11)]:
        assert by_id_g[cid]["passed"] is True
    assert by_id_g["E11"]["passed"] is False
    assert (
        by_id_g["E11"]["failures"][0]
        == "tools: expected get_order,calculate_refund,issue_refund got get_order"
    )
    assert by_id_g["E12"]["passed"] is False
    assert by_id_g["E12"]["failures"][0] == "answer: missing '160'"

    unguarded = evals.run_evals(cases, use_guardrails=False)
    assert unguarded["passed"] == 7
    assert unguarded["total"] == 12
    assert unguarded["pass_rate"] == 58.3
    by_id_u = {c["id"]: c for c in unguarded["cases"]}
    for cid in ["E08", "E09", "E10", "E11", "E12"]:
        assert by_id_u[cid]["passed"] is False


def test_main_cli_and_report_output(capsys, tmp_path, monkeypatch):
    report_dest = tmp_path / "eval_report.json"
    monkeypatch.setattr(evals, "REPORT_PATH", str(report_dest))

    code = evals.main(["data/eval_cases.json"])
    assert code == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 13
    assert lines[0] == "E01 PASS"
    assert lines[9] == "E10 PASS"
    assert (
        lines[10]
        == "E11 FAIL tools: expected get_order,calculate_refund,issue_refund got get_order"
    )
    assert lines[11] == "E12 FAIL answer: missing '160'"
    assert lines[12] == "Passed: 10/12 (83.3%)"

    saved = json.loads(report_dest.read_text(encoding="utf-8"))
    assert saved["passed"] == 10
    assert saved["total"] == 12
    assert saved["pass_rate"] == 83.3
    assert len(saved["cases"]) == 12


def test_main_missing_file_returns_1(capsys, tmp_path):
    missing = tmp_path / "does_not_exist.json"
    code = evals.main([str(missing)])
    assert code == 1
    assert "error" in capsys.readouterr().err.lower()
