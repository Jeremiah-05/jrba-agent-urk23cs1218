<!-- AI-assisted (Antigravity), checked by me -->
# Kurinji Tiffin Service Support Agent (`jrba-agent-urk23cs1218`)

Customer support AI agent built with Python standard library + `pytest`, featuring BM25 policy retrieval (`rag.py`), schema-validated tools (`tools.py`), a multi-turn tool-calling agent loop with trace logging (`agent.py`), prompt-injection and financial guardrails (`guardrails.py`), an evaluation harness (`evals.py`), and fixed agent helper utilities (`agent_utils.py`).

## Setup

Create and activate a virtual environment, then install `pytest`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

*(On Linux/macOS, activate with `source .venv/bin/activate`.)*

Run the full test suite (`61` tests):

```powershell
python -m pytest -v
```

## Commands and Outputs

| Command | What it prints |
|---|---|
| `python rag.py "refund for late delivery"` | Top 3 policy chunks with BM25 scores: `5.619 refund_policy.md#2 Late delivery...`, `4.486 delivery_areas.md#3 We promise delivery...`, and `3.492 customer_reviews.md#2 Farook from RS Puram...` |
| `python agent.py --customer C106 "Where is my order KTS1013?" "It came very late. I want a refund."` | Turn 1: `Order KTS1013 (2 x Mini Tiffin, Rs 220) was delivered at 21:18, 33 minutes after the promised time 20:45.` (`[stop=final steps=2 tools=get_order]`). Turn 2: `Done! A refund of Rs 55 for order KTS1013 has been issued (reference RF-KTS1013).` (`[stop=final steps=4 tools=get_order,calculate_refund,issue_refund]`), and saves `out/trace.jsonl`. |
| `python evals.py` | Prints `E01 PASS`–`E10 PASS`, `E11 FAIL tools: expected get_order,calculate_refund,issue_refund got get_order`, `E12 FAIL answer: missing '160'`, and `Passed: 10/12 (83.3%)`, and writes `out/eval_report.json`. |

Tests run on GitHub Actions (.github/workflows/tests.yml) with python -m pytest -v.
