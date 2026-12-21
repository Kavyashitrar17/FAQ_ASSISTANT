"""
Unit tests for eval/evaluate_retrieval.py (no models, Ollama or vector store needed).

Run from the project root:
    python testing/test_eval_metrics.py
or:
    python -m pytest testing/test_eval_metrics.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import evaluate_retrieval as ev  # noqa: E402


def doc(question: str):
    return SimpleNamespace(metadata={"question": question})


def make_data(tmp: Path) -> Path:
    data = tmp / "data"
    data.mkdir()
    (data / "a.json").write_text(json.dumps({
        "service": "Prepaid",
        "topics": [{"name": "T", "questions": [
            {"question": "How do I recharge?", "answer": "Use the app."},
            {"question": "How do I check balance?", "answer": "Dial *121#."},
        ]}],
    }), encoding="utf-8")
    return data


def write_golden(tmp: Path, rows: list[list[str]]) -> Path:
    path = tmp / "golden.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "category", "expected_questions", "notes"])
        w.writerows(rows)
    return path


# ── metric functions ────────────────────────────────────────────────────────

def test_normalize_collapses_case_and_spaces():
    assert ev.normalize("  How  DO I\nrecharge? ") == "how do i recharge?"


def test_parse_expected_splits_on_double_bar():
    assert ev.parse_expected("A? || B?") == ["A?", "B?"]
    assert ev.parse_expected("") == []
    assert ev.parse_expected(" || ") == []


def test_first_relevant_rank():
    docs = [doc("x"), doc("Target"), doc("y")]
    assert ev.first_relevant_rank(docs, ["target"], depth=5) == 2
    assert ev.first_relevant_rank(docs, ["target"], depth=1) is None   # beyond depth
    assert ev.first_relevant_rank(docs, ["nope"], depth=5) is None
    assert ev.first_relevant_rank([], ["target"], depth=5) is None


def test_recall_and_mrr_hand_computed():
    ranks = [1, 3, None, 2]
    assert ev.recall_at_k(ranks, 1) == 0.25
    assert ev.recall_at_k(ranks, 3) == 0.75
    assert abs(ev.mrr(ranks) - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-12
    assert ev.recall_at_k([], 3) == 0.0 and ev.mrr([]) == 0.0


def test_wilson_interval_known_values():
    lo, hi = ev.wilson_interval(49, 50)
    assert abs(lo - 0.895) < 0.002 and abs(hi - 0.996) < 0.002
    assert ev.wilson_interval(0, 0) == (0.0, 0.0)


# ── golden loading ──────────────────────────────────────────────────────────

def test_load_golden_accepts_valid_and_rejects_invalid_rows():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        index = ev.load_faq_index(make_data(tmp))
        golden = write_golden(tmp, [
            ["g1", "recharge kaise karu", "hinglish", "How do I recharge?", ""],
            ["g2", "weather", "out-of-scope", "", ""],
            ["g3", "typo row", "typo", "How do I rechrge?", ""],                    # FAQ does not exist
            ["g4", "no expected", "paraphrase", "", ""],                            # needs an expected FAQ
            ["g1", "dup id", "paraphrase", "How do I recharge?", ""],               # duplicate id
            ["g5", "", "paraphrase", "How do I recharge?", ""],                     # empty query
            ["g6", "oos with label", "out-of-scope", "How do I recharge?", ""],     # oos must be empty
            ["g7", "two valid", "ambiguous", "How do I recharge? || how do i CHECK balance?", ""],
        ])
        rows, problems = ev.load_golden(golden, index)
        assert [r["id"] for r in rows] == ["g1", "g2", "g7"]
        assert len(problems) == 5
        assert any("g3" in p and "not found" in p for p in problems)
        assert rows[2]["expected"] == ["how do i recharge?", "how do i check balance?"]


def test_load_golden_missing_column_is_an_error():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        index = ev.load_faq_index(make_data(tmp))
        bad = tmp / "bad.csv"
        bad.write_text("id,query\ng1,hello\n", encoding="utf-8")
        try:
            ev.load_golden(bad, index)
        except ValueError as e:
            assert "missing columns" in str(e)
        else:
            raise AssertionError("expected ValueError")


# ── evaluation loop ─────────────────────────────────────────────────────────

ROWS = [
    {"id": "a", "query": "q1", "category": "x", "expected": ["t1"], "notes": ""},
    {"id": "b", "query": "q2", "category": "x", "expected": ["t2"], "notes": ""},
    {"id": "c", "query": "q3", "category": "y", "expected": ["t3"], "notes": ""},
    {"id": "d", "query": "oos", "category": "out-of-scope", "expected": [], "notes": ""},
]


def fake_retrieve(query):
    if query == "q1":      # A finds it at rank 1, B at rank 2
        return {"A": [doc("T1"), doc("z")], "B": [doc("z"), doc("T1")]}
    if query == "q2":      # A misses, B finds it at rank 3
        return {"A": [doc("z")], "B": [doc("z"), doc("z"), doc("T2")]}
    if query == "q3":
        raise RuntimeError("boom")   # an error counts as a miss and must not stop the run
    return {"A": [doc("z")], "B": [doc("z")]}  # out-of-scope


def test_evaluate_computes_metrics_and_handles_errors():
    res = ev.evaluate(ROWS, fake_retrieve, depth=5)
    assert res["n_scored"] == 3 and res["n_out_of_scope"] == 1
    assert len(res["errors"]) == 1 and res["errors"][0]["id"] == "c"
    a, b = res["summary"]["A"], res["summary"]["B"]
    assert a["n"] == 3 and b["n"] == 3
    assert abs(a["recall@1"] - 1 / 3) < 1e-12 and abs(a["recall@3"] - 1 / 3) < 1e-12
    assert abs(b["recall@1"] - 0) < 1e-12 and abs(b["recall@3"] - 2 / 3) < 1e-12
    assert abs(a["mrr@5"] - 1 / 3) < 1e-12
    assert abs(b["mrr@5"] - (1 / 2 + 1 / 3) / 3) < 1e-12
    assert res["by_category"]["x"]["B"]["recall@3"] == 1.0
    assert res["by_category"]["y"]["B"]["recall@3"] == 0.0


def test_out_of_scope_is_not_scored_but_top_result_is_kept():
    res = ev.evaluate(ROWS, fake_retrieve, depth=5)
    oos = next(r for r in res["per_query"] if r["id"] == "d")
    assert oos["ranks"] == {} and oos["top3"]["A"] == ["z"]


def test_depth_applies_to_every_configuration():
    res = ev.evaluate([ROWS[1]], fake_retrieve, depth=2)   # B's hit is at rank 3, beyond depth 2
    assert res["summary"]["B"]["recall@3"] == 0.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", name, "->", repr(exc))
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
