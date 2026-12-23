"""
refusal_check.py - does the live chatbot refuse what it should, and answer
what it should?

For every labelled query (default: golden.csv and heldout.csv) it asks the
RUNNING backend (uvicorn must be up) and checks whether the reply is a
refusal. Reports two numbers - they must be read together:

  correct refusals : of the queries with NO answer in the FAQ (out-of-scope,
                     not-in-faq), how many were refused
  false refusals   : of the queries that DO have an FAQ answer, how many
                     were wrongly refused

"too-vague" rows are excluded: either a clarifying question or a refusal
is acceptable there. Run it on the same commit as the retrieval evaluation.

Usage (backend running):
    python -m eval.refusal_check
    python -m eval.refusal_check --files eval/heldout.csv --limit 30
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.api_client import ask, is_refusal  # noqa: E402
from eval.evaluate_retrieval import DATA_DIR, load_faq_index, load_golden  # noqa: E402

SHOULD_REFUSE = {"out-of-scope", "not-in-faq"}
SKIP = {"too-vague"}
DEFAULT_FILES = [ROOT / "eval" / "golden.csv", ROOT / "eval" / "heldout.csv"]
RESULTS_PATH = ROOT / "eval" / "results" / "refusal_latest.json"


def score(records: list[dict]) -> dict:
    """records: [{category, refused}] -> counts and rates (pure, unit-tested)."""
    should = [r for r in records if r["category"] in SHOULD_REFUSE]
    should_not = [r for r in records if r["category"] not in SHOULD_REFUSE | SKIP]
    correct = sum(1 for r in should if r["refused"])
    false = sum(1 for r in should_not if r["refused"])
    return {
        "should_refuse_n": len(should),
        "correct_refusals": correct,
        "correct_refusal_rate": correct / len(should) if should else float("nan"),
        "should_answer_n": len(should_not),
        "false_refusals": false,
        "false_refusal_rate": false / len(should_not) if should_not else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--files", nargs="+", type=Path, default=DEFAULT_FILES)
    p.add_argument("--limit", type=int, default=0, help="only the first N rows per file (quick check)")
    p.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = p.parse_args(argv)

    faq_index = load_faq_index(DATA_DIR)
    records: list[dict] = []
    for path in args.files:
        rows, problems = load_golden(path, faq_index)
        for prob in problems:
            print("SKIPPED INVALID ROW", prob)
        if args.limit:
            rows = rows[: args.limit]
        for row in rows:
            try:
                reply = ask(row["query"], args.base_url)
            except Exception as exc:  # keep going
                print(f"[{path.name} {row['id']}] ERROR {exc!r}")
                continue
            refused = is_refusal(reply["answer"])
            records.append({
                "file": path.name, "id": row["id"], "query": row["query"],
                "category": row["category"], "refused": refused,
                "answer": reply["answer"][:300],
            })
            print(f"[{path.name} {row['id']}] {'REFUSED' if refused else 'answered'}  {row['category']:<12} {row['query']}")

    if not records:
        print("No answers collected. Is the backend running?")
        return 2

    result = score(records)
    print("\n" + "=" * 70)
    print(f"Run time                : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Correct refusals        : {result['correct_refusals']}/{result['should_refuse_n']} "
          f"({result['correct_refusal_rate']:.1%})  [out-of-scope + not-in-faq]")
    print(f"False refusals          : {result['false_refusals']}/{result['should_answer_n']} "
          f"({result['false_refusal_rate']:.1%})  [queries that have an FAQ answer]")
    print("\nWrongly answered (should have refused):")
    for r in records:
        if r["category"] in SHOULD_REFUSE and not r["refused"]:
            print(f"  [{r['file']} {r['id']}] {r['query']!r} -> {r['answer'][:90]!r}")
    print("\nWrongly refused (should have answered):")
    for r in records:
        if r["category"] not in SHOULD_REFUSE | SKIP and r["refused"]:
            print(f"  [{r['file']} {r['id']}] {r['query']!r}")
    print("=" * 70)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": result, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
