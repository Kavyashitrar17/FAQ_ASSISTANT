"""
latency_benchmark.py - measure how long answers take on the RUNNING backend.

Sends in-scope queries from the labelled files, each in a fresh conversation
(so nothing is cached or reused), and reports P50 / P95 for:
  first_token_s : time until the first token arrives (what the user feels)
  total_s       : time until the answer is complete

Report the model and hardware next to the numbers - they depend on both.
The first request after startup loads models; use --warmup 1 (default).

Usage (backend running):
    python -m eval.latency_benchmark --n 30
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.api_client import ask, summarise  # noqa: E402
from eval.evaluate_retrieval import DATA_DIR, NO_ANSWER_CATEGORIES, load_faq_index, load_golden  # noqa: E402

DEFAULT_FILES = [ROOT / "eval" / "golden.csv", ROOT / "eval" / "heldout.csv"]
RESULTS_PATH = ROOT / "eval" / "results" / "latency_latest.json"


def pick_queries(files: list[Path], n: int) -> list[str]:
    """Distinct in-scope queries, spread evenly across the files."""
    faq_index = load_faq_index(DATA_DIR)
    seen, queries = set(), []
    for path in files:
        rows, _ = load_golden(path, faq_index)
        for row in rows:
            if row["category"] in NO_ANSWER_CATEGORIES or row["query"] in seen:
                continue
            seen.add(row["query"])
            queries.append(row["query"])
    if n and len(queries) > n:
        step = len(queries) / n
        queries = [queries[int(i * step)] for i in range(n)]
    return queries


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--files", nargs="+", type=Path, default=DEFAULT_FILES)
    p.add_argument("--n", type=int, default=30, help="how many queries to time")
    p.add_argument("--warmup", type=int, default=1, help="untimed requests first")
    p.add_argument("--label", default="", help="e.g. 'llama3.2:3b on i5 CPU' - stored with the result")
    p.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = p.parse_args(argv)

    queries = pick_queries(args.files, args.n)
    if not queries:
        print("No queries to time.")
        return 2

    for q in queries[: args.warmup]:
        print(f"warm-up: {q}")
        try:
            ask(q, args.base_url)
        except Exception as exc:
            print("Cannot reach the backend:", repr(exc))
            return 2

    first, total, rows = [], [], []
    for i, q in enumerate(queries, 1):
        try:
            r = ask(q, args.base_url)
        except Exception as exc:
            print(f"[{i}/{len(queries)}] ERROR {exc!r}")
            continue
        first.append(r["first_token_s"])
        total.append(r["total_s"])
        rows.append({"query": q, "first_token_s": round(r["first_token_s"], 3), "total_s": round(r["total_s"], 3)})
        print(f"[{i}/{len(queries)}] first={r['first_token_s']:.1f}s total={r['total_s']:.1f}s  {q}")

    result = {
        "run_time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "label": args.label,
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
        "first_token_s": summarise(first),
        "total_s": summarise(total),
        "queries": rows,
    }
    print("\n" + "=" * 60)
    print(f"{args.label or '(no label)'} | {result['machine']}")
    for key in ("first_token_s", "total_s"):
        s = result[key]
        print(f"{key:<14} n={s['n']:<3} P50={s['p50']:>7.2f}s  P95={s['p95']:>7.2f}s  max={s['max']:>7.2f}s")
    print("=" * 60)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
