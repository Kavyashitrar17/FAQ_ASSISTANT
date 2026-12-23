"""
Retrieval evaluation for the Airtel FAQ Assistant.

Run from anywhere:
    python eval/evaluate_retrieval.py
    python eval/evaluate_retrieval.py --strict          # fail if any golden row is invalid

What it measures
----------------
For every query in eval/golden.csv it runs the project's own retrieval
functions and records the rank of the first correct FAQ in four configurations:

    FAISS only            semantic_search(query)
    BM25 only             keyword_search(query)
    Hybrid RRF            reciprocal_rank_fusion(faiss, bm25)
    Hybrid RRF + rerank   rerank(query, hybrid)          <- cross-encoder is called

Metrics: Recall@1, Recall@3 and MRR@K, where K = settings.final_top_k (5).
All four configurations are cut to the same depth K so the numbers are comparable.
The reranker only returns K documents, so MRR is MRR@K for every configuration.

What it deliberately does NOT do
--------------------------------
* It never passes a service filter. The correct service is not given to the search.
* It evaluates the query as typed. Query rewriting, slot memory, intent
  classification and follow-up turns are not part of this measurement.
* Out-of-scope rows (no expected FAQ) are excluded from Recall and MRR. Their top
  result is listed so you can inspect it by hand.

Pure helper functions at the top do not import the backend, so they can be tested
without models. The backend is imported only inside build_retriever().
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "eval" / "golden.csv"
DATA_DIR = ROOT / "data"
RESULTS_PATH = ROOT / "eval" / "results" / "latest.json"

CONFIG_ORDER = ["FAISS only", "BM25 only", "Hybrid RRF", "Hybrid RRF + rerank"]
OUT_OF_SCOPE = "out-of-scope"
# Categories whose correct behaviour is "no FAQ answers this": not scored for
# retrieval; the top result is only listed for manual inspection and the
# refusal behaviour is measured by eval/refusal_check.py.
#   out-of-scope - not about Airtel (weather, cricket) or a competitor
#   not-in-faq   - about Airtel but no FAQ in data/ answers it
#   too-vague    - needs a clarifying question ("help me", "not working")
NO_ANSWER_CATEGORIES = {OUT_OF_SCOPE, "not-in-faq", "too-vague"}
SEPARATOR = "||"


# ── Text and data helpers (no backend needed) ───────────────────────────────

def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so tiny formatting differences don't matter."""
    return " ".join(str(text).lower().split())


def load_faq_index(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    """Map normalised FAQ question -> {question, service, source_file}."""
    index: dict[str, dict] = {}
    for path in sorted(Path(data_dir).glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for topic in data.get("topics", []):
            for faq in topic.get("questions", []):
                if not isinstance(faq, dict):
                    continue
                question = faq.get("question", "").strip()
                if question and faq.get("answer", "").strip():
                    index[normalize(question)] = {
                        "question": question,
                        "service": data.get("service", "Unknown"),
                        "source_file": path.name,
                    }
    return index


def parse_expected(cell: str) -> list[str]:
    """Split the expected_questions cell on '||'. Empty cell -> empty list."""
    return [part.strip() for part in (cell or "").split(SEPARATOR) if part.strip()]


def load_golden(golden_path: Path, faq_index: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """
    Read the golden CSV. Returns (rows, problems).

    rows     - valid rows, each with 'expected' (list of normalised questions)
    problems - one human-readable line per invalid row; those rows are excluded
    """
    rows: list[dict] = []
    problems: list[str] = []
    seen_ids: set[str] = set()

    with open(golden_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"id", "query", "category", "expected_questions"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{golden_path} is missing columns: {sorted(missing)}")

        for line_no, raw in enumerate(reader, start=2):
            row_id = (raw.get("id") or "").strip() or f"line{line_no}"
            query = (raw.get("query") or "").strip()
            category = (raw.get("category") or "").strip()
            expected_raw = parse_expected(raw.get("expected_questions") or "")

            if row_id in seen_ids:
                problems.append(f"[{row_id}] duplicate id")
                continue
            seen_ids.add(row_id)

            if not query:
                problems.append(f"[{row_id}] empty query")
                continue
            if not category:
                problems.append(f"[{row_id}] empty category")
                continue

            expected: list[str] = []
            bad = [q for q in expected_raw if normalize(q) not in faq_index]
            if bad:
                for q in bad:
                    problems.append(f"[{row_id}] expected FAQ not found in data/: {q!r}")
                continue
            expected = [normalize(q) for q in expected_raw]

            if category not in NO_ANSWER_CATEGORIES and not expected:
                problems.append(f"[{row_id}] category {category!r} needs at least one expected FAQ")
                continue
            if category in NO_ANSWER_CATEGORIES and expected:
                problems.append(f"[{row_id}] {category} rows must have no expected FAQ")
                continue

            rows.append({
                "id": row_id,
                "query": query,
                "category": category,
                "expected": expected,
                "notes": (raw.get("notes") or "").strip(),
            })
    return rows, problems


# ── Metrics ──────────────────────────────────────────────────────────────────

def doc_question(doc) -> str:
    """The FAQ question stored in a retrieved document's metadata, normalised."""
    metadata = getattr(doc, "metadata", None) or {}
    return normalize(metadata.get("question", ""))


def first_relevant_rank(docs: list, expected: list[str], depth: int) -> int | None:
    """1-based rank of the first retrieved doc whose question is expected, within depth."""
    expected_set = set(expected)
    for rank, doc in enumerate(docs[:depth], start=1):
        if doc_question(doc) in expected_set:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Shows how uncertain a small N is."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


# ── Evaluation loop ──────────────────────────────────────────────────────────

def evaluate(rows: list[dict], retrieve, depth: int) -> dict:
    """
    Run every row through `retrieve(query) -> {config_name: [docs]}`.

    Returns per-query records plus aggregate metrics. A retrieval error is recorded
    and counted as a miss for that query; it never stops the run.
    """
    scored = [r for r in rows if r["category"] not in NO_ANSWER_CATEGORIES]
    out_of_scope = [r for r in rows if r["category"] in NO_ANSWER_CATEGORIES]

    per_query: list[dict] = []
    errors: list[dict] = []
    configs: list[str] = []

    for row in rows:
        try:
            results = retrieve(row["query"])
        except Exception as exc:  # keep going; report at the end
            errors.append({"id": row["id"], "query": row["query"], "error": repr(exc)})
            results = {}

        for name in results:
            if name not in configs:
                configs.append(name)

        record = {
            "id": row["id"],
            "query": row["query"],
            "category": row["category"],
            "expected": row["expected"],
            "ranks": {},
            "top3": {},
        }
        for name, docs in results.items():
            record["top3"][name] = [doc_question(d) for d in docs[:3]]
            if row["category"] not in NO_ANSWER_CATEGORIES:
                record["ranks"][name] = first_relevant_rank(docs, row["expected"], depth)
        per_query.append(record)

    by_id = {r["id"]: r for r in per_query}
    summary: dict[str, dict] = {}
    by_category: dict[str, dict[str, dict]] = {}

    for name in configs:
        ranks = [by_id[r["id"]]["ranks"].get(name) for r in scored]
        hits3 = sum(1 for x in ranks if x is not None and x <= 3)
        low, high = wilson_interval(hits3, len(ranks))
        summary[name] = {
            "n": len(ranks),
            "recall@1": recall_at_k(ranks, 1),
            "recall@3": recall_at_k(ranks, 3),
            f"mrr@{depth}": mrr(ranks),
            "recall@3_ci95": [low, high],
        }
        for category in sorted({r["category"] for r in scored}):
            cat_ranks = [by_id[r["id"]]["ranks"].get(name) for r in scored if r["category"] == category]
            by_category.setdefault(category, {})[name] = {
                "n": len(cat_ranks),
                "recall@3": recall_at_k(cat_ranks, 3),
            }

    return {
        "configs": configs,
        "depth": depth,
        "n_scored": len(scored),
        "n_out_of_scope": len(out_of_scope),
        "summary": summary,
        "by_category": by_category,
        "per_query": per_query,
        "errors": errors,
    }


# ── Real retrievers (imports the backend; needs vector_store/ built) ─────────

def build_retriever():
    """
    Returns (retrieve_fn, depth, counters, settings).

    Reuses the project's own functions with their real signatures:
        semantic_search(query, service=None) -> [(Document, score)]
        keyword_search(query, service=None)  -> [(Document, score)]
        reciprocal_rank_fusion(*ranked_lists) -> [Document]
        rerank(query, docs) -> top settings.final_top_k [Document]
    No service is passed anywhere.
    """
    os.chdir(ROOT)  # settings use relative paths such as vector_store/faiss_index

    from backend.config import settings
    from backend.retrieval.hybrid import reciprocal_rank_fusion
    from backend.retrieval.keyword import keyword_search
    from backend.retrieval.reranker import rerank
    from backend.retrieval.semantic import semantic_search

    depth = settings.final_top_k
    counters = {"rerank_calls": 0}

    def retrieve(query: str) -> dict[str, list]:
        semantic = semantic_search(query)
        keyword = keyword_search(query)
        fused = reciprocal_rank_fusion(semantic, keyword)
        counters["rerank_calls"] += 1
        reranked = rerank(query, fused)
        return {
            "FAISS only": [doc for doc, _ in semantic][:depth],
            "BM25 only": [doc for doc, _ in keyword][:depth],
            "Hybrid RRF": fused[:depth],
            "Hybrid RRF + rerank": reranked[:depth],
        }

    return retrieve, depth, counters, settings


# ── Reporting ────────────────────────────────────────────────────────────────

def pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def print_report(result: dict, header: dict, faq_index: dict, problems: list[str]) -> None:
    depth = result["depth"]
    line = "=" * 78
    print(line)
    print("RETRIEVAL EVALUATION")
    print(line)
    for key, value in header.items():
        print(f"{key:<22}: {value}")
    print(f"{'Queries evaluated':<22}: {result['n_scored']} (Recall/MRR)")
    print(f"{'Out-of-scope rows':<22}: {result['n_out_of_scope']} (listed below, not scored)")
    print(f"{'Excluded invalid rows':<22}: {len(problems)}")
    print(f"{'Retrieval errors':<22}: {len(result['errors'])}")
    print("Service filter used   : NONE (the correct service is not given to the search)")
    print(f"Depth                 : top {depth} for every configuration (MRR is MRR@{depth})")

    if problems:
        print("\nInvalid golden rows (excluded):")
        for p in problems:
            print("  -", p)

    print("\n" + line)
    print(f"{'Configuration':<24}{'N':>4}{'Recall@1':>10}{'Recall@3':>10}{f'MRR@{depth}':>9}   95% CI for Recall@3")
    print("-" * 78)
    for name in result["configs"]:
        s = result["summary"][name]
        lo, hi = s["recall@3_ci95"]
        print(f"{name:<24}{s['n']:>4}{pct(s['recall@1']):>10}{pct(s['recall@3']):>10}"
              f"{s[f'mrr@{depth}']:>9.3f}   {100*lo:.0f}% - {100*hi:.0f}%")

    print("\nRecall@3 by query category")
    print("-" * 78)
    cats = result["by_category"]
    print(f"{'category':<16}{'N':>4}" + "".join(f"{n[:19]:>21}" for n in result["configs"]))
    for category, per_cfg in cats.items():
        n = next(iter(per_cfg.values()))["n"]
        print(f"{category:<16}{n:>4}" + "".join(f"{pct(per_cfg[c]['recall@3']):>21}" for c in result["configs"]))

    final = result["configs"][-1] if result["configs"] else None
    if final:
        print(f"\nMisses for '{final}' (expected FAQ not in top 3)")
        print("-" * 78)
        shown = 0
        for rec in result["per_query"]:
            rank = rec["ranks"].get(final)
            if rec["category"] not in NO_ANSWER_CATEGORIES and (rank is None or rank > 3):
                shown += 1
                exp = faq_index[rec["expected"][0]]["question"]
                got = rec["top3"].get(final, [])
                got_text = faq_index.get(got[0], {}).get("question", got[0]) if got else "(nothing)"
                print(f"[{rec['id']}] {rec['query']!r}\n    expected: {exp}\n    got #1  : {got_text}")
        if not shown:
            print("(none)")

        print(f"\nOut-of-scope queries: top result for '{final}' (inspect by hand)")
        print("-" * 78)
        any_oos = False
        for rec in result["per_query"]:
            if rec["category"] in NO_ANSWER_CATEGORIES:
                any_oos = True
                got = rec["top3"].get(final, [])
                got_text = faq_index.get(got[0], {}).get("question", got[0]) if got else "(nothing)"
                print(f"[{rec['id']}] {rec['query']!r} -> {got_text}")
        if not any_oos:
            print("(none)")

    if result["errors"]:
        print("\nRetrieval errors")
        for e in result["errors"]:
            print(f"  [{e['id']}] {e['query']!r}: {e['error']}")
    print(line)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FAISS, BM25 and hybrid retrieval on eval/golden.csv")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH, help="where to write the JSON results")
    parser.add_argument("--strict", action="store_true", help="exit with an error if any golden row is invalid")
    parser.add_argument(
        "--min-recall3", type=float, default=None,
        help="regression gate: exit 4 if 'Hybrid RRF + rerank' Recall@3 (0-1) is below this",
    )
    args = parser.parse_args(argv)

    # The Windows console (cp1252) cannot print characters such as the rupee
    # sign that appear in some FAQs; without this the report crashes before
    # the results file is written.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    faq_index = load_faq_index(args.data)
    rows, problems = load_golden(args.golden, faq_index)

    if problems and args.strict:
        print("Invalid golden rows:")
        for p in problems:
            print("  -", p)
        return 2
    if not rows:
        print("No valid golden rows to evaluate.")
        return 2

    retrieve, depth, counters, settings = build_retriever()
    result = evaluate(rows, retrieve, depth)

    # The point of this script is to compare against the reranker, so make sure it really ran.
    if counters["rerank_calls"] == 0:
        print("ERROR: the reranker was never called, so the rerank configuration is not valid.")
        return 3
    if len(result["errors"]) == len(rows):
        print("ERROR: every query failed. Is vector_store/ built? Run: python -m ingestion.ingest")
        return 3

    header = {
        "Run time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Git commit": git_commit(),
        "Golden file": f"{args.golden.name} (sha256 {file_hash(args.golden)}, {len(rows) + len(problems)} rows)",
        "FAQ questions in data": len(faq_index),
        "Embedding model": settings.embedding_model,
        "Reranker model": settings.reranker_model,
        "semantic/bm25 top_k": f"{settings.semantic_top_k}/{settings.bm25_top_k}",
        "Similarity threshold": settings.similarity_threshold,
        "Reranker calls": counters["rerank_calls"],
    }
    print_report(result, header, faq_index, problems)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"header": header, "invalid_rows": problems, **result}, f, indent=2, ensure_ascii=False)
    print(f"Results written to {args.out}")

    if args.min_recall3 is not None:
        recall3 = result["summary"]["Hybrid RRF + rerank"]["recall@3"]
        verdict = "PASS" if recall3 >= args.min_recall3 else "FAIL"
        print(f"Regression gate: Recall@3 {recall3:.3f} vs minimum {args.min_recall3:.3f} -> {verdict}")
        if recall3 < args.min_recall3:
            return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
