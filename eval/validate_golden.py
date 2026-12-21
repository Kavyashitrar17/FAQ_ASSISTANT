"""
Check eval/golden.csv before using it. Uses the same loader as the evaluation
script, so what passes here is exactly what the evaluation will accept.

Run:  python eval/validate_golden.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.evaluate_retrieval import DATA_DIR, GOLDEN_PATH, load_faq_index, load_golden  # noqa: E402


def main() -> int:
    faq_index = load_faq_index(DATA_DIR)
    print(f"FAQ questions in data/: {len(faq_index)}")

    rows, problems = load_golden(GOLDEN_PATH, faq_index)
    for problem in problems:
        print("PROBLEM", problem)

    categories = Counter(r["category"] for r in rows)
    services: Counter = Counter()
    for r in rows:
        for q in r["expected"]:
            services[faq_index[q]["service"]] += 1
            break  # count each query once, by its first expected FAQ

    print(f"\n{len(rows)} valid queries, {len(problems)} problems")
    print("By category:", dict(sorted(categories.items())))
    print("By service :", dict(sorted(services.items())))
    all_services = {v["service"] for v in faq_index.values()}
    missing = sorted(all_services - set(services))
    if missing:
        print("Services with no query yet:", missing)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
