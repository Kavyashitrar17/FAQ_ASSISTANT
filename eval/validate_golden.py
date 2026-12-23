"""
Check a labelled query file (default eval/golden.csv) before using it. Uses the
same loader as the evaluation script, so what passes here is exactly what the
evaluation will accept.

Run:  python -m eval.validate_golden                 (golden.csv)
      python -m eval.validate_golden eval/heldout.csv
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate_retrieval import (  # noqa: E402
    DATA_DIR,
    GOLDEN_PATH,
    NO_ANSWER_CATEGORIES,
    load_faq_index,
    load_golden,
)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else GOLDEN_PATH

    faq_index = load_faq_index(DATA_DIR)
    print(f"FAQ questions in data/: {len(faq_index)}")
    print(f"Checking: {path}")

    rows, problems = load_golden(path, faq_index)
    for problem in problems:
        print("PROBLEM", problem)

    categories = Counter(r["category"] for r in rows)
    services: Counter = Counter()
    for r in rows:
        for q in r["expected"]:
            services[faq_index[q]["service"]] += 1
            break  # count each query once, by its first expected FAQ

    scored = sum(1 for r in rows if r["category"] not in NO_ANSWER_CATEGORIES)
    print(f"\n{len(rows)} valid queries ({scored} scored for retrieval), {len(problems)} problems")
    print("By category:", dict(sorted(categories.items())))
    print("By service :", dict(sorted(services.items())))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
