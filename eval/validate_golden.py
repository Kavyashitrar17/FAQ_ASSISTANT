"""
Check eval/golden.csv before using it.
Run from the airtel_rag folder:  python eval/validate_golden.py
"""
import csv
import glob
import json

# 1. Load every FAQ question that exists in the data folder.
known = set()
for path in glob.glob("data/*.json"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for topic in data["topics"]:
        for faq in topic["questions"]:
            known.add(faq["question"].strip())
print(f"FAQ questions in data/: {len(known)}")

# 2. Read the golden set and check every expected question exists.
problems = 0
ids = set()
with open("eval/golden.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    if row["id"] in ids:
        print(f"[{row['id']}] duplicate id")
        problems += 1
    ids.add(row["id"])

    if not row["query"].strip():
        print(f"[{row['id']}] empty query")
        problems += 1

    expected = [q.strip() for q in row["expected_questions"].split("||") if q.strip()]
    if row["category"] != "out-of-scope" and not expected:
        print(f"[{row['id']}] no expected question")
        problems += 1
    for q in expected:
        if q not in known:
            print(f"[{row['id']}] expected question not found in data: {q!r}")
            problems += 1

print(f"{len(rows)} queries checked, {problems} problems")