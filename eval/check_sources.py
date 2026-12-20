"""
Ask the running backend one question and print the answer and its sources.
Usage (from the airtel_rag folder, backend running on port 8000):
    python eval/check_sources.py "what is airtel black"
"""
import json
import sys

import requests

URL = "http://127.0.0.1:8000/chat/stream"


def ask(question: str) -> tuple[str, dict]:
    answer = ""
    final = {}
    with requests.post(URL, json={"question": question}, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            frame = json.loads(line[len("data: "):])
            if "token" in frame:
                answer += frame["token"]
            if frame.get("done"):
                final = frame
    return answer, final


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "what is airtel black"
    answer, final = ask(q)
    print("QUESTION:", q)
    print("\nANSWER:\n", answer)
    print("\nSOURCES:")
    for s in final.get("sources", []):
        print(f"  [{s['index']}] {s['source']} | {s['section']}")
    print("\nREWRITTEN:", final.get("rewritten_query"))
    print("INTENT:", final.get("intent"))