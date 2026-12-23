"""Model-free tests for the eval helpers, plus a run of both scripts against a mock server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from eval import latency_benchmark, refusal_check
from eval.api_client import ask, is_refusal, percentile, summarise


def test_is_refusal_detects_both_kinds_and_languages():
    assert is_refusal("I can only help with Airtel services - prepaid ...")
    assert is_refusal("I could not find that in my knowledge base.")
    assert is_refusal("Mujhe is baare mein koi  information nahi mili.")
    assert is_refusal("Main sirf Airtel services mein help kar sakta hoon")
    assert not is_refusal("Open the Airtel Thanks app and choose Recharge.")


def test_percentile_matches_known_values():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 95) == 10
    assert percentile([0, 10], 95) == 9.5
    assert percentile([], 50) != percentile([], 50)  # nan


def test_summarise_keys():
    s = summarise([1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["p50"] == 2.0 and s["max"] == 3.0


def test_refusal_score_counts_correctly():
    recs = [
        {"category": "out-of-scope", "refused": True},
        {"category": "out-of-scope", "refused": False},
        {"category": "not-in-faq", "refused": True},
        {"category": "english", "refused": False},
        {"category": "hinglish", "refused": True},   # false refusal
        {"category": "too-vague", "refused": True},  # ignored
    ]
    r = refusal_check.score(recs)
    assert (r["correct_refusals"], r["should_refuse_n"]) == (2, 3)
    assert (r["false_refusals"], r["should_answer_n"]) == (1, 2)


class _Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = body["question"].lower()
        text = "I can only help with Airtel services." if ("weather" in q or "cricket" in q) else "Open the app."
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps({'token': text})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'sources': [], 'intent': 'new_query', 'done': True})}\n\n".encode())


def _serve():
    server = HTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_ask_and_scripts_against_mock_server(tmp_path, capsys):
    server, url = _serve()
    try:
        r = ask("weather today", url)
        assert is_refusal(r["answer"]) and r["first_token_s"] <= r["total_s"]

        out = tmp_path / "refusal.json"
        assert refusal_check.main(["--base-url", url, "--limit", "12", "--out", str(out)]) == 0
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["should_refuse_n"] > 0
        assert "Correct refusals" in capsys.readouterr().out

        out2 = tmp_path / "lat.json"
        assert latency_benchmark.main(["--base-url", url, "--n", "5", "--warmup", "1", "--out", str(out2)]) == 0
        lat = json.loads(out2.read_text(encoding="utf-8"))
        assert lat["total_s"]["n"] == 5
    finally:
        server.shutdown()
