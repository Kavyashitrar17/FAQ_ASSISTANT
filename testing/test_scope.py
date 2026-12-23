from backend.generation.scope import is_in_scope, rule_verdict, refusal_text


def fake_llm(answer):
    return lambda *a, **k: answer


def test_airtel_vocabulary_is_in_scope_without_llm():
    def boom(*a, **k):
        raise AssertionError("LLM must not be called when rules decide")

    for q in ["my wifi is slow", "recharge nahi hua", "dth channels not coming",
              "postpiad bil is wrong", "airtl recharg nahi hua", "brodband slow hai",
              "sim band ho gaya", "how to port my jio number to airtel",
              "esim activate kaise kare", "roaming pack for dubai"]:
        ok, reason = is_in_scope(q, mode="rules+llm", complete=boom)
        assert ok and reason == "rule-in", q


def test_competitor_without_switching_is_out_of_scope():
    for q in ["jio recharge plan", "compare airtel and jio", "is vi cheaper than airtel",
              "tata play vs airtel dth"]:
        assert rule_verdict(q) == "out", q


def test_switching_or_porting_with_competitor_is_allowed():
    for q in ["how to port my jio number to airtel", "want to switch to jio how do i leave airtel"]:
        assert rule_verdict(q) != "out", q


def test_unsure_questions_go_to_the_llm():
    assert is_in_scope("best pizza near me", mode="rules+llm", complete=fake_llm("NO")) == (False, "llm-out")
    # short Hinglish questions with only generic words are decided by the LLM
    assert is_in_scope("net chal nahi raha", mode="rules+llm", complete=fake_llm("YES")) == (True, "llm-in")
    assert is_in_scope("otp nahi aa raha", mode="rules+llm", complete=fake_llm("YES")) == (True, "llm-in")
    assert is_in_scope("bhai help karo", mode="rules+llm", complete=fake_llm("YES. It is")) == (True, "llm-in")


def test_llm_failure_fails_open():
    def broken(*a, **k):
        raise RuntimeError("server down")

    assert is_in_scope("best pizza near me", mode="rules+llm", complete=broken) == (True, "llm-error")


def test_modes():
    assert is_in_scope("weather today", mode="off") == (True, "disabled")
    # rules-only never calls an LLM and lets unsure questions through
    assert is_in_scope("net chal nahi raha", mode="rules") == (True, "rules-unsure-pass")
    assert is_in_scope("jio recharge plan", mode="rules") == (False, "rule-out")
    assert is_in_scope("weather today", mode="rules") == (False, "rule-out")


def test_refusal_language():
    assert "only help with Airtel" in refusal_text("english")
    assert "sirf Airtel" in refusal_text("hinglish")


# --- generic words must not count as Airtel evidence -------------------------

GENERIC_ONLY = [
    "how do I pay my electricity bill",
    "reset my bank account password",
    "my data plan password remote connection",
    "pay my credit card bill",
    "call me back about my account payment",
    "internet banking login not working",
    "tv remote not working",
    "what is my gas connection number",
]


def test_generic_words_alone_are_not_airtel_evidence():
    for q in GENERIC_ONLY:
        assert rule_verdict(q) != "in", q


def test_generic_only_questions_reach_the_llm_which_can_refuse():
    calls = []

    def llm(*a, **k):
        calls.append(a)
        return "NO"

    for q in ["reset my bank account password", "tv remote not working",
              "my data plan password remote connection"]:
        assert rule_verdict(q) == "unsure", q
        assert is_in_scope(q, mode="rules+llm", complete=llm) == (False, "llm-out"), q
    assert len(calls) == 3


def test_clearly_other_topics_are_refused_by_rules_even_without_llm():
    for q in ["How do I pay my electricity bill?", "pay my water bill online",
              "gas bill due date", "credit card bill payment", "weather today"]:
        assert rule_verdict(q) == "out", q
        assert is_in_scope(q, mode="rules") == (False, "rule-out"), q


def test_strong_airtel_evidence_beats_other_topic_words():
    # Airtel Payments Bank can pay bills; the word "airtel" decides.
    assert rule_verdict("pay electricity bill with airtel payments bank") == "in"


def test_valid_short_and_hinglish_questions_are_never_refused_when_llm_agrees():
    for q in ["otp nahi aa raha", "net chal nahi raha", "bill galat aaya hai",
              "balance kat gaya", "channel nahi aa raha", "plan validity khatam",
              "pay my phone bill"]:
        assert rule_verdict(q) != "out", q
        ok, reason = is_in_scope(q, mode="rules+llm", complete=fake_llm("YES"))
        assert ok, (q, reason)


def test_typos_of_distinctive_words_count_as_evidence():
    for q in ["airtl recharg nahi hua", "postpiad bil is wrong", "brodband slow",
              "aitel postpid plan", "rechrage failed", "prepad number"]:
        assert rule_verdict(q) == "in", q


def test_typo_matching_does_not_fire_on_ordinary_words():
    for q in ["I need to discharge the outer shell", "prepared a postal package",
              "airport parking charges are not it", "the rooter was broad",
              "mainstream streaming"]:
        # none of these contain a real Airtel term
        assert rule_verdict(q) != "in", q


def test_competitor_switching_and_porting_still_allowed():
    for q in ["how to port my jio number to airtel",
              "want to switch from vi to airtel",
              "mnp request kaise kare vodafone se airtel"]:
        assert rule_verdict(q) == "in", q


def test_labelled_query_files_are_not_refused_by_rules():
    """No in-scope query in the golden or held-out file is refused by rules."""
    import csv, pathlib
    root = pathlib.Path(__file__).resolve().parent.parent / "eval"
    no_answer = {"out-of-scope", "not-in-faq", "too-vague", "competitor-switch"}
    seen = 0
    for name in ("golden.csv", "heldout.csv"):
        with open(root / name, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["category"] in no_answer:
                    continue
                seen += 1
                assert rule_verdict(row["query"]) != "out", (name, row["id"], row["query"])
    assert seen > 80
