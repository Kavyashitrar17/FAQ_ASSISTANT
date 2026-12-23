from langchain_core.documents import Document

from backend.generation.hallucination import (
    add_confidence_note,
    grounding_report,
    is_grounded,
)

DOCS = [
    Document(
        page_content=(
            "Question: How many days does MNP porting to Airtel take?\n"
            "Answer: Porting usually takes 3 to 5 working days after the request "
            "is accepted. Your SIM stays active during this time."
        )
    )
]


def test_supported_answer_is_untouched():
    ans = "Porting usually takes 3 to 5 working days after your request is accepted."
    assert is_grounded(ans, DOCS)
    assert add_confidence_note(ans, DOCS) == ans


def test_invented_number_gets_a_note():
    ans = "Porting takes 14 working days and costs Rs 499."
    report = grounding_report(ans, DOCS)
    assert report["unsupported_numbers"] == ["14", "499"]
    assert add_confidence_note(ans, DOCS) != ans


def test_low_word_overlap_gets_a_note():
    ans = "Please contact your regional franchise manager regarding complaint escalation."
    assert not is_grounded(ans, DOCS)
    assert "could not fully verify" in add_confidence_note(ans, DOCS)


def test_abstention_counts_as_grounded():
    assert is_grounded("I could not find that in my knowledge base.", DOCS)
    assert is_grounded("I can only help with Airtel services.", DOCS)


def test_hinglish_skips_word_overlap_but_not_numbers():
    ok = "Aapka porting request 3 se 5 din mein complete ho jayega."
    assert is_grounded(ok, DOCS, language="hinglish")
    bad = "Porting mein 21 din lagte hain."
    assert not is_grounded(bad, DOCS, language="hinglish")
    assert "verify" in add_confidence_note(bad, DOCS, language="hinglish")


def test_empty_answer_is_returned_unchanged():
    assert add_confidence_note("", DOCS) == ""
