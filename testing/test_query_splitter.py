"""
Unit tests for backend/multi_query/query_splitter.py

Run with: pytest tests/test_query_splitter.py -v
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.multiquery.query_splitter import split_query, is_multi_query


class TestSingleQuestion:
    def test_plain_single_question(self):
        result = split_query("My Airtel Fiber is slow.")
        assert result == ["My Airtel Fiber is slow."]
        assert not is_multi_query("My Airtel Fiber is slow.")

    def test_single_question_with_question_mark(self):
        result = split_query("How do I recharge my prepaid number?")
        assert len(result) == 1


class TestTwoQuestions:
    def test_and_conjunction(self):
        result = split_query("My Airtel Fiber is slow and my recharge failed.")
        assert len(result) == 2
        assert "slow" in result[0]
        assert "recharge failed" in result[1]

    def test_question_word_and_conjunction(self):
        result = split_query(
            "What are Airtel Black plans and how do I replace my SIM?"
        )
        assert len(result) == 2
        assert result[0].lower().startswith("what")
        assert result[1].lower().startswith("how")

    def test_double_question_mark_split(self):
        result = split_query(
            "What are Airtel Black plans? How do I replace my SIM?"
        )
        assert len(result) == 2

    def test_ampersand_conjunction(self):
        result = split_query("My recharge failed & my KYC is also failed")
        assert len(result) == 2


class TestThreeQuestions:
    def test_three_and_chained_questions(self):
        # Unambiguous: each clause is joined by an explicit "and" (not a
        # comma-list pattern), so this is confidently split into 3.
        result = split_query(
            "My recharge failed and my KYC failed and my SIM is not working"
        )
        assert len(result) == 3
        assert "recharge failed" in result[0]
        assert "KYC failed" in result[1]
        assert "SIM is not working" in result[2]

    def test_max_sub_queries_cap_respected(self):
        result = split_query(
            "My recharge failed and my KYC failed and my SIM is not working",
            max_sub_queries=2,
        )
        assert len(result) <= 2


class TestNoSplit:
    def test_terms_and_conditions_not_split(self):
        result = split_query("terms and conditions apply")
        assert len(result) == 1

    def test_black_and_white_not_split(self):
        result = split_query("black and white theme")
        assert len(result) == 1

    def test_oxford_comma_list_not_split(self):
        # "A, B, and C" reads as a list, not 3 independent questions.
        result = split_query("I want to check my SIM, router, and modem settings")
        assert len(result) == 1

    def test_fish_and_chips_not_split(self):
        result = split_query("fish and chips please")
        assert len(result) == 1

    def test_short_fragment_not_split(self):
        result = split_query("SIM and OK")
        assert len(result) == 1

    def test_empty_string(self):
        assert split_query("") == [""]


class TestHinglishMultiQuery:
    def test_aur_conjunction(self):
        result = split_query("Mera fiber slow hai aur recharge fail ho gaya")
        assert len(result) == 2
        assert "fiber slow" in result[0]
        assert "recharge fail" in result[1]

    def test_aur_single_question_not_split(self):
        # "aur" without a second independent clause shouldn't force a split.
        result = split_query("mera naam aur number yeh hai")
        # Both sides are short/ambiguous -> conservative: expect no forced
        # split unless a domain/question signal is present on both sides.
        assert len(result) == 1


class TestConversationFollowUp:
    def test_followup_message_with_two_questions(self):
        # The splitter only looks at the raw message text; conversation
        # history is threaded through separately by the orchestrator via
        # the existing (unchanged) query rewriter.
        result = split_query(
            "also how much does the Black plan cost and can I upgrade today"
        )
        assert len(result) == 2


class TestBackwardCompatibility:
    def test_single_question_returns_original_text_unmodified(self):
        original = "  My Airtel Fiber is slow.  "
        result = split_query(original)
        # Only strip()'d, never rewritten/altered otherwise, so downstream
        # single-query behavior is untouched.
        assert result == [original.strip()]