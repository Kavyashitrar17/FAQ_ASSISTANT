from backend.cache_policy import is_answer_cacheable
from backend.memory.slot_manager import SlotManager

SM = SlotManager()


def test_standalone_first_turn_question_is_cacheable():
    assert is_answer_cacheable("new_query", "how to recharge my prepaid number", [], SM)


def test_followups_and_history_are_not_cacheable():
    assert not is_answer_cacheable("new_query", "what are its benefits", [], SM)
    assert not is_answer_cacheable("new_query", "still not working", [], SM)
    assert not is_answer_cacheable("new_query", "how to recharge", [{"role": "user", "content": "x"}], SM)


def test_other_intents_are_not_cacheable():
    for intent in ("continuation", "clarification", "greeting", "negative_continuation"):
        assert not is_answer_cacheable(intent, "tell me more", [], SM)
