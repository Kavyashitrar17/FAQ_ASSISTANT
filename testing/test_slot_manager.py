"""
test_slot_manager.py

Run with: pytest test_slot_manager.py -v

These are new tests for the new module only — nothing here touches or
depends on the existing chatbot test suite, so existing tests are unaffected.
"""

from backend.memory.slot_manager import SlotManager, merge_slots, extract_slots_rule_based


def test_extracts_service_and_issue():
    slots = extract_slots_rule_based("My Airtel Fiber is slow.")
    assert slots["service"] == "Fiber"
    assert slots["issue"] == "Slow Internet"
    assert slots["current_topic"] == "Slow Internet"


def test_extracts_troubleshooting_step():
    slots = extract_slots_rule_based("I already restarted the router.")
    assert "router_restart" in slots["troubleshooting_steps_completed"]
    assert slots["device"] == "Router"


def test_negated_step_not_recorded():
    slots = extract_slots_rule_based("I have not restarted the router yet.")
    assert "troubleshooting_steps_completed" not in slots


def test_merge_does_not_duplicate_list_items():
    existing = {"troubleshooting_steps_completed": ["router_restart"]}
    new = {"troubleshooting_steps_completed": ["router_restart", "checked_cables"]}
    merged = merge_slots(existing, new)
    assert merged["troubleshooting_steps_completed"] == ["router_restart", "checked_cables"]


def test_merge_does_not_overwrite_scalar_with_empty():
    existing = {"service": "Fiber"}
    new = {"service": None}
    merged = merge_slots(existing, new)
    assert merged["service"] == "Fiber"


def test_full_conversation_flow_matches_spec_example():
    """Reproduces the exact scenario from the requirements."""
    conversation_state = {"history": [], "slots": {}}
    manager = SlotManager()

    manager.update(conversation_state, "My Airtel Fiber is slow.")
    manager.update(conversation_state, "I already restarted the router.")
    slots_before_third_turn = manager.update(conversation_state, "Still not working.")

    assert slots_before_third_turn["service"] == "Fiber"
    assert slots_before_third_turn["issue"] in ("Slow Internet", "No Connectivity")
    assert "router_restart" in slots_before_third_turn["troubleshooting_steps_completed"]

    prompt_block = manager.format_for_prompt(slots_before_third_turn)
    assert "Fiber" in prompt_block
    assert "router" in prompt_block.lower()

    retrieval_query = manager.build_retrieval_query("Still not working.", slots_before_third_turn)
    assert "Fiber" in retrieval_query


def test_slots_persist_across_unrelated_turn():
    conversation_state = {"history": [], "slots": {}}
    manager = SlotManager()
    manager.update(conversation_state, "My Airtel Fiber is slow.")
    manager.update(conversation_state, "Ok thanks")  # no new slot info
    slots = manager.get(conversation_state)
    assert slots["service"] == "Fiber"  # not erased by an uninformative turn