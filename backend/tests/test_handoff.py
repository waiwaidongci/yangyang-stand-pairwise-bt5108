from src.domain import algorithm, handoff
from tests.domain_helpers import default_params, fixture_rows


def records():
    return algorithm.evaluate(fixture_rows(), default_params())["records"]


def test_zero_capacity_keeps_demand_summary_and_review_ids():
    plan = handoff.plan(records(), 0)
    assert plan["slots_used"] == 0
    assert plan["slots_free"] == 0
    assert plan["items"] == []
    assert "stand-12" in plan["needs_second_comparison_ids"]


def test_capacity_five_covers_each_section_before_doubling_up():
    plan = handoff.plan(records(), 5)
    assert plan["slots_used"] == 5
    first_four_sections = [item["section"] for item in plan["items"][:4]]
    assert len(set(first_four_sections)) == 4
    # Sparse stands under re-comparison are never given a repair slot.
    assert all(not item["review"] for item in plan["items"])
    assert sum(plan["repairs_by_section"].values()) == 5


def test_allocation_never_exceeds_available_stands():
    plan = handoff.plan(records(), 500)
    eligible = [row for row in records() if not row["review"]]
    assert plan["slots_used"] == len(eligible)
    assert plan["slots_free"] == 500 - len(eligible)
