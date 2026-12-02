from src.domain import algorithm, decision
from tests.domain_helpers import default_params, fixture_rows


def make_result():
    return algorithm.evaluate(fixture_rows(), default_params())


def test_handoff_reads_back_both_sides_of_the_split():
    result = make_result()
    handoff = decision.handoff(result)
    assert handoff["training_pair_ids"] == result["diagnostics"]["training_pair_ids"]
    assert handoff["holdout_pair_ids"] == result["diagnostics"]["holdout_pair_ids"]
    assert handoff["cross_room_holdout_pair_ids"] == result["diagnostics"]["cross_room_holdout_pair_ids"]
    assert not set(handoff["training_pair_ids"]) & set(handoff["holdout_pair_ids"])


def test_original_threshold_blocks_issuance_when_overall_log_loss_fails():
    result = make_result()
    handoff = decision.handoff(result)
    assert handoff["observed"] <= decision.RULE["threshold"]
    # Simulate a degraded run that misses the original threshold.
    result["metrics"]["holdout_pair_log_loss"] = decision.RULE["threshold"] + 0.01
    handoff = decision.handoff(result)
    assert handoff["eligible"] is False
    assert handoff["action"] == decision.RULE["fallback_action"]


def test_cross_room_threshold_blocks_issuance_even_if_overall_passes():
    result = make_result()
    result["metrics"]["holdout_pair_log_loss"] = 0.4
    result["metrics"]["cross_room_holdout_pair_log_loss"] = decision.CROSS_ROOM_RULE["threshold"] + 0.05
    handoff = decision.handoff(result)
    assert handoff["eligible"] is False
    assert handoff["cross_room_rule"]["observed"] > decision.CROSS_ROOM_RULE["threshold"]


def test_disconnected_training_graph_prevents_issuance():
    result = make_result()
    result["diagnostics"]["training_graph_connected"] = False
    assert decision.handoff(result)["eligible"] is False


def test_missing_cross_room_review_pair_prevents_issuance():
    result = make_result()
    result["diagnostics"]["cross_room_holdout_pairs"] = 0
    result["diagnostics"]["cross_room_holdout_pair_ids"] = []
    assert decision.handoff(result)["eligible"] is False


def test_sparse_stand_stays_listed_for_second_comparison():
    result = make_result()
    handoff = decision.handoff(result)
    # The seeded fixture deliberately gives stand-12 fewer than three partners.
    assert "stand-12" in handoff["review_ids"]
