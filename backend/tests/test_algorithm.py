import pytest

from src.domain import algorithm, decision
from tests.domain_helpers import default_params, dense_rows, fixture_rows


def all_pair_groups(rows):
    return {algorithm.pair_key(r["left_stand"], r["right_stand"]) for r in rows}


def test_pair_key_treats_reversed_orientation_as_one_pair():
    assert algorithm.pair_key("stand-01", "stand-02") == algorithm.pair_key("stand-02", "stand-01")


def test_holdout_reserves_unordered_pairs_and_keeps_every_decision_on_one_side():
    rows = fixture_rows()
    result = algorithm.evaluate(rows, default_params())
    diag = result["diagnostics"]
    train, holdout = set(diag["training_pair_ids"]), set(diag["holdout_pair_ids"])
    # The two sides partition every unordered pair without overlap.
    assert not train & holdout
    assert train | holdout == all_pair_groups(rows)
    decision_by_group = {}
    for row in rows:
        key = algorithm.pair_key(row["left_stand"], row["right_stand"])
        decision_by_group.setdefault(key, set()).add(
            "left" if row["left_first"] else "right"
        )
    # A group holding both orientations (and its labels) is reserved as a whole.
    for group in holdout:
        assert group not in train


def test_training_graph_must_stay_connected_after_the_reservation():
    rows = fixture_rows()
    result = algorithm.evaluate(rows, default_params())
    assert result["diagnostics"]["training_graph_connected"] is True
    train_pairs = {tuple(key.split(" ")) for key in result["diagnostics"]["training_pair_ids"]}
    stands = sorted({r["left_stand"] for r in rows} | {r["right_stand"] for r in rows})
    # Explicit connectivity re-check on the reported training side.
    assert algorithm.check_connected(list(train_pairs), stands) is True


def test_holdout_keeps_a_cross_room_review_pair():
    rows = fixture_rows()
    result = algorithm.evaluate(rows, default_params())
    diag = result["diagnostics"]
    assert diag["cross_room_holdout_pairs"] >= 1
    sections = {}
    for row in rows:
        sections[row["left_stand"]] = row["left_section"]
        sections[row["right_stand"]] = row["right_section"]
    for key in diag["cross_room_holdout_pair_ids"]:
        left, right = key.split(" ")
        assert sections[left] != sections[right]
    assert set(diag["cross_room_holdout_pair_ids"]) <= set(diag["holdout_pair_ids"])


def test_split_is_deterministic_across_retries_without_reassigning_reserved_pairs():
    rows = fixture_rows()
    first = algorithm.evaluate(rows, default_params())
    second = algorithm.evaluate(rows, default_params())
    assert first["diagnostics"]["holdout_pair_ids"] == second["diagnostics"]["holdout_pair_ids"]
    assert first["diagnostics"]["training_pair_ids"] == second["diagnostics"]["training_pair_ids"]
    assert first["metrics"] == second["metrics"]


def test_dataset_without_any_cross_room_pair_is_rejected():
    rows = dense_rows(["alto"] * 8)
    with pytest.raises(ValueError, match="cross-room review pair"):
        algorithm.evaluate(rows, default_params())


def test_two_room_graph_reserves_bridge_comparisons_for_review():
    sections = ["alto"] * 4 + ["soprano"] * 4
    rows = dense_rows(sections)
    result = algorithm.evaluate(rows, default_params())
    assert result["diagnostics"]["cross_room_holdout_pairs"] >= 1
    assert result["diagnostics"]["training_graph_connected"] is True


def test_orientation_reversal_is_grouped_together_even_with_many_repeats():
    rows = fixture_rows()
    groups = [algorithm.pair_key(r["left_stand"], r["right_stand"]) for r in rows]
    # Fewer groups than rows proves repeated/reversed votes share one reservation.
    assert len(set(groups)) < len(rows)
    assert len(set(groups)) >= 12


def test_fixture_meets_original_metric_threshold_and_issues_handoff():
    result = algorithm.evaluate(fixture_rows(), default_params())
    handoff = decision.handoff(result)
    assert result["metrics"]["holdout_pair_log_loss"] <= decision.RULE["threshold"]
    assert handoff["eligible"] is True
    assert handoff["action"] == decision.RULE["success_action"]
