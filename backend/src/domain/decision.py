"""Handoff criterion for 合唱团谱架成对修复排程."""


RULE = {"metric": 'holdout_pair_log_loss', "operator": '<=', "threshold": 0.66,
        "success_action": 'issue_music_stand_repair_queue', "fallback_action": 'repeat_sparse_stand_comparisons'}
CROSS_ROOM_RULE = {"metric": 'cross_room_holdout_pair_log_loss', "operator": '<=', "threshold": 0.66}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    cross_room_value = result["metrics"][CROSS_ROOM_RULE["metric"]]
    diagnostics = result["diagnostics"]
    # Issue only when the training comparison graph stayed connected and the
    # cross-room pairs reserved from training also clear the original threshold.
    connected = bool(diagnostics.get("training_graph_connected", False))
    cross_room_reviewed = diagnostics.get("cross_room_holdout_pairs", 0) > 0
    eligible = (
        connected
        and cross_room_reviewed
        and value <= RULE["threshold"]
        and cross_room_value <= CROSS_ROOM_RULE["threshold"]
    )
    return {
        **RULE, "observed": value, "eligible": eligible,
        "cross_room_rule": {**CROSS_ROOM_RULE, "observed": cross_room_value},
        "training_graph_connected": connected,
        "cross_room_review_pair_count": diagnostics.get("cross_room_holdout_pairs", 0),
        "training_pair_ids": diagnostics["training_pair_ids"],
        "holdout_pair_ids": diagnostics["holdout_pair_ids"],
        "cross_room_holdout_pair_ids": diagnostics["cross_room_holdout_pair_ids"],
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
