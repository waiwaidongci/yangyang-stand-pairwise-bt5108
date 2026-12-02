"""Estimate comparative priorities from repeated music-stand repair decisions."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit

from src.domain.numeric import number


SEED = 524
SPLIT_ATTEMPTS = 32


def pair_key(left, right):
    """Reversed orientations of one comparison are the same unordered pair."""
    return " ".join(sorted((left, right)))


def cross_room_keys(pairs, section_of):
    return {pair_key(left, right) for left, right in pairs if section_of[left] != section_of[right]}


def read_profiles(rows):
    profiles = {}
    for row in rows:
        if row["left_stand"] == row["right_stand"]:
            raise ValueError("Each comparison must identify two different stands.")
        for side in ("left", "right"):
            stand = row[f"{side}_stand"]
            profile = row[f"{side}_section"], row[f"{side}_rehearsal_hours"]
            if stand in profiles and profiles[stand] != profile:
                raise ValueError(f"Conflicting rehearsal schedule or section for stand {stand}.")
            profiles[stand] = profile
    if not 5 <= len(profiles) <= 80:
        raise ValueError("Record comparisons among 5 to 80 distinct music stands.")
    return profiles


def fit(positions, observed, stand_count, shrinkage):
    if len(set(observed)) != 2:
        raise ValueError("Both left-first and right-first decisions are required in the fit.")
    left, right = positions.T

    def objective(scores):
        margin = scores[left] - scores[right]
        cost = np.sum(np.logaddexp(0.0, margin) - observed * margin)
        residual = expit(margin) - observed
        gradient = shrinkage * scores
        np.add.at(gradient, left, residual)
        np.add.at(gradient, right, -residual)
        return cost + 0.5 * shrinkage * np.sum(scores ** 2), gradient

    fit_result = minimize(objective, np.zeros(stand_count), jac=True, method="L-BFGS-B")
    if not fit_result.success:
        raise ValueError("The paired comparison model could not reach a stable optimum.")
    return fit_result.x - fit_result.x.mean()


def check_connected(pairs, stands):
    graph = defaultdict(set)
    for left, right in pairs:
        graph[left].add(right)
        graph[right].add(left)
    visited = set()
    open_nodes = [stands[0]]
    while open_nodes:
        node = open_nodes.pop()
        if node not in visited:
            visited.add(node)
            open_nodes.extend(graph[node] - visited)
    if len(visited) != len(stands):
        raise ValueError("The compared stands must form a connected ranking graph.")
    return True


def select_holdout(positions, groups, observed, pairs, stands, section_of):
    """Reserve unordered pairs for holdout without disconnecting the training graph.

    A rejected split is returned to the pool of unopened reservations and another
    reservation is drawn. The accepted split still keeps a cross-room holdout pair
    so the reversal-immune review covers comparisons between the two rehearsal rooms.
    """
    splitter = GroupShuffleSplit(n_splits=SPLIT_ATTEMPTS, test_size=.22, random_state=SEED)
    cross_room = cross_room_keys(pairs, section_of)
    for train, holdout in splitter.split(positions, groups=groups):
        try:
            check_connected([pairs[pos] for pos in train], stands)
        except ValueError:
            continue
        if len(set(observed[train])) != 2:
            continue
        holdout_pairs = [pairs[pos] for pos in holdout]
        if not (cross_room & {pair_key(left, right) for left, right in holdout_pairs}):
            continue
        return train, holdout
    raise ValueError(
        "No pair holdout kept the training graph connected while retaining a cross-room review pair."
    )


def evaluate(rows, params):
    rows = sorted(rows, key=lambda row: row["id"])
    profiles = read_profiles(rows)
    stands = sorted(profiles)
    index = {stand: offset for offset, stand in enumerate(stands)}
    pairs = [(r["left_stand"], r["right_stand"]) for r in rows]
    groups = [pair_key(left, right) for left, right in pairs]
    if len(set(groups)) < 12:
        raise ValueError("Record at least twelve distinct unordered comparison pairs.")
    positions = np.asarray([(index[left], index[right]) for left, right in pairs])
    observed = np.asarray([r["left_first"] for r in rows])
    check_connected(pairs, stands)
    section_of = {stand: profile[0] for stand, profile in profiles.items()}
    train, holdout = select_holdout(positions, groups, observed, pairs, stands, section_of)

    holdout_coefficients = fit(positions[train], observed[train], len(stands), params.shrinkage)
    left, right = positions[holdout].T
    holdout_prob = expit(holdout_coefficients[left] - holdout_coefficients[right])
    cross_room = cross_room_keys(pairs, section_of)
    cross_room_holdout = np.asarray([groups[pos] in cross_room for pos in holdout])
    if not cross_room_holdout.any():
        raise ValueError("The holdout must contain at least one cross-room comparison pair.")
    cross_room_log_loss = number(log_loss(
        observed[holdout][cross_room_holdout], holdout_prob[cross_room_holdout], labels=[0, 1],
    ))
    coefficients = fit(positions, observed, len(stands), params.shrinkage)
    partners = defaultdict(set)
    for left, right in pairs:
        partners[left].add(right)
        partners[right].add(left)
    comparisons = Counter(stand for pair in pairs for stand in pair)
    records = []
    for stand, coefficient in zip(stands, coefficients):
        section, hours = profiles[stand]
        probability = number(expit(coefficient))
        records.append({
            "id": stand, "section": section, "next_rehearsal_hours": hours,
            "repair_priority_probability": probability, "partner_stands": len(partners[stand]),
            "decisions_count": comparisons[stand], "review": bool(len(partners[stand]) < 3 or comparisons[stand] < 5),
        })
    records.sort(key=lambda row: (-row["repair_priority_probability"], row["id"]))
    train_pair_ids = sorted({groups[pos] for pos in train})
    holdout_pair_ids = sorted({groups[pos] for pos in holdout})
    cross_room_holdout_ids = sorted(set(holdout_pair_ids) & cross_room)
    return {
        "metrics": {"holdout_pair_log_loss": number(log_loss(observed[holdout], holdout_prob, labels=[0, 1])),
                    "cross_room_holdout_pair_log_loss": cross_room_log_loss,
                    "holdout_half_probability_loss": number(-np.log(0.5)),
                    "holdout_pair_accuracy": number(np.mean((holdout_prob > .5) == observed[holdout]))},
        "diagnostics": {"fit_unordered_pairs": len(train_pair_ids),
                        "holdout_unordered_pairs": len(holdout_pair_ids),
                        "holdout_decisions": len(holdout), "ranked_stands": len(stands),
                        "centered_score_shrinkage": params.shrinkage,
                        "training_graph_connected": True,
                        "cross_room_holdout_pairs": len(cross_room_holdout_ids),
                        "training_pair_ids": train_pair_ids,
                        "holdout_pair_ids": holdout_pair_ids,
                        "cross_room_holdout_pair_ids": cross_room_holdout_ids},
        "records": records,
    }
