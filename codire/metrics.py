from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def _as_array(values: list[int] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _swap_dir(values: np.ndarray) -> np.ndarray:
    swapped = values.copy()
    swapped[values == 1] = 2
    swapped[values == 2] = 1
    return swapped


def compute_metrics(
    y_rel: list[int] | np.ndarray,
    p_rel: list[int] | np.ndarray,
    y_dir: list[int] | np.ndarray,
    p_dir: list[int] | np.ndarray,
    negative_id: int,
) -> dict[str, float]:
    y_rel_arr = _as_array(y_rel)
    p_rel_arr = _as_array(p_rel)
    y_dir_arr = _as_array(y_dir)
    p_dir_arr = _as_array(p_dir)
    p, r, f1_weighted, _ = precision_recall_fscore_support(
        y_rel_arr,
        p_rel_arr,
        average="weighted",
        zero_division=0,
    )
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_rel_arr,
        p_rel_arr,
        average="macro",
        zero_division=0,
    )
    positive = y_rel_arr != negative_id
    direction_error = float(np.mean(y_dir_arr[positive] != p_dir_arr[positive])) if np.any(positive) else 0.0
    return {
        "accuracy": float(accuracy_score(y_rel_arr, p_rel_arr)),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f1_weighted),
        "f1_macro": float(f1_macro),
        "direction_error_rate": direction_error,
        "gold_direction_error_rate": direction_error,
    }


def compute_swap_consistency(
    y_rel: list[int] | np.ndarray,
    raw_rel: list[int] | np.ndarray,
    raw_dir: list[int] | np.ndarray,
    swap_rel: list[int] | np.ndarray,
    swap_dir: list[int] | np.ndarray,
    negative_id: int,
) -> dict[str, float]:
    y_rel_arr = _as_array(y_rel)
    raw_rel_arr = _as_array(raw_rel)
    raw_dir_arr = _as_array(raw_dir)
    swap_rel_arr = _as_array(swap_rel)
    swap_dir_arr = _as_array(swap_dir)
    support = y_rel_arr != negative_id
    expected_swap_dir = _swap_dir(raw_dir_arr)
    relation_ok = raw_rel_arr == swap_rel_arr
    direction_ok = expected_swap_dir == swap_dir_arr
    triplet_ok = relation_ok & direction_ok
    if not np.any(support):
        return {
            "swap_support": 0.0,
            "relation_consistency": 0.0,
            "direction_consistency": 0.0,
            "direction_error_rate": 0.0,
            "triplet_consistency": 0.0,
            "swap_plus": 0.0,
            "conflict_rate": 0.0,
            "conflict_count": 0.0,
        }
    relation_consistency = float(np.mean(relation_ok[support]))
    direction_consistency = float(np.mean(direction_ok[support]))
    triplet_consistency = float(np.mean(triplet_ok[support]))
    conflict_count = int(np.sum(~triplet_ok[support]))
    return {
        "swap_support": float(np.sum(support)),
        "relation_consistency": relation_consistency,
        "direction_consistency": direction_consistency,
        "direction_error_rate": 1.0 - direction_consistency,
        "triplet_consistency": triplet_consistency,
        "swap_plus": triplet_consistency,
        "conflict_rate": 1.0 - triplet_consistency,
        "conflict_count": float(conflict_count),
    }
