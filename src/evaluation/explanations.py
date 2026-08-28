from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from ..models.archpnet import ArchPNet, load_archpnet_checkpoint


def _leaf_prototypes(model: ArchPNet) -> np.ndarray:
    return torch.stack(
        [
            torch.sigmoid(record.node.raw_waveform.detach())
            for record in model.prototype_tree.leaf_records()
        ]
    ).cpu().numpy()


def _realism_at_k(
    prototypes: np.ndarray,
    real_waveforms: np.ndarray,
    neighbors: int,
) -> np.ndarray:
    count = min(int(neighbors), len(real_waveforms))
    nearest = np.full((len(prototypes), count), np.inf, dtype=np.float64)
    for begin in range(0, len(real_waveforms), 4096):
        values = real_waveforms[begin : begin + 4096]
        distance = np.abs(
            prototypes[:, None, :] - values[None, :, :]
        ).mean(axis=-1)
        candidates = np.concatenate((nearest, distance), axis=1)
        nearest = np.partition(candidates, count - 1, axis=1)[:, :count]
    return nearest.mean(axis=1)


def evaluate_explanations(
    model: ArchPNet,
    arrays: Dict[str, np.ndarray],
    train_waveforms: np.ndarray,
    contribution_coverage: float = 0.90,
    realism_neighbors: int = 5,
) -> Dict[str, object]:
    patch_size = model.patch_size
    prototypes = _leaf_prototypes(model)
    leaf_count = len(prototypes)
    soft_mass = np.zeros(leaf_count, dtype=np.float64)
    oracle_coverage_error = 0.0
    sufficiency_error = 0.0
    sufficiency_value_count = 0
    prototype_counts: List[np.ndarray] = []

    target = arrays["target_delta"].reshape(-1, patch_size)
    active = arrays["active_mask"].reshape(-1, patch_size).any(axis=-1)
    probability = arrays["active_leaf_probabilities_patch"].reshape(
        -1, leaf_count
    )
    active_probability = arrays["active_probability_patch"].reshape(-1)
    chunk_size = 16 * (model.window_length // patch_size)
    for begin in range(0, len(target), chunk_size):
        end = begin + chunk_size
        target_chunk = target[begin:end]
        active_chunk = active[begin:end]
        probability_chunk = probability[begin:end]
        active_probability_chunk = active_probability[begin:end]
        joint_responsibility = (
            active_probability_chunk[:, None] * probability_chunk
        )
        active_target = target_chunk[active_chunk]
        active_responsibility = joint_responsibility[active_chunk]
        if len(active_target):
            distance = np.abs(
                active_target[:, None, :] - prototypes[None, :, :]
            ).mean(axis=-1)
            soft_mass += active_responsibility.sum(axis=0)
            oracle_coverage_error += float(
                (
                    active_probability_chunk[active_chunk]
                    * distance.min(axis=-1)
                ).sum()
            )

        contribution = (
            joint_responsibility[:, :, None]
            * prototypes[None, :, :]
        )
        contribution_mass = contribution.sum(axis=-1)
        total_mass = contribution_mass.sum(axis=-1)
        explained = active_chunk & (total_mass > 1e-12)
        if not explained.any():
            continue

        explained_mass = contribution_mass[explained]
        order = np.argsort(-explained_mass, axis=-1)
        sorted_mass = np.take_along_axis(explained_mass, order, axis=-1)
        cumulative = np.cumsum(sorted_mass, axis=-1)
        threshold = contribution_coverage * total_mass[explained, None]
        count = (cumulative < threshold).sum(axis=-1) + 1
        prototype_counts.append(count)

        rank = np.empty_like(order)
        rank[np.arange(len(order))[:, None], order] = np.arange(leaf_count)[None, :]
        keep = rank < count[:, None]
        reduced = (contribution[explained] * keep[:, :, None]).sum(axis=1)
        full = contribution[explained].sum(axis=1)
        sufficiency_error += float(np.abs(full - reduced).sum())
        sufficiency_value_count += int(full.size)

    usage = soft_mass / max(float(soft_mass.sum()), 1e-12)
    realism = _realism_at_k(
        prototypes,
        train_waveforms,
        realism_neighbors,
    )
    counts = np.concatenate(prototype_counts) if prototype_counts else np.zeros(1)

    return {
        "sufficiency": float(
            100.0 * sufficiency_error / max(sufficiency_value_count, 1)
        ),
        "count": {
            "mean": float(counts.mean()),
            "median": float(np.median(counts)),
            "p90": float(np.quantile(counts, 0.90)),
        },
        "realism": float(
            100.0 * np.dot(usage, realism)
        ),
        "oracle_fit": float(
            100.0
            * oracle_coverage_error
            / max(float(soft_mass.sum()), 1e-12)
        ),
    }


def evaluate_stability(
    checkpoint_paths: Sequence[Union[str, Path]],
) -> Dict[str, object]:
    prototype_sets = [
        _leaf_prototypes(load_archpnet_checkpoint(path, "cpu")[0])
        for path in checkpoint_paths
    ]
    pairwise = []
    for left_index, right_index in combinations(range(len(prototype_sets)), 2):
        left = prototype_sets[left_index]
        right = prototype_sets[right_index]
        size = max(len(left), len(right))
        cost = np.ones((size, size), dtype=np.float64)
        cost[: len(left), : len(right)] = np.clip(
            np.abs(left[:, None, :] - right[None, :, :]).mean(axis=-1),
            0.0,
            1.0,
        )
        row, column = linear_sum_assignment(cost)
        pairwise.append(
            {
                "left": int(left_index),
                "right": int(right_index),
                "stability": float(
                    100.0 * (1.0 - cost[row, column].sum() / size)
                ),
            }
        )
    scores = np.asarray(
        [item["stability"] for item in pairwise],
        dtype=np.float64,
    )
    return {
        "stability": float(scores.mean()),
        "standard_deviation": float(scores.std(ddof=0)),
        "seed_count": int(len(prototype_sets)),
        "pairwise": pairwise,
    }
