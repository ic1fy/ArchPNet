from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.loader import NILMData, restore_target_watts


def disaggregation_metrics(
    prediction_watts: np.ndarray,
    target_watts: np.ndarray,
) -> Dict[str, float]:
    prediction = np.maximum(
        np.asarray(prediction_watts, dtype=np.float64),
        0.0,
    )
    target = np.asarray(target_watts, dtype=np.float64)
    error = prediction - target
    return {
        "mae": float(np.abs(error).mean()),
        "sae": float(
            abs(float(error.sum())) / max(float(target.sum()), 1e-12)
        ),
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    nilm_data: NILMData,
    device: torch.device,
    num_workers: int = 0,
    dataset=None,
    collect_explanations: bool = False,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    evaluation_dataset = nilm_data.test_dataset if dataset is None else dataset
    loader = DataLoader(
        evaluation_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=num_workers,
    )
    model.eval()
    target_watts, target_delta, prediction_delta, active_mask = (
        [],
        [],
        [],
        [],
    )
    active_probability, leaf_probability = [], []
    for batch in loader:
        output = model(batch["aggregate"].to(device))
        target_watts.append(batch["target_watts"].numpy())
        target_delta.append(batch["target_delta"].numpy())
        active_mask.append(batch["active_mask"].numpy())
        prediction_delta.append(output["prediction"].cpu().numpy())
        if collect_explanations:
            active_probability.append(
                output["active_probability_patch"].cpu().numpy()
            )
            leaf_probability.append(
                output["active_leaf_probabilities_patch"].cpu().numpy()
            )

    arrays = {
        "target_watts": np.concatenate(target_watts, axis=0),
        "target_delta": np.concatenate(target_delta, axis=0),
        "prediction_delta": np.concatenate(prediction_delta, axis=0),
        "active_mask": np.concatenate(active_mask, axis=0),
    }
    if collect_explanations:
        arrays["active_probability_patch"] = np.concatenate(
            active_probability, axis=0
        )
        arrays["active_leaf_probabilities_patch"] = np.concatenate(
            leaf_probability, axis=0
        )
    arrays["prediction_watts"] = restore_target_watts(
        arrays["prediction_delta"],
        nilm_data.off_baseline,
        nilm_data.active_scale,
    )
    metrics = disaggregation_metrics(
        arrays["prediction_watts"],
        arrays["target_watts"],
    )
    return metrics, arrays
