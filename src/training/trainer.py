from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..config import ExperimentConfig
from ..data.loader import NILMData
from ..evaluation.metrics import evaluate_model
from ..models.archpnet import ArchPNet
from .tree_growth import Plateau, TreeGrowth


class ArchPNetTrainer(TreeGrowth):
    def __init__(
        self,
        model: ArchPNet,
        data: NILMData,
        config: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.data = data
        self.config = config
        self.device = device
        self.optimizer = self._new_optimizer()
        self._growth_steps = 0
        self._plateau = Plateau(
            config.tree_growth.split_patience,
            config.tree_growth.initial_split_min_epochs,
        )
        self._stage_best = None

    def _new_optimizer(self, learning_rate: float = 3e-4) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=float(learning_rate),
            weight_decay=1e-3,
        )

    def _state_schedule(self, epoch: int) -> None:
        target_alpha = float(self.config.network.state_entmax_alpha)
        target_temperature = float(self.config.network.entmax_temperature)
        softmax_epochs = 5
        anneal_epochs = 15
        if epoch <= softmax_epochs:
            alpha = 1.0
            temperature = 2.0
        elif anneal_epochs and epoch <= softmax_epochs + anneal_epochs:
            progress = (epoch - softmax_epochs) / float(anneal_epochs)
            alpha = 1.0 + progress * (target_alpha - 1.0)
            temperature = 2.0 + progress * (
                target_temperature - 2.0
            )
        else:
            alpha = target_alpha
            temperature = target_temperature
        self.model.state_entmax_alpha = float(alpha)
        self.model.entmax_temperature = float(temperature)

    def _loader(self) -> DataLoader:
        dataset = self.data.train_dataset
        event = np.asarray(
            [bool(items) for items in dataset.window_events],
            dtype=bool,
        )
        positive = int(event.sum())
        negative = int((~event).sum())
        sampler = None
        shuffle = True
        if positive and negative:
            weights = np.where(
                event,
                0.5 / positive,
                0.5 / negative,
            )
            sampler = WeightedRandomSampler(
                torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(dataset),
                replacement=True,
            )
            shuffle = False
        return DataLoader(
            dataset,
            batch_size=16,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.config.runtime.num_workers,
        )

    def _objective(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        output = self.model(batch["aggregate"])
        target = batch["target_delta"]
        return (output["prediction"] - target).pow(2).mean()

    def _train_epoch(
        self,
        epoch: int,
    ) -> float:
        self._state_schedule(epoch)
        self.model.train()
        loss_sum = 0.0
        batches = 0
        for raw in self._loader():
            batch = {name: value.to(self.device) for name, value in raw.items()}
            self.optimizer.zero_grad(set_to_none=True)
            total = self._objective(batch)
            total.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                5.0,
            )
            self.optimizer.step()
            loss_sum += float(total.detach())
            batches += 1
        return loss_sum / max(batches, 1)

    def _metrics(
        self,
        dataset,
        active_patch_mse: bool = False,
    ) -> Dict[str, object]:
        metrics, arrays = evaluate_model(
            self.model,
            self.data,
            self.device,
            self.config.runtime.num_workers,
            dataset=dataset,
            collect_explanations=False,
        )
        if not active_patch_mse:
            return metrics
        delta_error = arrays["prediction_delta"] - arrays["target_delta"]
        patch_error = delta_error.reshape(
            len(delta_error), -1, self.model.patch_size
        )
        active_blocks = arrays["active_mask"].reshape(
            len(arrays["active_mask"]), -1, self.model.patch_size
        ).any(axis=-1)
        patch_mse = np.mean(patch_error**2, axis=-1)
        metrics["active_patch_mse"] = float(np.mean(patch_mse[active_blocks]))
        return metrics

    def run(self) -> None:
        for epoch in range(1, int(self.config.runtime.epochs) + 1):
            train_loss = self._train_epoch(epoch)
            train = self._metrics(
                self.data.train_dataset,
                active_patch_mse=True,
            )
            test = self._metrics(self.data.test_dataset)
            self._maybe_split(
                train["active_patch_mse"],
                epoch,
            )
            print(
                "epoch={:03d} loss={:.6f} "
                "train_mae={:.2f}W train_sae={:.2%} "
                "test_mae={:.2f}W test_sae={:.2%}".format(
                    epoch,
                    train_loss,
                    train["mae"],
                    train["sae"],
                    test["mae"],
                    test["sae"],
                ),
                flush=True,
            )
