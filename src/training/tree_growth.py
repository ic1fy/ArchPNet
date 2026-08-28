import math
from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, List, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from ..models.prototype_tree import fit_kmeans


@dataclass
class Plateau:
    patience: int
    minimum_epochs: int
    epoch: int = 0
    bad_epochs: int = 0
    best: float = math.inf

    def update(self, value: float) -> Tuple[bool, bool]:
        self.epoch += 1
        value = float(value)
        improved = value < self.best
        if improved:
            self.best = value

        if self.epoch <= self.minimum_epochs:
            self.bad_epochs = 0
        elif improved:
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        converged = self.bad_epochs >= self.patience
        return improved, converged

    def reset(self, minimum_epochs: int) -> None:
        self.minimum_epochs = int(minimum_epochs)
        self.epoch = 0
        self.bad_epochs = 0
        self.best = math.inf


class TreeGrowth:
    @staticmethod
    def _advance_evaluation_loader_rng() -> None:
        torch.empty((), dtype=torch.int64).random_()

    @torch.no_grad()
    def _collect_split_candidates(
        self,
    ) -> Tuple[
        Dict[str, float],
        Dict[str, Dict[str, np.ndarray]],
    ]:
        self.model.eval()
        leaf_mass: DefaultDict[str, float] = defaultdict(float)
        values: DefaultDict[str, List[np.ndarray]] = defaultdict(list)
        queries: DefaultDict[str, List[np.ndarray]] = defaultdict(list)
        weights: DefaultDict[str, List[np.ndarray]] = defaultdict(list)
        event_indices = [
            index
            for index, events in enumerate(self.data.train_dataset.window_events)
            if events
        ]
        loader = DataLoader(
            Subset(self.data.train_dataset, event_indices),
            batch_size=16,
            shuffle=False,
            num_workers=self.config.runtime.num_workers,
        )
        for raw in loader:
            aggregate = raw["aggregate"].to(self.device)
            target = raw["target_delta"].to(self.device)
            active = raw["active_mask"].to(self.device).bool()
            output = self.model(aggregate)
            target_blocks = target.reshape(
                len(target), -1, self.model.patch_size
            )
            active_blocks = active.reshape(
                len(active), -1, self.model.patch_size
            ).any(dim=-1)
            responsibility = output["active_leaf_probabilities_patch"]
            for index, leaf_id in enumerate(output["leaf_ids"]):
                weight = responsibility[..., index] * active_blocks.to(
                    responsibility.dtype
                )
                leaf_mass[leaf_id] += float(weight.sum())
                if active_blocks.any():
                    values[leaf_id].append(
                        target_blocks[active_blocks].cpu().numpy()
                    )
                    queries[leaf_id].append(
                        output["query_tokens"][active_blocks].cpu().numpy()
                    )
                    weights[leaf_id].append(
                        responsibility[..., index][active_blocks].cpu().numpy()
                    )

        candidates = {}
        for leaf_id in values:
            candidates[leaf_id] = {
                "values": np.concatenate(values[leaf_id]),
                "queries": np.concatenate(queries[leaf_id]),
                "weights": np.concatenate(weights[leaf_id]),
            }
        return dict(leaf_mass), candidates

    def _split(
        self,
        leaf_mass: Dict[str, float],
        candidates: Dict[str, Dict[str, np.ndarray]],
        epoch: int,
    ) -> int:
        minimum_child_mass = float(
            self.config.tree_growth.min_samples_per_child
        )
        minimum_parent_mass = (
            self.model.prototype_tree.children_per_split * minimum_child_mass
        )
        eligible = [
            record
            for record in self.model.prototype_tree.leaf_records()
            if record.node.depth < self.model.prototype_tree.max_depth
            and leaf_mass.get(record.identifier, 0.0) >= minimum_parent_mass
        ]
        if not eligible:
            return 0
        raw_split_count = len(eligible) * self.config.tree_growth.split_fraction
        split_limit = max(1, math.ceil(raw_split_count))
        maximum_per_round = int(self.config.tree_growth.max_splits_per_round)
        if maximum_per_round > 0:
            split_limit = min(split_limit, maximum_per_round)
        child_count = self.model.prototype_tree.children_per_split
        minimum_samples = int(math.ceil(minimum_parent_mass))
        proposals = []
        for record in eligible:
            identifier = record.identifier
            sample = candidates.get(identifier)
            if sample is None or len(sample["values"]) < minimum_samples:
                continue
            sample_weight = np.asarray(sample["weights"], dtype=np.float64)
            if float(sample_weight.sum()) < minimum_samples:
                continue
            fitted = fit_kmeans(
                sample["values"],
                n_clusters=child_count,
                n_init=10,
                random_state=self.config.runtime.seed + int(epoch) - 1,
                sample_weight=sample_weight,
            )
            labels = fitted.labels_
            parent_value = (
                torch.sigmoid(record.node.raw_waveform.detach()).cpu().numpy()
            )
            parent_error = float(
                np.sum(
                    sample_weight
                    * np.mean((sample["values"] - parent_value) ** 2, axis=1)
                )
            )
            oracle_child_error = float(
                np.sum(
                    sample_weight
                    * np.mean(
                        (sample["values"] - fitted.cluster_centers_[labels]) ** 2,
                        axis=1,
                    )
                )
            )
            cluster_mass = np.bincount(
                labels, weights=sample_weight, minlength=child_count
            )
            if np.any(cluster_mass < minimum_child_mass):
                continue
            cluster_fraction = cluster_mass / max(float(cluster_mass.sum()), 1e-12)
            if np.any(
                cluster_fraction
                < float(self.config.tree_growth.min_child_cluster_fraction)
            ):
                continue
            query_centers = []
            for cluster_index in range(child_count):
                member = labels == cluster_index
                query_centers.append(
                    np.average(
                        sample["queries"][member],
                        axis=0,
                        weights=sample_weight[member],
                    )
                )
            query_centers = np.stack(query_centers)
            query_centers /= np.maximum(
                np.linalg.norm(query_centers, axis=1, keepdims=True),
                1e-12,
            )
            parent_key = record.node.key.detach().cpu().numpy()
            parent_key /= max(float(np.linalg.norm(parent_key)), 1e-12)
            key_scale = float(self.config.tree_growth.child_key_query_scale)
            key_centers = (
                (1.0 - key_scale) * parent_key[None, :]
                + key_scale * query_centers
            )
            key_centers /= np.maximum(
                np.linalg.norm(key_centers, axis=1, keepdims=True),
                1e-12,
            )
            oracle_gain = (parent_error - oracle_child_error) / max(
                parent_error, 1e-12
            )
            if oracle_gain < self.config.tree_growth.min_split_reconstruction_gain:
                continue
            proposals.append(
                {
                    "record": record,
                    "fitted": fitted,
                    "reducible_error": parent_error - oracle_child_error,
                    "key_centers": key_centers,
                }
            )

        selected_proposals = sorted(
            proposals, key=lambda item: -item["reducible_error"]
        )[:split_limit]

        split_count = 0
        for proposal in selected_proposals:
            record = proposal["record"]
            identifier = record.identifier
            fitted = proposal["fitted"]
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                int(self.config.runtime.seed + 1009 * int(epoch))
            )
            noise = torch.randn(
                child_count,
                record.node.key.numel(),
                generator=generator,
                dtype=torch.float32,
            ).to(record.node.key)
            key_tensor = F.normalize(
                torch.as_tensor(
                    proposal["key_centers"],
                    dtype=record.node.key.dtype,
                    device=record.node.key.device,
                )
                + 1e-3 * noise,
                dim=-1,
            )
            parent_value = torch.sigmoid(record.node.raw_waveform.detach())
            centers = torch.as_tensor(
                fitted.cluster_centers_,
                dtype=record.node.raw_waveform.dtype,
                device=record.node.raw_waveform.device,
            )
            centered_offset = centers - centers.mean(dim=0, keepdim=True)
            value_tensor = (
                parent_value.unsqueeze(0)
                + float(self.config.tree_growth.child_value_split_scale)
                * centered_offset
            ).clamp(1e-4, 1.0 - 1e-4)
            if self.model.prototype_tree.split_initialized(
                identifier, key_tensor, value_tensor
            ):
                split_count += 1
        if split_count:
            self.optimizer = self._new_optimizer(
                self.config.tree_growth.growth_learning_rate
            )
        return split_count

    def _maybe_split(
        self,
        objective: float,
        epoch: int,
    ) -> None:
        if self._growth_steps >= self.config.tree_growth.max_split_rounds:
            return
        if (
            self.config.runtime.epochs - int(epoch)
            < self.config.tree_growth.min_epochs_after_last_split
        ):
            return
        value = float(objective)
        improved, converged = self._plateau.update(value)
        if improved:
            self._stage_best = {
                "state": {
                    name: value.detach().cpu().clone()
                    for name, value in self.model.state_dict().items()
                },
            }
        if not converged:
            return
        best = self._stage_best or {"state": None}
        if best["state"] is not None:
            self.model.load_state_dict(best["state"])
        self._advance_evaluation_loader_rng()
        leaf_mass, candidates = self._collect_split_candidates()
        if self._split(leaf_mass, candidates, epoch):
            self._growth_steps += 1
            self._advance_evaluation_loader_rng()
        self._stage_best = None
        self._plateau.reset(self.config.tree_growth.split_min_epochs)
