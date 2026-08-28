import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .entmax import entmax


def fit_kmeans(
    values: np.ndarray,
    n_clusters: int,
    n_init: int,
    random_state: int,
    sample_weight: Optional[np.ndarray] = None,
) -> object:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        fitted = KMeans(
            n_clusters=int(n_clusters),
            n_init=int(n_init),
            random_state=int(random_state),
        ).fit(values, sample_weight=sample_weight)
    return fitted


def _pool(logits: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(logits, dim=-1) - math.log(logits.shape[-1])


class PrototypeNode(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        waveform_length: int,
        depth: int,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.key = nn.Parameter(torch.randn(embedding_dim) / math.sqrt(embedding_dim))
        self.raw_waveform = nn.Parameter(torch.zeros(waveform_length))
        self.child_nodes = nn.ModuleList()

    @property
    def is_leaf(self) -> bool:
        return len(self.child_nodes) == 0

    def create_children(self, count: int) -> None:
        for _ in range(int(count)):
            child = PrototypeNode(
                len(self.key),
                len(self.raw_waveform),
                self.depth + 1,
            ).to(self.key)
            self.child_nodes.append(child)
        self.key.requires_grad_(True)
        self.raw_waveform.requires_grad_(False)

    def initialize_children(
        self,
        key_centers: torch.Tensor,
        waveform_centers: torch.Tensor,
    ) -> None:
        self.create_children(len(key_centers))
        with torch.no_grad():
            for child, key, waveform in zip(
                self.child_nodes, key_centers, waveform_centers
            ):
                child.key.copy_(F.normalize(key.to(child.key), dim=0))
                value = waveform.to(child.raw_waveform).clamp(1e-4, 1.0 - 1e-4)
                child.raw_waveform.copy_(torch.logit(value))


@dataclass
class LeafRecord:
    path: Tuple[int, ...]
    node: PrototypeNode

    @property
    def identifier(self) -> str:
        identifier = "r{}".format(self.path[0])
        for child in self.path[1:]:
            identifier += ".c{}".format(child)
        return identifier


class HierarchicalPrototypeTree(nn.Module):
    def __init__(
        self,
        root_count: int,
        embedding_dim: int,
        waveform_length: int,
        children_per_split: int,
        max_depth: int,
        prototype_temperature: float,
    ) -> None:
        super().__init__()
        self.children_per_split = int(children_per_split)
        self.max_depth = int(max_depth)
        self.prototype_temperature = float(prototype_temperature)
        self.roots = nn.ModuleList(
            [
                PrototypeNode(embedding_dim, waveform_length, 0)
                for _ in range(int(root_count))
            ]
        )

    def leaf_records(self) -> List[LeafRecord]:
        records: List[LeafRecord] = []

        def visit(node: PrototypeNode, path: Tuple[int, ...]) -> None:
            if node.is_leaf:
                records.append(LeafRecord(path, node))
                return
            for index, child in enumerate(node.child_nodes):
                visit(child, path + (index,))

        for index, root in enumerate(self.roots):
            visit(root, (index,))
        return records

    def split_initialized(
        self,
        identifier: str,
        key_centers: torch.Tensor,
        waveform_centers: torch.Tensor,
    ) -> bool:
        records = {record.identifier: record for record in self.leaf_records()}
        record = records.get(identifier)
        if record is None or record.node.depth >= self.max_depth:
            return False
        record.node.initialize_children(key_centers, waveform_centers)
        return True

    def _scores(
        self,
        query: torch.Tensor,
        nodes: Sequence[PrototypeNode],
    ) -> torch.Tensor:
        keys = torch.stack([node.key for node in nodes])
        return (
            torch.einsum(
                "...d,nd->...n",
                F.normalize(query, dim=-1),
                F.normalize(keys, dim=-1),
            )
            / self.prototype_temperature
        )

    def route_tokens_with_off(
        self,
        query: torch.Tensor,
        off_keys: torch.Tensor,
        active_bias: torch.Tensor,
        active_entmax_alpha: float,
    ) -> Dict[str, object]:
        off_logits = (
            torch.einsum(
                "...d,nd->...n",
                F.normalize(query, dim=-1),
                F.normalize(off_keys, dim=-1),
            )
            / self.prototype_temperature
        )
        root_scores = self._scores(query, list(self.roots))
        root_logits = root_scores + active_bias

        state_bank_logits = torch.stack(
            (
                _pool(off_logits),
                _pool(root_logits),
            ),
            dim=-1,
        )
        root_probability = entmax(
            root_logits,
            alpha=active_entmax_alpha,
            dim=-1,
        )
        records: List[LeafRecord] = []
        leaf_probabilities: List[torch.Tensor] = []

        def distribute(
            node: PrototypeNode,
            path: Tuple[int, ...],
            probability: torch.Tensor,
        ) -> None:
            if node.is_leaf:
                records.append(LeafRecord(path, node))
                leaf_probabilities.append(probability)
                return
            child_logits = self._scores(query, list(node.child_nodes))
            conditional = entmax(
                child_logits,
                alpha=active_entmax_alpha,
                dim=-1,
            )
            for child_index, child in enumerate(node.child_nodes):
                distribute(
                    child,
                    path + (child_index,),
                    probability * conditional[..., child_index],
                )

        for root_index, root in enumerate(self.roots):
            distribute(root, (root_index,), root_probability[..., root_index])
        leaf_probability_bank = torch.stack(leaf_probabilities, dim=-1)
        return {
            "state_bank_logits": state_bank_logits,
            "root_probabilities": root_probability,
            "leaf_probabilities": leaf_probability_bank,
            "leaf_waveforms": torch.stack(
                [torch.sigmoid(record.node.raw_waveform) for record in records]
            ),
            "records": records,
        }

    def topology(self) -> Dict[str, object]:
        def describe(node: PrototypeNode, index: int) -> Dict[str, object]:
            return {
                "index": int(index),
                "depth": int(node.depth),
                "children": [
                    describe(child, child_index)
                    for child_index, child in enumerate(node.child_nodes)
                ],
            }

        return {
            "max_depth": self.max_depth,
            "children_per_split": self.children_per_split,
            "roots": [describe(root, index) for index, root in enumerate(self.roots)],
            "leaf_ids": [record.identifier for record in self.leaf_records()],
        }

    def restore_topology(self, topology: Dict[str, object]) -> None:
        def restore(node: PrototypeNode, description: Dict[str, object]) -> None:
            children = description.get("children", [])
            if not children:
                node.child_nodes = nn.ModuleList()
                node.key.requires_grad_(True)
                node.raw_waveform.requires_grad_(True)
                return
            node.child_nodes = nn.ModuleList()
            node.create_children(len(children))
            for child, child_description in zip(node.child_nodes, children):
                restore(child, child_description)

        for root, description in zip(self.roots, topology["roots"]):
            restore(root, description)
