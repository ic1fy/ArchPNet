import math
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import ModelConfig
from .encoder import ConvResidualBiLSTMEncoder
from .prototype_tree import HierarchicalPrototypeTree, fit_kmeans
from .entmax import entmax


class LocalPrototypeRoutingFilter(nn.Module):
    def __init__(self, hidden_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.input_layer = nn.Conv1d(2, hidden_channels, self.kernel_size)
        self.output_layer = nn.Conv1d(hidden_channels, 1, self.kernel_size)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def _pad(self, values: torch.Tensor) -> torch.Tensor:
        amount = self.kernel_size // 2
        return F.pad(values, (amount, amount), mode="replicate")

    def forward(
        self,
        active_logit: torch.Tensor,
        root_probability: torch.Tensor,
    ) -> torch.Tensor:
        confidence = root_probability.max(dim=-1).values
        features = torch.stack((active_logit, confidence), dim=1)
        hidden = F.silu(self.input_layer(self._pad(features)))
        return active_logit + self.output_layer(self._pad(hidden)).squeeze(1)


class ArchPNet(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        root_count: int,
        window_length: int,
    ) -> None:
        super().__init__()
        self.window_length = int(window_length)
        self.patch_size = int(config.patch_size)
        self.active_root_count = int(root_count)
        self.off_key_count = int(config.off_key_count)
        self.state_entmax_alpha = float(config.state_entmax_alpha)
        self.active_entmax_alpha = float(config.active_entmax_alpha)
        self.entmax_temperature = float(config.entmax_temperature)
        self.encoder = ConvResidualBiLSTMEncoder(
            self.patch_size,
            int(config.embedding_dim),
            int(config.bilstm_layers),
            float(config.dropout),
        )
        self.off_keys = nn.ParameterList(
            [
                nn.Parameter(
                    torch.randn(config.embedding_dim) / math.sqrt(config.embedding_dim)
                )
                for _ in range(self.off_key_count)
            ]
        )
        self.active_state_bias = nn.Parameter(
            torch.tensor(float(config.state_initial_bias))
        )
        self.local_routing_filter = LocalPrototypeRoutingFilter(
            config.local_routing_filter_channels,
            config.local_routing_filter_kernel,
        )
        self.prototype_tree = HierarchicalPrototypeTree(
            root_count=self.active_root_count,
            embedding_dim=int(config.embedding_dim),
            waveform_length=self.patch_size,
            children_per_split=int(config.children_per_split),
            max_depth=int(config.max_tree_depth),
            prototype_temperature=float(config.prototype_temperature),
        )

    def off_key_bank(self) -> torch.Tensor:
        return torch.stack(list(self.off_keys), dim=0)

    def initialize_key_banks(self, random_state: int = 2026) -> None:
        count = self.off_key_count + self.active_root_count
        dimension = int(self.off_keys[0].numel())
        rng = np.random.default_rng(int(random_state))
        if count <= dimension:
            directions = np.linalg.qr(
                rng.normal(size=(dimension, count))
            )[0][:, :count].T
        else:
            directions = rng.normal(size=(count, dimension))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(
                min=1e-12
            )
        tensor = torch.as_tensor(
            directions,
            dtype=self.off_keys[0].dtype,
            device=self.off_keys[0].device,
        )
        with torch.no_grad():
            for index, key in enumerate(self.off_keys):
                key.copy_(tensor[index])
            for index, root in enumerate(self.prototype_tree.roots):
                root.key.copy_(tensor[self.off_key_count + index])

    def initialize_prototypes(
        self,
        waveforms: np.ndarray,
        random_state: int = 2026,
    ) -> None:
        values = np.asarray(waveforms, dtype=np.float32)
        fitted = fit_kmeans(
            values,
            n_clusters=self.active_root_count,
            n_init=10,
            random_state=int(random_state),
        )
        centers = fitted.cluster_centers_
        centers = np.ascontiguousarray(
            np.clip(centers, 1e-4, 1.0 - 1e-4),
            dtype=np.float32,
        )
        for root, center in zip(self.prototype_tree.roots, centers):
            value = torch.from_numpy(center).to(root.raw_waveform)
            with torch.no_grad():
                root.raw_waveform.copy_(torch.log(value / (1.0 - value)))

    def forward(
        self,
        aggregate: torch.Tensor,
    ) -> Dict[str, object]:
        query = self.encoder(aggregate)
        routing = self.prototype_tree.route_tokens_with_off(
            query,
            self.off_key_bank(),
            self.active_state_bias,
            active_entmax_alpha=self.active_entmax_alpha,
        )
        leaf_probabilities = routing["leaf_probabilities"]
        state_bank_logits = routing["state_bank_logits"]
        active_logit = state_bank_logits[..., 1] - state_bank_logits[..., 0]
        active_logit = self.local_routing_filter(
            active_logit,
            routing["root_probabilities"],
        )
        state_logits = torch.stack(
            (
                torch.zeros_like(active_logit),
                active_logit,
            ),
            dim=-1,
        ) / self.entmax_temperature
        state_probability = entmax(
            state_logits,
            alpha=self.state_entmax_alpha,
            dim=-1,
        )
        active_probability = state_probability[..., 1]
        active_value = torch.einsum(
            "bpk,km->bpm",
            leaf_probabilities,
            routing["leaf_waveforms"],
        )
        prediction_blocks = active_probability.unsqueeze(-1) * active_value
        prediction = prediction_blocks.reshape(len(aggregate), self.window_length)
        return {
            "query_tokens": query,
            "prediction": prediction,
            "active_probability_patch": active_probability,
            "active_leaf_probabilities_patch": leaf_probabilities,
            "leaf_ids": [record.identifier for record in routing["records"]],
            "leaf_waveforms": routing["leaf_waveforms"],
        }


def load_archpnet_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[ArchPNet, Dict[str, object]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    topology = checkpoint["topology"]
    model = ArchPNet(
        ModelConfig(**checkpoint["network"]),
        root_count=len(topology["roots"]),
        window_length=int(checkpoint["window_length"]),
    )
    model.prototype_tree.restore_topology(topology)
    model.load_state_dict(checkpoint["state_dict"])
    routing_state = checkpoint["routing_state"]
    model.state_entmax_alpha = float(routing_state["state_entmax_alpha"])
    model.active_entmax_alpha = float(routing_state["active_entmax_alpha"])
    model.entmax_temperature = float(routing_state["entmax_temperature"])
    return model.to(device).eval(), checkpoint
