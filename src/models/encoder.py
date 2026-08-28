import torch
from torch import nn


class PatchAttentionPool(nn.Module):
    def __init__(self, patch_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.score = nn.Linear(embedding_dim, 1)
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, channels, length = hidden.shape
        patches = hidden.transpose(1, 2).reshape(
            batch, length // self.patch_size, self.patch_size, channels
        )
        weights = torch.softmax(self.score(patches), dim=2)
        pooled = torch.sum(weights * patches, dim=2)
        return self.output_norm(pooled)


class ConvResidualFrontend(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.power_convolution = nn.Conv1d(1, dimension, 5, padding=2)
        self.power_pool = nn.LPPool1d(norm_type=2, kernel_size=2, stride=2)
        self.threshold_network = nn.Sequential(
            nn.Linear(2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus(),
        )
        self.gate_temperature = nn.Parameter(torch.tensor(0.25))
        self.change_convolution = nn.Conv1d(1, dimension, 5, padding=2)
        self.change_pool = nn.LPPool1d(norm_type=2, kernel_size=2, stride=2)
        self.normalization = nn.LayerNorm(dimension)

    def forward(self, aggregate: torch.Tensor) -> torch.Tensor:
        signal = aggregate.unsqueeze(1)
        power = self.power_pool(
            self.power_convolution(signal)
        ).transpose(1, 2)

        difference = torch.diff(
            aggregate,
            dim=1,
            prepend=aggregate[:, :1],
        )
        statistics = torch.stack(
            (aggregate.mean(dim=1), aggregate.std(dim=1, unbiased=False)),
            dim=-1,
        )
        threshold = self.threshold_network(statistics).unsqueeze(-1)
        temperature = self.gate_temperature.abs().clamp_min(1e-3)
        gate = torch.sigmoid(
            (aggregate.abs().unsqueeze(1) - threshold) / temperature
        )
        conditional = gate * difference.unsqueeze(1) + (
            1.0 - gate
        ) * signal
        change = self.change_pool(
            self.change_convolution(conditional)
        ).transpose(1, 2)
        return self.normalization(power + change)


class ConvResidualBiLSTMEncoder(nn.Module):
    def __init__(
        self,
        patch_size: int,
        embedding_dim: int,
        bilstm_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.frontend = ConvResidualFrontend(embedding_dim)
        self.context_encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=embedding_dim // 2,
            num_layers=int(bilstm_layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if bilstm_layers > 1 else 0.0,
        )
        self.context_norm = nn.LayerNorm(embedding_dim)
        self.patch_pool = PatchAttentionPool(patch_size // 2, embedding_dim)

    def forward(self, aggregate: torch.Tensor) -> torch.Tensor:
        hidden = self.frontend(aggregate)
        contextual, _ = self.context_encoder(hidden)
        contextual = self.context_norm(hidden + contextual)
        return self.patch_pool(contextual.transpose(1, 2))
