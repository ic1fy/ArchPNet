from dataclasses import dataclass
from pathlib import Path

import yaml


def _project_path(value: str) -> str:
    path = Path(value).expanduser()
    return str(
        path
        if path.is_absolute()
        else (Path(__file__).resolve().parents[1] / path).resolve()
    )


@dataclass
class DataConfig:
    path: str
    dataset: str
    time_column: str = "Time"
    aggregate_column: str = "Aggregate"
    appliance: str = "Fridge"

    def __post_init__(self) -> None:
        self.path = _project_path(self.path)


@dataclass
class StateConfig:
    on_threshold_watts: float
    off_threshold_watts: float
    min_on_samples: int
    max_inactive_samples: int
    min_event_samples: int = 1
    short_event_peak_watts: float = 0.0


@dataclass
class ModelConfig:
    embedding_dim: int = 256
    patch_size: int = 16
    bilstm_layers: int = 3
    initial_root_count: int = 2
    children_per_split: int = 2
    max_tree_depth: int = 2
    prototype_temperature: float = 0.20
    state_initial_bias: float = -4.5
    state_entmax_alpha: float = 1.5
    entmax_temperature: float = 1.0
    active_entmax_alpha: float = 1.5
    off_key_count: int = 10
    local_routing_filter_kernel: int = 5
    local_routing_filter_channels: int = 8
    dropout: float = 0.1


@dataclass
class TreeGrowthConfig:
    split_fraction: float = 0.5
    max_splits_per_round: int = 3
    growth_learning_rate: float = 2e-4
    child_value_split_scale: float = 0.2
    child_key_query_scale: float = 0.0
    split_patience: int = 10
    split_min_epochs: int = 20
    initial_split_min_epochs: int = 100
    max_split_rounds: int = 5
    min_epochs_after_last_split: int = 30
    min_samples_per_child: int = 16
    min_child_cluster_fraction: float = 0.05
    min_split_reconstruction_gain: float = 0.0


@dataclass
class RuntimeConfig:
    device: str = "auto"
    seed: int = 2026
    deterministic: bool = True
    num_workers: int = 0
    epochs: int = 300


@dataclass
class ExperimentConfig:
    data: DataConfig
    state: StateConfig
    network: ModelConfig
    tree_growth: TreeGrowthConfig
    runtime: RuntimeConfig

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        with Path(path).resolve().open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
        return cls(
            data=DataConfig(**value["data"]),
            state=StateConfig(**value["state"]),
            network=ModelConfig(**value["network"]),
            tree_growth=TreeGrowthConfig(**value["tree_growth"]),
            runtime=RuntimeConfig(**value["runtime"]),
        )
