import os
import random

import numpy as np
import torch

from .config import ExperimentConfig
from .data.loader import load_data
from .models.archpnet import ArchPNet
from .training.trainer import ArchPNetTrainer


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _set_seed(seed: int, deterministic: bool) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)


class ArchPNetExperiment:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        _set_seed(config.runtime.seed, config.runtime.deterministic)
        self.device = _resolve_device(config.runtime.device)
        self.data = load_data(config.data, config.state)
        self.window_length = self.data.train_dataset.window_length
        waveforms = self.data.train_dataset.local_active_waveforms(
            config.network.patch_size
        )
        self.model = ArchPNet(
            config.network,
            root_count=config.network.initial_root_count,
            window_length=self.window_length,
        )
        self.model.initialize_prototypes(
            waveforms,
            random_state=config.runtime.seed,
        )
        self.model.initialize_key_banks(random_state=config.runtime.seed)

    def train(self) -> None:
        ArchPNetTrainer(
            self.model,
            self.data,
            self.config,
            self.device,
        ).run()
