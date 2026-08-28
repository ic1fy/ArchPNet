from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import DataConfig, StateConfig
from .events import (
    Standardization,
    continuity_breaks,
    estimate_off_baseline,
    find_events,
)


def restore_target_watts(
    delta: np.ndarray,
    off_baseline: float,
    active_scale: float,
) -> np.ndarray:
    return np.maximum(
        float(off_baseline) + float(active_scale) * np.asarray(delta, dtype=np.float32),
        0.0,
    ).astype(np.float32)


class EventWindowDataset(Dataset):
    def __init__(
        self,
        aggregate: np.ndarray,
        target_watts: np.ndarray,
        starts: Sequence[int],
        events: Sequence[Tuple[int, int]],
        window_length: int,
        off_baseline: float,
        active_scale: float,
        active_clip: float,
    ) -> None:
        self.aggregate = np.asarray(aggregate, dtype=np.float32)
        self.target_watts = np.asarray(target_watts, dtype=np.float32)
        self.starts = np.asarray(starts, dtype=np.int64)
        events = list(events)
        self.window_length = int(window_length)
        self.off_baseline = float(off_baseline)
        self.active_scale = float(active_scale)
        self.active_clip = float(active_clip)
        self.supervision_active = np.zeros(len(self.target_watts), dtype=bool)
        for start, end in events:
            self.supervision_active[start:end] = True
        self.window_events = [
            [
                (
                    max(start, int(window_start)) - int(window_start),
                    min(end, int(window_start) + self.window_length)
                    - int(window_start),
                )
                for start, end in events
                if end > int(window_start)
                and start < int(window_start) + self.window_length
            ]
            for window_start in self.starts
        ]

    def __len__(self) -> int:
        return int(len(self.starts))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        start = int(self.starts[index])
        end = start + self.window_length
        target = self.target_watts[start:end]
        active = self.supervision_active[start:end]
        cleaned = np.where(
            active,
            np.clip(target, 0.0, self.active_clip),
            self.off_baseline,
        )
        target_delta = np.maximum(
            (cleaned - self.off_baseline) / self.active_scale,
            0.0,
        ).astype(np.float32)
        return {
            "aggregate": torch.from_numpy(self.aggregate[start:end].copy()),
            "target_delta": torch.from_numpy(target_delta),
            "target_watts": torch.from_numpy(target.copy()),
            "active_mask": torch.from_numpy(active.astype(np.float32)),
        }

    def local_active_waveforms(self, length: int) -> np.ndarray:
        waveforms = []
        for start in self.starts:
            start = int(start)
            target = self.target_watts[start : start + self.window_length]
            active = self.supervision_active[start : start + self.window_length]
            cleaned = np.where(
                active,
                np.clip(target, 0.0, self.active_clip),
                self.off_baseline,
            )
            delta = np.maximum(
                (cleaned - self.off_baseline) / self.active_scale,
                0.0,
            )
            for patch_start in range(0, self.window_length, int(length)):
                patch_end = patch_start + int(length)
                if active[patch_start:patch_end].any():
                    waveforms.append(
                        np.clip(delta[patch_start:patch_end], 0.0, 1.0).astype(
                            np.float32
                        )
                    )
        if not waveforms:
            return np.empty((0, int(length)), dtype=np.float32)
        return np.stack(waveforms)


@dataclass
class NILMData:
    active_scale: float
    off_baseline: float
    train_dataset: EventWindowDataset
    test_dataset: EventWindowDataset


def load_data(config: DataConfig, state: StateConfig) -> NILMData:
    window_length = 576
    train_fraction = 0.8
    active_scale_quantile = 0.95
    active_clip_quantile = 0.995
    path = Path(config.path)
    frame = pd.read_csv(
        path,
        usecols=[
            config.time_column,
            config.aggregate_column,
            config.appliance,
        ],
    )
    timestamps = pd.to_datetime(frame[config.time_column])
    breaks = continuity_breaks(timestamps, config.dataset)
    aggregate_raw = frame[config.aggregate_column].to_numpy(dtype=np.float32)
    target_raw = frame[config.appliance].to_numpy(dtype=np.float32)
    train_end = int(len(frame) * train_fraction)

    aggregate_scaler = Standardization.fit(aggregate_raw[:train_end])
    aggregate = aggregate_scaler.transform(aggregate_raw)
    training_target = target_raw[:train_end]
    on_threshold = float(state.on_threshold_watts)
    off_threshold = float(state.off_threshold_watts)
    active_train = training_target[training_target > on_threshold]
    active_scale = max(float(np.quantile(active_train, active_scale_quantile)), 1e-6)
    active_clip = max(
        float(np.quantile(active_train, active_clip_quantile)), active_scale
    )
    off_baseline = estimate_off_baseline(training_target, off_threshold)

    def build(begin: int, end: int) -> EventWindowDataset:
        target = target_raw[begin:end]
        local_breaks = breaks[begin:end].copy()
        local_breaks[0] = False
        events = find_events(
            target,
            on_threshold,
            state.max_inactive_samples,
            state.min_on_samples,
            off_threshold,
            local_breaks,
            state.min_event_samples,
            state.short_event_peak_watts,
        )
        starts = [
            start
            for start in range(0, end - begin - window_length + 1, window_length)
            if not local_breaks[start + 1 : start + window_length].any()
        ]
        return EventWindowDataset(
            aggregate[begin:end],
            target,
            starts,
            events,
            window_length,
            off_baseline,
            active_scale,
            active_clip,
        )

    return NILMData(
        active_scale=active_scale,
        off_baseline=off_baseline,
        train_dataset=build(0, train_end),
        test_dataset=build(train_end, len(frame)),
    )
