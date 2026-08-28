from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Standardization:
    mean: float
    scale: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardization":
        array = np.asarray(values, dtype=np.float64)
        scale = float(array.std(ddof=0))
        return cls(float(array.mean()), scale if scale > 0.0 else 1.0)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, dtype=np.float64) - self.mean) / self.scale
        ).astype(np.float32)

def continuity_breaks(timestamps, dataset: str) -> np.ndarray:
    seconds = pd.Series(timestamps).diff().dt.total_seconds().to_numpy()
    maximum = 20.0 if str(dataset).upper() == "REDD" else 120.0
    breaks = np.asarray((seconds > maximum) | (seconds < 0.0), dtype=bool)
    breaks[0] = False
    return breaks


def estimate_off_baseline(values: np.ndarray, threshold: float) -> float:
    off = np.asarray(values)[np.asarray(values) <= threshold]
    if off.size == 0:
        return 0.0
    rounded = np.rint(np.clip(off, 0.0, None)).astype(np.int64)
    return float(np.argmax(np.bincount(rounded)))


def find_events(
    values: np.ndarray,
    on_threshold: float,
    max_inactive_samples: int,
    min_on_samples: int,
    off_threshold: float,
    break_before: np.ndarray,
    min_event_samples: int = 1,
    short_event_peak_watts: float = 0.0,
) -> List[Tuple[int, int]]:
    array = np.asarray(values)
    breaks = np.asarray(break_before, dtype=bool)
    boundaries = [0, *np.flatnonzero(breaks).tolist(), len(array)]
    events: List[Tuple[int, int]] = []
    for segment_start, segment_end in zip(boundaries[:-1], boundaries[1:]):
        segment = array[segment_start:segment_end]
        support = segment > float(off_threshold)
        off_baseline = estimate_off_baseline(segment, off_threshold)
        edge_threshold = off_baseline + max(
            1.0, 0.15 * (float(off_threshold) - off_baseline)
        )
        edge_extension_limit = max(3, min(20, int(max_inactive_samples)))
        changes = np.flatnonzero(
            np.concatenate(([False], support, [False]))[1:]
            != np.concatenate(([False], support, [False]))[:-1]
        )
        runs = [
            (int(segment_start + start), int(segment_start + end))
            for start, end in zip(changes[0::2], changes[1::2])
        ]
        groups: List[List[Tuple[int, int]]] = []
        for run in runs:
            if groups and run[0] - groups[-1][-1][1] <= max_inactive_samples:
                groups[-1].append(run)
            else:
                groups.append([run])
        for group in groups:
            start, end = group[0][0], group[-1][1]
            anchors = int((array[start:end] > float(on_threshold)).sum())
            if anchors < min_on_samples:
                continue
            raw_start, raw_end = start, end
            touches_data_boundary = (
                raw_start == segment_start or raw_end == segment_end
            )
            short_but_strong = (
                float(short_event_peak_watts) > 0.0
                and int(
                    (array[raw_start:raw_end] > float(short_event_peak_watts)).sum()
                )
                >= min_on_samples
            )
            if (
                raw_end - raw_start < int(min_event_samples)
                and not touches_data_boundary
                and not short_but_strong
            ):
                continue
            while (
                start > segment_start
                and raw_start - start < edge_extension_limit
                and array[start - 1] > edge_threshold
            ):
                start -= 1
            while (
                end < segment_end
                and end - raw_end < edge_extension_limit
                and array[end] > edge_threshold
            ):
                end += 1
            events.append((start, end))
    return events
