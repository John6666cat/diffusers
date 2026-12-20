"""Research-only Spectrum placement v0.3. No scheduler or model mutation."""

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PlacementProfile:
    coordinate: Literal["sigma", "sigma_ratio"]
    threshold: float
    minimum_prefix: int
    steps: tuple[int, ...]
    restore: int = 0
    full_compute: tuple[int, ...] = ()


ANIMA_BASE = PlacementProfile("sigma", 0.85, 0, (64, 79))
KLEIN_BASE_4B = PlacementProfile("sigma", 0.925, 0, (50, 80))
SD15 = PlacementProfile("sigma_ratio", 0.75, 6, (20, 24, 36))
SDXL = PlacementProfile("sigma_ratio", 0.75, 6, (20, 24, 28, 36), restore=1, full_compute=(20,))


def forecast_indices(sigmas, profile: PlacementProfile) -> tuple[int, ...]:
    """Plan once from an N+1 grid. The terminal zero is not a denoising step."""
    n = len(sigmas) - 1
    if n not in profile.steps:
        raise ValueError("Unsupported step count for this placement profile")
    values = sigmas.tolist() if hasattr(sigmas, "tolist") else sigmas
    if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) for s in values):
        raise ValueError("Expected a finite one-dimensional sigma grid")
    if values[-1] != 0 or any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError("Expected strictly descending sigmas with a terminal zero")
    if profile.coordinate == "sigma_ratio":
        x = [s / (1 + s) for s in values]
    elif profile.coordinate == "sigma" and values[0] <= 1:
        x = values
    else:
        raise ValueError("Unsupported placement coordinate or grid")
    if any(a <= b for a, b in zip(x, x[1:])):
        raise ValueError("Collapsed placement intervals")
    start = max(1, profile.minimum_prefix, sum(s >= profile.threshold for s in x[:-1]))
    stop = n - 4
    r = max(0, stop - start)
    budget = max(0, min((2 * r - 2) // 3, (4 * r + 40) // 9))
    if n <= 18 or n in profile.full_compute or budget < 4:
        return ()
    # Restore predictions only after optimizing. Do not move any later predictions.
    return _allocate(x, start, stop, budget)[profile.restore:]


def _allocate(x, start, stop, budget):
    weights = [math.exp(7.47267145874779 * x[i]) * (x[i] - x[i + 1]) for i in range(start, stop)]
    total = sum(weights)
    # (forecast count, consecutive forecasts) -> (loss, indices), with lexicographic ties.
    states = {(0, 0): (0.0, ())}
    for i in range(start, stop):
        q = sum(weights[i - start:]) / total
        scale = math.exp(7.46 * x[i]) * (x[i] - x[i + 1])
        choices = (i in (start, start + 2),) if i < start + 4 else (False, True)
        updated = {}
        for (count, run), (loss, indices) in states.items():
            for predict in choices:
                if predict:
                    if count == budget or run == 2:
                        continue
                    cost = scale * (x[i - run - 1] - x[i])
                    key = (count + 1, run + 1)
                    value = (loss + cost * (1 + 2 * q if run else 1), indices + (i,))
                else:
                    key, value = (count, 0), (loss, indices)
                if key not in updated or value < updated[key]:
                    updated[key] = value
        states = updated
    # Prefer the requested budget, falling back to the largest feasible smaller count.
    return min((-count, loss, indices) for (count, _), (loss, indices) in states.items())[2]
