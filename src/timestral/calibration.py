"""Fit on held-out rolling forecasts that precede the evaluation period."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from timestral.backtest import Backtest
from timestral.forecaster import Forecast


def _isotonic(p, event):
    """Pool equal probabilities, then merge adjacent blocks with decreasing rates."""
    knots, index, weights = np.unique(p, return_inverse=True, return_counts=True)
    successes = np.bincount(index, weights=event)
    blocks = []
    for i, (total, count) in enumerate(zip(successes, weights)):
        start = i
        while blocks and blocks[-1][1] / blocks[-1][2] > total / count:
            start, prev, weight = blocks.pop()
            total += prev
            count += weight
        blocks.append((start, total, count))
    rates = np.empty_like(knots)
    stop = len(knots)
    for start, total, count in reversed(blocks):
        rates[start:stop] = total / count
        stop = start
    return knots, rates


@dataclass(frozen=True)
class Calibration:
    levels: tuple[float, ...]
    offsets: Tensor
    thresholds: Tensor
    curves: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]

    @classmethod
    def fit(cls, run: Backtest, threshold):
        """Learn separate quantile offsets and raw exceedance maps per variable and lead."""
        f = run.forecasts["model"]
        thresholds = torch.as_tensor(threshold, dtype=f.quantiles.dtype)
        if thresholds.ndim > 1 or not thresholds.isfinite().all():
            raise ValueError("use a finite scalar or one threshold per variable")
        probabilities = f.probability_above(thresholds)
        events = run.actual > f._as_threshold(thresholds)
        levels = torch.tensor(f.quantile_levels, dtype=torch.float64)
        offsets = torch.zeros_like(f.quantiles[0])
        curves = {}
        for v, h in np.ndindex(offsets.shape[:2]):
            y = run.actual[:, v, h]
            q = f.quantiles[:, v, h]
            valid = y.isfinite() & q.isfinite().all(-1)
            residuals = (y[valid, None] - q[valid]).sort(dim=0).values
            n = len(residuals)
            if not n:
                raise ValueError(f"no calibration pairs for variable {v}, lead {h + 1}")
            # One-sided conformal ranks, bounded by the available residual sample.
            ranks = ((n + 1) * levels).ceil().long().clamp(1, n)
            offsets[v, h] = residuals[ranks - 1, torch.arange(len(levels))]
            curves[v, h] = _isotonic(probabilities[valid, v, h].numpy(), events[valid, v, h].numpy())
        return cls(f.quantile_levels, offsets, thresholds.clone(), curves)

    def _check(self, f):
        if f.quantile_levels != self.levels or f.quantiles.shape[1:] != self.offsets.shape:
            raise ValueError("forecast must match calibration variables, horizon and levels")

    def adjust(self, forecast: Forecast) -> Forecast:
        """Apply residual offsets and rearrange crossed quantiles in physical units."""
        self._check(forecast)
        q = forecast.quantiles + self.offsets.to(forecast.quantiles)
        if forecast.bounds is not None:
            lower, upper = forecast.bounds
            q = q.clamp(lower[..., None, None], upper[..., None, None])
        return Forecast(q.sort(dim=-1).values, self.levels, forecast.bounds)

    def probability_above(self, forecast: Forecast) -> Tensor:
        """Map the original forecast's probabilities at the fitted threshold."""
        self._check(forecast)
        p = forecast.probability_above(self.thresholds)
        result = p.detach().cpu().numpy().copy()
        for (v, h), (knots, rates) in self.curves.items():
            result[:, v, h] = np.interp(result[:, v, h], knots, rates)
        return torch.as_tensor(result, device=p.device)
