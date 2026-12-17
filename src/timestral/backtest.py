"""Rolling-origin evaluation on a regular grid. Each origin is the first unseen index."""

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import torch
from torch import Tensor

from timestral.forecaster import Forecast


@dataclass(frozen=True)
class Backtest:
    origins: tuple[int, ...]
    actual: Tensor  # (origin, variable, lead)
    scale: Tensor  # seasonal absolute error of each training prefix
    forecasts: dict[str, Forecast]

    def scores(self, threshold=None, bins: int = 10) -> dict[str, dict[str, Tensor]]:
        """Return (variable, lead) metrics. Reliability adds a final probability-bin axis."""
        if bins < 1:
            raise ValueError("bins must be positive")
        results = {}
        for name, forecast in self.forecasts.items():
            q = forecast.quantiles
            valid = self.actual.isfinite() & q.isfinite().all(-1)
            y = self.actual.masked_fill(~valid, torch.nan)
            levels = q.new_tensor(forecast.quantile_levels)
            error = y[..., None] - q
            loss = torch.maximum(levels * error, (levels - 1) * error)
            denom = y.abs().nansum(0)
            metrics = {
                "count": valid.sum(0),
                "mase": ((forecast.median - y).abs() / self.scale).nanmean(0),
                "wql": 2 * loss.mean(-1).nansum(0) / denom.masked_fill(denom == 0, torch.nan),
            }
            for coverage, low, high in [(80, 0.1, 0.9), (90, 0.05, 0.95)]:
                inside = (forecast.quantile(low) <= y) & (y <= forecast.quantile(high))
                metrics[f"coverage_{coverage}"] = inside.float().masked_fill(~valid, torch.nan).nanmean(0)
            if threshold is not None:
                p = forecast.probability_above(threshold).masked_fill(~valid, torch.nan)
                event = (y > forecast._as_threshold(threshold)).float()
                metrics["brier"] = ((p - event) ** 2).nanmean(0)
                bucket = (p * bins).long().clamp(0, bins - 1)
                selected = (bucket[..., None] == torch.arange(bins)) & valid[..., None]
                metrics["bin_count"] = selected.sum(0)
                for key, values in [("mean_probability", p), ("event_rate", event)]:
                    metrics[key] = values[..., None].expand_as(selected).masked_fill(~selected, torch.nan).nanmean(0)
            results[name] = metrics
        return results


def backtest(
    predict: Callable[[Tensor, int], Forecast],
    values,
    *,
    initial: int,
    horizon: int,
    season: int,
    step: int = 1,
    dates: Sequence[date] | None = None,
) -> Backtest:
    """Call predict(prefix, horizon) with (1, V, T) history only. Supply dates for climatology."""
    x = torch.as_tensor(values, dtype=torch.float32, device="cpu")
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or not 1 <= season < initial or min(step, horizon) < 1 or initial + horizon > x.size(-1):
        raise ValueError("expected (V, T) or (T,), positive step/horizon and season < initial <= T - horizon")
    if dates is not None:
        if len(dates) != x.size(-1) or any(a >= b for a, b in itertools.pairwise(dates)):
            raise ValueError("dates must increase and match the time axis")
        days = torch.tensor([d.month * 100 + d.day for d in dates])
    x = x.masked_fill(~x.isfinite(), torch.nan)
    origins = tuple(range(initial, x.size(-1) - horizon + 1, step))
    predictions, scales, actuals, persistence, seasonal, climatology = [], [], [], [], [], []
    bounds = []
    levels = None
    for t in origins:
        history = x[:, :t]
        forecast = predict(history[None].clone(), horizon)
        if levels is None:
            levels = forecast.quantile_levels
            if not {0.05, 0.1, 0.5, 0.9, 0.95}.issubset(levels):
                raise ValueError("scoring requires quantiles 0.05, 0.1, 0.5, 0.9 and 0.95")
        if forecast.quantile_levels != levels or forecast.quantiles.shape != (1, len(x), horizon, len(levels)):
            raise ValueError("inconsistent prediction shape or quantile levels")
        if forecast.bounds is not None:
            bounds.append(tuple(b.detach().cpu() for b in forecast.bounds))
        predictions.append(forecast.quantiles[0].detach().cpu().float())
        actuals.append(x[:, t : t + horizon])
        scale = (history[:, season:] - history[:, :-season]).abs().nanmean(-1, keepdim=True)
        scales.append(scale.masked_fill(scale == 0, torch.nan))
        last = torch.where(history.isfinite(), torch.arange(t), -1).amax(-1, keepdim=True)
        persistence.append(history.gather(1, last.clamp_min(0)).expand(-1, horizon))
        seasonal.append(history[:, t - season + torch.arange(horizon) % season])
        if dates is not None:
            daily = []
            for day in days[t : t + horizon]:
                sample = history[:, days[:t] == day]
                if sample.size(1):
                    daily.append(torch.nanquantile(sample, x.new_tensor(levels), dim=1).T)
                else:
                    daily.append(x.new_full((len(x), len(levels)), torch.nan))
            climatology.append(torch.stack(daily, dim=1))
    if bounds and len(bounds) != len(origins):
        raise ValueError("supply forecast bounds consistently across origins")
    support = (torch.cat([lo for lo, _ in bounds]), torch.cat([hi for _, hi in bounds])) if bounds else None
    forecasts = {"model": Forecast(torch.stack(predictions), levels, support)}
    for name, rows in [("persistence", persistence), ("seasonal", seasonal)]:
        forecasts[name] = Forecast(torch.stack(rows)[..., None].expand(-1, -1, -1, len(levels)), levels)
    if dates is not None:
        forecasts["climatology"] = Forecast(torch.stack(climatology), levels)
    return Backtest(origins, torch.stack(actuals), torch.stack(scales), forecasts)
