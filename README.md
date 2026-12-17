<p align="center">
  <img src="assets/timestral-banner.jpg" alt="Timestral" width="100%">
</p>

# Timestral

<p>
  <a href="https://mistral.ai/news/timestral">Blog post</a> ·
  <a href="https://huggingface.co/collections/mistralai/timestral">Hugging Face collection</a> ·
  <a href="#license">License</a>
</p>

Timestral is a family of time series foundation models for multivariate probabilistic forecasting, with support for past-only and known-future covariates.
This repository provides standalone inference for Timestral models. It needs only PyTorch, NumPy, `safetensors` and `huggingface_hub`, and runs on CPU or GPU.

> **License:** the code in this repository is licensed under [Apache 2.0](LICENSE). The Timestral model weights are released separately on the Hugging Face Hub under a [Modified MIT license](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE). See [License](#license).

## Highlights

At launch, Timestral-209M ranked first among pretrained and zero-shot models on the three main public forecasting benchmarks:

- 🥇 **GIFT-Eval**: #1 among pretrained and zero-shot models.
- 🥇 **TIME**: #1 across 98 tasks.
- 🥇 **fev-bench**: #1 across 100 tasks.

All four sizes (5M, 28M, 123M, 209M) sit on the Pareto front of accuracy versus model size. Full results are in the [blog post](https://mistral.ai/news/timestral) and the model cards on [Hugging Face](https://huggingface.co/collections/mistralai/timestral).

- **Multivariate**: the variates of a series are forecast jointly.
- **Covariates**: past-only, known-future and categorical.
- **Probabilistic**: 21 quantiles per time step.
- **Long context**: up to 32,768 steps.
- **CPU-friendly**: no GPU needed for inference.

## Install

```bash
pip install git+https://github.com/mistralai/timestral.git   # Python >= 3.10, torch >= 2.4
```

Or from a clone with [uv](https://docs.astral.sh/uv/), using the versions pinned in `uv.lock`:

```bash
git clone https://github.com/mistralai/timestral.git && cd timestral
uv sync --frozen
source .venv/bin/activate
```

## Models

The weights are on the Hugging Face Hub, in the Mistral AI organization:

| model | Hub repo | weights (fp32) |
|---|---|---|
| Timestral-5M | [`mistralai/Timestral-5M`](https://huggingface.co/mistralai/Timestral-5M) | 21 MB |
| Timestral-28M | [`mistralai/Timestral-28M`](https://huggingface.co/mistralai/Timestral-28M) | 111 MB |
| Timestral-123M | [`mistralai/Timestral-123M`](https://huggingface.co/mistralai/Timestral-123M) | 490 MB |
| Timestral-209M | [`mistralai/Timestral-209M`](https://huggingface.co/mistralai/Timestral-209M) | 837 MB |

`from_pretrained` downloads `config.json` and `model.safetensors` once to the Hub cache.

## Forecast

```python
import numpy as np
from timestral import TimestralForecaster

forecaster = TimestralForecaster.from_pretrained("mistralai/Timestral-209M")  # device="cuda" for a GPU

context = np.random.randn(2, 1, 2000).cumsum(-1)        # (series, variates, time); NaN = missing
forecast = forecaster.forecast(context, prediction_length=96)

forecast.quantiles.shape   # (2, 1, 96, 21): series, variates, horizon, quantile levels
forecast.quantile_levels   # (0.01, 0.05, 0.1, ..., 0.9, 0.95, 0.99)
forecast.median            # (2, 1, 96)
forecast.quantile(0.9)     # (2, 1, 96)
forecast.probability_above(10.0)  # (2, 1, 96): quantile-interpolated threshold risk
forecast.probability_outside(6.5, 9.0)  # risk outside a locally justified safe range
```

- `context` can be `(B, V, T)`, `(B, T)` (one variate per series) or `(T,)` (one series),
  as a NumPy array or a torch tensor. The variates of a series are forecast jointly.
- NaN marks a missing value. `observation_mask` (same shape, False = missing) can mark more.
- The context is capped at the trained length (32768 steps); the most recent steps are kept.
- Horizons longer than one decode block (32 patches = 1024 steps) are forecast block by
  block; each block's median is fed back as context.
- `lower_bounds` and `upper_bounds` accept a scalar, `(variates,)`, or
  `(series, variates)` array to enforce physical limits on the returned quantiles.

For example, a three-variate water-quality series containing dissolved oxygen, pH, and
temperature can use parameter-specific bounds:

```python
forecast = forecaster.forecast(
    context,
    prediction_length=96,
    known_covariates=weather_and_calendar,
    lower_bounds=[0.0, 0.0, -5.0],
    upper_bounds=[25.0, 14.0, 40.0],
    clip_nonnegative=False,
)
```

Use locally justified bounds and evaluate forecasts with rolling-origin backtests against
seasonal and persistence baselines. Forecasts complement field and laboratory measurements;
they do not by themselves establish contamination, safety, attribution, or compliance.
Threshold probabilities can support review queues, but should be calibrated on local held-out
observations before alerting.

### Rolling water-quality evaluation

Use a regular grid with missing values marked by NaN. This example assumes two daily
series in the order chlorophyll-a and temperature, with Python dates in `dates`.
Choose the seasonal lag and thresholds for the site.

```python
from timestral.backtest import backtest
from timestral.calibration import Calibration

def predict(history, horizon):
    return forecaster.forecast(history, horizon, transform=["log", None],
                               clip_nonnegative=False)

run = backtest(predict, observations, initial=730, horizon=7, season=365,
               step=7, dates=dates)
scores = run.scores(threshold=[10.0, 25.0])
print(scores["model"]["mase"])  # (variable, lead)

# Use a dedicated calibration period ending before the first evaluation origin.
calibration = Calibration.fit(run, threshold=[10.0, 25.0])
raw = predict(observations[None], 7)
adjusted = calibration.adjust(raw)
risk = calibration.probability_above(raw)
```

- `observations` has shape `(V, T)` or `(T,)`. Each callback receives only the
  prefix `(1, V, origin)` and the horizon. For weather inputs, retrieve the forecast
  available at that origin. Keep measured future weather out of the callback.
- Compare `model`, `persistence`, `seasonal` and, with dates, `climatology`.
  Climatology pools earlier observations by month and day. Missing matches are
  omitted. Inspect `count` before comparing scores. Point baselines repeat one
  value across all quantiles.
- MASE uses each prefix's mean absolute seasonal difference. WQL averages twice
  the summed pinball loss across levels and divides by summed absolute observations.
  Undefined scales or denominators yield NaN. Coverage uses central 80% and 90%
  intervals. A threshold adds Brier scores and equal-width reliability bins with
  `bin_count`, `mean_probability` and `event_rate`.
- Use `transform`, `past_transform` and `known_transform` for targets and numeric
  covariates. Each accepts one name or a per-channel list. Use `log` for positive
  values, `log1p` above −1, `logit` strictly between 0 and 1, or `None`.
  Quantiles and bounds use original units. Feedback respects bounds on both passes.
- Threshold probabilities interpolate between quantiles and extrapolate with
  exponential tails matching the adjacent slope. Flat edges carry no additional
  tail. These are modeling assumptions. Check reliability on later data.
- Calibration fits residual quantiles and isotonic exceedance curves independently
  per variable and lead. Both methods consume the original forecast. Sample ranks
  are capped at available observations. Sparse events and serial dependence can
  limit calibration. Evaluate on a separate, later period before operational use.

For a single sensor or satellite series, `timestral.water.prepare_water` aggregates
complete intervals in `[start, stop)` using NumPy timestamps and a duration such as
`np.timedelta64(7, "D")`. Set `expected` to scheduled readings per interval.
Use `median` as the target and `fraction_observed` as a past covariate. Censored
values are excluded and counted separately. Supply measured additive bias via
`drift`. Optional `max_change` rejects jumps from the last accepted reading and
`flatline` rejects repeated readings starting at the specified run length. Inspect
rejections for real changes before using either filter.

### Water-quality covariates

Keep measurements at their available precision: a sunshine duration such as
`6.465972222222222` hours is a valid floating-point covariate and does not need rounding.
Stack observations available at the forecast origin as past covariates:

```python
past = np.stack([sunshine_duration_hours, tsm, kd490], axis=1)

forecast = forecaster.forecast(
    water_quality_targets,
    prediction_length=horizon,
    past_covariates=past,
    known_covariates=forecast_weather_and_calendar,
    lower_bounds=physical_lower_bounds,
    upper_bounds=physical_upper_bounds,
    clip_nonnegative=False,
)
```

Use TSM, Kd490, sunshine, rainfall, wind, discharge, and field observations as
`past_covariates` when they are observed only through the forecast origin. Put them in
`known_covariates` only when their future values come from a forecast issued at or before
that origin. Align every source to one regular time grid, retain missing values as `NaN`,
and include seasonal/calendar covariates.

### Loading options

`from_pretrained` takes a Hub repo id or a local directory with `config.json` and
`model.safetensors`. 

- `revision` pins a branch, tag or commit; `cache_dir` and `token` work as in `huggingface_hub`.
- `local_files_only=True` (or `HF_HUB_OFFLINE=1`) reads from the cache without network access.

### Covariates

```python
forecast = forecaster.forecast(
    context,                          # (B, V, T)
    prediction_length=96,
    past_covariates=past,             # (B, C_past, T): known over the context only
    known_covariates=known,           # (B, C_known, T + 96): known over context and horizon
)
```

Covariates are conditioning rows: they are not forecast, and covariate rows never read the
targets. Known-future covariate rows whose values are all 0 or 1 are treated as indicators.
NaN marks a missing covariate value.

### Categorical covariates

```python
forecast = forecaster.forecast(
    context,
    prediction_length=96,
    categorical_past_covariates=codes_past,     # (B, C, T) numeric category codes, NaN = missing
    categorical_known_covariates=codes_known,   # (B, C, T + 96)
)
```

Pass categories as numeric codes (for example `pandas.factorize`), with NaN for missing values
and for any padding. For a univariate target each categorical row is target-encoded per series:
category `c` becomes `(mean + sum_c) / (1 + count_c)` over the forward-filled context, missing
values form their own category, and a category absent from the context maps to the series
mean. Multivariate targets receive the raw codes. Encoded rows are appended after the numeric
covariates. `timestral.covariate_encoding.target_encode` exposes the encoding.

## Architecture

Timestral is a causal patch-based transformer trained with Decoupled Horizon Forecasting (DHF), where forecasts are generated from separate prediction tokens that read the causally encoded context. Each variate is a target, a past-only covariate or a known-future covariate: covariates pass information to targets but never read them, and only known-future covariates see the forecast horizon. A quantile head outputs 21 non-crossing quantiles per time step, and each forecast patch is denormalized with the statistics of the context and the block's earlier predicted medians.

## Benchmarks

Timestral is evaluated zero-shot on three benchmarks, with the forecaster defaults and the full
history up to 32768 steps as context:

| benchmark | inputs beyond the target |
|---|---|
| [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) (97 configs) | `past_feat_dynamic_real` as past covariates |
| [fev-bench](https://github.com/autogluon/fev) (100 tasks) | past and known covariates; categorical columns target-encoded |
| [TIME](https://github.com/zqiao11/TIME) (98 tasks) | none (TIME has no covariates) |

## Contributing

We do not accept pull requests. Bug reports and questions are welcome as
[GitHub issues](https://github.com/mistralai/timestral/issues).

timestral is maintained by the team at Mistral AI. We answer issues on a
best-effort basis and fix security vulnerabilities and major bugs. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to report an issue.

## License

The code in this repository (the `timestral` package and tests) is licensed under the
Apache License 2.0. See the [LICENSE](LICENSE) file.

The Timestral model weights are not covered by the Apache License 2.0. They are distributed
separately on the Hugging Face Hub under a Modified MIT license, available in each model repository
([Timestral-5M](https://huggingface.co/mistralai/Timestral-5M/blob/main/LICENSE),
[Timestral-28M](https://huggingface.co/mistralai/Timestral-28M/blob/main/LICENSE),
[Timestral-123M](https://huggingface.co/mistralai/Timestral-123M/blob/main/LICENSE),
[Timestral-209M](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE)).
When using the model weights, you must not use them in a manner that infringes, misappropriates,
or otherwise violates any third party's rights, including intellectual property rights.
