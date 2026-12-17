import math

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import timestral.loading
from timestral import Forecast, TimestralConfig, TimestralForecaster, TimestralModel
from timestral.covariate_encoding import target_encode

KNOTS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95)


def tiny_forecaster(block_size: int = 4, max_context: int = 256) -> TimestralForecaster:
    config = TimestralConfig(
        patch_size=8,
        d_model=32,
        num_heads=4,
        mlp_hidden_dim=64,
        block_schedule=("time", "time_variate", "time", "time_variate"),
        quantile_knots=KNOTS,
        block_size=block_size,
        context_length=max_context,
    )
    torch.manual_seed(0)
    model = TimestralModel(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return TimestralForecaster(model.eval())


def series(batch: int, variates: int, length: int, seed: int = 0, positive: bool = False) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(length, dtype=torch.float32)
    x = 10 * torch.sin(2 * math.pi * t / 24) + torch.randn(batch, variates, length, generator=g).cumsum(-1)
    return x.abs() + 1 if positive else x


@pytest.mark.parametrize(
    ("variates", "length", "horizon"),
    [(1, 100, 12), (3, 300, 50), (2, 37, 70)],  # one block; context past the cap; three blocks after a short context
)
def test_forecast_shapes_and_finite(variates: int, length: int, horizon: int) -> None:
    fc = tiny_forecaster()
    x = series(2, variates, length)
    x[0, 0, 5:9] = float("nan")
    out = fc.forecast(x, prediction_length=horizon)
    assert isinstance(out, Forecast)
    assert out.quantiles.shape == (2, variates, horizon, len(KNOTS))
    assert torch.isfinite(out.quantiles).all()
    assert (out.quantiles.diff(dim=-1) >= 0).all(), "quantiles must be sorted"


def test_symmetric_averaging_is_odd_with_covariates() -> None:
    """The negated pass negates the covariates too, so negating every input reflects the forecast exactly."""
    fc = tiny_forecaster()
    x = series(2, 1, 120, seed=3)
    past = series(2, 2, 120, seed=1)
    known = series(2, 1, 120 + 24, seed=2)
    pos = fc.forecast(x, 24, past_covariates=past, known_covariates=known, clip_nonnegative=False).quantiles
    neg = fc.forecast(-x, 24, past_covariates=-past, known_covariates=-known, clip_nonnegative=False).quantiles
    torch.testing.assert_close(neg, -pos.flip(-1), rtol=0, atol=0)


def test_forecast_respects_per_variate_bounds() -> None:
    fc = tiny_forecaster()
    x = series(2, 3, 120)
    out = fc.forecast(
        x,
        24,
        lower_bounds=[0.0, 6.5, -5.0],
        upper_bounds=[20.0, 9.5, 35.0],
        clip_nonnegative=False,
    ).quantiles

    assert (out[:, 0] >= 0.0).all() and (out[:, 0] <= 20.0).all()
    assert (out[:, 1] >= 6.5).all() and (out[:, 1] <= 9.5).all()
    assert (out[:, 2] >= -5.0).all() and (out[:, 2] <= 35.0).all()


def test_forecast_rejects_inverted_bounds() -> None:
    fc = tiny_forecaster()
    with pytest.raises(ValueError, match="lower_bounds must be <= upper_bounds"):
        fc.forecast(series(1, 2, 120), 24, lower_bounds=[0.0, 10.0], upper_bounds=[20.0, 9.0])


def test_forecast_threshold_probabilities_interpolate_quantiles() -> None:
    quantiles = torch.tensor([[[[0.0, 10.0, 20.0]], [[5.0, 15.0, 25.0]]]])
    forecast = Forecast(quantiles, (0.1, 0.5, 0.9))

    torch.testing.assert_close(forecast.probability_below([15.0, 15.0]), torch.tensor([[[0.7], [0.5]]]))
    torch.testing.assert_close(forecast.probability_above([15.0, 15.0]), torch.tensor([[[0.3], [0.5]]]))
    torch.testing.assert_close(
        forecast.probability_above(30.0), torch.tensor([[[0.1 * math.exp(-4)], [0.1 * math.exp(-2)]]])
    )
    torch.testing.assert_close(forecast.probability_outside(5.0, 15.0), torch.tensor([[[0.6], [0.6]]]))

    with pytest.raises(ValueError, match="lower threshold must be <= upper threshold"):
        forecast.probability_outside(15.0, 5.0)


def test_categorical_covariates_are_target_encoded() -> None:
    fc = tiny_forecaster()
    x = series(2, 1, 120, positive=True)
    g = torch.Generator().manual_seed(7)
    cat_known = torch.randint(0, 4, (2, 1, 120 + 24), generator=g).float()
    cat_known[0, 0, 10:20] = float("nan")
    out = fc.forecast(x, 24, categorical_known_covariates=cat_known, symmetric_averaging=False).quantiles
    encoded = torch.stack(
        [torch.from_numpy(np.concatenate(target_encode(x[i, 0].numpy(), cat_known[i, 0, :120].numpy(), cat_known[i, 0, 120:].numpy())))
         for i in range(2)]
    )[:, None]
    torch.testing.assert_close(out, fc.forecast(x, 24, known_covariates=encoded, symmetric_averaging=False).quantiles)


def test_from_pretrained_local_directory_and_hub_repo(tmp_path, monkeypatch) -> None:
    fc = tiny_forecaster()
    fc.config.save(tmp_path / "config.json")
    save_file(fc.model.state_dict(), tmp_path / "model.safetensors")
    x = series(2, 1, 100)
    expected = fc.forecast(x, prediction_length=12).quantiles

    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(timestral.loading, "snapshot_download", fake_snapshot_download)
    local = TimestralForecaster.from_pretrained(tmp_path)
    assert not calls  # an existing directory never touches the Hub
    torch.testing.assert_close(local.forecast(x, prediction_length=12).quantiles, expected, rtol=0, atol=0)

    hub = TimestralForecaster.from_pretrained("org/timestral-tiny", revision="v1", token=False, local_files_only=True)
    assert calls == [("org/timestral-tiny", {"revision": "v1", "cache_dir": None, "token": False,
                                             "local_files_only": True,
                                             "allow_patterns": ["config.json", "model.safetensors"]})]
    torch.testing.assert_close(hub.forecast(x, prediction_length=12).quantiles, expected, rtol=0, atol=0)


def test_tail_probabilities_and_point_mass():
    forecast = Forecast(torch.tensor([[[[4., 5., 6.], [5., 5., 5.]]]]), (0.01, 0.5, 0.99))
    assert forecast.probability_outside(-1000, 1000).max() == 0
    assert forecast.probability_above(5)[0, 0, 1] == 0
    assert 0 < forecast.probability_above(6.01)[0, 0, 0] < 0.01


def test_bounded_feedback_with_known_covariates(monkeypatch):
    fc = tiny_forecaster(block_size=1)
    contexts = []
    predict = fc.model.predict_block

    def capture(context, *args):
        contexts.append(context[:, -8:].clone())
        return predict(context, *args)

    monkeypatch.setattr(fc.model, "predict_block", capture)
    fc.forecast(series(1, 1, 16), 16, lower_bounds=3, upper_bounds=3, known_covariates=torch.ones(1, 1, 32))
    for block, sign in [(1, 1), (3, -1)]:
        assert (contexts[block][0] == 3 * sign).all()
        assert (contexts[block][1] == sign).all()


def test_mixed_transforms_match_manual_inference():
    fc = tiny_forecaster()
    x = torch.rand(1, 4, 32) * 0.8 + 0.1
    x[..., 4] = torch.nan
    cov = torch.rand(1, 1, 48)
    manual = torch.stack([x[:, 0].log(), x[:, 1].log1p(), x[:, 2].logit(), x[:, 3]], 1)
    raw = fc.forecast(manual, 16, known_covariates=cov.log(), clip_nonnegative=False).quantiles
    expected = torch.stack([raw[:, 0].exp(), raw[:, 1].expm1(), raw[:, 2].sigmoid(), raw[:, 3]], 1)
    result = fc.forecast(
        x,
        16,
        transform=["log", "log1p", "logit", None],
        known_transform="log",
        known_covariates=cov,
        clip_nonnegative=False,
    )
    torch.testing.assert_close(result.quantiles, expected)
    with pytest.raises(ValueError, match="log"):
        fc.forecast(torch.zeros(12), 1, transform="log")


def test_transformed_forecast_bounds_and_mask():
    fc = tiny_forecaster(block_size=1)
    x = torch.linspace(0, 0.9, 24)
    result = fc.forecast(x, 20, observation_mask=x > 0, transform="logit", lower_bounds=0.1, upper_bounds=0.8)
    assert (result.quantiles >= 0.1).all() and (result.quantiles <= 0.8).all()
    assert result.probability_outside(0.09, 0.8).max() == 0
    with pytest.raises(ValueError, match="domain"):
        fc.forecast(x, 1, transform="logit", lower_bounds=2)
    with pytest.raises(ValueError, match="channel"):
        fc.forecast(x, 1, transform=["log", None])
