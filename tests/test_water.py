from datetime import date

import numpy as np
import pytest
import torch

from timestral import Forecast
from timestral.backtest import backtest
from timestral.calibration import Calibration, _isotonic
from timestral.water import prepare_water

LEVELS = (0.05, 0.1, 0.5, 0.9, 0.95)


def constant(history, horizon):
    return Forecast(torch.ones(1, history.shape[1], horizon, 5), LEVELS)


def test_backtest_prefixes_and_hand_scored_metrics():
    seen = []

    def predict(history, horizon):
        seen.append(history.flatten().tolist())
        return constant(history, horizon)

    run = backtest(predict, [1, 2, 3, 4, 5, 6], initial=3, horizon=2, season=2)
    assert seen == [[1, 2, 3], [1, 2, 3, 4]]
    assert run.forecasts["seasonal"].median.tolist() == [[[2, 3]], [[3, 4]]]
    scores = run.scores(4, bins=2)
    assert scores["persistence"]["mase"].tolist() == [[0.5, 1]]
    model = scores["model"]
    torch.testing.assert_close(model["wql"], torch.tensor([[7 / 9, 9 / 11]]))
    assert model["coverage_80"].sum() == model["coverage_90"].sum() == 0
    assert model["brier"].tolist() == [[0.5, 1]]
    assert model["bin_count"].tolist() == [[[2, 0], [2, 0]]]
    assert model["event_rate"][0, 0, 0] == 0.5
    assert model["mean_probability"][0, 0, 0] == 0
    assert model["event_rate"][0, 0, 1].isnan()


def test_climatology_uses_only_previous_calendar_days_and_skips_missing():
    dates = [date(y, 3, 1) for y in range(2022, 2027)]
    run = backtest(constant, [1, 3, np.nan, 99, np.nan], initial=3, horizon=2, season=1, dates=dates)
    assert run.forecasts["climatology"].median.tolist() == [[[2, 2]]]
    assert run.forecasts["persistence"].median.tolist() == [[[3, 3]]]
    scores = run.scores(2)
    assert scores["seasonal"]["count"].sum() == 0
    assert scores["climatology"]["count"].tolist() == [[1, 0]]
    assert scores["model"]["brier"][0, 1].isnan()


def test_calibration_by_variable_and_lead():
    run = backtest(constant, [[1, 2, 3, 4, 5], [1, 2, 6, 7, 8]], initial=3, horizon=2, season=1)
    calibration = Calibration.fit(run, [4, 6])
    raw = run.forecasts["model"]
    torch.testing.assert_close(calibration.adjust(raw).median, run.actual)
    assert calibration.probability_above(raw).tolist() == [[[0, 1], [1, 1]]]
    with pytest.raises(ValueError, match="match calibration"):
        calibration.adjust(constant(run.actual, 1))
    knots, rates = _isotonic([0, 0.1, 0.1, 0.2, 0.3], [0, 1, 1, 0, 1])
    np.testing.assert_allclose(knots, [0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(rates, [0, 2 / 3, 2 / 3, 1])


def test_undefined_scale_and_empty_calibration():
    run = backtest(constant, [1, 1, np.nan], initial=2, horizon=1, season=1)
    assert run.scores()["model"]["mase"].isnan().all()
    with pytest.raises(ValueError, match="no calibration pairs"):
        Calibration.fit(run, 5)
    with pytest.raises(ValueError, match="season"):
        backtest(constant, [1, 2], initial=1, horizon=1, season=1)


def test_water_grid_counts_missing_censored_and_rejected_separately():
    start = np.datetime64("2025-01-01")
    grid = prepare_water(
        start + np.arange(8),
        [2, 3, 0, 100, 4, 4, 4, np.nan],
        start=start,
        stop=start + 12,
        interval=np.timedelta64(4, "D"),
        expected=4,
        drift=1,
        censored=[False, False, True, False] + [False] * 4,
        max_change=5,
        flatline=3,
    )
    np.testing.assert_allclose(grid.median, [1.5, 3, np.nan])
    np.testing.assert_allclose(grid.fraction_observed, [0.5, 0.5, 0])
    assert grid.censored_count.tolist() == [1, 0, 0]
    assert grid.rejected_count.tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="increasing"):
        prepare_water([1, 0], [2, 3], start=0, stop=2, interval=1, expected=1)
