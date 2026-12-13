import numpy as np
import pandas as pd
import pytest

from spendwise import forecasting as fc


def series(values, start="2025-01"):
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="M"), dtype=float)


def test_metrics():
    assert fc.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert fc.rmse([1, 2, 3], [2, 2, 5]) == pytest.approx(np.sqrt(5 / 3))


def test_linear_regression_recovers_trend():
    y = np.array([100, 110, 120, 130, 140, 150, 160], float)
    assert fc.linear_regression_forecast(y, 2) == pytest.approx([170, 180])


def test_moving_average():
    y = np.array([10, 20, 30, 40, 50], float)
    assert fc.moving_average_forecast(y, 3).tolist() == [40, 40, 40]


def test_exp_smoothing_constant_series():
    y = np.full(10, 500.0)
    assert fc.exp_smoothing_forecast(y, 3) == pytest.approx([500, 500, 500], rel=1e-3)


def test_backtest_is_out_of_sample():
    y = np.array([100, 110, 120, 130, 140, 150, 160, 170], float)
    bt = fc.backtest(y, "Linear Regression")
    assert len(bt) == 4
    assert bt["predicted"].values == pytest.approx(bt["actual"].values)   # perfect line → zero error
    # step t is predicted from y[:t] only
    assert bt["step"].tolist() == [4, 5, 6, 7]


def test_forecast_expenses_perfect_trend():
    s = series([200, 210, 220, 230, 240, 250, 260, 270])
    res = fc.forecast_expenses(s, horizon=3)
    lr = res.metrics.set_index("model").loc["Linear Regression"]
    assert lr["MAE"] == pytest.approx(0, abs=1e-6) and lr["RMSE"] == pytest.approx(0, abs=1e-6)
    assert res.best_model == "Linear Regression"
    f = res.forecasts[res.forecasts["model"] == "Linear Regression"]
    assert f["forecast"].tolist() == pytest.approx([280, 290, 300])
    assert [str(m) for m in f["month"]] == ["2025-09", "2025-10", "2025-11"]
    assert set(res.metrics["model"]) == set(fc.MODEL_NAMES)


def test_forecasts_non_negative_and_bands():
    s = series([900, 700, 500, 300, 200, 100, 50, 20])
    res = fc.forecast_expenses(s, horizon=6)
    assert (res.forecasts["forecast"] >= 0).all() and (res.forecasts["lower"] >= 0).all()
    assert (res.forecasts["upper"] >= res.forecasts["forecast"]).all()


def test_insufficient_history_raises():
    with pytest.raises(fc.InsufficientDataError):
        fc.forecast_expenses(series([100, 120, 130, 125, 140]))
    with pytest.raises(fc.InsufficientDataError):
        fc.forecast_expenses(series([0, 0, 0, 0, 100, 0, 0]))


def test_invalid_horizon():
    with pytest.raises(ValueError):
        fc.forecast_expenses(series(range(1, 13)), horizon=0)
    with pytest.raises(ValueError):
        fc.forecast_expenses(series(range(1, 13)), horizon=7)


def test_demo_data_forecast(demo_categorized):
    from spendwise import analytics as an

    res = fc.forecast_expenses(an.monthly_expense_series(demo_categorized), 3)
    assert len(res.history) == 12
    assert res.metrics["RMSE"].is_monotonic_increasing
    assert (res.metrics["RMSE"] >= res.metrics["MAE"]).all()
