"""Monthly expense forecasting.

Three models are compared with a rolling-origin (walk-forward) backtest:
each past month is predicted using only the months before it, and MAE/RMSE
are computed from those genuine out-of-sample errors.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config

MODEL_NAMES = ["Linear Regression", "Moving Average (3 mo)", "Exponential Smoothing"]
MAX_HORIZON = 6
MIN_TRAIN = 4


class InsufficientDataError(ValueError):
    pass


def linear_regression_forecast(y: np.ndarray, h: int) -> np.ndarray:
    t = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(t, y)
    future = np.arange(len(y), len(y) + h).reshape(-1, 1)
    return model.predict(future)


def moving_average_forecast(y: np.ndarray, h: int, window: int = 3) -> np.ndarray:
    w = min(window, len(y))
    return np.repeat(float(np.mean(y[-w:])), h)


def exp_smoothing_forecast(y: np.ndarray, h: int) -> np.ndarray:
    """Holt's damped-trend smoothing with ≥8 points, simple smoothing otherwise."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(y) >= 8:
            fit = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                       initialization_method="estimated").fit()
        else:
            fit = SimpleExpSmoothing(y, initialization_method="estimated").fit()
        return np.asarray(fit.forecast(h), dtype=float)


MODELS = {
    "Linear Regression": linear_regression_forecast,
    "Moving Average (3 mo)": moving_average_forecast,
    "Exponential Smoothing": exp_smoothing_forecast,
}


def mae(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def backtest(y: np.ndarray, model: str, n_tests: int | None = None) -> pd.DataFrame:
    """One-step-ahead walk-forward backtest. Returns actual vs predicted rows."""
    fn = MODELS[model]
    n = len(y)
    n_tests = n_tests or min(6, n - MIN_TRAIN)
    rows = []
    for t in range(n - n_tests, n):
        pred = max(float(fn(y[:t], 1)[0]), 0.0)
        rows.append({"step": t, "actual": float(y[t]), "predicted": pred})
    return pd.DataFrame(rows)


@dataclass
class ForecastResult:
    history: pd.Series                 # Period('M') -> amount
    forecasts: pd.DataFrame            # month, model, forecast, lower, upper
    metrics: pd.DataFrame              # model, MAE, RMSE, MAPE
    backtests: dict[str, pd.DataFrame]
    best_model: str


def forecast_expenses(series: pd.Series, horizon: int = 3) -> ForecastResult:
    """Forecast future monthly totals from a monthly series of complete months."""
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"Horizon must be between 1 and {MAX_HORIZON} months.")
    series = series.astype(float)
    n = len(series)
    if n < config.MIN_MONTHS_FOR_FORECAST:
        raise InsufficientDataError(
            f"Forecasting needs at least {config.MIN_MONTHS_FOR_FORECAST} complete months of history; "
            f"only {n} available. Import more statement history to enable forecasts.")
    if (series > 0).sum() < config.MIN_MONTHS_FOR_FORECAST:
        raise InsufficientDataError("Too many months without any spending to fit a reliable model.")
    y = series.values
    last = series.index[-1]
    future = pd.period_range(last + 1, periods=horizon, freq="M")

    metrics, backtests, frames = [], {}, []
    for name, fn in MODELS.items():
        bt = backtest(y, name)
        backtests[name] = bt
        m_rmse = rmse(bt["actual"], bt["predicted"])
        nz = bt["actual"] > 0
        mape = float(np.mean(np.abs((bt.loc[nz, "actual"] - bt.loc[nz, "predicted"]) / bt.loc[nz, "actual"]))) \
            if nz.any() else np.nan
        metrics.append({"model": name, "MAE": mae(bt["actual"], bt["predicted"]), "RMSE": m_rmse,
                        "MAPE": mape, "tests": len(bt)})
        pred = np.clip(fn(y, horizon), 0, None)
        steps = np.arange(1, horizon + 1)
        # approximate 95% band: backtest RMSE widened with horizon
        width = 1.96 * m_rmse * np.sqrt(steps)
        frames.append(pd.DataFrame({"month": future, "model": name, "forecast": pred,
                                    "lower": np.clip(pred - width, 0, None), "upper": pred + width}))
    metrics_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    return ForecastResult(history=series, forecasts=pd.concat(frames, ignore_index=True),
                          metrics=metrics_df, backtests=backtests, best_model=metrics_df.loc[0, "model"])
