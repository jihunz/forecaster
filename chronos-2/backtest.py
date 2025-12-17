import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from chronos import Chronos2Pipeline


# ==========
# Backtest settings (edit these in your IDE and run this file)
# ==========
# NOTE:
# We do NOT train/finetune Chronos here. These are evaluation ("test") settings for walk-forward backtesting.
# - TEST_CONTEXT_START: earliest date allowed in the context/history given to the model
# - TEST_ASOF_*: range of "as-of" dates; for each as-of date we forecast the next HORIZON steps and score errors.
#
# Multi-year evaluation range (you can change these freely)
TEST_CONTEXT_START = "2023-01-01"
TEST_ASOF_START = "2023-01-02"
TEST_ASOF_STOP = "2025-12-31"

HORIZON = 5
STEP_BDAYS = 5  # for multi-year eval, 1 can be very slow on CPU; change to 1 for maximum resolution
SEASONALITY_BDAYS = 5

MODEL_ID = "amazon/chronos-2"
DEVICE_MAP = "cpu"

# Target representation:
# - "logret": model predicts log-returns; we convert back to level for evaluation
# - "level": model predicts the level directly
TARGET_MODE = "logret"

# Context mode
# - "expanding": context grows from TEST_CONTEXT_START to each test_asof
# - "rolling": fixed-length context window ending at each test_asof
CONTEXT_MODE = "rolling"
ROLLING_WINDOW_BDAYS = 252  # ~1 year of business days

# Regime split (low-vol vs high-vol)
REGIME_VOL_WINDOW_BDAYS = 20  # rolling window to estimate realized vol before test_asof

# Output controls
PRINT_PER_SPLIT_TABLE = False  # set True if you want to see every split row
PRINT_HEAD_N = 12  # when PRINT_PER_SPLIT_TABLE=False, still print first N rows


def regularize_time_index(
    df: pd.DataFrame,
    timestamp_col: str = "date",
    value_col: str = "value",
    freq: str = "B",
    fill_method: str = "ffill",
) -> pd.DataFrame:
    """
    Chronos `predict_df` requires timestamps with a regular frequency (no gaps).
    Many FRED series (e.g., exchange rates) have missing days (weekends/holidays),
    so we reindex to a regular calendar and fill missing values.
    """
    if df.empty:
        return df

    s = (
        df[[timestamp_col, value_col]]
        .dropna(subset=[timestamp_col])
        .assign(**{timestamp_col: lambda x: pd.to_datetime(x[timestamp_col])})
        .sort_values(timestamp_col)
        .drop_duplicates(subset=[timestamp_col], keep="last")
        .set_index(timestamp_col)[value_col]
        .astype("float64")
    )

    full_index = pd.date_range(s.index.min(), s.index.max(), freq=freq)
    s = s.reindex(full_index)

    if fill_method == "ffill":
        s = s.ffill().bfill()
    elif fill_method == "bfill":
        s = s.bfill().ffill()
    elif fill_method == "interpolate":
        s = s.interpolate(method="time").ffill().bfill()
    else:
        raise ValueError(f"Unknown fill_method: {fill_method}")

    out = s.reset_index().rename(columns={"index": timestamp_col, value_col: value_col})
    return out


def get_wd_exrate() -> pd.DataFrame:
    # NOTE: kept consistent with chronos-2/main.py for reproducible comparisons
    FRED_API_KEY = os.getenv("FRED_API_KEY")
    if not FRED_API_KEY:
        raise RuntimeError(
            "Missing FRED_API_KEY. Set environment variable FRED_API_KEY (or use a .env loader in your IDE)."
        )
    series_id = "DEXKOUS"

    url = (
        "https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&api_key={FRED_API_KEY}&file_type=json"
    )

    df = pd.read_json(url)
    obs = pd.DataFrame(df["observations"].tolist())
    obs["date"] = pd.to_datetime(obs["date"])
    obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
    obs = obs.dropna(subset=["value"]).sort_values("date")

    # Make timestamps regular so Chronos can infer a frequency (pd.infer_freq).
    obs = regularize_time_index(obs, timestamp_col="date", value_col="value", freq="B", fill_method="ffill")
    return obs


def _series_by_date(df: pd.DataFrame, date_col: str = "date", value_col: str = "value") -> pd.Series:
    s = (
        df[[date_col, value_col]]
        .assign(**{date_col: lambda x: pd.to_datetime(x[date_col])})
        .sort_values(date_col)
        .drop_duplicates(subset=[date_col], keep="last")
        .set_index(date_col)[value_col]
        .astype("float64")
    )
    s.name = value_col
    return s


@dataclass(frozen=True)
class BacktestRow:
    test_asof: pd.Timestamp
    mae_chronos: float
    mae_naive: float
    mae_seasonal: float
    mase_chronos: float
    mase_naive: float
    mase_seasonal: float
    diracc_chronos: float
    diracc_naive: float
    diracc_seasonal: float
    pre_vol: float


def backtest_expanding(
    df: pd.DataFrame,
    pipeline: Chronos2Pipeline,
    test_context_start: str,
    test_asof_start: str,
    test_asof_stop: str,
    context_mode: str = "expanding",
    rolling_window_bdays: int = 252,
    horizon: int = 5,
    step: int = 5,
    seasonality_bdays: int = 5,
    series_id: str = "USDKRW",
    target_mode: str = "logret",
    regime_vol_window_bdays: int = 20,
) -> list[BacktestRow]:
    """
    Expanding-window walk-forward backtest.
    For each test_asof date, use [test_context_start, test_asof] as context and forecast `horizon` business days.
    Evaluate MAE on the forecast timestamps (same timestamps for all models).
    """
    full_series = _series_by_date(df, "date", "value")

    context_start_ts = pd.Timestamp(test_context_start)
    asof_start_ts = pd.Timestamp(test_asof_start)
    asof_stop_ts = pd.Timestamp(test_asof_stop)

    # Ensure we don't choose a test_asof that doesn't have enough future ground truth.
    max_test_asof = full_series.index.max() - pd.offsets.BDay(horizon)
    asof_stop_ts = min(asof_stop_ts, max_test_asof)

    # Candidate test_asof dates (on the same business-day grid as the data)
    candidates = pd.date_range(asof_start_ts, asof_stop_ts, freq=pd.offsets.BDay(step))

    rows: list[BacktestRow] = []
    seasonal_lag = pd.offsets.BDay(seasonality_bdays)

    def _sign(x: float) -> int:
        if x > 0:
            return 1
        if x < 0:
            return -1
        return 0

    for test_asof in candidates:
        if context_mode == "expanding":
            context_slice = full_series.loc[context_start_ts:test_asof]
        elif context_mode == "rolling":
            window_start = pd.Timestamp(test_asof) - pd.offsets.BDay(rolling_window_bdays - 1)
            if window_start < context_start_ts:
                window_start = context_start_ts
            context_slice = full_series.loc[window_start:test_asof]
        else:
            raise ValueError(f"Unknown context_mode: {context_mode}")

        if len(context_slice) < 3:
            continue

        # MASE denominator: in-sample MAE of 1-step naive forecast on the *level* series.
        # (Standard non-seasonal MASE scaling; used even if we model log-returns.)
        diffs = context_slice.diff().abs().dropna()
        if diffs.empty:
            continue
        mase_denom = float(diffs.mean())
        if mase_denom == 0.0:
            # Flat series; MAE may still be 0. Avoid division-by-zero.
            mase_denom = 1e-12

        # Build model context based on the chosen target representation
        if target_mode == "logret":
            # r_t = log(y_t / y_{t-1}) defined from the 2nd timestamp onward
            logret = np.log(context_slice).diff().dropna()
            if len(logret) < 3:
                continue
            context_timestamps = logret.index
            context_target = logret.values
            last_level_value = float(context_slice.iloc[-1])
        elif target_mode == "level":
            context_timestamps = context_slice.index
            context_target = context_slice.values
            last_level_value = float(context_slice.iloc[-1])
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")

        context_df = pd.DataFrame(
            {
                "id": [series_id] * len(context_target),
                "timestamp": context_timestamps,
                "target": context_target,
            }
        )

        pred = pipeline.predict_df(
            context_df,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )

        pred_dates = pd.DatetimeIndex(pred["timestamp"])
        actual = full_series.reindex(pred_dates)
        # With regularized index, actual should exist; still guard just in case.
        mask = actual.notna()
        if mask.sum() == 0:
            continue

        y_true = actual[mask].to_numpy(dtype="float64")
        pred_point = pred.loc[mask.to_numpy(), "predictions"].to_numpy(dtype="float64")

        # Convert model outputs to level predictions for evaluation
        if target_mode == "logret":
            # pred_point are predicted log-returns; convert to level:
            # y_{T+k} = y_T * exp(sum_{i=1..k} r_{T+i})
            cum = np.cumsum(pred_point)
            y_hat = last_level_value * np.exp(cum)
        else:
            y_hat = pred_point

        # Baselines are computed on the *level* series at the same evaluation timestamps
        last_value = float(context_slice.iloc[-1])
        y_naive = np.full_like(y_true, fill_value=last_value, dtype="float64")

        seasonal_vals = np.array(
            [context_slice.get(pd.Timestamp(ts) - seasonal_lag, np.nan) for ts in pred_dates[mask]],
            dtype="float64",
        )
        seasonal_vals = np.where(np.isnan(seasonal_vals), last_value, seasonal_vals)

        mae_chronos = float(np.mean(np.abs(y_hat - y_true)))
        mae_naive = float(np.mean(np.abs(y_naive - y_true)))
        mae_seasonal = float(np.mean(np.abs(seasonal_vals - y_true)))

        # Direction accuracy (step-wise): sign of change per step
        # Compare predicted and actual step directions over the forecast horizon.
        y0 = last_value
        actual_steps = np.concatenate([[y0], y_true])
        pred_steps = np.concatenate([[y0], y_hat])
        naive_steps = np.concatenate([[y0], y_naive])
        seasonal_steps = np.concatenate([[y0], seasonal_vals])

        actual_dirs = np.array([_sign(actual_steps[i + 1] - actual_steps[i]) for i in range(len(y_true))], dtype=int)
        pred_dirs = np.array([_sign(pred_steps[i + 1] - pred_steps[i]) for i in range(len(y_true))], dtype=int)
        naive_dirs = np.array([_sign(naive_steps[i + 1] - naive_steps[i]) for i in range(len(y_true))], dtype=int)
        seasonal_dirs = np.array(
            [_sign(seasonal_steps[i + 1] - seasonal_steps[i]) for i in range(len(y_true))], dtype=int
        )

        diracc_chronos = float(np.mean(pred_dirs == actual_dirs))
        diracc_naive = float(np.mean(naive_dirs == actual_dirs))
        diracc_seasonal = float(np.mean(seasonal_dirs == actual_dirs))

        # Pre-asof volatility proxy: std of recent log returns before/including test_asof
        pre_logret = np.log(context_slice).diff().dropna()
        if len(pre_logret) >= 2:
            pre_vol = float(pre_logret.tail(regime_vol_window_bdays).std(ddof=0))
        else:
            pre_vol = float("nan")

        rows.append(
            BacktestRow(
                test_asof=pd.Timestamp(test_asof),
                mae_chronos=mae_chronos,
                mae_naive=mae_naive,
                mae_seasonal=mae_seasonal,
                mase_chronos=float(mae_chronos / mase_denom),
                mase_naive=float(mae_naive / mase_denom),
                mase_seasonal=float(mae_seasonal / mase_denom),
                diracc_chronos=diracc_chronos,
                diracc_naive=diracc_naive,
                diracc_seasonal=diracc_seasonal,
                pre_vol=pre_vol,
            )
        )

    return rows


def _summarize(rows: list[BacktestRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        {
            "test_asof": [r.test_asof for r in rows],
            "mae_chronos": [r.mae_chronos for r in rows],
            "mae_naive": [r.mae_naive for r in rows],
            "mae_seasonal": [r.mae_seasonal for r in rows],
            "mase_chronos": [r.mase_chronos for r in rows],
            "mase_naive": [r.mase_naive for r in rows],
            "mase_seasonal": [r.mase_seasonal for r in rows],
            "diracc_chronos": [r.diracc_chronos for r in rows],
            "diracc_naive": [r.diracc_naive for r in rows],
            "diracc_seasonal": [r.diracc_seasonal for r in rows],
            "pre_vol": [r.pre_vol for r in rows],
        }
    )
    return df


def main():
    df = get_wd_exrate()
    pipeline = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=DEVICE_MAP)

    rows = backtest_expanding(
        df=df,
        pipeline=pipeline,
        test_context_start=TEST_CONTEXT_START,
        test_asof_start=TEST_ASOF_START,
        test_asof_stop=TEST_ASOF_STOP,
        context_mode=CONTEXT_MODE,
        rolling_window_bdays=ROLLING_WINDOW_BDAYS,
        horizon=HORIZON,
        step=STEP_BDAYS,
        seasonality_bdays=SEASONALITY_BDAYS,
        target_mode=TARGET_MODE,
        regime_vol_window_bdays=REGIME_VOL_WINDOW_BDAYS,
    )

    bt = _summarize(rows)
    if bt.empty:
        print("No backtest rows produced. Check date ranges and data availability.")
        return

    # Per-split table
    if PRINT_PER_SPLIT_TABLE:
        print(bt.to_string(index=False))
    else:
        head = bt.head(PRINT_HEAD_N)
        print(head.to_string(index=False))
        if len(bt) > len(head):
            print(f"\n... ({len(bt) - len(head)} more rows)")

    # Summary (overall)
    summary_mae = bt[["mae_chronos", "mae_naive", "mae_seasonal"]].agg(["mean", "std", "min", "max"])
    print("\nSummary (MAE):")
    print(summary_mae.to_string())

    summary_mase = bt[["mase_chronos", "mase_naive", "mase_seasonal"]].agg(["mean", "std", "min", "max"])
    print("\nSummary (MASE):")
    print(summary_mase.to_string())

    summary_dir = bt[["diracc_chronos", "diracc_naive", "diracc_seasonal"]].agg(["mean", "std", "min", "max"])
    print("\nSummary (Direction accuracy):")
    print(summary_dir.to_string())

    # Win rates
    win_naive = float((bt["mae_chronos"] < bt["mae_naive"]).mean())
    win_seasonal = float((bt["mae_chronos"] < bt["mae_seasonal"]).mean())
    print("\nWin rate:")
    print(f"Chronos < Naive: {win_naive:.3f}")
    print(f"Chronos < Seasonal naive({SEASONALITY_BDAYS}B): {win_seasonal:.3f}")

    # Regime split (low/high vol) based on median pre_vol over all splits
    bt_reg = bt.dropna(subset=["pre_vol"]).copy()
    if not bt_reg.empty:
        thr = float(bt_reg["pre_vol"].median())
        bt_reg["regime"] = np.where(bt_reg["pre_vol"] <= thr, "low_vol", "high_vol")

        def _reg_summary(df_: pd.DataFrame) -> pd.Series:
            return pd.Series(
                {
                    "n": len(df_),
                    "mean_mae_chronos": float(df_["mae_chronos"].mean()),
                    "mean_mae_naive": float(df_["mae_naive"].mean()),
                    "win_rate_vs_naive": float((df_["mae_chronos"] < df_["mae_naive"]).mean()),
                    "mean_diracc_chronos": float(df_["diracc_chronos"].mean()),
                    "mean_diracc_naive": float(df_["diracc_naive"].mean()),
                }
            )

        reg_table = bt_reg.groupby("regime", observed=True).apply(_reg_summary).reset_index()
        print("\nRegime breakdown (by pre_vol median split):")
        print(reg_table.to_string(index=False))


if __name__ == "__main__":
    main()
