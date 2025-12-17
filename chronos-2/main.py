import os
import pandas as pd
import numpy as np

from chronos import Chronos2Pipeline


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


def get_wd_exrate():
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
    # "B" (business day) matches typical exchange-rate series availability.
    obs = regularize_time_index(obs, timestamp_col="date", value_col="value", freq="B", fill_method="ffill")
    return obs


def main():
    df = get_wd_exrate()
    start = '2025-08-01'
    end = '2025-12-01'
    df_train = df[
        (df['date'] >= start) &
        (df['date'] <= end)
        ].copy()


    pipeline = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map="cpu",
    )

    context_df = pd.DataFrame(
        {
            "id": ["USDKRW"] * len(df_train),
            "timestamp": df_train["date"],
            "target": df_train['value'],
        }
    )

    pred = pipeline.predict_df(
        context_df,
        prediction_length=5,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )

    # 예측된 날짜들만 추출
    pred_dates = pred["timestamp"]

    gt = (
        df[df["date"].isin(pred_dates)]
        .assign(
            timestamp=lambda x: x["date"],
            actual=lambda x: x["value"],
        )
        [["timestamp", "actual"]]
    )

    comparison = (
        pred.merge(gt, on="timestamp", how="inner")
        .sort_values("timestamp")
    )

    # Baselines on the same evaluation rows (same timestamps as `comparison`)
    train_series = _series_by_date(df_train, date_col="date", value_col="value")
    last_value = float(train_series.iloc[-1])

    comparison = comparison.copy()
    comparison["naive"] = last_value

    # Seasonal naive with 5 business-day seasonality (weekly pattern on business-day index)
    seasonal_lag = pd.offsets.BDay(5)
    comparison["seasonal_naive"] = comparison["timestamp"].map(
        lambda ts: train_series.get(pd.Timestamp(ts) - seasonal_lag, np.nan)
    )
    # Fallback if seasonal value not available
    comparison["seasonal_naive"] = comparison["seasonal_naive"].fillna(last_value)

    print(comparison.to_string(index=False))
    mae_chronos = np.mean(np.abs(comparison["predictions"] - comparison["actual"]))
    mae_naive = np.mean(np.abs(comparison["naive"] - comparison["actual"]))
    mae_seasonal = np.mean(np.abs(comparison["seasonal_naive"] - comparison["actual"]))

    print("MAE (Chronos):", mae_chronos)
    print("MAE (Naive):", mae_naive)
    print("MAE (Seasonal naive, 5B):", mae_seasonal)


if __name__ == "__main__":
    main()
