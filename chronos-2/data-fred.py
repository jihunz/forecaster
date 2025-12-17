import os
import pandas as pd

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

print(obs)