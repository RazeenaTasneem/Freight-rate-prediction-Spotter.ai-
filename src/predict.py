"""Load the exported model bundle and predict rates for arbitrary loads."""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import HAV_ROAD_FACTOR, haversine, make_features  # noqa: E402
from train import FEATURES  # noqa: E402


def load_bundle(model_dir="models"):
    d = Path(model_dir)
    daily = pd.read_csv(d / "daily_context.csv", index_col="date", parse_dates=["date"])
    lane = pd.read_csv(d / "lane_distance.csv", index_col="lane")["distance"]
    cities = pd.read_csv(d / "cities.csv").set_index("city")
    models = [lgb.Booster(model_file=str(p)) for p in sorted(d.glob("model_seed*.txt"))]
    return {"ctx": {"daily": daily, "lane_dist": lane}, "cities": cities, "models": models}


def default_distance(bundle, pickup, delivery):
    """Known lane -> median historical distance; new lane -> great-circle x road factor."""
    key = f"{pickup}>{delivery}"
    if key in bundle["ctx"]["lane_dist"].index:
        return float(bundle["ctx"]["lane_dist"][key])
    c = bundle["cities"]
    h = haversine(c.loc[pickup, "lat"], c.loc[pickup, "lon"], c.loc[delivery, "lat"], c.loc[delivery, "lon"])
    return float(max(70.0, h * HAV_ROAD_FACTOR))


def build_rows(bundle, loads: pd.DataFrame) -> pd.DataFrame:
    """loads needs: pickup, delivery, equipment, weight, date, distance; market_index/quote_signal optional."""
    d = loads.copy()
    d["date"] = pd.to_datetime(d["date"])
    c = bundle["cities"]
    for side in ["pickup", "delivery"]:
        d[f"{side}_lat"] = d[side].map(c["lat"]).values
        d[f"{side}_lon"] = d[side].map(c["lon"]).values
    daily = bundle["ctx"]["daily"].reindex(d["date"])
    if "market_index" not in d:
        d["market_index"] = np.nan
    if "quote_signal" not in d:
        d["quote_signal"] = np.nan
    d["market_index"] = d["market_index"].fillna(pd.Series(daily["mi_day"].values, index=d.index))
    d["quote_signal"] = d["quote_signal"].fillna(pd.Series(daily["qs_day"].values, index=d.index))
    return d


def predict(bundle, loads: pd.DataFrame) -> np.ndarray:
    d = build_rows(bundle, loads)
    X = make_features(d, bundle["ctx"])
    log_rpm = np.mean([m.predict(X[FEATURES]) for m in bundle["models"]], axis=0)
    return np.exp(log_rpm + np.log(X["distance"].values))
