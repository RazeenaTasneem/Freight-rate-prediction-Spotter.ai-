"""Data cleaning and feature engineering for the freight-rate model.

Everything here is label-free, so statistics (daily market index, lane distances)
can safely be computed over train + validation + December rows together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
HAV_ROAD_FACTOR = 1.18  # median road-distance / great-circle ratio observed in the data


def haversine(lat1, lon1, lat2, lon2):
    r = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_frames(train_path, val_path):
    train = pd.read_csv(train_path, parse_dates=["date"])
    val = pd.read_csv(val_path, parse_dates=["date"])
    return train, val


def build_context(frames: list[pd.DataFrame]) -> dict:
    """Label-free lookup tables built from every available row (train + validation)."""
    allx = pd.concat(frames, ignore_index=True)
    allx["lane"] = allx["pickup"] + ">" + allx["delivery"]
    lane_dist = allx.groupby("lane")["distance"].median()
    daily = allx.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    # fill any date with no market_index at all by interpolation
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full).interpolate(limit_direction="both")
    daily["mi_7d_mean"] = daily["mi_day"].rolling(7, min_periods=1).mean()
    daily["mi_chg_7d"] = daily["mi_day"] - daily["mi_day"].shift(7).bfill()
    daily["mi_chg_1d"] = daily["mi_day"].diff().fillna(0)
    return {"lane_dist": lane_dist, "daily": daily}


def make_features(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    lane = df["pickup"] + ">" + df["delivery"]
    hav = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)

    # --- distance: replace noisy per-row distance by lane median when lane is known
    lane_med = lane.map(ctx["lane_dist"])
    dist_clean = lane_med.fillna(df["distance"].clip(lower=70))
    x["distance"] = df["distance"]
    x["dist_clean"] = dist_clean
    x["log_dist"] = np.log(dist_clean)
    x["hav"] = hav
    x["dist_over_hav"] = df["distance"] / hav.clip(lower=20)
    x["lane_known"] = lane_med.notna().astype(int)

    # --- weight: sign flips (abs min is 5,000) + missing values
    w = df["weight"]
    x["weight_neg"] = (w < 0).astype(int)
    x["weight_missing"] = w.isna().astype(int)
    x["weight_abs"] = w.abs()

    # --- market signals
    daily = ctx["daily"].reindex(df["date"]).reset_index(drop=True)
    daily.index = df.index
    x["mi_missing"] = df["market_index"].isna().astype(int)
    x["mi_load"] = df["market_index"].fillna(daily["mi_day"])
    for c in ["mi_day", "qs_day", "mi_7d_mean", "mi_chg_7d", "mi_chg_1d"]:
        x[c] = daily[c]
    x["quote_signal"] = df["quote_signal"]
    x["qs_dev"] = df["quote_signal"] - daily["qs_day"]

    # --- calendar (no month feature: train has no Nov/Dec so it cannot be learned)
    x["dow"] = df["date"].dt.dayofweek
    x["dom"] = df["date"].dt.day

    # --- geography (coordinates generalise to cities never seen in training)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        x[c] = df[c]
    x["dlat"] = df.delivery_lat - df.pickup_lat
    x["dlon"] = df.delivery_lon - df.pickup_lon
    x["bearing"] = np.degrees(np.arctan2(x["dlon"], x["dlat"]))

    x["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return x
