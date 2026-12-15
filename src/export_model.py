"""Train the final model on all labelled data and save everything the demo app needs to ./models.

Run from repo root:  python src/export_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_context, load_frames, make_features  # noqa: E402
from train import FEATURES, PARAMS, SEEDS  # noqa: E402


def main(data_dir="data", out_dir="models"):
    data, out = Path(data_dir), Path(out_dir)
    out.mkdir(exist_ok=True)
    train, val = load_frames(data / "train_test.csv", data / "validation.csv")
    ctx = build_context([train.drop(columns="posted_rate"), val])
    X = make_features(train, ctx)
    y = np.log(train.posted_rate) - np.log(X["distance"])
    for s in SEEDS:
        lgb.LGBMRegressor(**PARAMS, random_state=s).fit(X[FEATURES], y).booster_.save_model(str(out / f"model_seed{s}.txt"))
    ctx["daily"].rename_axis("date").to_csv(out / "daily_context.csv")
    ctx["lane_dist"].rename("distance").rename_axis("lane").to_csv(out / "lane_distance.csv")
    allx = pd.concat([train, val])
    cities = pd.concat([
        allx[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        allx[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").sort_values("city")
    cities.to_csv(out / "cities.csv", index=False)
    print(f"Saved {len(SEEDS)} models + context tables to {out}/")


if __name__ == "__main__":
    main()
