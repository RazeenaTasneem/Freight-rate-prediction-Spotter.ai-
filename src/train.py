"""Train, validate and predict: freight-rate model.

Run from the repo root:  python src/train.py
Outputs (in ./outputs):  validation_predictions.csv, december_chart_predictions.csv,
                         validation_metrics.json, feature_importance.png, holdout_diagnostics.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_context, haversine, load_frames, make_features  # noqa: E402

# Features used by the final model (see report for the ablations behind this list)
FEATURES = [
    "distance", "hav", "dist_over_hav",
    "weight_abs", "weight_neg", "weight_missing",
    "mi_load", "mi_day", "mi_missing", "qs_day", "quote_signal",
    "dow",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon", "bearing",
    "equipment",
]
PARAMS = dict(
    objective="l1", learning_rate=0.03, num_leaves=63, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_estimators=800, n_jobs=4, verbose=-1,
)
SEEDS = [0, 1, 2, 3, 4]

# Rolling-origin folds: each validates on the 2 months after the training window,
# mirroring the real task (train on Jan-Oct, predict the next 2 months).
FOLDS = [("2025-05-01", "2025-06-30"), ("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]


def metrics(actual, pred) -> dict:
    ae = np.abs(actual - pred)
    ape = ae / actual
    return {
        "MAE": float(ae.mean()), "MedAE": float(ae.median()),
        "MAPE_%": float(ape.mean() * 100), "MdAPE_%": float(ape.median() * 100),
        "RMSE": float(np.sqrt(((actual - pred) ** 2).mean())),
    }


def fit_predict(X_train, y_log_train, X_pred, seeds=SEEDS):
    """Seed-averaged LightGBM; returns predictions in log(rate-per-mile) space."""
    preds = []
    for s in seeds:
        m = lgb.LGBMRegressor(**PARAMS, random_state=s).fit(X_train[FEATURES], y_log_train)
        preds.append(m.predict(X_pred[FEATURES]))
    return np.mean(preds, axis=0), m


def baseline_predict(train, test):
    """Naive benchmark: distance x median rate-per-mile of the equipment type."""
    rpm = (train.posted_rate / train.distance).groupby(train.equipment).median()
    return test.distance * test.equipment.map(rpm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", default="outputs")
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, val = load_frames(data / "train_test.csv", data / "validation.csv")
    dec = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])

    # Label-free context (daily market index, etc.) from every row we are allowed to see.
    ctx = build_context([train.drop(columns="posted_rate"), val])
    X = make_features(train, ctx)
    y_log = np.log(train.posted_rate) - np.log(X["distance"])  # model log(rate per mile)
    off = np.log(X["distance"])
    report: dict = {"data_quality": {}, "folds": {}}

    # ---------------- data-quality summary
    report["data_quality"] = {
        "train_rows": len(train), "validation_rows": len(val),
        "train_negative_weight": int((train.weight < 0).sum()),
        "train_missing_weight": int(train.weight.isna().sum()),
        "train_missing_market_index": int(train.market_index.isna().sum()),
        "val_missing_market_index": int(val.market_index.isna().sum()),
        "val_rows_with_unseen_city": float(
            (~val.pickup.isin(set(train.pickup) | set(train.delivery))
             | ~val.delivery.isin(set(train.pickup) | set(train.delivery))).mean()),
    }

    # ---------------- rolling-origin validation (time-based splits, no shuffling)
    rows = []
    for a, b in FOLDS:
        itr, iva = train.date < a, (train.date >= a) & (train.date <= b)
        p_log, _ = fit_predict(X[itr], y_log[itr], X[iva])
        pred = np.exp(p_log + off[iva])
        r = {"fold": f"train < {a} | validate {a}..{b}", "n_val": int(iva.sum())}
        r.update({f"model_{k}": v for k, v in metrics(train.posted_rate[iva], pred).items()})
        r.update({f"base_{k}": v for k, v in metrics(
            train.posted_rate[iva], baseline_predict(train[itr], train[iva])).items()})
        rows.append(r)
        print(r["fold"], {k: round(v, 2) for k, v in r.items() if k.startswith("model_")})
        if b == FOLDS[-1][1]:
            holdout = pd.DataFrame({"actual": train.posted_rate[iva], "pred": pred, "date": train.date[iva],
                                    "equipment": train.equipment[iva]})
    folds_df = pd.DataFrame(rows)
    report["folds"] = rows
    report["mean_over_folds"] = {c: float(folds_df[c].mean()) for c in folds_df.columns
                                 if c.startswith(("model_", "base_"))}

    # ---------------- robustness: lanes touching cities never seen in training (12% of final rows)
    cities = sorted(set(train.pickup) | set(train.delivery))
    unseen = []
    for seed in range(3):
        hold = set(np.random.RandomState(seed).choice(cities, 8, replace=False))
        touch = train.pickup.isin(hold) | train.delivery.isin(hold)
        itr = (train.date < "2025-09-01") & ~touch
        iva = (train.date >= "2025-09-01") & touch
        p_log, _ = fit_predict(X[itr], y_log[itr], X[iva], seeds=[0])
        unseen.append(metrics(train.posted_rate[iva], np.exp(p_log + off[iva])))
    report["unseen_city_holdout"] = {k: float(np.mean([u[k] for u in unseen])) for k in unseen[0]}
    print("unseen-city holdout:", {k: round(v, 2) for k, v in report["unseen_city_holdout"].items()})

    # ---------------- final fit on ALL labelled data, predict the 12,000 validation loads
    Xv = make_features(val, ctx)
    pv_log, last_model = fit_predict(X, y_log, Xv)
    val_pred = np.exp(pv_log + np.log(Xv["distance"]))
    template = pd.read_csv(data / "validation_predictions_template.csv")
    pred_df = pd.DataFrame({"load_id": val.load_id, "predicted_rate": val_pred.round(2)})
    final = template[["load_id"]].merge(pred_df, on="load_id", how="left")
    assert final.predicted_rate.notna().all() and len(final) == 12_000
    final.to_csv(out / "validation_predictions.csv", index=False)

    # ---------------- December chart: same lane every day, only the date changes.
    # Daily market_index / quote_signal come from the provided validation file (it covers Dec 2025).
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns=lambda c: c.replace("pickup", "city")),
        train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns=lambda c: c.replace("delivery", "city")),
    ]).drop_duplicates("city").set_index("city")
    d = dec.copy()
    for side in ["pickup", "delivery"]:
        d[f"{side}_lat"] = d[side].map(coords["city_lat"])
        d[f"{side}_lon"] = d[side].map(coords["city_lon"])
    daily = ctx["daily"].reindex(d["date"])
    d["market_index"] = daily["mi_day"].values
    d["quote_signal"] = daily["qs_day"].values
    Xd = make_features(d, ctx)
    pd_log, _ = fit_predict(X, y_log, Xd)
    dec["predicted_rate"] = np.exp(pd_log + np.log(Xd["distance"])).round(2)
    dec.assign(date=dec.date.dt.strftime("%Y-%m-%d")).to_csv(out / "december_chart_predictions.csv", index=False)

    # ---------------- diagnostics
    imp = pd.Series(last_model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5)); (imp / imp.sum() * 100).plot.barh(ax=ax, color="#064A56")
    ax.set_xlabel("Share of total gain (%)"); ax.set_title("Feature importance (final model)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    h = holdout.sample(min(4000, len(holdout)), random_state=0)
    axes[0].scatter(h.actual, h.pred, s=5, alpha=0.35, color="#064A56")
    lim = [0, float(h.actual.quantile(0.995))]; axes[0].plot(lim, lim, "r--", lw=1)
    axes[0].set(xlim=lim, ylim=lim, xlabel="Actual posted rate ($)", ylabel="Predicted ($)",
                title="Final hold-out (Sep-Oct 2025)")
    pe = ((holdout.pred - holdout.actual) / holdout.actual * 100).clip(-60, 60)
    axes[1].hist(pe, bins=80, color="#064A56"); axes[1].axvline(0, color="r", lw=1)
    axes[1].set(xlabel="Percentage error (%, clipped to ±60)", ylabel="Loads", title="Error distribution")
    fig.tight_layout(); fig.savefig(out / "holdout_diagnostics.png", dpi=150); plt.close(fig)

    (out / "validation_metrics.json").write_text(json.dumps(report, indent=2))
    print("Wrote predictions, December chart inputs, metrics and diagnostics to", out)


if __name__ == "__main__":
    main()
