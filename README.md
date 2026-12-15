# Freight Rate Prediction

Predict `posted_rate` for 12,000 loads (Nov-Dec 2025) from 48,000 labelled loads (Jan-Oct 2025),
plus a fixed 31-day December forecast for one lane (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb).

**Model:** seed-averaged LightGBM predicting `log(rate per mile)` with an L1 objective, trained on cleaned,
label-free features (daily market aggregates, geography, weight, equipment, distance).
**Validation:** rolling-origin, time-based splits (never random) + an unseen-city hold-out.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. put the assessment files in ./data with these names
#    train_test.csv, validation.csv, validation_predictions_template.csv, december_chart_inputs.csv

# 2. train, validate, predict (~1-2 min on a laptop CPU)
python src/train.py

# 3. check the files with the provided scorer and build the December chart
python score.py --predictions outputs/validation_predictions.csv \
                --december-predictions outputs/december_chart_predictions.csv
```

Outputs land in `outputs/`:

| File | What it is |
|---|---|
| `validation_predictions.csv` | The 12,000 final predictions (`load_id,predicted_rate`) |
| `december_chart_predictions.csv` | `december_chart_inputs.csv` with `predicted_rate` filled in |
| `validation_metrics.json` | Fold-by-fold metrics, baseline comparison, data-quality counts |
| `feature_importance.png`, `holdout_diagnostics.png` | Diagnostics used in the report |

`score.py` then writes `scorer_results/candidate_december.png`.

## Live demo (interactive app)

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

Pick a lane, equipment, weight and date and the real trained model returns the predicted rate, the rate per mile and a
±30-day curve for the same load. Extra tabs show the December forecast and the validation results.
The trained models and lookup tables are committed in `models/` (re-create them with `python src/export_model.py`),
so the demo needs no data files. To host it free, deploy this repo on Streamlit Community Cloud with `app.py` as the main file.

## Repo layout

```
src/features.py   cleaning + feature engineering (label-free)
src/train.py      validation, final fit, predictions, December chart inputs, diagnostics
src/export_model.py  saves the final models + lookup tables to models/ for the demo
src/predict.py    loads the saved models and predicts any load
app.py            Streamlit live demo
models/           trained LightGBM models (5 seeds) + context tables
score.py          scorer provided by Spotter (unchanged)
```

## Key decisions (details in the report)

- **Time-based validation.** Train = Jan-Oct, test = Nov-Dec, so every split trains on the past and validates on the next
  two months. Random K-fold would leak the strong day-level market signal.
- **Data quality.** 0.6% negative weights (sign flips, |w| >= 5,000) -> absolute value; missing weight and
  `market_index` kept as NaN / imputed from the day's mean, with flags; per-row distance outliers handled by also providing
  haversine and distance/haversine ratio; ~1.4% of labels are extreme (rate/mile > 4 or < 1.2) and unexplained by any feature,
  so an L1 (median) loss is used instead of squared error.
- **Distribution shift.** `market_index` drops from ~1.08 (train) to ~0.93 (Nov-Dec) and 12% of validation loads touch 8 cities
  absent from training. No month feature is used (it cannot extrapolate); geography enters through coordinates, so new
  cities are handled like any other location. An unseen-city hold-out confirms this works.
- **December chart.** The December input file has no `market_index` / `quote_signal`; the daily means of those two columns
  are taken from `validation.csv`, which covers all of December (features only, no labels).
