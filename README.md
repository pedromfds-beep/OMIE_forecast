# OMIE Forecast

Day-ahead electricity price forecasting for the Iberian Electricity Market (**OMIE / Portugal**) using a two-stage hybrid model (**Prophet** macro baseline + **LightGBM** residual point and `p10`/`p90` quantile models) driven by **Open-Meteo** multi-regional weather forecasts, **MIBGAS** gas spot prices, and EU ETS carbon benchmarks.

## Setup

Use Python 3.14 (the version used for the bundled model and pinned dependency versions), then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Commands

Run commands through [cli.py](cli.py) from this directory (or from elsewhere; `cli.py` sets the project directory automatically):

```bash
python cli.py forecast --help
python cli.py forecast --no-show
python cli.py train --help
python cli.py train --test-days 7
python cli.py tune
```

* `forecast` ([forecast_day_ahead.py](forecast_day_ahead.py)): loads `omie_hybrid_model.joblib`, fetches current OMIE prices and Open-Meteo forecasts (with local CSV fallbacks when offline), ingests MIBGAS spot prices, predicts 48h (today + tomorrow) at 15-minute resolution, prints evaluation diagnostics, and saves a forecast plot (plus optional CSV via `--export-csv`).
* `train` ([train_hybrid_model.py](train_hybrid_model.py)): builds historical hourly Prophet and 15-minute LightGBM datasets, trains the two-stage ensemble with out-of-fold residuals, evaluates on a recursive hold-out window, and saves `omie_hybrid_model.joblib`, `omie_hybrid_metadata.json`, and diagnostic plots.
* `tune` ([tune_lgbm_hyperparameters.py](tune_lgbm_hyperparameters.py)): runs rolling `TimeSeriesSplit` grid search for LightGBM residual hyperparameters and writes `best_hyperparameters.json`. Run `python cli.py train` afterward to apply the tuned parameters to the saved model.

## Repository Layout

* `cli.py` — Unified CLI entry point (`forecast`, `train`, `tune`).
* `market_data_features.py` — OMIE, MIBGAS, and Open-Meteo data loaders, PV/wind physical proxies, carbon/solar-fleet curves, and shared feature engineering.
* `forecast_day_ahead.py` — Operational day-ahead forecasting, live/archive comparison, CSV export, and plotting.
* `train_hybrid_model.py` — Two-stage Prophet + LightGBM training and recursive backtesting.
* `tune_lgbm_hyperparameters.py` — Rolling cross-validation hyperparameter search for LightGBM.
* `omie_hybrid_model.joblib`, `omie_hybrid_metadata.json`, `best_hyperparameters.json` — Pre-trained model bundle (~19 MB), evaluation metadata, and tuned hyperparameters.
* `OMIED*_dfPrices*.csv`, `MIBGAS_Data_*.csv`, `historical_*.csv` — Local historical OMIE electricity prices, MIBGAS gas prices, and Open-Meteo regional weather data used for training and offline fallbacks.
* `tests/` — Unit tests (`test_cli.py`, `test_missing_weather_data.py`).

The model artifact (~19 MB) is tracked directly without Git LFS. Generated plots (`*.png`), request caches (`.cache.sqlite`), virtual environments, and Python bytecode are excluded by `.gitignore`.

## Weather & Maintenance Notes

* Weather gaps of up to 3 consecutive values are filled from adjacent valid observations; longer gaps, all-missing features, or un-derivable inputs raise an error instead of silently substituting zeros.
* `EUA_CARBON_MONTHLY_BENCHMARKS` (through `2026-12`) and `IBERIAN_SOLAR_FLEET_INDEX` (through `2027`) in `market_data_features.py` are benchmark lookup tables that should be updated periodically for future years.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Data Sources & License

* Code is licensed under the [MIT License](LICENSE).
* Historical datasets and live feeds originate from **OMIE** (Iberian electricity market prices), **MIBGAS** (Iberian gas spot prices), and **Open-Meteo** (meteorological archive and forecasts). Check upstream terms before redistributing bundled CSVs in downstream projects.
