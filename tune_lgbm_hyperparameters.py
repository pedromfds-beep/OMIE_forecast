#!/usr/bin/env python3
"""
OMIE Predictive Model Hyperparameter Optimization Script
Runs systematic grid/random search across LightGBM hyperparameters:
- num_leaves, learning_rate, min_child_samples
- subsample (bagging_fraction), colsample_bytree (feature_fraction)
- reg_alpha (L1 regularization), reg_lambda (L2 regularization)
- objective (regression_l1 vs huber)

Uses TimeSeriesSplit (rolling cross-validation) on historical OMIE data,
identifies the best hyperparameter configuration that minimizes MAE,
and outputs a comparison report and parameter configuration file.
"""

import os
import json
import itertools
import warnings
import pandas as pd
import numpy as np
from datetime import datetime
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from market_data_features import (
    load_all_historical_csvs,
    get_historical_weather,
    load_mibgas_data,
    engineer_autoregressive_features,
    add_seasonal_features,
    MODEL_FEATURES
)
from train_hybrid_model import (
    build_and_train_prophet,
    compute_oof_prophet_baseline,
    compute_recency_weights,
    prepare_prophet_history,
    predict_recursive_holdout,
)

warnings.filterwarnings('ignore')

TUNED_PARAMS_FILE = "best_hyperparameters.json"

def prepare_dataset():
    """Loads and constructs the aligned dataset with multi-regional solar, wind, demand, and MIBGAS gas features."""
    print("[*] Ingesting historical OMIE prices, Open-Meteo weather, and MIBGAS gas prices...")
    price_df = load_all_historical_csvs(freq='15min')
    weather_df = get_historical_weather()
    weather_quarterly = weather_df.set_index('ds').resample('15min').interpolate(method='time')
    quarter_dates = pd.date_range(
        weather_quarterly.index.min(),
        weather_quarterly.index.max() + pd.Timedelta(minutes=45),
        freq='15min',
    )
    weather_df = weather_quarterly.reindex(quarter_dates).ffill(limit=3)
    weather_df.index.name = 'ds'
    weather_df = weather_df.reset_index()
    gas_df = load_mibgas_data()

    weather_cols = [
        'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
        'solar_iberia_aggregate', 'solar_fleet_suppression', 'solar_east_west_gradient',
        'wind_power_pt_north', 'wind_power_galicia', 'wind_power_aggregate',
        'renewable_total_suppression', 'wind_power_proxy', 'hdd', 'cdd', 'temp_ambient'
    ]
    merged = pd.merge(
        price_df,
        weather_df[['ds'] + [c for c in weather_cols if c in weather_df.columns]],
        on='ds',
        how='inner'
    )
    merged['ds'] = pd.to_datetime(merged['ds'])
    merged['date'] = merged['ds'].dt.floor('D')

    if 'solar_fleet_suppression' not in merged.columns:
        from market_data_features import get_solar_fleet_scale
        merged['solar_fleet_suppression'] = np.round(
            merged['solar_pv_kwh'] * get_solar_fleet_scale(merged['ds']), 2
        )

    # Merge daily MIBGAS gas prices & EUA carbon price
    merged = pd.merge(merged, gas_df[['date', 'gas_price', 'carbon_price', 'gas_marginal_cost']], on='date', how='left')
    merged['gas_price'] = merged['gas_price'].ffill().bfill().fillna(50.0)
    merged['carbon_price'] = merged['carbon_price'].ffill().bfill().fillna(80.0)
    merged['gas_marginal_cost'] = merged['gas_marginal_cost'].ffill().bfill().fillna(
        (50.0 / 0.55) + (0.38 * 80.0) + 3.0
    )

    merged = add_seasonal_features(merged, date_col='ds')
    merged = engineer_autoregressive_features(merged, freq='15min')
    merged = merged.sort_values('ds').reset_index(drop=True)

    clean_df = merged.dropna(subset=MODEL_FEATURES + ['y']).reset_index(drop=True)
    return clean_df

def run_grid_search(df, param_grid, prophet_history, holdout_days=2, n_splits=2):
    """Tunes on rolling recursive windows while reserving the latest window for final testing."""
    test_size = holdout_days * 24 * 4
    if len(df) <= (n_splits + 1) * test_size:
        raise ValueError("Not enough quarter-hour observations for tuning and a reserved final holdout.")
    tuning_df = df.iloc[:-test_size].reset_index(drop=True)
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    oof_baseline = compute_oof_prophet_baseline(
        tuning_df,
        freq='15min',
        prophet_history=prophet_history,
    )
    prophet_cols = ['ds', 'y', 'is_winter', 'is_spring', 'is_summer', 'is_autumn', 'gas_marginal_cost']
    all_combos = [
        dict(zip(param_grid, values))
        for values in itertools.product(*(param_grid[key] for key in param_grid))
    ]
    folds = []
    for train_indices, test_indices in splitter.split(tuning_df):
        train_pool = tuning_df.iloc[train_indices].copy().reset_index(drop=True)
        holdout_test = tuning_df.iloc[test_indices].copy().reset_index(drop=True)
        train_oof = oof_baseline[train_indices]
        oof_mask = np.isfinite(train_oof)
        if not oof_mask.any():
            raise ValueError("A tuning fold has no out-of-fold Prophet residuals to train on.")

        X_train = train_pool.loc[oof_mask, MODEL_FEATURES].copy()
        X_train['prophet_baseline'] = train_oof[oof_mask]
        residual_train = (
            train_pool.loc[oof_mask, 'y'].to_numpy(dtype=float) - train_oof[oof_mask]
        )
        sample_weights = compute_recency_weights(
            train_pool.loc[oof_mask, 'ds'],
            half_life_days=730,
        )
        completed_hour_cutoff = (
            train_pool['ds'].max() + pd.Timedelta(minutes=15)
        ).floor('h')
        prophet_train = prophet_history[prophet_history['ds'] < completed_hour_cutoff]
        prophet_model = build_and_train_prophet(prophet_train[prophet_cols])
        folds.append((train_pool, holdout_test, X_train, residual_train, sample_weights, prophet_model))

    print(f"\n[*] Evaluating {len(all_combos)} configurations across {n_splits} rolling "
          f"{holdout_days}-day recursive windows; the latest {holdout_days} days are reserved.")
    print("-" * 92)
    print(f"{'#':<3} | {'Objective':<14} | {'Leaves':<6} | {'MinChild':<8} | "
          f"{'Rolling MAE':<12} | {'Fold MAEs':<22}")
    print("-" * 92)

    best_score = float('inf')
    best_params = None
    results = []
    t0_all = datetime.now()

    for idx, params in enumerate(all_combos, 1):
        fold_maes = []
        fold_rmses = []
        for train_pool, holdout_test, X_train, residual_train, sample_weights, prophet_model in folds:
            model = lgb.LGBMRegressor(
                **params,
                n_estimators=600,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            model.fit(X_train, residual_train, sample_weight=sample_weights)

            recursive = predict_recursive_holdout(
                train_pool,
                holdout_test,
                prophet_model,
                model,
                freq='15min',
            )
            final_pred = (
                recursive['prophet_baseline'].to_numpy(dtype=float)
                + recursive['pred_residual'].to_numpy(dtype=float)
            )
            actual = holdout_test['y'].to_numpy(dtype=float)
            fold_maes.append(mean_absolute_error(actual, final_pred))
            fold_rmses.append(root_mean_squared_error(actual, final_pred))

        mae = float(np.mean(fold_maes))
        rmse = float(np.mean(fold_rmses))
        results.append({
            'params': params,
            'mae': mae,
            'rmse': rmse,
            'fold_maes': [float(score) for score in fold_maes],
        })

        is_best = mae < best_score
        if is_best:
            best_score = mae
            best_params = params
        fold_text = ', '.join(f'{score:.2f}' for score in fold_maes)
        marker = '  * Best' if is_best else ''
        print(f"{idx:<3} | {params['objective']:<14} | {params['num_leaves']:<6} | "
              f"{params['min_child_samples']:<8} | {mae:>8.2f} €/MWh | {fold_text:<22}{marker}")

    total_time = (datetime.now() - t0_all).total_seconds()
    print("-" * 92)
    print(f"[+] Optimization completed in {total_time:.1f} seconds.")
    return best_params, best_score, results

def main():
    print("=" * 92)
    print("      OMIE HYBRID LIGHTGBM HYPERPARAMETER OPTIMIZATION (GRID SEARCH)")
    print("=" * 92)

    df = prepare_dataset()
    prophet_history = prepare_prophet_history()

    # Compact search for recent, recursive 48-hour performance.
    param_grid = {
        'objective': ['regression_l1', 'huber'],
        'num_leaves': [31, 63],
        'learning_rate': [0.05],
        'min_child_samples': [25, 50],
        'subsample': [0.80],
        'colsample_bytree': [0.80],
        'reg_alpha': [0.05, 0.20],
        'reg_lambda': [0.10]
    }

    best_params, best_score, results = run_grid_search(
        df,
        param_grid,
        prophet_history,
        holdout_days=2,
        n_splits=2,
    )

    print("\n" + "=" * 88)
    print("                      OPTIMIZATION RESULTS SUMMARY")
    print("=" * 88)
    print(f"  Mean Rolling Validation MAE:  {best_score:.2f} €/MWh")
    print("\n  Optimal Hyperparameter Configuration:")
    for k, v in best_params.items():
        print(f"    - {k:<20}: {v}")
    print("=" * 88)

    # Save best parameters to JSON
    output_data = {
        'optimized_at': datetime.now().isoformat(),
        'best_rolling_mae': round(best_score, 2),
        'validation_frequency': '15min',
        'validation_horizon_hours': 48,
        'rolling_validation_folds': 2,
        'best_hyperparameters': best_params
    }
    with open(TUNED_PARAMS_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[+] Optimal parameters saved to '{TUNED_PARAMS_FILE}'.")

if __name__ == "__main__":
    main()
