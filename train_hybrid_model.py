#!/usr/bin/env python3
"""
OMIE Hybrid Predictive Model Training Script (Prophet + Tuned LightGBM + MIBGAS)
Stage 1: Prophet captures macro trend, calendar seasonality, holidays, and MIBGAS gas marginal cost.
Stage 2: Tuned LightGBM trains on residuals using autoregressive price lags, rolling volatility,
         Open-Meteo weather regressors, MIBGAS spot gas price, and spark spread.
"""

import os
import json
import argparse
import logging
import warnings
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lightgbm as lgb
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from market_data_features import (
    load_all_historical_csvs,
    add_seasonal_features,
    get_historical_weather,
    load_mibgas_data,
    engineer_autoregressive_features,
    MODEL_FEATURES
)

logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

HYBRID_MODEL_FILE = "omie_hybrid_model.joblib"
METADATA_FILE = "omie_hybrid_metadata.json"
BACKTEST_PLOT_FILE = "training_hybrid_backtest.png"
FEATURE_IMPORTANCE_PLOT = "hybrid_feature_importance.png"
TUNED_PARAMS_FILE = "best_hyperparameters.json"

HYBRID_FEATURES = MODEL_FEATURES + ['prophet_baseline']
PROPHET_REGRESSOR_COLS = ['ds', 'y', 'is_winter', 'is_spring', 'is_summer', 'is_autumn', 'gas_marginal_cost']
PROPHET_PREDICT_COLS = ['ds', 'is_winter', 'is_spring', 'is_summer', 'is_autumn', 'gas_marginal_cost']


def load_optimal_params():
    """Loads tuned hyperparameters from best_hyperparameters.json or uses defaults."""
    if os.path.exists(TUNED_PARAMS_FILE):
        try:
            with open(TUNED_PARAMS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            tuned_mae = data.get('best_rolling_mae', data.get('best_holdout_mae', 'N/A'))
            print(f"[*] Loaded tuned hyperparameters from '{TUNED_PARAMS_FILE}' "
                  f"(rolling validation MAE: {tuned_mae} €).")
            params = data.get('best_hyperparameters', {})
            if params:
                return params
        except Exception as e:
            print(f"[!] Warning reading '{TUNED_PARAMS_FILE}': {e}. Falling back to defaults.")

    return {
        'objective': 'regression_l1',
        'num_leaves': 63,
        'learning_rate': 0.04,
        'min_child_samples': 25,
        'subsample': 0.80,
        'colsample_bytree': 0.90,
        'reg_alpha': 0.05,
        'reg_lambda': 0.10
    }


def _create_prophet_instance():
    """Creates a configured Prophet model without duplicate daily seasonality."""
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.20, #previous 0.08
        seasonality_prior_scale=10.0
    )
    m.add_country_holidays(country_name='PT')
    m.add_seasonality(name='daily_high_res', period=1, fourier_order=15)
    for s in ['winter', 'spring', 'summer', 'autumn']:
        m.add_seasonality(name=f'{s}_pattern', period=365.25, fourier_order=5, condition_name=f'is_{s}')
    m.add_regressor('gas_marginal_cost')
    return m


def build_and_train_prophet(df_train):
    """Stage 1: Fits baseline Prophet on calendar seasonalities, PT holidays, and gas marginal cost."""
    print("  [*] [Stage 1] Fitting Prophet base model (macro trend, seasonalities, PT holidays & MIBGAS gas floor)...")
    m = _create_prophet_instance()
    t0 = datetime.now()
    m.fit(df_train[PROPHET_REGRESSOR_COLS])
    sec = (datetime.now() - t0).total_seconds()
    print(f"  [+] [Stage 1] Prophet fitted in {sec:.1f}s.")
    return m


def prepare_prophet_history():
    """Builds long-history hourly inputs for the trend/seasonality baseline."""
    price_df = load_all_historical_csvs(freq='h')
    weather_df = get_historical_weather()
    gas_df = load_mibgas_data()
    weather_cols = [
        'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
        'solar_iberia_aggregate', 'solar_fleet_suppression', 'solar_east_west_gradient',
        'wind_power_pt_north', 'wind_power_galicia', 'wind_power_aggregate', 'renewable_total_suppression',
        'wind_power_proxy', 'hdd', 'cdd', 'temp_ambient'
    ]
    history = pd.merge(
        price_df,
        weather_df[['ds'] + [col for col in weather_cols if col in weather_df.columns]],
        on='ds',
        how='inner',
    )
    history['ds'] = pd.to_datetime(history['ds'])
    history['date'] = history['ds'].dt.floor('D')
    history = pd.merge(
        history,
        gas_df[['date', 'gas_price', 'carbon_price', 'gas_marginal_cost']],
        on='date',
        how='left',
    ).sort_values('ds').reset_index(drop=True)
    history['gas_price'] = history['gas_price'].ffill().bfill().fillna(50.0)
    history['carbon_price'] = history['carbon_price'].ffill().bfill().fillna(80.0)
    history['gas_marginal_cost'] = history['gas_marginal_cost'].ffill().bfill().fillna(
        (50.0 / 0.55) + (0.38 * 80.0) + 3.0
    )
    return add_seasonal_features(history, date_col='ds').dropna(
        subset=PROPHET_REGRESSOR_COLS
    ).reset_index(drop=True)


def compute_oof_prophet_baseline(df_train, n_splits=4, freq='h', prophet_history=None):
    """
    Generates out-of-fold Prophet baseline predictions on the training set so Stage 2
    learns from realistic out-of-sample residuals rather than overly tight in-sample fits.
    """
    if freq not in ('h', '15min'):
        raise ValueError("freq must be 'h' or '15min'.")
    steps_per_hour = 4 if freq == '15min' else 1
    n = len(df_train)
    oof_preds = np.full(n, np.nan, dtype=float)
    if n < 24 * 60 * steps_per_hour or n_splits < 2:
        return oof_preds

    # Prophet folds have multi-year history, so a 90-day quarter-hour warm-up is enough.
    min_train_size = max(24 * 90 * steps_per_hour, 24 * 30 * steps_per_hour)
    remaining = n - min_train_size
    if remaining <= 0:
        return oof_preds

    fold_size = max(remaining // n_splits, 1)
    for fold in range(n_splits):
        train_end = min_train_size + fold * fold_size
        val_start = train_end
        val_end = n if fold == n_splits - 1 else min(n, val_start + fold_size)
        if val_start >= val_end or train_end < 24 * 14:
            continue

        fold_model = _create_prophet_instance()
        if prophet_history is None:
            fold_train = df_train.iloc[:train_end]
        else:
            val_start_date = df_train.iloc[val_start]['ds']
            completed_hour_cutoff = val_start_date.floor('h')
            fold_train = prophet_history[prophet_history['ds'] < completed_hour_cutoff]
        if fold_train.empty:
            continue
        fold_model.fit(fold_train[PROPHET_REGRESSOR_COLS])
        fcst = fold_model.predict(df_train.iloc[val_start:val_end][PROPHET_PREDICT_COLS])
        oof_preds[val_start:val_end] = fcst['yhat'].to_numpy(dtype=float)

    return oof_preds


def compute_recency_weights(timestamps, half_life_days=730):
    """
    Computes exponential decay sample weights prioritizing recent market years (2024-2026)
    while retaining earlier years (2021-2023) with smaller non-zero weight.
    half_life_days=730 (2 years) means data from 2 years ago has weight 0.5, 4 years ago has 0.25.
    """
    ts = pd.to_datetime(timestamps)
    max_ts = ts.max()
    age_days = (max_ts - ts).dt.total_seconds() / 86400.0
    decay_rate = np.log(2.0) / half_life_days
    weights = np.exp(-decay_rate * age_days)
    weights = np.clip(weights, 0.20, 1.0)
    return weights.to_numpy(dtype=float)


def train_lightgbm_ensemble(X_train, y_residual, opt_params, sample_weight=None):
    """
    Stage 2: Fits LightGBM models on residuals using tuned hyperparameters and sample recency weights.
    - Point forecaster (regression_l1)
    - Quantile lower bound (alpha=0.10)
    - Quantile upper bound (alpha=0.90)
    """
    print("  [*] [Stage 2] Training LightGBM residual booster & quantile models with tuned hyperparameters and recency weights...")
    t0 = datetime.now()

    lgb_point = lgb.LGBMRegressor(
        **opt_params,
        n_estimators=600,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_point.fit(X_train, y_residual, sample_weight=sample_weight)

    quantile_params = {k: v for k, v in opt_params.items() if k != 'objective'}
    lgb_p10 = lgb.LGBMRegressor(
        **quantile_params,
        objective='quantile',
        alpha=0.10,
        n_estimators=450,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_p10.fit(X_train, y_residual, sample_weight=sample_weight)

    lgb_p90 = lgb.LGBMRegressor(
        **quantile_params,
        objective='quantile',
        alpha=0.90,
        n_estimators=450,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_p90.fit(X_train, y_residual, sample_weight=sample_weight)

    sec = (datetime.now() - t0).total_seconds()
    print(f"  [+] [Stage 2] LightGBM ensemble trained in {sec:.1f}s.")
    return lgb_point, lgb_p10, lgb_p90


def predict_recursive_holdout(
    df_history,
    df_future,
    prophet_model,
    lgb_point,
    lgb_p10=None,
    lgb_p90=None,
    freq='h',
):
    """Forecast a holdout recursively, using prior predictions instead of holdout actual prices."""
    history = df_history.copy().sort_values('ds').reset_index(drop=True)
    future = df_future.copy().sort_values('ds').reset_index(drop=True)
    predictions = []

    for i in range(len(future)):
        current = future.iloc[[i]].copy()
        current['y'] = np.nan

        engineered = engineer_autoregressive_features(
            pd.concat([history, current], ignore_index=True),
            freq=freq,
        )
        current_features = engineered.iloc[[-1]]
        baseline = float(
            prophet_model.predict(current_features[PROPHET_PREDICT_COLS])['yhat'].iloc[0]
        )
        X = current_features[MODEL_FEATURES].copy()
        X['prophet_baseline'] = baseline
        if X.isna().to_numpy().any():
            raise ValueError(
                f"Missing model features while recursively forecasting {current['ds'].iloc[0]}."
            )

        point_residual = float(lgb_point.predict(X)[0])
        p10_residual = float(lgb_p10.predict(X)[0]) if lgb_p10 is not None else np.nan
        p90_residual = float(lgb_p90.predict(X)[0]) if lgb_p90 is not None else np.nan
        predictions.append({
            'ds': current['ds'].iloc[0],
            'prophet_baseline': baseline,
            'pred_residual': point_residual,
            'pred_p10_residual': p10_residual,
            'pred_p90_residual': p90_residual,
        })

        current['y'] = baseline + point_residual
        history = pd.concat([history, current], ignore_index=True)

    return pd.DataFrame(predictions)


def evaluate_predictions(y_true, y_pred, timestamps):
    """Computes comprehensive electricity market evaluation metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    sum_actual = np.sum(np.abs(y_true))
    wape = (np.sum(np.abs(y_true - y_pred)) / sum_actual * 100.0) if sum_actual > 0 else 0.0
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if (np.std(y_true) > 0 and np.std(y_pred) > 0) else 0.0

    if len(y_true) > 1:
        dir_true = np.sign(np.diff(y_true))
        dir_pred = np.sign(np.diff(y_pred))
        dir_acc = float(np.mean(dir_true == dir_pred) * 100.0)
    else:
        dir_acc = 0.0

    hours = pd.to_datetime(timestamps).hour
    is_peak = (hours >= 8) & (hours < 20)
    is_solar = (hours >= 11) & (hours <= 16)

    peak_mae = float(mean_absolute_error(y_true[is_peak], y_pred[is_peak])) if np.any(is_peak) else 0.0
    offpeak_mae = float(mean_absolute_error(y_true[~is_peak], y_pred[~is_peak])) if np.any(~is_peak) else 0.0
    solar_mae = float(mean_absolute_error(y_true[is_solar], y_pred[is_solar])) if np.any(is_solar) else 0.0

    spike_thresh = np.percentile(y_true, 90)
    is_spike = y_true >= spike_thresh
    spike_mae = float(mean_absolute_error(y_true[is_spike], y_pred[is_spike])) if np.any(is_spike) else 0.0

    return {
        'mae': round(float(mae), 2),
        'rmse': round(float(rmse), 2),
        'wape_pct': round(float(wape), 2),
        'r2': round(float(r2), 4),
        'pearson_r': round(float(corr), 4),
        'directional_accuracy_pct': round(float(dir_acc), 2),
        'peak_hours_mae': round(peak_mae, 2),
        'offpeak_hours_mae': round(offpeak_mae, 2),
        'midday_solar_mae': round(solar_mae, 2),
        'spikes_top_10pct_mae': round(spike_mae, 2),
        'spikes_threshold_eur': round(float(spike_thresh), 2)
    }


def plot_backtest_results(df_test, y_pred, y_lower, y_upper, output_file=BACKTEST_PLOT_FILE):
    """Plots true out-of-sample backtest results comparing actual prices vs hybrid predictions."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2.6, 1]}, dpi=120)

    ax1.plot(df_test['ds'], df_test['y'], label="Actual Price (Unseen Hold-out)", color='#1f77b4', linewidth=1.8, drawstyle='steps-post')
    ax1.plot(df_test['ds'], y_pred, label="Tuned Hybrid Forecast", color='#d62728', linewidth=2.0, linestyle='--', drawstyle='steps-post')
    ax1.fill_between(df_test['ds'], y_lower, y_upper, color='#d62728', alpha=0.18, label="Ordered p10-p90 envelope")

    ax1.set_title("Optimized Hybrid Model Evaluation (with MIBGAS Gas Spot): Out-of-Sample Backtesting", fontsize=13, fontweight='bold')
    ax1.set_ylabel("Price (€/MWh)", fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', framealpha=0.9)

    residuals = df_test['y'].to_numpy(dtype=float) - np.asarray(y_pred, dtype=float)
    ax2.plot(df_test['ds'], residuals, color='#2c3e50', linewidth=1.2, label="Residual Error (Actual - Forecast)")
    ax2.axhline(0, color='red', linestyle='--', linewidth=1.0)
    ax2.set_ylabel("Residual (€)", fontsize=11)
    ax2.set_xlabel("Time (Europe/Lisbon)", fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right')

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax2.get_xticklabels(), rotation=30, ha='right')

    fig.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close(fig)


def plot_feature_importance(model, features, output_file=FEATURE_IMPORTANCE_PLOT):
    """Visualizes the top feature importances of the LightGBM booster."""
    importance = model.feature_importances_
    idx = np.argsort(importance)[::-1]

    plt.figure(figsize=(10, 6.5), dpi=120)
    plt.barh(np.array(features)[idx][:18][::-1], importance[idx][:18][::-1], color='#3498db', edgecolor='#2980b9')
    plt.xlabel("Feature Importance (Split Gain)", fontsize=11)
    plt.title("Top Feature Importances in LightGBM Residual Booster (with MIBGAS)", fontsize=12, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, axis='x')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train OMIE Optimized Hybrid Model with MIBGAS Gas Data")
    parser.add_argument("--test-days", type=int, default=7, help="Hold-out evaluation window in days (default: 7)")
    args = parser.parse_args()

    print("=" * 88)
    print("      INITIALIZING HYBRID MODEL TRAINING (PROPHET + LIGHTGBM + MIBGAS GAS)")
    print("=" * 88)

    opt_params = load_optimal_params()

    # 1. Ingest OMIE electricity prices, Open-Meteo weather, and MIBGAS gas data
    print("\n[*] Loading historical electricity market records, meteorological data, and MIBGAS gas prices...")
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
    print(f"[+] Loaded {len(gas_df):,} daily MIBGAS gas prices.")
    prophet_history = prepare_prophet_history()

    weather_cols = [
        'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
        'solar_iberia_aggregate', 'solar_fleet_suppression', 'solar_east_west_gradient',
        'wind_power_pt_north', 'wind_power_galicia', 'wind_power_aggregate', 'renewable_total_suppression',
        'wind_power_proxy', 'hdd', 'cdd', 'temp_ambient'
    ]
    merged = pd.merge(price_df, weather_df[['ds'] + [c for c in weather_cols if c in weather_df.columns]], on='ds', how='inner')
    merged['ds'] = pd.to_datetime(merged['ds'])
    merged['date'] = merged['ds'].dt.floor('D')

    if 'solar_fleet_suppression' not in merged.columns:
        from market_data_features import get_solar_fleet_scale
        merged['solar_fleet_suppression'] = np.round(merged['solar_pv_kwh'] * get_solar_fleet_scale(merged['ds']), 2)

    # Merge daily MIBGAS gas prices & EUA carbon price
    merged = pd.merge(merged, gas_df[['date', 'gas_price', 'carbon_price', 'gas_marginal_cost']], on='date', how='left')
    merged['gas_price'] = merged['gas_price'].ffill().bfill().fillna(50.0)
    merged['carbon_price'] = merged['carbon_price'].ffill().bfill().fillna(80.0)
    merged['gas_marginal_cost'] = merged['gas_marginal_cost'].ffill().bfill().fillna(
        (50.0 / 0.55) + (0.38 * 80.0) + 3.0
    )

    merged = add_seasonal_features(merged, date_col='ds')
    merged = merged.sort_values('ds').reset_index(drop=True)
    merged_raw = merged.copy()
    merged = engineer_autoregressive_features(merged, freq='15min')
    merged = merged.sort_values('ds').reset_index(drop=True)

    # 2. Train/Test split for out-of-sample evaluation
    split_date = merged['ds'].max() - pd.Timedelta(days=args.test_days)
    df_train = merged[merged['ds'] <= split_date].copy()
    df_test = merged[merged['ds'] > split_date].copy()

    required_clean_cols = list(dict.fromkeys(HYBRID_FEATURES[:-1] + ['y', 'gas_marginal_cost']))
    df_train_clean = df_train.dropna(subset=required_clean_cols).reset_index(drop=True)
    df_test_clean = df_test.dropna(subset=required_clean_cols).reset_index(drop=True)

    print(f"[+] Total observations: {len(merged):,} | Train: {len(df_train_clean):,} | Test: {len(df_test_clean):,} (last {args.test_days} days)")

    # 3. Stage 1: Fit Prophet Base Model (with gas marginal cost) & compute out-of-fold baseline
    completed_hour_cutoff = (split_date + pd.Timedelta(minutes=15)).floor('h')
    prophet_model = build_and_train_prophet(
        prophet_history[prophet_history['ds'] < completed_hour_cutoff]
    )

    oof_baseline = compute_oof_prophet_baseline(
        df_train_clean,
        freq='15min',
        prophet_history=prophet_history,
    )
    oof_mask = np.isfinite(oof_baseline)
    if not oof_mask.any():
        raise ValueError(
            "Not enough training history to create out-of-fold Prophet predictions; "
            "increase the training window before fitting the residual models."
        )
    if not oof_mask.all():
        print(f"[*] Excluding {(~oof_mask).sum():,} warm-up rows without out-of-fold Prophet predictions.")
    df_train_clean = df_train_clean.loc[oof_mask].reset_index(drop=True)
    oof_baseline = oof_baseline[oof_mask]

    df_train_clean['prophet_baseline'] = oof_baseline
    y_residual_train = df_train_clean['y'].to_numpy(dtype=float) - df_train_clean['prophet_baseline'].to_numpy(dtype=float)

    # 4. Stage 2: Fit LightGBM Residual Booster & Quantiles with Recency Weights
    sample_weights_train = compute_recency_weights(df_train_clean['ds'], half_life_days=730)
    lgb_point, lgb_p10, lgb_p90 = train_lightgbm_ensemble(
        df_train_clean[HYBRID_FEATURES],
        y_residual_train,
        opt_params,
        sample_weight=sample_weights_train
    )

    # 5. Out-of-sample evaluation
    print("[*] Generating recursive hybrid predictions on unseen hold-out test set...")
    df_test_raw = merged_raw[merged_raw['ds'] > split_date].copy()
    recursive_predictions = predict_recursive_holdout(
        merged_raw[merged_raw['ds'] <= split_date],
        df_test_raw,
        prophet_model,
        lgb_point,
        lgb_p10,
        lgb_p90,
        freq='15min',
    )
    df_test_clean = df_test_clean.merge(
        recursive_predictions,
        on='ds',
        how='inner',
        validate='one_to_one',
    )
    pred_residual = df_test_clean['pred_residual'].to_numpy(dtype=float)
    pred_p10_res = df_test_clean['pred_p10_residual'].to_numpy(dtype=float)
    pred_p90_res = df_test_clean['pred_p90_residual'].to_numpy(dtype=float)

    base_test = df_test_clean['prophet_baseline'].to_numpy(dtype=float)
    y_pred_final = base_test + pred_residual
    raw_lower = base_test + pred_p10_res
    raw_upper = base_test + pred_p90_res
    raw_crossing_pct = float(np.mean(raw_lower > raw_upper) * 100.0)
    raw_point_outside_pct = float(
        np.mean((y_pred_final < np.minimum(raw_lower, raw_upper)) |
                (y_pred_final > np.maximum(raw_lower, raw_upper))) * 100.0
    )
    y_lower_final = np.minimum.reduce([raw_lower, raw_upper, y_pred_final])
    y_upper_final = np.maximum.reduce([raw_lower, raw_upper, y_pred_final])

    # 6. Compute Metrics & Quantile Calibration
    y_true_test = df_test_clean['y'].to_numpy(dtype=float)
    metrics = evaluate_predictions(y_true_test, y_pred_final, df_test_clean['ds'].to_numpy())
    in_interval = (y_true_test >= y_lower_final) & (y_true_test <= y_upper_final)
    metrics['p10_p90_coverage_pct'] = round(float(np.mean(in_interval) * 100.0), 2) if len(y_true_test) > 0 else 0.0
    metrics['p10_p90_avg_width_eur'] = round(float(np.mean(y_upper_final - y_lower_final)), 2) if len(y_true_test) > 0 else 0.0
    metrics['p10_p90_crossing_pct'] = round(raw_crossing_pct, 2)
    metrics['point_outside_raw_interval_pct'] = round(raw_point_outside_pct, 2)
    metrics['below_p10_pct'] = round(float(np.mean(y_true_test < y_lower_final) * 100.0), 2)
    metrics['above_p90_pct'] = round(float(np.mean(y_true_test > y_upper_final) * 100.0), 2)

    # 7. Print Final Evaluation Report
    print("\n" + "=" * 88)
    print("      OPTIMIZED HYBRID MODEL (PROPHET + LIGHTGBM + MIBGAS) EVALUATION REPORT")
    print("=" * 88)
    print(f"  Hold-out Test Window:                {df_test_clean['ds'].min()} to {df_test_clean['ds'].max()} ({len(df_test_clean)} intervals)")
    print("-" * 88)
    print(f"  Mean Absolute Error (MAE):           {metrics['mae']:>8.2f} €/MWh")
    print(f"  Root Mean Squared Error (RMSE):      {metrics['rmse']:>8.2f} €/MWh")
    print(f"  Weighted Abs % Error (WAPE):         {metrics['wape_pct']:>8.2f} %")
    print(f"  Coefficient of Determination (R²):   {metrics['r2']:>8.4f}")
    print(f"  Pearson Correlation (r):             {metrics['pearson_r']:>8.4f}")
    print(f"  Directional Accuracy:                {metrics['directional_accuracy_pct']:>8.2f} %")
    print("-" * 88)
    print(f"  Peak Hours MAE (08:00 - 20:00 PT):   {metrics['peak_hours_mae']:>8.2f} €/MWh")
    print(f"  Off-Peak Hours MAE:                  {metrics['offpeak_hours_mae']:>8.2f} €/MWh")
    print(f"  Midday Solar Hours MAE (11:00-16:00):{metrics['midday_solar_mae']:>8.2f} €/MWh")
    print(f"  Top 10% Spikes MAE (>{metrics['spikes_threshold_eur']:.1f} €):   {metrics['spikes_top_10pct_mae']:>8.2f} €/MWh")
    print("-" * 88)
    print(f"  p10-p90 Empirical Coverage (target~80%):{metrics['p10_p90_coverage_pct']:>7.2f} %")
    print(f"  p10-p90 Average Interval Width:      {metrics['p10_p90_avg_width_eur']:>8.2f} €/MWh")
    print(f"  Raw p10/p90 crossings:                {metrics['p10_p90_crossing_pct']:>8.2f} %")
    print(f"  Point outside raw p10-p90:            {metrics['point_outside_raw_interval_pct']:>8.2f} %")
    print(f"  Outside final interval (low/high):    {metrics['below_p10_pct']:>6.2f} / {metrics['above_p90_pct']:.2f} %")
    print("=" * 88 + "\n")

    # 8. Visualizations
    plot_backtest_results(df_test_clean, y_pred_final, y_lower_final, y_upper_final, output_file=BACKTEST_PLOT_FILE)
    plot_feature_importance(lgb_point, HYBRID_FEATURES, output_file=FEATURE_IMPORTANCE_PLOT)
    print(f"[+] Final evaluation plots saved: '{BACKTEST_PLOT_FILE}' and '{FEATURE_IMPORTANCE_PLOT}'.")

    # 9. Serialize Full Model Bundle
    print(f"[*] Serializing optimized hybrid model ensemble to '{HYBRID_MODEL_FILE}'...")
    bundle = {
        'prophet_model_json': model_to_json(prophet_model),
        'lgb_point': lgb_point,
        'lgb_p10': lgb_p10,
        'lgb_p90': lgb_p90,
        'features': HYBRID_FEATURES,
        'metrics': metrics,
        'hyperparameters': opt_params,
        'training_date': datetime.now().isoformat()
    }
    joblib.dump(bundle, HYBRID_MODEL_FILE)
    print(f"[+] Model bundle saved to '{HYBRID_MODEL_FILE}'.")

    metadata = {
        'model_architecture': 'Two-Stage Hybrid (Prophet + Tuned LightGBM + MIBGAS Gas Spot)',
        'generated_at': datetime.now().isoformat(),
        'hyperparameters': opt_params,
        'metrics': metrics,
        'features_used': HYBRID_FEATURES
    }
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"[+] Evaluation metadata saved to '{METADATA_FILE}'.")


if __name__ == "__main__":
    main()
