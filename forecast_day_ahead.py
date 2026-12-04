#!/usr/bin/env python3
"""
OMIE Day-Ahead Price Viewer and Predictor with Two-Stage Hybrid Model (Prophet + LightGBM + MIBGAS)
Downloads current day and next day OMIE electricity marginal prices (Portugal),
fetches real-time operational weather forecasts (Solar PV yield, Wind, Temperature) from Open-Meteo,
ingests MIBGAS spot gas prices (with automated forward-fill fallback for day-ahead),
constructs autoregressive price lags from recent market history,
generates weather-and-gas-driven hybrid price predictions and quantile risk bands (p10 - p90),
and displays/saves comprehensive comparison plots and metrics.
"""

import os
import sys
import argparse
import logging
import warnings
from datetime import datetime, timedelta
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from prophet.serialize import model_from_json
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from market_data_features import (
    fetch_omie_day,
    add_seasonal_features,
    get_weather_forecast,
    get_recent_omie_history,
    get_gas_price_for_horizon,
    fill_weather_gaps,
    MODEL_FEATURES
)

logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')

HYBRID_MODEL_FILE = "omie_hybrid_model.joblib"

def load_hybrid_model(model_path=HYBRID_MODEL_FILE):
    """Loads the serialized hybrid model bundle from disk."""
    if not os.path.exists(model_path):
        print(f"\n[!] Model file '{model_path}' not found.")
        print("[*] Please run 'python train_hybrid_model.py' first.")
        sys.exit(1)

    print(f"[*] Loading hybrid model bundle from '{model_path}'...")
    bundle = joblib.load(model_path)
    prophet_model = model_from_json(bundle['prophet_model_json'])
    lgb_point = bundle['lgb_point']
    lgb_p10 = bundle['lgb_p10']
    lgb_p90 = bundle['lgb_p90']
    features = bundle['features']
    return prophet_model, lgb_point, lgb_p10, lgb_p90, features

def construct_forecast_features(recent_history, target_start, target_end, weather_df, freq='15min'):
    """
    Constructs the feature table for the forecast horizon using real past lags,
    forecasted weather, and MIBGAS gas spot prices.
    """
    future_dates = pd.date_range(start=target_start, end=target_end, freq=freq)
    df_fcst = pd.DataFrame({'ds': future_dates})
    df_fcst = add_seasonal_features(df_fcst, date_col='ds')

    # 1. Resample weather to target frequency
    w_df = weather_df.copy()
    w_df['ds'] = pd.to_datetime(w_df['ds'])
    if getattr(w_df['ds'].dt, 'tz', None) is not None:
        w_df['ds'] = w_df['ds'].dt.tz_convert('Europe/Lisbon').dt.tz_localize(None)
    w_numeric_cols = [c for c in w_df.columns if c != 'ds' and pd.api.types.is_numeric_dtype(w_df[c])]
    weather_resampled = (
        w_df[['ds'] + w_numeric_cols]
        .sort_values('ds')
        .groupby('ds', as_index=True)
        .mean()
        .resample(freq)
        .interpolate(method='time')
        .reset_index()
    )
    weather_cols = [
        'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
        'solar_iberia_aggregate', 'solar_fleet_suppression', 'solar_east_west_gradient',
        'wind_power_pt_north', 'wind_power_galicia', 'wind_power_aggregate', 'renewable_total_suppression',
        'wind_power_proxy', 'hdd', 'cdd', 'temp_ambient'
    ]
    df_fcst = pd.merge(df_fcst, weather_resampled[['ds'] + [c for c in weather_cols if c in weather_resampled.columns]], on='ds', how='left')

    # 2. Join MIBGAS natural gas prices & EUA carbon prices
    gas_series = get_gas_price_for_horizon(target_start - pd.Timedelta(days=8), target_end)
    gas_resampled = gas_series.set_index('ds').resample(freq).ffill().reset_index()
    df_fcst = pd.merge(df_fcst, gas_resampled[['ds', 'gas_price', 'carbon_price', 'gas_marginal_cost']], on='ds', how='left')
    df_fcst['gas_price'] = df_fcst['gas_price'].ffill().bfill().fillna(50.0)
    df_fcst['carbon_price'] = df_fcst['carbon_price'].ffill().bfill().fillna(80.0)
    df_fcst['gas_marginal_cost'] = df_fcst['gas_marginal_cost'].ffill().bfill().fillna(
        (50.0 / 0.55) + (0.38 * 80.0) + 3.0
    )

    # 3. Join with recent history to calculate autoregressive lags
    # If recent_history is empty, fall back to historical CSV archive to avoid unanchored lags
    if recent_history.empty:
        try:
            from market_data_features import load_all_historical_csvs
            all_hist = load_all_historical_csvs(freq='15min')
            cutoff = target_start
            fallback_hist = all_hist[all_hist['ds'] < cutoff].tail(8 * 24 * 4)
            if not fallback_hist.empty:
                recent_history = fallback_hist
                print(f"[!] Live OMIE fetch returned empty; loaded past {len(recent_history)} records from local CSV archives.")
        except Exception as e:
            print(f"[!] Warning: local CSV history fallback failed: {e}")

    out_df = df_fcst.copy()
    missing_weather_cols = [col for col in weather_cols if col not in out_df.columns]
    if missing_weather_cols:
        print(f"[!] Weather forecast is missing columns: {', '.join(missing_weather_cols)}. "
              "Features will be derived from available weather inputs; unavailable inputs will raise an error.")
    present_weather_cols = [col for col in weather_cols if col in out_df.columns]
    if present_weather_cols:
        out_df = fill_weather_gaps(out_df, present_weather_cols, "Weather forecast")

    if 'solar_extremadura' not in out_df.columns:
        if 'solar_pv_kwh' not in out_df.columns:
            raise ValueError("Cannot derive solar_extremadura: solar_pv_kwh is unavailable.")
        out_df['solar_extremadura'] = out_df['solar_pv_kwh']
    if 'solar_andalucia' not in out_df.columns:
        if 'solar_pv_kwh' not in out_df.columns:
            raise ValueError("Cannot derive solar_andalucia: solar_pv_kwh is unavailable.")
        out_df['solar_andalucia'] = out_df['solar_pv_kwh']
    if 'solar_castilla' not in out_df.columns:
        if 'solar_pv_kwh' not in out_df.columns:
            raise ValueError("Cannot derive solar_castilla: solar_pv_kwh is unavailable.")
        out_df['solar_castilla'] = out_df['solar_pv_kwh']
    if 'solar_iberia_aggregate' not in out_df.columns:
        if 'solar_pv_kwh' not in out_df.columns:
            raise ValueError("Cannot derive solar_iberia_aggregate: solar_pv_kwh is unavailable.")
        out_df['solar_iberia_aggregate'] = np.round(
            0.15 * out_df['solar_pv_kwh']
            + 0.30 * out_df['solar_extremadura']
            + 0.35 * out_df['solar_andalucia']
            + 0.20 * out_df['solar_castilla'],
            2
        )
    if 'solar_fleet_suppression' not in out_df.columns:
        from market_data_features import get_solar_fleet_scale
        out_df['solar_fleet_suppression'] = np.round(
            out_df['solar_iberia_aggregate'] * get_solar_fleet_scale(out_df['ds']), 2
        )
    if 'solar_east_west_gradient' not in out_df.columns:
        out_df['solar_east_west_gradient'] = np.round(
            out_df['solar_castilla'] - out_df['solar_pv_kwh'], 2
        )

    if 'wind_power_aggregate' not in out_df.columns:
        wind_regions = ['wind_power_pt_north', 'wind_power_galicia']
        if not all(column in out_df.columns for column in wind_regions):
            raise ValueError(
                "Cannot derive wind_power_aggregate: regional wind features are unavailable."
            )
        out_df['wind_power_aggregate'] = np.round(
            0.55 * out_df['wind_power_pt_north']
            + 0.45 * out_df['wind_power_galicia'],
            4,
        )
    if 'wind_power_pt_north' not in out_df.columns:
        out_df['wind_power_pt_north'] = out_df['wind_power_aggregate']
    if 'wind_power_galicia' not in out_df.columns:
        out_df['wind_power_galicia'] = out_df['wind_power_aggregate']
    if 'wind_power_proxy' not in out_df.columns:
        out_df['wind_power_proxy'] = out_df['wind_power_aggregate']
    if 'renewable_total_suppression' not in out_df.columns:
        out_df['renewable_total_suppression'] = np.round(
            out_df['solar_fleet_suppression']
            + 600.0 * out_df['wind_power_aggregate'],
            2,
        )
    if 'temp_ambient' not in out_df.columns:
        raise ValueError("Cannot derive heating/cooling demand features: temp_ambient is unavailable.")
    if 'hdd' not in out_df.columns:
        out_df['hdd'] = np.maximum(0.0, 18.0 - out_df['temp_ambient'])
    if 'cdd' not in out_df.columns:
        out_df['cdd'] = np.maximum(0.0, out_df['temp_ambient'] - 22.0)
    out_df = fill_weather_gaps(out_df, weather_cols, "Derived forecast features")

    # Exact timestamp lag alignment using causal step-forward lookup (no linear interpolation smoothing)
    fallback_price = 85.0
    lag_history = None
    if not recent_history.empty:
        hist_df = recent_history[['ds', 'y']].copy()
        hist_df['ds'] = pd.to_datetime(hist_df['ds'])
        if getattr(hist_df['ds'].dt, 'tz', None) is not None:
            hist_df['ds'] = hist_df['ds'].dt.tz_convert('Europe/Lisbon').dt.tz_localize(None)
        hist_df['y'] = pd.to_numeric(hist_df['y'], errors='coerce')
        hist_clean = (
            hist_df.dropna(subset=['ds', 'y'])
            .sort_values('ds')
            .groupby('ds', as_index=False)['y']
            .mean()
        )
        if not hist_clean.empty:
            valid_mean = float(hist_clean['y'].mean())
            if pd.notna(valid_mean) and valid_mean > 0:
                fallback_price = valid_mean

            tolerance = pd.Timedelta('45min') if freq == '15min' else pd.Timedelta('90min')
            interval = pd.Timedelta(freq)
            history_dates = pd.date_range(
                start=out_df['ds'].min() - pd.Timedelta(hours=168) + interval,
                end=out_df['ds'].min() - interval,
                freq=freq,
            )
            history_lookup = pd.DataFrame({
                'target_ds': history_dates,
                'lookup_ds': history_dates - pd.Timedelta(hours=24),
            }).sort_values('lookup_ds')
            history_lags = pd.merge_asof(
                history_lookup,
                hist_clean.rename(columns={'ds': 'lookup_ds'}),
                on='lookup_ds',
                direction='nearest',
                tolerance=tolerance,
            ).sort_values('target_ds')['y']
            missing_history_lags = int(history_lags.isna().sum())
            if missing_history_lags:
                print(f"[!] Price history is missing {missing_history_lags} of "
                      f"{len(history_lags)} values needed for rolling lag features; "
                      "using adjacent known prices, then the historical mean.")
            lag_history = (
                pd.to_numeric(history_lags, errors='coerce')
                .ffill()
                .bfill()
                .fillna(fallback_price)
            )

            for lag_h in [24, 48, 72, 168]:
                lookup_df = pd.DataFrame({
                    'target_ds': out_df['ds'],
                    'lookup_ds': out_df['ds'] - pd.Timedelta(hours=lag_h)
                }).sort_values('lookup_ds')
                matched = pd.merge_asof(
                    lookup_df,
                    hist_clean.rename(columns={'ds': 'lookup_ds', f'lag_{lag_h}': 'y'}),
                    on='lookup_ds',
                    direction='nearest',
                    tolerance=tolerance
                ).rename(columns={'y': f'lag_{lag_h}'})
                matched = matched.sort_values('target_ds').reset_index(drop=True)
                out_df[f'lag_{lag_h}'] = matched[f'lag_{lag_h}'].to_numpy(dtype=float)

    from market_data_features import finalize_market_features
    out_df = finalize_market_features(
        out_df,
        freq=freq,
        has_target=False,
        fallback_price=fallback_price,
        lag_history=lag_history,
    )
    return out_df

def main():
    parser = argparse.ArgumentParser(description="Download OMIE prices, fetch Open-Meteo weather & MIBGAS gas, plot hybrid prediction")
    parser.add_argument("--date", type=str, default=None, help="Target date in YYYYMMDD format (default: today)")
    parser.add_argument("--output", type=str, default=None, help="Path to save plot image (default includes current date)")
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window (headless/batch mode)")
    parser.add_argument("--export-csv", type=str, default=None, help="Optional path to export merged data & predictions")
    args = parser.parse_args()

    print("=" * 72)
    print("   OMIE DAY-AHEAD TWO-STAGE HYBRID FORECASTING (WITH MIBGAS GAS)")
    print("=" * 72)

    # 1. Determine target dates
    if args.date:
        today_date = datetime.strptime(args.date, '%Y%m%d').date()
    else:
        today_date = datetime.now().date()

    tomorrow_date = today_date + timedelta(days=1)
    today_str = today_date.strftime('%Y%m%d')
    tomorrow_str = tomorrow_date.strftime('%Y%m%d')

    print(f"[*] Target horizon:  Today={today_str} ({today_date}) & Tomorrow={tomorrow_str} ({tomorrow_date})\n")

    # 2. Download OMIE price data (with local archive fallback if offline or in historical range)
    print(f"[*] Fetching today's OMIE data ({today_str})...")
    df_today, err_today = fetch_omie_day(today_date)

    # Fallback to local CSV archive if network fetch returned None
    if df_today is None:
        try:
            from market_data_features import load_all_historical_csvs
            all_prices = load_all_historical_csvs()
            match_today = all_prices[all_prices['ds'].dt.date == today_date]
            if not match_today.empty:
                df_today = match_today.set_index('ds')[['y']].rename(columns={'y': 'price (€/MWh)'})
                err_today = None
                print(f"[+] Loaded {len(df_today)} intervals for today from local historical CSV archive.")
        except Exception as e:
            print(f"[!] Could not load today's prices from the local archive: {e}")

    today_available = df_today is not None
    if today_available:
        print(f"[+] Successfully loaded {len(df_today)} intervals for today.")
    else:
        print(f"[-] Note: {err_today} (forecast will still be computed)")

    print(f"[*] Fetching tomorrow's OMIE data ({tomorrow_str})...")
    df_tomorrow, err_tomorrow = fetch_omie_day(tomorrow_date)

    # Fallback to local CSV archive for tomorrow
    if df_tomorrow is None:
        try:
            from market_data_features import load_all_historical_csvs
            all_prices = load_all_historical_csvs()
            match_tom = all_prices[all_prices['ds'].dt.date == tomorrow_date]
            if not match_tom.empty:
                df_tomorrow = match_tom.set_index('ds')[['y']].rename(columns={'y': 'price (€/MWh)'})
                err_tomorrow = None
                print(f"[+] Loaded {len(df_tomorrow)} intervals for tomorrow from local historical CSV archive.")
        except Exception as e:
            print(f"[!] Could not load tomorrow's prices from the local archive: {e}")

    tomorrow_available = df_tomorrow is not None
    if tomorrow_available:
        print(f"[+] Successfully loaded {len(df_tomorrow)} intervals for tomorrow.")
    else:
        print(f"[-] Note: {err_tomorrow} (forecast will still be computed)")

    # Combine available actuals
    actual_dfs = []
    if today_available:
        actual_dfs.append(df_today)
    if tomorrow_available:
        actual_dfs.append(df_tomorrow)

    if actual_dfs:
        combined_actual = pd.concat(actual_dfs)
        if combined_actual.index.tz is not None:
            combined_actual.index = combined_actual.index.tz_localize(None)
    else:
        combined_actual = pd.DataFrame(columns=['price (€/MWh)'])

    # Forecast horizon always covers both Today (00:00) through Tomorrow (23:45 / 23:00)
    pred_start = pd.Timestamp(today_date)
    pred_end = pd.Timestamp(tomorrow_date) + pd.Timedelta(hours=23, minutes=45)
    freq = '15min'

    # 3. Fetch past 8 days of actual OMIE prices for autoregressive lags
    print("[*] Fetching past 8 days of market prices to construct autoregressive memory...")
    recent_history = get_recent_omie_history(days=8, target_date=today_date)

    # If today's actual OMIE prices are already published, append today so tomorrow uses today's exact actuals as lag_24!
    if today_available and df_today is not None:
        idx_td = df_today.index.tz_localize(None) if df_today.index.tz is not None else df_today.index
        df_today_hist = pd.DataFrame({'ds': idx_td, 'y': df_today['price (€/MWh)'].values})
        recent_history = pd.concat([recent_history, df_today_hist]).sort_values('ds').drop_duplicates('ds').reset_index(drop=True)
        print(f"[+] Included today's actual published prices into autoregressive history ({len(recent_history)} total records).")
    else:
        print(f"[+] Retrieved {len(recent_history)} hourly historical records.")

    # 4. Fetch Open-Meteo weather forecast (with local fallback if offline)
    print("[*] Fetching operational weather forecast from Open-Meteo (Évora)...")
    try:
        weather_df = get_weather_forecast(past_days=1, forecast_days=2)
        print(f"[+] Weather forecast loaded: {len(weather_df)} hourly intervals.")
    except Exception as e:
        print(f"[-] Note: Real-time weather API unavailable ({e}). Falling back to cached local weather data.")
        from market_data_features import get_historical_weather
        cached_w = get_historical_weather()
        # Find matching month/day or latest available records
        cached_match = cached_w[
            (cached_w['ds'].dt.month == today_date.month) &
            (cached_w['ds'].dt.day.isin([today_date.day, tomorrow_date.day]))
        ]
        if cached_match.empty:
            cached_match = cached_w.tail(48)
        # Shift timestamps to target horizon
        t_offset = pred_start - cached_match['ds'].min()
        weather_df = cached_match.copy()
        weather_df['ds'] = weather_df['ds'] + t_offset
        print(f"[+] Loaded {len(weather_df)} synthetic/cached weather intervals for horizon.")

    # 5. Load Hybrid Model Bundle
    prophet_model, lgb_point, lgb_p10, lgb_p90, feature_names = load_hybrid_model()

    # 6. Construct feature table across the entire 48-hour horizon (Today + Tomorrow)
    print(f"[*] Generating features from {pred_start} to {pred_end}...")
    features_df = construct_forecast_features(recent_history, pred_start, pred_end, weather_df, freq=freq)
    print(f"[+] Active MIBGAS gas spot price: {features_df['gas_price'].iloc[0]:.2f} €/MWh_th (CCGT Marginal Floor: {features_df['gas_marginal_cost'].iloc[0]:.2f} €/MWh_elec)")

    # 7. Two-Stage Prediction
    # Stage 1: Prophet Baseline (with gas marginal cost)
    prophet_cols = ['ds', 'is_winter', 'is_spring', 'is_summer', 'is_autumn', 'gas_marginal_cost']
    prophet_fcst = prophet_model.predict(features_df[prophet_cols])
    features_df['prophet_baseline'] = prophet_fcst['yhat'].values

    # Stage 2: LightGBM Residual and Quantiles
    pred_res = lgb_point.predict(features_df[feature_names])
    p10_res = lgb_p10.predict(features_df[feature_names])
    p90_res = lgb_p90.predict(features_df[feature_names])

    features_df['yhat'] = features_df['prophet_baseline'] + pred_res
    raw_lo = features_df['prophet_baseline'] + p10_res
    raw_hi = features_df['prophet_baseline'] + p90_res
    raw_crossings = raw_lo > raw_hi
    raw_lower = np.minimum(raw_lo, raw_hi)
    raw_upper = np.maximum(raw_lo, raw_hi)
    raw_point_outside = (
        (features_df['yhat'] < raw_lower) |
        (features_df['yhat'] > raw_upper)
    )
    features_df['yhat_lower'] = np.minimum(raw_lower, features_df['yhat'])
    features_df['yhat_upper'] = np.maximum(raw_upper, features_df['yhat'])

    # 8. Calculate validation metrics where actual data is available
    if today_available:
        idx_t = df_today.index.tz_localize(None) if df_today.index.tz is not None else df_today.index
        comp_today = pd.merge(
            pd.DataFrame({'ds': idx_t, 'price': df_today['price (€/MWh)'].values}),
            features_df[['ds', 'yhat', 'yhat_lower', 'yhat_upper']],
            on='ds',
            how='inner'
        )
    else:
        comp_today = None

    if tomorrow_available:
        idx_m = df_tomorrow.index.tz_localize(None) if df_tomorrow.index.tz is not None else df_tomorrow.index
        comp_tomorrow = pd.merge(
            pd.DataFrame({'ds': idx_m, 'price': df_tomorrow['price (€/MWh)'].values}),
            features_df[['ds', 'yhat', 'yhat_lower', 'yhat_upper']],
            on='ds',
            how='inner'
        )
    else:
        comp_tomorrow = None

    # 9. Console Summary & Day-by-Day Evaluation
    print("\n" + "=" * 72)
    print("                      SUMMARY & EVALUATION")
    print("=" * 72)
    print(
        f"Raw interval diagnostics: {raw_crossings.sum()} p10/p90 crossings; "
        f"{raw_point_outside.sum()} point forecasts outside raw p10-p90."
    )

    def report_interval_coverage(label, comparison):
        if comparison is None or comparison.empty:
            return
        below = comparison['price'] < comparison['yhat_lower']
        above = comparison['price'] > comparison['yhat_upper']
        coverage = 1.0 - (below | above).mean()
        print(
            f"  p10-p90 coverage {label}: {coverage * 100:.2f}% "
            f"(below={below.mean() * 100:.2f}%, above={above.mean() * 100:.2f}%)"
        )

    # Slice today and tomorrow in forecast
    today_mask_fcst = (features_df['ds'].dt.date == today_date)
    tomorrow_mask_fcst = (features_df['ds'].dt.date == tomorrow_date)
    fcst_today = features_df[today_mask_fcst]
    fcst_tomorrow = features_df[tomorrow_mask_fcst]

    print(f"\n--- TODAY ({today_date}) ---")
    if today_available:
        print(f"  Actual Prices:   Avg={df_today['price (€/MWh)'].mean():>6.2f} € | Min={df_today['price (€/MWh)'].min():>6.2f} € | Max={df_today['price (€/MWh)'].max():>6.2f} €")
    else:
        print(f"  Actual Prices:   Not published on OMIE yet.")
    print(f"  Forecast Prices: Avg={fcst_today['yhat'].mean():>6.2f} € | Min={fcst_today['yhat'].min():>6.2f} € | Max={fcst_today['yhat'].max():>6.2f} €")

    if comp_today is not None and not comp_today.empty:
        mae_today = mean_absolute_error(comp_today['price'], comp_today['yhat'])
        rmse_today = root_mean_squared_error(comp_today['price'], comp_today['yhat'])
        print(f"  Accuracy Today:  MAE = {mae_today:>6.2f} €/MWh | RMSE = {rmse_today:>6.2f} €/MWh")
        report_interval_coverage("today", comp_today)

    print(f"\n--- TOMORROW ({tomorrow_date}) ---")
    if tomorrow_available:
        print(f"  Actual Prices:   Avg={df_tomorrow['price (€/MWh)'].mean():>6.2f} € | Min={df_tomorrow['price (€/MWh)'].min():>6.2f} € | Max={df_tomorrow['price (€/MWh)'].max():>6.2f} €")
    else:
        print(f"  Actual Prices:   Not published on OMIE yet (typically ~13:00 PT).")
    print(f"  Forecast Prices: Avg={fcst_tomorrow['yhat'].mean():>6.2f} € | Min={fcst_tomorrow['yhat'].min():>6.2f} € | Max={fcst_tomorrow['yhat'].max():>6.2f} €")

    if comp_tomorrow is not None and not comp_tomorrow.empty:
        mae_tom = mean_absolute_error(comp_tomorrow['price'], comp_tomorrow['yhat'])
        rmse_tom = root_mean_squared_error(comp_tomorrow['price'], comp_tomorrow['yhat'])
        print(f"  Accuracy Tom.:   MAE = {mae_tom:>6.2f} €/MWh | RMSE = {rmse_tom:>6.2f} €/MWh")
        report_interval_coverage("tomorrow", comp_tomorrow)

    if (comp_today is not None and not comp_today.empty) and (comp_tomorrow is not None and not comp_tomorrow.empty):
        comb_comp = pd.concat([comp_today, comp_tomorrow])
        mae_overall = mean_absolute_error(comb_comp['price'], comb_comp['yhat'])
        rmse_overall = root_mean_squared_error(comb_comp['price'], comb_comp['yhat'])
        print(f"\n--- OVERALL (48h Combined) ---")
        print(f"  Overall MAE:     {mae_overall:>6.2f} €/MWh | Overall RMSE: {rmse_overall:>6.2f} €/MWh")

    print("=" * 72 + "\n")

    print("\n[DIAGNOSTIC] Forecast feature & baseline summary:")
    diag_cols = [
    'prophet_baseline', 'yhat', 'yhat_lower', 'yhat_upper',
    'gas_price', 'carbon_price', 'gas_marginal_cost',
    'lag_24', 'lag_168', 'rolling_mean_24', 'spark_spread_lag24',
    'solar_iberia_aggregate', 'wind_power_aggregate'
    ]
    avail = [c for c in diag_cols if c in features_df.columns]
    print(features_df[avail].agg(['mean', 'min', 'max']).round(2).to_string())

    # 10. Visualization: Forecast, weather, and market-driver panels
    fig, (ax_price, ax_weather, ax_market) = plt.subplots(
        3, 1,
        figsize=(14, 10.5),
        sharex=True,
        gridspec_kw={'height_ratios': [3.0, 1.2, 1.1]},
        dpi=120
    )

    if today_available:
        idx_today = df_today.index.tz_localize(None) if df_today.index.tz is not None else df_today.index
        ax_price.plot(
            idx_today,
            df_today['price (€/MWh)'],
            label=f"Actual Today ({today_date})",
            color='#1f77b4',
            linewidth=2.0,
            drawstyle='steps-post'
        )

    if tomorrow_available:
        idx_tom = df_tomorrow.index.tz_localize(None) if df_tomorrow.index.tz is not None else df_tomorrow.index
        ax_price.plot(
            idx_tom,
            df_tomorrow['price (€/MWh)'],
            label=f"Actual Tomorrow ({tomorrow_date})",
            color='#2ca02c',
            linewidth=2.0,
            drawstyle='steps-post'
        )

    ax_price.plot(
        features_df['ds'],
        features_df['yhat'],
        label="Hybrid Forecast: Today & Tomorrow",
        color='#d62728',
        linewidth=2.2,
        linestyle='--',
        drawstyle='steps-post'
    )
    ax_price.plot(
        features_df['ds'],
        features_df['prophet_baseline'],
        label="Prophet Baseline",
        color='#9467bd',
        linewidth=1.5,
        linestyle='-.',
        drawstyle='steps-post'
    )
    ax_price.fill_between(
        features_df['ds'],
        features_df['yhat_lower'],
        features_df['yhat_upper'],
        color='#d62728',
        alpha=0.18,
        label="Ordered p10-p90 envelope (point included)"
    )

    # Plot gas marginal floor benchmark
    ax_price.plot(
        features_df['ds'],
        features_df['gas_marginal_cost'],
        color='#7f8c8d',
        linestyle=':',
        linewidth=1.4,
        label=f"CCGT Gas Marginal Floor (~{features_df['gas_marginal_cost'].iloc[0]:.0f} €)"
    )

    ax_price.set_title(f"OMIE Marginal Price & Forecast: Today ({today_date}) & Tomorrow ({tomorrow_date}) (PT Hour)", fontsize=13, fontweight='bold')
    ax_price.set_ylabel("Price (€/MWh)", fontsize=11)
    ax_price.grid(True, linestyle=':', alpha=0.6)
    ax_price.legend(loc='lower left', framealpha=0.7, fontsize=8)

    midnight_marker = pd.Timestamp(tomorrow_date)
    for axis in (ax_price, ax_weather, ax_market):
        axis.axvline(x=midnight_marker, color='gray', linestyle='-.', alpha=0.7)

    # Weather panel: solar yield and ambient temperature
    ax_weather_temp = ax_weather.twinx()

    if 'solar_iberia_aggregate' in features_df.columns:
        ax_weather.fill_between(features_df['ds'], 0, features_df['solar_iberia_aggregate'], color='#f39c12', alpha=0.4, label="Blended Iberian PV Yield (aggregate)")
        ax_weather.plot(features_df['ds'], features_df['solar_iberia_aggregate'], color='#d35400', linewidth=1.2)
        ax_weather.set_ylabel("PV Yield (kWh)", color='#d35400', fontsize=10)
        ax_weather.tick_params(axis='y', labelcolor='#d35400')

    if 'temp_ambient' in features_df.columns:
        ax_weather_temp.plot(features_df['ds'], features_df['temp_ambient'], color='#2980b9', linewidth=1.5, linestyle=':', label="Ambient Temp (°C)")
        ax_weather_temp.set_ylabel("Temp (°C)", color='#2980b9', fontsize=10)
        ax_weather_temp.tick_params(axis='y', labelcolor='#2980b9')

    weather_handles, weather_labels = ax_weather.get_legend_handles_labels()
    temp_handles, temp_labels = ax_weather_temp.get_legend_handles_labels()
    ax_weather.legend(weather_handles + temp_handles, weather_labels + temp_labels,
                      loc='upper left', framealpha=0.7, fontsize=8)
    ax_weather.grid(True, linestyle=':', alpha=0.5)

    # Market-driver panel: aggregate wind proxy and carbon price use separate units.
    ax_market_carbon = ax_market.twinx()
    if 'wind_power_aggregate' in features_df.columns:
        ax_market.plot(
            features_df['ds'],
            features_df['wind_power_aggregate'],
            color='#16a085',
            linewidth=1.5,
            label="Aggregate wind generation proxy",
        )
        ax_market.set_ylabel("Wind proxy (0–1)", color='#16a085', fontsize=10)
        ax_market.tick_params(axis='y', labelcolor='#16a085')
    if 'carbon_price' in features_df.columns:
        ax_market_carbon.plot(
            features_df['ds'],
            features_df['carbon_price'],
            color='#8e44ad',
            linewidth=1.5,
            linestyle=':',
            label="Carbon price (€/tCO₂)",
        )
        ax_market_carbon.set_ylabel("Carbon price (€/tCO₂)", color='#8e44ad', fontsize=10)
        ax_market_carbon.tick_params(axis='y', labelcolor='#8e44ad')
    market_handles, market_labels = ax_market.get_legend_handles_labels()
    carbon_handles, carbon_labels = ax_market_carbon.get_legend_handles_labels()
    ax_market.legend(market_handles + carbon_handles, market_labels + carbon_labels,
                     loc='upper left', framealpha=0.7, fontsize=8)
    ax_market.set_xlabel("Time (Europe/Lisbon)", fontsize=11)
    ax_market.grid(True, linestyle=':', alpha=0.5)

    ax_market.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax_market.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.setp(ax_market.get_xticklabels(), rotation=35, ha='right')

    fig.tight_layout()
    # Determine output file name (include current date if not provided)
    if args.output:
        output_path = args.output
    else:
        # Use the target date (today_date) as part of the filename
        output_path = f"omie_day_ahead_forecast_{today_date.strftime('%Y%m%d')}.png"
    plt.savefig(output_path, dpi=300)
    print(f"[+] Plot saved to '{output_path}'")

    if args.export_csv:
        comp_frames = [df for df in (comp_today, comp_tomorrow) if df is not None and not df.empty]
        if comp_frames:
            merged_comp = pd.concat(comp_frames, ignore_index=True).sort_values('ds').drop_duplicates('ds', keep='last')
            merged_out = pd.merge(features_df, merged_comp[['ds', 'price']], on='ds', how='left')
            merged_out.to_csv(args.export_csv, index=False, encoding='utf-8-sig')
            print(f"[+] Merged actual and forecast exported to '{args.export_csv}'")
        else:
            features_df.to_csv(args.export_csv, index=False, encoding='utf-8-sig')
            print(f"[+] Forecast data exported to '{args.export_csv}'")

    if not args.no_show:
        try:
            if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
                plt.show()
        except Exception as e:
            print(f"[-] Could not display window: {e}")

if __name__ == "__main__":
    main()
