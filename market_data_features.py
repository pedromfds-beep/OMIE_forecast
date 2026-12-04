"""
OMIE Market Data and Feature Engineering
Shared functions for loading, downloading, preprocessing, feature engineering,
Open-Meteo meteorological data retrieval, and MIBGAS natural gas spot data
for the Iberian Electricity Market (OMIE/MIBEL).
"""

import os
import glob
import json
import urllib.request
import urllib.error
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
import openmeteo_requests
import requests_cache
from retry_requests import retry

# Default base URL patterns for OMIE marginal price download
# OMIE publishes both marginalpdbcpt (Portugal specific) and marginalpdbc (Iberian common)
OMIE_CANDIDATE_PATTERNS = [
    ("marginalpdbcpt", "https://www.omie.es/en/file-download?parents=marginalpdbcpt&filename=marginalpdbcpt_{date}.1"),
    ("marginalpdbc",   "https://www.omie.es/en/file-download?parents=marginalpdbc&filename=marginalpdbc_{date}.1"),
]
OMIE_BASE_URL = OMIE_CANDIDATE_PATTERNS[0][1]

# Default meteorological locations
# 1. Évora (Alentejo, Portugal - baseline solar hub)
EVORA_LAT = 38.5714
EVORA_LON = -7.9135
HISTORICAL_WEATHER_FILE = "historical_weather_evora.csv"

# 2. Key Iberian Utility-Scale Solar Hubs (Extremadura, Andalucía, Castilla-La Mancha)
# Extremadura (Mérida/Badajoz - 8.5 GW, adjacent to Portugal)
SOLAR_EXTREMADURA_LAT = 38.90
SOLAR_EXTREMADURA_LON = -6.35
# Andalucía (Seville/Córdoba - 10.7 GW, highest irradiance in Europe)
SOLAR_ANDALUCIA_LAT = 37.38
SOLAR_ANDALUCIA_LON = -5.98
# Castilla-La Mancha (Albacete/Ciudad Real - 8.6 GW, high-altitude plateau)
SOLAR_CASTILLA_LAT = 39.28
SOLAR_CASTILLA_LON = -2.60
HISTORICAL_SOLAR_REGIONAL_FILE = "historical_solar_regional.csv"

# 3. Regional Wind Generation Hubs
# Northern / Central Portugal (Serra da Lousã / Dão-Lafões - major wind cluster)
WIND_PT_NORTH_LAT = 40.50
WIND_PT_NORTH_LON = -7.80
# Galicia (Northwestern Spain - interconnected Iberian wind corridor)
WIND_GALICIA_LAT = 42.50
WIND_GALICIA_LON = -8.00
HISTORICAL_WIND_FILE = "historical_wind_regional.csv"

# Historical EU Carbon Allowance (EUA) price curve (€/tonne CO2)
# Monthly / yearly benchmark series (EU ETS Phase 4 compliance benchmarks)
EUA_CARBON_MONTHLY_BENCHMARKS = {
    # 2021
    (2021, 1): 33.5, (2021, 2): 37.8, (2021, 3): 41.2, (2021, 4): 45.3,
    (2021, 5): 52.6, (2021, 6): 52.8, (2021, 7): 53.2, (2021, 8): 56.7,
    (2021, 9): 61.4, (2021, 10): 59.8, (2021, 11): 66.5, (2021, 12): 79.2,
    # 2022
    (2022, 1): 84.1, (2022, 2): 89.2, (2022, 3): 78.4, (2022, 4): 80.5,
    (2022, 5): 84.2, (2022, 6): 84.8, (2022, 7): 81.3, (2022, 8): 88.5,
    (2022, 9): 71.6, (2022, 10): 68.2, (2022, 11): 74.9, (2022, 12): 85.8,
    # 2023
    (2023, 1): 83.2, (2023, 2): 96.1, (2023, 3): 89.4, (2023, 4): 91.5,
    (2023, 5): 83.6, (2023, 6): 88.2, (2023, 7): 87.1, (2023, 8): 86.4,
    (2023, 9): 82.5, (2023, 10): 81.1, (2023, 11): 76.8, (2023, 12): 72.5,
    # 2024
    (2024, 1): 64.8, (2024, 2): 56.4, (2024, 3): 58.9, (2024, 4): 66.2,
    (2024, 5): 72.1, (2024, 6): 68.5, (2024, 7): 66.8, (2024, 8): 70.4,
    (2024, 9): 65.2, (2024, 10): 64.9, (2024, 11): 67.5, (2024, 12): 69.8,
    # 2025
    (2025, 1): 75.9, (2025, 2): 75.8, (2025, 3): 71.2, (2025, 4): 64.1,
    (2025, 5): 68.4, (2025, 6): 69.8, (2025, 7): 70.0, (2025, 8): 73.5,
    (2025, 9): 74.2, (2025, 10): 78.0, (2025, 11): 80.5, (2025, 12): 82.7,
    # 2026
    (2026, 1): 86.6, (2026, 2): 78.2, (2026, 3): 68.1, (2026, 4): 74.5,
    (2026, 5): 75.3, (2026, 6): 77.8, (2026, 7): 79.5, (2026, 8): 81.6,
    (2026, 9): 83.2, (2026, 10): 86.0, (2026, 11): 85.0, (2026, 12): 85.0,
}

def get_carbon_price(dt_series):
    """
    Returns a smoothly time-interpolated EU Carbon Allowance price (€/tonne CO2)
    for each timestamp using mid-month anchor points from EUA_CARBON_MONTHLY_BENCHMARKS.
    """
    dt_s = pd.to_datetime(dt_series)
    if len(dt_s) == 0:
        return np.array([], dtype=float)

    # Anchor each benchmark at the 15th of its month for smooth continuous transitions
    anchor_dates = []
    anchor_vals = []
    for (y, m), val in sorted(EUA_CARBON_MONTHLY_BENCHMARKS.items()):
        anchor_dates.append(pd.Timestamp(year=int(y), month=int(m), day=15))
        anchor_vals.append(float(val))

    anchor_series = pd.Series(anchor_vals, index=pd.DatetimeIndex(anchor_dates)).sort_index()
    anchor_series = anchor_series[~anchor_series.index.duplicated(keep='last')]

    # Normalize query timestamps to tz-naive for interpolation
    q_naive = dt_s.dt.tz_convert('Europe/Lisbon').dt.tz_localize(None) if getattr(dt_s.dt, 'tz', None) is not None else dt_s

    # Combine anchor points and query timestamps, linearly interpolate over time, clamp at edges
    combined_idx = anchor_series.index.union(pd.DatetimeIndex(q_naive)).sort_values()
    interp_series = (
        anchor_series.reindex(combined_idx)
        .interpolate(method='time', limit_area='inside')
        .ffill()
        .bfill()
        .fillna(80.0)
    )
    mapped = interp_series.reindex(pd.DatetimeIndex(q_naive)).to_numpy(dtype=float)
    return np.round(mapped, 2)

# Historical Iberian Solar Fleet Capacity (GW DC + AC utility & distributed)
# Benchmark values for Portugal + Spain:
# 2021: ~18.5 GW -> Index = 1.00 (baseline)
# 2022: ~23.5 GW -> Index = 1.27
# 2023: ~34.0 GW -> Index = 1.84
# 2024: ~44.0 GW -> Index = 2.38
# 2025: ~53.0 GW -> Index = 2.86
# 2026: ~58.0 GW -> Index = 3.14
IBERIAN_SOLAR_FLEET_INDEX = {
    2021: 1.00,
    2022: 1.27,
    2023: 1.84,
    2024: 2.38,
    2025: 2.86,
    2026: 3.14,
    2027: 3.40
}

def get_solar_fleet_scale(dt_series):
    """
    Returns a smoothly time-interpolated Iberian solar capacity multiplier for each
    timestamp, anchored at mid-year (July 1) to reflect gradual capacity additions.
    """
    dt_s = pd.to_datetime(dt_series)
    if len(dt_s) == 0:
        return np.array([], dtype=float)

    anchor_dates = [pd.Timestamp(year=int(y), month=7, day=1) for y in sorted(IBERIAN_SOLAR_FLEET_INDEX.keys())]
    anchor_vals = [float(IBERIAN_SOLAR_FLEET_INDEX[y]) for y in sorted(IBERIAN_SOLAR_FLEET_INDEX.keys())]

    anchor_series = pd.Series(anchor_vals, index=pd.DatetimeIndex(anchor_dates)).sort_index()
    anchor_series = anchor_series[~anchor_series.index.duplicated(keep='last')]

    q_naive = dt_s.dt.tz_convert('Europe/Lisbon').dt.tz_localize(None) if getattr(dt_s.dt, 'tz', None) is not None else dt_s

    combined_idx = anchor_series.index.union(pd.DatetimeIndex(q_naive)).sort_values()
    interp_series = (
        anchor_series.reindex(combined_idx)
        .interpolate(method='time', limit_area='inside')
        .ffill()
        .bfill()
        .fillna(3.14)
    )
    mapped = interp_series.reindex(pd.DatetimeIndex(q_naive)).to_numpy(dtype=float)
    return np.round(mapped, 4)

# Model feature set (including autoregressive lags, multi-regional solar, multi-regional wind, calendar, seasonal interactions, power demand, and MIBGAS gas indicators)
MODEL_FEATURES = [
    'lag_24', 'lag_48', 'lag_72', 'lag_168',
    'diff_24_48', 'diff_24_168',
    'rolling_mean_24', 'rolling_std_24', 'rolling_min_24', 'rolling_max_24',
    'rolling_mean_168',
    'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
    'solar_iberia_aggregate', 'solar_fleet_suppression', 'solar_east_west_gradient',
    'wind_power_pt_north', 'wind_power_galicia', 'wind_power_aggregate', 'renewable_total_suppression',
    'estimated_demand_gw', 'residual_demand_gw', 'zero_price_risk_flag', 'evening_ramp_stress',
    'solar_x_summer', 'solar_x_spring', 'wind_x_autumn', 'wind_x_winter',
    'solar_duck_depth', 'summer_midday_suppression',
    'hdd', 'cdd', 'temp_ambient',
    'gas_price', 'carbon_price', 'gas_marginal_cost', 'spark_spread_lag24',
    'hour', 'dayofweek', 'is_weekend', 'month',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos'
]

def get_season(dt):
    """Returns the season name ('winter', 'spring', 'summer', 'autumn') for a given datetime."""
    month = dt.month
    if month in [12, 1, 2]:
        return 'winter'
    elif month in [3, 4, 5]:
        return 'spring'
    elif month in [6, 7, 8]:
        return 'summer'
    return 'autumn'

def add_seasonal_features(df, date_col='ds'):
    """Adds boolean indicator columns for the four seasons to a dataframe."""
    d = df.copy()
    months = pd.to_datetime(d[date_col]).dt.month
    d['is_winter'] = months.isin([12, 1, 2])
    d['is_spring'] = months.isin([3, 4, 5])
    d['is_summer'] = months.isin([6, 7, 8])
    d['is_autumn'] = months.isin([9, 10, 11])
    return d

def compute_dc_pv_generation(gti_w_m2, temp_ambient, plant_capacity_kwp=1000.0, dc_loss_factor=0.93, temp_coeff=0.0035):
    """
    Computes hourly DC yield profile for a single-axis tracking PV system.
    Direct implementation matching get_PVdata.py (1 MWp nominal capacity at STC).
    """
    gti = np.asarray(gti_w_m2, dtype=float)
    temp = np.asarray(temp_ambient, dtype=float)
    if not np.isfinite(gti).all() or not np.isfinite(temp).all():
        raise ValueError("Solar generation requires finite irradiance and temperature values.")

    gti_kw_m2 = np.maximum(0.0, gti / 1000.0)
    temp_cell = temp + (gti_kw_m2 * 28.0)

    thermal_loss = np.where(temp_cell > 25.0, 1.0 - (temp_coeff * (temp_cell - 25.0)), 1.0)
    thermal_loss = np.clip(thermal_loss, 0.5, 1.0)

    hourly_dc_kwh = plant_capacity_kwp * gti_kw_m2 * dc_loss_factor * thermal_loss
    return np.round(hourly_dc_kwh, 2)

def compute_wind_turbine_power(wind_speed_100m):
    """
    Computes normalized wind turbine electrical capacity factor [0.0, 1.0]
    based on a standard IEC Class II/III utility-scale power curve (100m hub-height):
    - Cut-in wind speed: 3.0 m/s (below this: 0.0)
    - Rated wind speed: 12.0 m/s (reaches 100% capacity)
    - Cut-out wind speed: 25.0 m/s (feathered/shutdown for storm protection)
    - Cubic ramp between cut-in and rated: P ~ ((v - 3) / 9)^3
    """
    v = np.asarray(wind_speed_100m, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Wind generation requires finite wind-speed values.")
    power = np.zeros_like(v)

    # Ramping region [3.0, 12.0)
    ramp_mask = (v >= 3.0) & (v < 12.0)
    power[ramp_mask] = ((v[ramp_mask] - 3.0) / 9.0) ** 3

    # Rated power region [12.0, 25.0]
    rated_mask = (v >= 12.0) & (v <= 25.0)
    power[rated_mask] = 1.0

    # High wind storm cut-out > 25.0 m/s remains 0.0
    return np.round(np.clip(power, 0.0, 1.0), 4)

def fill_weather_gaps(df, columns, context="weather data"):
    """Fill short missing runs from adjacent valid observations; reject all-missing inputs."""
    d = df.copy()
    absent = [column for column in columns if column not in d.columns]
    if absent:
        raise ValueError(f"{context} is missing required columns: {', '.join(absent)}")

    for column in columns:
        values = pd.to_numeric(d[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.isna().any():
            missing_count = int(values.isna().sum())
            missing_runs = values.isna().groupby(
                values.isna().ne(values.isna().shift()).cumsum()
            ).sum()
            longest_gap = int(missing_runs.max())
            if longest_gap > 3:
                raise ValueError(
                    f"{context} feature '{column}' has a gap of {longest_gap} consecutive "
                    "missing values; the maximum adjacent-value fill is 3."
                )
            print(f"[!] {context} feature '{column}' is missing {missing_count} of "
                  f"{len(values)} values; filling from adjacent valid observations.")
            values = values.ffill().bfill()
        if values.isna().any():
            raise ValueError(
                f"{context} feature '{column}' has no valid values to fill "
                f"{int(values.isna().sum())} missing observations."
            )
        d[column] = values
    return d

def compute_weather_features(df_weather):
    """
    Computes meteorological derivative features for market price modeling:
    - solar_pv_kwh: Solar PV yield (1 MWp tracker proxy)
    - solar_fleet_suppression: Scaled by Iberian solar fleet growth (2021-2026)
    - wind_power_pt_north: Aerodynamic turbine yield in Northern Portugal
    - wind_power_galicia: Aerodynamic turbine yield in Galicia
    - wind_power_aggregate: Combined Iberian regional wind generation proxy
    - renewable_total_suppression: Joint solar + wind supply merit order displacement
    - hdd: Heating Degree Days (thermostatic winter heating demand)
    - cdd: Cooling Degree Days (thermostatic summer cooling demand)
    """
    d = df_weather.copy()
    if 'ds' not in d.columns and 'date' in d.columns:
        d = d.rename(columns={'date': 'ds'})
    if 'ds' not in d.columns:
        raise ValueError("Weather data must include a 'ds' timestamp column.")
    d['ds'] = pd.to_datetime(d['ds'])
    weather_inputs = [
        'gti_w_m2', 'temp_ambient', 'global_tilted_irradiance', 'temperature_2m',
        'gti_extremadura', 'temp_extremadura', 'gti_andalucia', 'temp_andalucia',
        'gti_castilla', 'temp_castilla', 'wind_speed_100m',
        'wind_speed_100m_pt_north', 'wind_speed_100m_galicia',
        'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla',
        'wind_power_pt_north', 'wind_power_galicia', 'hdd', 'cdd',
    ]
    present_weather_inputs = [column for column in weather_inputs if column in d.columns]
    if present_weather_inputs:
        d = fill_weather_gaps(d, present_weather_inputs, "Weather input")

    # 1. Multi-Regional Solar PV Generation Proxies
    # Évora (Alentejo)
    if 'gti_w_m2' in d.columns and 'temp_ambient' in d.columns:
        d['solar_pv_kwh'] = compute_dc_pv_generation(d['gti_w_m2'], d['temp_ambient'])
    elif 'global_tilted_irradiance' in d.columns and 'temperature_2m' in d.columns:
        d['solar_pv_kwh'] = compute_dc_pv_generation(d['global_tilted_irradiance'], d['temperature_2m'])
    elif 'solar_pv_kwh' in d.columns:
        d['solar_pv_kwh'] = pd.to_numeric(d['solar_pv_kwh'], errors='coerce')
    else:
        raise ValueError(
            "Cannot derive solar_pv_kwh: weather data needs irradiance and temperature "
            "or a precomputed solar_pv_kwh series."
        )

    # Extremadura (8.5 GW hub)
    if 'gti_extremadura' in d.columns and 'temp_extremadura' in d.columns:
        d['solar_extremadura'] = compute_dc_pv_generation(d['gti_extremadura'], d['temp_extremadura'])
    elif 'solar_extremadura' not in d.columns:
        d['solar_extremadura'] = d['solar_pv_kwh']

    # Andalucía (10.7 GW hub)
    if 'gti_andalucia' in d.columns and 'temp_andalucia' in d.columns:
        d['solar_andalucia'] = compute_dc_pv_generation(d['gti_andalucia'], d['temp_andalucia'])
    elif 'solar_andalucia' not in d.columns:
        d['solar_andalucia'] = d['solar_pv_kwh']

    # Castilla-La Mancha (8.6 GW hub)
    if 'gti_castilla' in d.columns and 'temp_castilla' in d.columns:
        d['solar_castilla'] = compute_dc_pv_generation(d['gti_castilla'], d['temp_castilla'])
    elif 'solar_castilla' not in d.columns:
        d['solar_castilla'] = d['solar_pv_kwh']

    # Iberian Weighted Composite Solar Yield (reflecting actual GW regional capacities):
    # 15% Alentejo/PT, 30% Extremadura, 35% Andalucía, 20% Castilla-La Mancha
    d['solar_iberia_aggregate'] = np.round(
        0.15 * d['solar_pv_kwh'] +
        0.30 * d['solar_extremadura'] +
        0.35 * d['solar_andalucia'] +
        0.20 * d['solar_castilla'],
        2
    )

    # Dynamic solar fleet suppression proxy (accounting for 3.1x solar capacity growth from 2021 to 2026)
    d['solar_fleet_suppression'] = np.round(d['solar_iberia_aggregate'] * get_solar_fleet_scale(d['ds']), 2)

    # Cross-Iberian Solar Gradient (captures cloud front movement East vs West)
    d['solar_east_west_gradient'] = np.round(d['solar_castilla'] - d['solar_pv_kwh'], 2)

    # 2. Multi-Regional Wind Generation Proxies
    # Northern Portugal
    if 'wind_speed_100m_pt_north' in d.columns:
        d['wind_power_pt_north'] = compute_wind_turbine_power(d['wind_speed_100m_pt_north'])
    elif 'wind_power_pt_north' not in d.columns:
        if 'wind_speed_100m' in d.columns:
            d['wind_power_pt_north'] = compute_wind_turbine_power(d['wind_speed_100m'])
        else:
            raise ValueError("Cannot derive Portugal wind generation: no wind-speed data is available.")

    # Galicia
    if 'wind_speed_100m_galicia' in d.columns:
        d['wind_power_galicia'] = compute_wind_turbine_power(d['wind_speed_100m_galicia'])
    elif 'wind_power_galicia' not in d.columns:
        if 'wind_speed_100m' in d.columns:
            d['wind_power_galicia'] = compute_wind_turbine_power(d['wind_speed_100m'])
        else:
            raise ValueError("Cannot derive Galicia wind generation: no wind-speed data is available.")

    # Combined Regional Wind Generation Index (55% North PT, 45% Galicia)
    d['wind_power_aggregate'] = np.round(0.55 * d['wind_power_pt_north'] + 0.45 * d['wind_power_galicia'], 4)
    # Legacy fallback column
    d['wind_power_proxy'] = d['wind_power_aggregate']

    # Joint Renewable Supply Merit-Order Displacement (Solar fleet + Wind fleet proxy)
    # 1.0 unit of normalized aggregate wind represents ~600 kWh equivalent displacement
    d['renewable_total_suppression'] = np.round(d['solar_fleet_suppression'] + (600.0 * d['wind_power_aggregate']), 2)

    # 3. Thermostatic Temperature Demand (HDD / CDD)
    temp_col = 'temp_ambient' if 'temp_ambient' in d.columns else ('temperature_2m' if 'temperature_2m' in d.columns else None)
    if temp_col:
        d['hdd'] = np.maximum(0.0, 18.0 - d[temp_col])
        d['cdd'] = np.maximum(0.0, d[temp_col] - 22.0)
    elif not {'hdd', 'cdd'}.issubset(d.columns):
        raise ValueError("Cannot derive hdd/cdd: weather data has no temperature values.")

    return fill_weather_gaps(
        d,
        [
            'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia',
            'solar_castilla', 'wind_power_pt_north', 'wind_power_galicia',
            'wind_power_aggregate', 'hdd', 'cdd',
        ],
        "Derived weather data",
    )

def load_mibgas_data(pattern='MIBGAS_Data_*.csv', base_dir='.'):
    """
    Loads, cleans, and consolidates all MIBGAS CSV files in base_dir.
    Filters for product GDAES_D+1 (Gas Day-Ahead Spain PVB).
    Returns a continuous daily DataFrame with ['date', 'gas_price', 'carbon_price', 'gas_marginal_cost'].
    """
    search_path = os.path.join(base_dir, pattern)
    files = sorted(glob.glob(search_path))
    if not files:
        print("[!] Warning: No MIBGAS CSV files found matching", search_path)
        return pd.DataFrame(columns=['date', 'gas_price', 'carbon_price', 'gas_marginal_cost'])

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, sep=';', skiprows=1)
            df.columns = [c.strip().replace('"', '') for c in df.columns]
            if 'Product' not in df.columns:
                continue
            gda = df[df['Product'] == 'GDAES_D+1'].copy()
            gda['delivery_date'] = pd.to_datetime(gda['First Day Delivery'], format='%d/%m/%Y', errors='coerce')
            price_cols = [c for c in gda.columns if 'Daily Price' in c]
            if not price_cols:
                continue
            gda['gas_price'] = pd.to_numeric(gda[price_cols[0]].astype(str).str.replace(',', '.'), errors='coerce')
            valid = gda.dropna(subset=['delivery_date', 'gas_price'])
            dfs.append(valid[['delivery_date', 'gas_price']])
        except Exception as e:
            print(f"[!] Warning reading MIBGAS file {f}: {e}")

    if not dfs:
        return pd.DataFrame(columns=['date', 'gas_price', 'carbon_price', 'gas_marginal_cost'])

    all_gas = pd.concat(dfs).sort_values('delivery_date').drop_duplicates('delivery_date').reset_index(drop=True)

    # Reindex to full daily range to forward-fill weekends / minor missing dates
    full_idx = pd.date_range(all_gas['delivery_date'].min(), all_gas['delivery_date'].max(), freq='D')
    all_gas = all_gas.set_index('delivery_date').reindex(full_idx)
    all_gas['gas_price'] = all_gas['gas_price'].ffill().bfill()
    all_gas = all_gas.reset_index().rename(columns={'index': 'date'})

    # Carbon Allowance (EUA) price (€/t CO2)
    all_gas['carbon_price'] = get_carbon_price(all_gas['date'])

    # Combined Cycle Gas Turbine (CCGT) Short Run Marginal Cost (€/MWh_elec):
    # SRMC = (Gas_price / 0.55 efficiency) + (0.38 tCO2/MWh * Carbon_price) + 3.0 €/MWh VOM
    all_gas['gas_marginal_cost'] = np.round(
        (all_gas['gas_price'] / 0.55) + (0.38 * all_gas['carbon_price']) + 3.0,
        2
    )
    return all_gas

def get_gas_price_for_horizon(start_dt, end_dt, base_dir='.'):
    """
    Returns an hourly gas price, carbon price, and marginal cost series matching [start_dt, end_dt].
    Carries the latest known MIBGAS observation forward when target dates exceed the local data.
    """
    gas_daily = load_mibgas_data(base_dir=base_dir)
    target_dates = pd.date_range(start=start_dt, end=end_dt, freq='h')
    df_hourly = pd.DataFrame({'ds': target_dates})
    df_hourly['date'] = df_hourly['ds'].dt.floor('D')

    if not gas_daily.empty:
        gas_daily = gas_daily.copy()
        gas_daily['date'] = pd.to_datetime(gas_daily['date']).dt.floor('D')
        start_day = df_hourly['date'].min()
        end_day = df_hourly['date'].max()
        in_range = gas_daily[gas_daily['date'].between(start_day, end_day)]
        source = gas_daily[gas_daily['date'] <= end_day].sort_values('date')

        if source.empty:
            print("[!] No MIBGAS observations at or before the forecast horizon; "
                  "using fallback gas=50.00 €/MWh_th and carbon=80.00 €/tCO2.")
            merged = df_hourly.copy()
            merged['gas_price'] = 50.0
            merged['carbon_price'] = 80.0
            merged['gas_marginal_cost'] = (50.0 / 0.55) + (0.38 * 80.0) + 3.0
        else:
            latest_date = source['date'].max()
            if in_range.empty:
                age_days = (start_day - latest_date).days
                print(f"[!] No MIBGAS records in the requested horizon; carrying forward "
                      f"the {latest_date.date()} observation ({age_days} day(s) old at horizon start).")
            elif latest_date < end_day:
                print(f"[!] MIBGAS data ends at {latest_date.date()} within the requested horizon; "
                      "later hours will use its forward-filled value.")
            else:
                print(f"[+] MIBGAS data is available through {latest_date.date()} for the requested horizon.")

            merged = pd.merge_asof(
                df_hourly.sort_values('date'),
                source,
                on='date',
                direction='backward',
            )
            defaults = {
                'gas_price': 50.0,
                'carbon_price': 80.0,
                'gas_marginal_cost': (50.0 / 0.55) + (0.38 * 80.0) + 3.0,
            }
            for column, default in defaults.items():
                merged[column] = pd.to_numeric(merged[column], errors='coerce').ffill().fillna(default)
    else:
        print("[!] MIBGAS data is unavailable; using fallback gas=50.00 €/MWh_th "
              "and carbon=80.00 €/tCO2.")
        merged = df_hourly.copy()
        merged['gas_price'] = 50.0
        merged['carbon_price'] = 80.0
        merged['gas_marginal_cost'] = (50.0 / 0.55) + (0.38 * 80.0) + 3.0
    return merged[['ds', 'gas_price', 'carbon_price', 'gas_marginal_cost']]

def compute_iberian_demand_and_net_load(df):
    """
    Computes synthetic Iberian total power demand (GW) and residual/net load curve.

    1. Base diurnality: Standard Iberian double-peak profile (Red Eléctrica & REN benchmarks:
       working day baseline ~27-34 GW, weekend baseline ~20-25 GW).
    2. Thermostatic sensitivity: Heating demand driven by HDD, Cooling/AC driven by CDD.
    3. Net load (Residual demand): Demand minus total dispatched renewable capacity (GW).
    4. Zero-price cliff indicator: Flags when residual demand falls below the Iberian must-run
       nuclear and baseload run-of-river hydro floor (~7.5-8.5 GW).
    5. Evening ramp stress: Tracks the gradient of residual demand ramp (MW/h) when the sun sets.
    """
    d = df.copy()
    d = fill_weather_gaps(
        d,
        ['hdd', 'cdd', 'solar_iberia_aggregate', 'wind_power_aggregate'],
        "Demand and renewable features",
    )
    if 'ds' in d.columns:
        dt_s = pd.to_datetime(d['ds'])
        hours = d['hour'].to_numpy(dtype=int) if 'hour' in d.columns else dt_s.dt.hour.to_numpy(dtype=int)
        dayofweek = d['dayofweek'].to_numpy(dtype=int) if 'dayofweek' in d.columns else dt_s.dt.dayofweek.to_numpy(dtype=int)
    else:
        hours = d['hour'].to_numpy(dtype=int)
        dayofweek = d['dayofweek'].to_numpy(dtype=int)

    is_weekend = (dayofweek >= 5).astype(float)

    # 24-hour normalized shape for Iberian weekdays [0.0 - 1.0]
    # Peak 1: 11:00-13:00 (industrial/commercial), Peak 2: 20:00-22:00 (residential/cooking)
    weekday_shape = np.array([
        0.58, 0.52, 0.48, 0.47, 0.48, 0.53, 0.65, 0.80, 0.90, 0.95,
        0.98, 1.00, 0.99, 0.97, 0.93, 0.91, 0.90, 0.91, 0.93, 0.97,
        1.00, 0.98, 0.88, 0.72
    ])
    weekend_shape = np.array([
        0.54, 0.49, 0.46, 0.44, 0.44, 0.46, 0.50, 0.58, 0.68, 0.78,
        0.85, 0.88, 0.87, 0.84, 0.80, 0.78, 0.78, 0.80, 0.83, 0.88,
        0.92, 0.90, 0.80, 0.66
    ])

    # Base load level (GW): ~28 GW weekday base, ~23 GW weekend base
    base_level = np.where(is_weekend == 1, 23.0, 28.0)
    amplitude = np.where(is_weekend == 1, 6.0, 7.5)

    hourly_shape = np.where(
        is_weekend == 1,
        weekend_shape[hours],
        weekday_shape[hours]
    )

    # Thermostatic load adjustment:
    # Winter heating adds ~0.25 GW per degree below 18°C (HDD)
    # Summer AC adds ~0.35 GW per degree above 22°C (CDD)
    hdd_val = d['hdd'].values
    cdd_val = d['cdd'].values
    thermo_load = (0.25 * hdd_val) + (0.35 * cdd_val)

    estimated_demand_gw = np.round(base_level + (amplitude * (hourly_shape - 0.5) * 2) + thermo_load, 2)
    d['estimated_demand_gw'] = estimated_demand_gw

    # Renewable capacity proxy in GW:
    # A 1 MWp tracker yield (kWh/h) is ~0.001 GWp per kWh/h, scaled by baseline ~18.5 GW Iberian
    # solar fleet and current solar_fleet_scale (~1.0x in 2021 to ~3.14x in 2026) -> ~18.5 GW per 1000 kWh/h * scale.
    # Wind aggregate capacity factor [0.0 - 1.0] scales across ~34 GW Iberian wind fleet.
    if 'ds' not in d.columns:
        raise ValueError("Demand and renewable features require timestamps in 'ds'.")
    solar_scale = get_solar_fleet_scale(d['ds'])
    solar_yield_norm = d['solar_iberia_aggregate'].to_numpy(dtype=float) / 1000.0
    solar_gw = solar_yield_norm * 18.5 * solar_scale
    wind_gw = d['wind_power_aggregate'].to_numpy(dtype=float) * 34.0
    total_renewable_gw = np.round(solar_gw + wind_gw, 2)

    # Residual demand (Net load): System Demand - Non-dispatchable Renewables
    residual_demand_gw = np.round(estimated_demand_gw - total_renewable_gw, 2)
    d['residual_demand_gw'] = residual_demand_gw

    # Zero-price cliff risk: Must-run baseload (Nuclear ~7.1 GW + Run-of-River Hydro ~1.5 GW = ~8.6 GW floor)
    # When residual demand < 8.5 GW, CCGT & storage are completely driven out and bids hit 0.0 €/MWh
    d['zero_price_risk_flag'] = (residual_demand_gw <= 8.5).astype(float)

    # Evening ramp stress: Change in residual demand over the last 2 hours (captures the sudden evening surge)
    res_series = pd.Series(residual_demand_gw, index=d.index)
    ramp_stress = res_series.diff(2).bfill()
    if ramp_stress.isna().any():
        raise ValueError("At least three observations are required to calculate evening ramp stress.")
    d['evening_ramp_stress'] = np.round(ramp_stress, 2)

    return d

def engineer_autoregressive_features(df, freq='h'):
    """
    Constructs autoregressive price lags, rolling volatility statistics,
    spark spread ratios, and calendar features.
    """
    if freq not in ('h', '15min'):
        raise ValueError("freq must be 'h' or '15min'.")
    steps_per_hour = 4 if freq == '15min' else 1
    d = df.copy()
    d['ds'] = pd.to_datetime(d['ds'])
    d = d.sort_values('ds').reset_index(drop=True)

    # Autoregressive price lags
    for lag in [24, 48, 72, 168]:
        d[f'lag_{lag}'] = d['y'].shift(lag * steps_per_hour)

    # Price momentum
    d['diff_24_48'] = d['lag_24'] - d['lag_48']
    d['diff_24_168'] = d['lag_24'] - d['lag_168']

    # Rolling window statistics on past known prices (t-24 onwards)
    d['rolling_mean_24'] = d['lag_24'].rolling(24 * steps_per_hour, min_periods=1).mean()
    d['rolling_std_24'] = d['lag_24'].rolling(24 * steps_per_hour, min_periods=1).std(ddof=0)
    d['rolling_min_24'] = d['lag_24'].rolling(24 * steps_per_hour, min_periods=1).min()
    d['rolling_max_24'] = d['lag_24'].rolling(24 * steps_per_hour, min_periods=1).max()
    d['rolling_mean_168'] = d['lag_24'].rolling(168 * steps_per_hour, min_periods=1).mean()

    # Clean spark spread proxy (yesterday's electricity minus gas marginal cost)
    if 'gas_marginal_cost' in d.columns:
        d['spark_spread_lag24'] = d['lag_24'] - d['gas_marginal_cost']
    else:
        raise ValueError("Cannot derive spark_spread_lag24 without gas_marginal_cost.")

    # Calendar features
    d['hour'] = d['ds'].dt.hour
    d['dayofweek'] = d['ds'].dt.dayofweek
    d['is_weekend'] = (d['dayofweek'] >= 5).astype(int)
    d['month'] = d['ds'].dt.month

    # Cyclical trigonometric encodings (avoids boundary discontinuity at 23h -> 0h and Dec -> Jan)
    d['hour_sin'] = np.round(np.sin(2.0 * np.pi * d['hour'] / 24.0), 6)
    d['hour_cos'] = np.round(np.cos(2.0 * np.pi * d['hour'] / 24.0), 6)
    d['month_sin'] = np.round(np.sin(2.0 * np.pi * (d['month'] - 1) / 12.0), 6)
    d['month_cos'] = np.round(np.cos(2.0 * np.pi * (d['month'] - 1) / 12.0), 6)
    d['dayofweek_sin'] = np.round(np.sin(2.0 * np.pi * d['dayofweek'] / 7.0), 6)
    d['dayofweek_cos'] = np.round(np.cos(2.0 * np.pi * d['dayofweek'] / 7.0), 6)

    # Seasonal interaction terms (allows trees to apply distinct regimes per season)
    is_summer_val = d['month'].isin([6, 7, 8]).astype(float)
    is_spring_val = d['month'].isin([3, 4, 5]).astype(float)
    is_autumn_val = d['month'].isin([9, 10, 11]).astype(float)
    is_winter_val = d['month'].isin([12, 1, 2]).astype(float)

    if 'solar_fleet_suppression' not in d.columns:
        if 'solar_iberia_aggregate' not in d.columns:
            raise ValueError("Seasonal weather features require solar generation data.")
        d['solar_fleet_suppression'] = np.round(
            d['solar_iberia_aggregate'] * get_solar_fleet_scale(d['ds']), 2
        )
    if 'wind_power_aggregate' not in d.columns:
        wind_columns = ['wind_power_pt_north', 'wind_power_galicia']
        d = fill_weather_gaps(d, wind_columns, "Seasonal wind features")
        d['wind_power_aggregate'] = np.round(
            0.55 * d['wind_power_pt_north'] + 0.45 * d['wind_power_galicia'], 4
        )
    d = fill_weather_gaps(
        d, ['solar_fleet_suppression', 'wind_power_aggregate'],
        "Seasonal weather interactions",
    )
    solar_fleet = d['solar_fleet_suppression']
    wind_agg = d['wind_power_aggregate']

    d['solar_x_summer'] = np.round(solar_fleet * is_summer_val, 2)
    d['solar_x_spring'] = np.round(solar_fleet * is_spring_val, 2)
    d['wind_x_autumn'] = np.round(wind_agg * is_autumn_val, 4)
    d['wind_x_winter'] = np.round(wind_agg * is_winter_val, 4)

    # Midday duck-curve depth and zero-price suppression indicator
    is_midday = ((d['hour'] >= 11) & (d['hour'] <= 16)).astype(float)
    d['solar_duck_depth'] = np.round(solar_fleet * np.maximum(0.0, d['hour_sin']), 2)
    d['summer_midday_suppression'] = np.round(solar_fleet * is_summer_val * is_midday, 2)

    # Compute Iberian power demand curve, net load, and zero-price risk
    d = compute_iberian_demand_and_net_load(d)

    return d

def get_recent_omie_history(days=8, target_date=None):
    """
    Downloads the past `days` of OMIE market prices leading up to target_date.
    Preserves the source market interval so quarter-hour lags remain exact when available.
    """
    if target_date is None:
        target_date = datetime.now().date()

    dfs = []
    missing_days = []
    for i in range(days, 0, -1):
        d = target_date - timedelta(days=i)
        d_df, err = fetch_omie_day(d)
        if d_df is not None:
            if d_df.index.tz is not None:
                d_df.index = d_df.index.tz_localize(None)
            d_prices = d_df.rename(columns={'price (€/MWh)': 'y'}).rename_axis('ds').reset_index()
            dfs.append(d_prices[['ds', 'y']])
        else:
            missing_days.append(d)

    if dfs:
        combined = pd.concat(dfs).sort_values('ds').drop_duplicates('ds').reset_index(drop=True)
        if missing_days:
            missing = ', '.join(day.isoformat() for day in missing_days)
            print(f"[!] OMIE price history is incomplete; unavailable dates: {missing}. "
                  f"Using {len(combined)} records from {combined['ds'].min()} to {combined['ds'].max()}.")
        else:
            print(f"[+] OMIE price history: {len(combined)} records from "
                  f"{combined['ds'].min()} to {combined['ds'].max()}.")
        return combined
    requested_start = target_date - timedelta(days=days)
    if missing_days:
        missing = ', '.join(day.isoformat() for day in missing_days)
        print(f"[!] No OMIE price history was retrieved for {requested_start} to "
              f"{target_date - timedelta(days=1)}; unavailable dates: {missing}.")
    return pd.DataFrame(columns=['ds', 'y'])

def _download_historical_weather_range(start_date, end_date):
    """Downloads matching hourly weather observations for all six modeled locations."""
    cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": [
            EVORA_LAT, WIND_PT_NORTH_LAT, WIND_GALICIA_LAT,
            SOLAR_EXTREMADURA_LAT, SOLAR_ANDALUCIA_LAT, SOLAR_CASTILLA_LAT,
        ],
        "longitude": [
            EVORA_LON, WIND_PT_NORTH_LON, WIND_GALICIA_LON,
            SOLAR_EXTREMADURA_LON, SOLAR_ANDALUCIA_LON, SOLAR_CASTILLA_LON,
        ],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["temperature_2m", "global_tilted_irradiance", "wind_speed_100m"],
        "tilt": 0,
        "azimuth": "nan",
        "timezone": "Europe/Lisbon",
    }

    responses = openmeteo.weather_api(url, params=params)
    if len(responses) != 6:
        raise ValueError(f"Expected weather data for 6 locations, received {len(responses)}.")

    hourly = [response.Hourly() for response in responses]
    dates = pd.date_range(
        start=pd.to_datetime(hourly[0].Time(), unit="s"),
        end=pd.to_datetime(hourly[0].TimeEnd(), unit="s"),
        freq="1h",
        inclusive="left",
    )
    for location in hourly[1:]:
        location_dates = pd.date_range(
            start=pd.to_datetime(location.Time(), unit="s"),
            end=pd.to_datetime(location.TimeEnd(), unit="s"),
            freq="1h",
            inclusive="left",
        )
        if not location_dates.equals(dates):
            raise ValueError("Open-Meteo returned misaligned hourly weather ranges across locations.")

    values = lambda location, variable: location.Variables(variable).ValuesAsNumpy()
    evora = pd.DataFrame({
        "ds": dates,
        "temp_ambient": values(hourly[0], 0),
        "gti_w_m2": values(hourly[0], 1),
        "wind_speed_100m": values(hourly[0], 2),
    })
    solar = pd.DataFrame({
        "ds": dates,
        "temp_extremadura": values(hourly[3], 0),
        "gti_extremadura": values(hourly[3], 1),
        "temp_andalucia": values(hourly[4], 0),
        "gti_andalucia": values(hourly[4], 1),
        "temp_castilla": values(hourly[5], 0),
        "gti_castilla": values(hourly[5], 1),
    })
    wind = pd.DataFrame({
        "ds": dates,
        "wind_speed_100m_pt_north": values(hourly[1], 2),
        "wind_speed_100m_galicia": values(hourly[2], 2),
    })
    return evora, solar, wind


def get_historical_weather(start_date='2021-01-01', end_date=None,
                           cache_file=HISTORICAL_WEATHER_FILE,
                           wind_cache_file=HISTORICAL_WIND_FILE,
                           solar_cache_file=HISTORICAL_SOLAR_REGIONAL_FILE):
    """
    Loads and extends hourly historical weather caches through the requested date.
    """
    if end_date is None:
        end_date = (datetime.now().date() - timedelta(days=2)).strftime('%Y-%m-%d')

    requested_start = pd.Timestamp(start_date).normalize()
    requested_end = pd.Timestamp(end_date).normalize()
    if requested_end < requested_start:
        raise ValueError("Historical weather end_date must not precede start_date.")

    cache_paths = {
        "evora": cache_file,
        "solar": solar_cache_file,
        "wind": wind_cache_file,
    }
    caches = {}
    download_starts = []
    for name, path in cache_paths.items():
        if os.path.exists(path):
            cached = pd.read_csv(path)
            if 'ds' not in cached.columns:
                raise ValueError(f"Weather cache '{path}' is missing the 'ds' column.")
            cached['ds'] = pd.to_datetime(cached['ds'])
            cached = cached.sort_values('ds').drop_duplicates('ds', keep='last')
        else:
            cached = pd.DataFrame(columns=['ds'])
        caches[name] = cached

        if cached.empty:
            download_starts.append(requested_start)
        else:
            latest_day = cached['ds'].max().normalize()
            if latest_day < requested_end:
                download_starts.append(max(requested_start, latest_day + pd.Timedelta(days=1)))

    if download_starts:
        download_start = min(download_starts)
        print(f"[*] Extending historical weather caches from {download_start.date()} "
              f"through {requested_end.date()} using Open-Meteo Archive...")
        extensions = _download_historical_weather_range(
            download_start.strftime('%Y-%m-%d'),
            requested_end.strftime('%Y-%m-%d'),
        )
        for name, path, extension in zip(
            ('evora', 'solar', 'wind'),
            cache_paths.values(),
            extensions,
        ):
            combined = pd.concat([caches[name], extension], ignore_index=True)
            combined = combined.sort_values('ds').drop_duplicates('ds', keep='last').reset_index(drop=True)
            combined.to_csv(path, index=False)
            caches[name] = combined
            print(f"[+] Updated weather cache '{path}': {len(combined):,} hourly rows, "
                  f"through {combined['ds'].max()}.")

    for name, path in cache_paths.items():
        if caches[name].empty:
            raise ValueError(f"Weather cache '{path}' is empty after the archive update.")
        latest = caches[name]['ds'].max().normalize()
        if latest < requested_end:
            print(f"[!] Weather cache '{path}' only covers through {latest.date()}, "
                  f"before requested end date {requested_end.date()}.")

    df_raw = caches['evora']
    for name in ('solar', 'wind'):
        df_raw = pd.merge(df_raw, caches[name], on='ds', how='left')

    return compute_weather_features(df_raw)

def get_weather_forecast(past_days=1, forecast_days=2):
    """
    Retrieves operational weather forecast across Évora (solar/temp),
    key Iberian solar hubs (Extremadura, Andalucía, Castilla-La Mancha),
    and regional wind hubs (North PT & Galicia) from Open-Meteo Forecast API.
    Covers yesterday, today, and tomorrow in Europe/Lisbon local time.
    """
    cache_session = requests_cache.CachedSession('.cache', expire_after=1800)
    retry_session = retry(cache_session, retries=3, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://api.open-meteo.com/v1/forecast"
    # Query 6 locations simultaneously:
    # 0: Évora, 1: North PT, 2: Galicia, 3: Extremadura, 4: Andalucía, 5: Castilla-La Mancha
    params = {
        "latitude": [EVORA_LAT, WIND_PT_NORTH_LAT, WIND_GALICIA_LAT, SOLAR_EXTREMADURA_LAT, SOLAR_ANDALUCIA_LAT, SOLAR_CASTILLA_LAT],
        "longitude": [EVORA_LON, WIND_PT_NORTH_LON, WIND_GALICIA_LON, SOLAR_EXTREMADURA_LON, SOLAR_ANDALUCIA_LON, SOLAR_CASTILLA_LON],
        "hourly": ["temperature_2m", "global_tilted_irradiance", "wind_speed_100m"],
        "tilt": 0,
        "azimuth": "nan",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "Europe/Lisbon"
    }

    responses = openmeteo.weather_api(url, params=params)
    res_evora = responses[0]
    res_pt = responses[1]
    res_galicia = responses[2]
    res_extremadura = responses[3]
    res_andalucia = responses[4]
    res_castilla = responses[5]

    h_evora = res_evora.Hourly()
    h_pt = res_pt.Hourly()
    h_galicia = res_galicia.Hourly()
    h_ext = res_extremadura.Hourly()
    h_and = res_andalucia.Hourly()
    h_cas = res_castilla.Hourly()

    dates = pd.date_range(
        start=pd.to_datetime(h_evora.Time(), unit="s"),
        end=pd.to_datetime(h_evora.TimeEnd(), unit="s"),
        freq="1h",
        inclusive="left"
    )

    df_raw = pd.DataFrame({
        "ds": dates,
        "temp_ambient": h_evora.Variables(0).ValuesAsNumpy(),
        "gti_w_m2": h_evora.Variables(1).ValuesAsNumpy(),
        "wind_speed_100m": h_evora.Variables(2).ValuesAsNumpy(),
        "wind_speed_100m_pt_north": h_pt.Variables(2).ValuesAsNumpy(),
        "wind_speed_100m_galicia": h_galicia.Variables(2).ValuesAsNumpy(),
        "temp_extremadura": h_ext.Variables(0).ValuesAsNumpy(),
        "gti_extremadura": h_ext.Variables(1).ValuesAsNumpy(),
        "temp_andalucia": h_and.Variables(0).ValuesAsNumpy(),
        "gti_andalucia": h_and.Variables(1).ValuesAsNumpy(),
        "temp_castilla": h_cas.Variables(0).ValuesAsNumpy(),
        "gti_castilla": h_cas.Variables(1).ValuesAsNumpy(),
    })

    return compute_weather_features(df_raw)

def process_omie_raw(raw_df):
    """
    Processes the raw OMIE semicolon-delimited dataframe.
    Handles both hourly (24/25 intervals) and 15-minute (96/100 intervals) data.
    Prioritizes Portuguese marginal price (col 5), falling back to Spanish price (col 4).
    Converts timestamps from Spain (Europe/Madrid) to Portugal (Europe/Lisbon).
    """
    # Normalize whether raw_df was read with or without index_col=False
    if isinstance(raw_df.index, pd.MultiIndex):
        data = raw_df.reset_index()
    else:
        data = raw_df.copy()

    # Keep only valid numeric year rows (filters out footer lines like '*')
    years = pd.to_numeric(data.iloc[:, 0], errors='coerce')
    valid_mask = years.notna()
    data = data.loc[valid_mask].reset_index(drop=True)

    df = pd.DataFrame()
    df['year'] = pd.to_numeric(data.iloc[:, 0]).astype(int)
    df['month'] = pd.to_numeric(data.iloc[:, 1]).astype(int)
    df['day'] = pd.to_numeric(data.iloc[:, 2]).astype(int)

    interval_number = pd.to_numeric(data.iloc[:, 3]).astype(int)
    max_interval = interval_number.max()

    if max_interval > 25:
        df['hour'] = ((interval_number - 1) // 4).astype(int)
        df['minutes'] = ((interval_number - 1) % 4 * 15).astype(int)
    else:
        df['hour'] = (interval_number - 1).astype(int)
        df['minutes'] = 0

    pt_price = pd.to_numeric(data.iloc[:, 5].astype(str).str.replace(',', '.'), errors='coerce') if data.shape[1] > 5 else pd.Series(np.nan, index=data.index)
    es_price = pd.to_numeric(data.iloc[:, 4].astype(str).str.replace(',', '.'), errors='coerce') if data.shape[1] > 4 else pd.Series(np.nan, index=data.index)
    df['price (€/MWh)'] = pt_price.fillna(es_price)
    df = df.dropna(subset=['price (€/MWh)']).reset_index(drop=True)

    dt_naive = pd.to_datetime(df[['year', 'month', 'day', 'hour', 'minutes']])
    df = df[['price (€/MWh)']].copy()

    # Handle autumn DST fallback duplicate hours safely before tz_localize
    # First occurrence in Europe/Madrid is CEST (dst=True), second is CET (dst=False)
    is_dup = dt_naive.duplicated(keep=False)
    if is_dup.any():
        is_first = ~dt_naive.duplicated(keep='first')
        ambiguous_flags = np.where(is_dup, is_first, False)
        df.index = dt_naive.dt.tz_localize('Europe/Madrid', ambiguous=ambiguous_flags, nonexistent='shift_forward')
    else:
        df.index = dt_naive.dt.tz_localize('Europe/Madrid', ambiguous='NaT', nonexistent='shift_forward')

    df.index.name = 'datetime'
    df = df[df.index.notna()]
    df = df.tz_convert('Europe/Lisbon')

    return df

def fetch_omie_day(target_date):
    """
    Downloads and processes OMIE data for a specific date (datetime.date or 'YYYYMMDD').
    Tries marginalpdbcpt first, and falls back to marginalpdbc if 404.
    Returns (processed_df, None) on success or (None, error_message) on failure/404.
    """
    if isinstance(target_date, str):
        target_date_str = target_date
    elif isinstance(target_date, (datetime, date)):
        target_date_str = target_date.strftime('%Y%m%d')
    else:
        raise ValueError("target_date must be datetime, date or 'YYYYMMDD' string.")

    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    last_err = None

    for prefix, url_pattern in OMIE_CANDIDATE_PATTERNS:
        url = url_pattern.format(date=target_date_str)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as response:
                raw_df = pd.read_csv(response, delimiter=';', skiprows=1, header=None, index_col=False)
                if raw_df.empty or len(raw_df) < 2:
                    continue
                processed_df = process_omie_raw(raw_df)
                if processed_df.empty:
                    continue
                return processed_df, None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                last_err = f"HTTP 404: Data for {target_date_str} not published yet on OMIE."
            else:
                last_err = f"HTTP Error {e.code}: {e.reason}"
        except Exception as e:
            last_err = f"Network/Download Error: {str(e)}"

    return None, last_err

def load_all_historical_csvs(pattern='OMIED20*_dfPrices*.csv', base_dir='.', freq='h'):
    """
    Loads all historical CSV files matching the pattern, harmonizes columns,
    and resamples to the requested frequency without fabricating quarter-hour prices
    from older hourly observations.
    Returns cleaned DataFrame with columns ['ds', 'y'].
    """
    search_path = os.path.join(base_dir, pattern)
    csv_files = sorted(glob.glob(search_path))
    if not csv_files:
        raise FileNotFoundError(f"No historical CSV files found matching {search_path}")

    df_list = []
    for f in csv_files:
        df_temp = pd.read_csv(f)
        df_list.append(df_temp)

    df_all = pd.concat(df_list, ignore_index=True)
    df_all = df_all.rename(columns={'datetime': 'ds', 'price (€/MWh)': 'y'})
    df_all['ds'] = pd.to_datetime(df_all['ds'])

    if hasattr(df_all['ds'].dt, 'tz') and df_all['ds'].dt.tz is not None:
        df_all['ds'] = df_all['ds'].dt.tz_convert('Europe/Lisbon').dt.tz_localize(None)

    df_all = df_all.sort_values('ds').drop_duplicates('ds')

    if freq == '15min':
        intervals_per_day = df_all.groupby(df_all['ds'].dt.normalize()).size()
        quarter_hour_days = intervals_per_day[intervals_per_day >= 80]
        if quarter_hour_days.empty:
            raise ValueError("No genuine quarter-hour OMIE history was found.")
        first_quarter_hour_day = quarter_hour_days.index.min()
        df_all = df_all[df_all['ds'] >= first_quarter_hour_day]
        print(f"[*] Using genuine 15-minute OMIE observations from {first_quarter_hour_day.date()}; "
              "older hourly-only observations are excluded.")
    elif freq != 'h':
        raise ValueError("freq must be 'h' or '15min'.")

    df_resampled = df_all.set_index('ds').resample(freq).mean().reset_index()
    # Causal fill repairs only short gaps; it never creates quarter-hour data from hourly history.
    df_resampled['y'] = df_resampled['y'].ffill(limit=3)

    return df_resampled

def finalize_market_features(df, freq='1h', has_target=True, fallback_price=None, lag_history=None):
    """
    Deterministic feature builder shared across training and day-ahead forecasting.
    Constructs lag/rolling statistics (when has_target=True, assuming lags were already
    populated onto df), calendar & cyclical features, renewable saturation/interaction
    features, and Iberian demand/net-load indicators.
    """
    d = df.copy()
    d['ds'] = pd.to_datetime(d['ds'])
    if getattr(d['ds'].dt, 'tz', None) is not None:
        d['ds'] = d['ds'].dt.tz_convert('Europe/Lisbon').dt.tz_localize(None)
    d = d.sort_values('ds').reset_index(drop=True)

    steps_per_day = 96 if freq == '15min' else 24

    if has_target and 'y' in d.columns:
        for lag_h in [24, 48, 72, 168]:
            step_shift = (lag_h * steps_per_day) // 24
            d[f'lag_{lag_h}'] = d['y'].shift(step_shift)

    if fallback_price is None:
        valid_y = d['y'].dropna() if 'y' in d.columns else pd.Series(dtype=float)
        base_fb = float(valid_y.mean()) if not valid_y.empty and float(valid_y.mean()) > 0 else 85.0
    else:
        base_fb = float(fallback_price)

    for lag_h in [24, 48, 72, 168]:
        col = f'lag_{lag_h}'
        if col not in d.columns:
            d[col] = base_fb
        else:
            d[col] = pd.to_numeric(d[col], errors='coerce').bfill().ffill().fillna(base_fb)

    d['diff_24_48'] = d['lag_24'] - d['lag_48']
    d['diff_24_168'] = d['lag_24'] - d['lag_168']

    current_lag = pd.to_numeric(d['lag_24'], errors='coerce').reset_index(drop=True)
    if lag_history is not None:
        prior_lag = pd.to_numeric(pd.Series(lag_history), errors='coerce').reset_index(drop=True)
        rolling_lag = pd.concat([prior_lag, current_lag], ignore_index=True)
        forecast_offset = len(prior_lag)
    else:
        rolling_lag = current_lag
        forecast_offset = 0

    def forecast_window(window, operation):
        rolling = getattr(rolling_lag.rolling(window, min_periods=1), operation)()
        return rolling.iloc[forecast_offset:].to_numpy()

    d['rolling_mean_24'] = forecast_window(steps_per_day, 'mean')
    d['rolling_std_24'] = forecast_window(steps_per_day, 'std')
    d['rolling_std_24'] = pd.Series(d['rolling_std_24']).to_numpy()
    d['rolling_min_24'] = forecast_window(steps_per_day, 'min')
    d['rolling_max_24'] = forecast_window(steps_per_day, 'max')
    d['rolling_mean_168'] = forecast_window(7 * steps_per_day, 'mean')

    if 'gas_marginal_cost' in d.columns:
        d['spark_spread_lag24'] = d['lag_24'] - d['gas_marginal_cost']
    else:
        raise ValueError("Cannot derive spark_spread_lag24 without gas_marginal_cost.")

    d = add_seasonal_features(d, date_col='ds')

    d['hour'] = d['ds'].dt.hour
    d['dayofweek'] = d['ds'].dt.dayofweek
    d['is_weekend'] = (d['dayofweek'] >= 5).astype(int)
    d['month'] = d['ds'].dt.month

    d['hour_sin'] = np.round(np.sin(2.0 * np.pi * d['hour'] / 24.0), 6)
    d['hour_cos'] = np.round(np.cos(2.0 * np.pi * d['hour'] / 24.0), 6)
    d['month_sin'] = np.round(np.sin(2.0 * np.pi * (d['month'] - 1) / 12.0), 6)
    d['month_cos'] = np.round(np.cos(2.0 * np.pi * (d['month'] - 1) / 12.0), 6)
    d['dayofweek_sin'] = np.round(np.sin(2.0 * np.pi * d['dayofweek'] / 7.0), 6)
    d['dayofweek_cos'] = np.round(np.cos(2.0 * np.pi * d['dayofweek'] / 7.0), 6)

    if 'solar_iberia_aggregate' not in d.columns:
        solar_columns = [
            'solar_pv_kwh', 'solar_extremadura', 'solar_andalucia', 'solar_castilla'
        ]
        d = fill_weather_gaps(d, solar_columns, "Solar aggregate")
        d['solar_iberia_aggregate'] = np.round(
            0.15 * d['solar_pv_kwh']
            + 0.30 * d['solar_extremadura']
            + 0.35 * d['solar_andalucia']
            + 0.20 * d['solar_castilla'],
            2,
        )
    if 'solar_fleet_suppression' not in d.columns or d['solar_fleet_suppression'].isna().any():
        d['solar_fleet_suppression'] = np.round(
            pd.to_numeric(d['solar_iberia_aggregate'], errors='coerce') * get_solar_fleet_scale(d['ds']),
            2
        )
    if 'wind_power_aggregate' not in d.columns:
        wind_columns = ['wind_power_pt_north', 'wind_power_galicia']
        d = fill_weather_gaps(d, wind_columns, "Wind aggregate")
        d['wind_power_aggregate'] = np.round(
            0.55 * d['wind_power_pt_north'] + 0.45 * d['wind_power_galicia'], 4
        )
    if 'renewable_total_suppression' not in d.columns or d['renewable_total_suppression'].isna().any():
        d = fill_weather_gaps(
            d, ['solar_fleet_suppression', 'wind_power_aggregate'],
            "Renewable suppression",
        )
        d['renewable_total_suppression'] = np.round(
            pd.to_numeric(d['solar_fleet_suppression'], errors='coerce')
            + (600.0 * pd.to_numeric(d['wind_power_aggregate'], errors='coerce')),
            2
        )

    is_summer_val = d['month'].isin([6, 7, 8]).astype(float)
    is_spring_val = d['month'].isin([3, 4, 5]).astype(float)
    is_autumn_val = d['month'].isin([9, 10, 11]).astype(float)
    is_winter_val = d['month'].isin([12, 1, 2]).astype(float)

    d = fill_weather_gaps(
        d, ['solar_fleet_suppression', 'wind_power_aggregate'],
        "Seasonal weather interactions",
    )
    solar_fleet = pd.to_numeric(d['solar_fleet_suppression'], errors='coerce')
    wind_agg = pd.to_numeric(d['wind_power_aggregate'], errors='coerce')

    d['solar_x_summer'] = np.round(solar_fleet * is_summer_val, 2)
    d['solar_x_spring'] = np.round(solar_fleet * is_spring_val, 2)
    d['wind_x_autumn'] = np.round(wind_agg * is_autumn_val, 4)
    d['wind_x_winter'] = np.round(wind_agg * is_winter_val, 4)

    is_midday = ((d['hour'] >= 11) & (d['hour'] <= 16)).astype(float)
    d['solar_duck_depth'] = np.round(solar_fleet * np.maximum(0.0, d['hour_sin']), 2)
    d['summer_midday_suppression'] = np.round(solar_fleet * is_summer_val * is_midday, 2)

    if 'compute_iberian_demand_and_net_load' in globals():
        d = compute_iberian_demand_and_net_load(d)

    return d
