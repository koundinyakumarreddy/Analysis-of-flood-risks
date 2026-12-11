from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------
# Aquaculture Flood Impact Analysis
# Probability + Markov Chain + Classical SVM + Quantum-Kernel SVM
# Quantum model is a 4-qubit statevector simulation (not quantum hardware).
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FWI_ZIP = DATA_DIR / "fwi-farm-data-india-main.zip"
RAIN_PARQUET = DATA_DIR / "india_rain_daily_2015_2025.parquet"
MASTER_CSV = DATA_DIR / "aquaculture_master_dataset.csv"
JAPAN_MASTER_CSV = DATA_DIR / "japan_master_1250.csv"
JAPAN_SOURCE_CSV = DATA_DIR / "japan_source_245.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

STATES = ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu"]
# Approximate bounding boxes are used only to select rainfall grid cells.
# They are not district boundaries or farm GPS coordinates.
STATE_BOUNDS = {
    "Andhra Pradesh": (12.5, 19.5, 76.5, 85.0),
    "Telangana": (15.5, 20.0, 77.0, 81.5),
    "Karnataka": (11.5, 18.5, 73.5, 78.8),
    "Kerala": (8.0, 13.0, 74.5, 77.5),
    "Tamil Nadu": (8.0, 13.7, 76.0, 80.5),
}
STATE_CENTROIDS = {
    "Andhra Pradesh": (16.5, 80.6),
    "Telangana": (17.8, 79.0),
    "Karnataka": (15.0, 76.0),
    "Kerala": (10.5, 76.2),
    "Tamil Nadu": (11.0, 78.5),
}
FWI_REGION_CENTROIDS = {
    "Eluru": (16.7, 81.1),
    "Nellore": (14.45, 79.99),
}


DISTRICTS_BY_STATE = {
    "Andhra Pradesh": ["Eluru", "Nellore"],
    "Telangana": ["Nalgonda", "Suryapet", "Khammam", "Bhadradri Kothagudem", "Mahabubabad", "Warangal", "Karimnagar", "Jagtial", "Mancherial", "Jayashankar Bhupalpally"],
    "Karnataka": ["Udupi", "Dakshina Kannada", "Uttara Kannada", "Shivamogga", "Hassan", "Chikkamagaluru", "Belagavi"],
    "Kerala": ["Alappuzha", "Ernakulam", "Kollam", "Kottayam", "Thrissur", "Kozhikode"],
    "Tamil Nadu": ["Nagapattinam", "Mayiladuthurai", "Thanjavur", "Cuddalore", "Ramanathapuram", "Thoothukudi", "Chengalpattu", "Tiruvallur"],
}

FEATURES = [
    "Rainfall_mm",
    "Water_Temperature_C",
    "Dissolved_Oxygen_mg_L",
    "pH",
]
TARGET = "Mortality_Risk_Level"
CLASS_ORDER = ["Low", "Moderate", "High", "Critical"]
MARKOV_STATES = ["Low", "Moderate", "High", "Critical"]

def mortality_risk_level(rate):
    """Four-level target based on mortality-rate percentage (proxy for real FWI rows)."""
    if pd.isna(rate):
        return np.nan
    if rate <= 0:
        return "Low"
    if rate <= 2:
        return "Moderate"
    if rate <= 5:
        return "High"
    return "Critical"


def safe_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_dates(series: pd.Series) -> pd.Series:
    # FWI dates are commonly recorded as MM/DD/YYYY.
    out = pd.to_datetime(series, format="%m/%d/%Y", errors="coerce")
    missing = out.isna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(series.loc[missing], errors="coerce", dayfirst=False)
    return out


@st.cache_data(show_spinner=False)
def load_fwi_files(zip_file_bytes: bytes):
    with zipfile.ZipFile(io.BytesIO(zip_file_bytes)) as archive:
        def read_csv_by_suffix(suffix: str) -> pd.DataFrame:
            matches = [n for n in archive.namelist() if n.endswith(suffix)]
            if not matches:
                raise FileNotFoundError(f"Could not find {suffix} inside the FWI ZIP.")
            with archive.open(matches[0]) as f:
                return pd.read_csv(f, low_memory=False)
        wq = read_csv_by_suffix("data/water_quality.csv")
        ponds = read_csv_by_suffix("data/enrolled_ponds.csv")
        stocking = read_csv_by_suffix("data/stocking_harvest.csv")
    return wq, ponds, stocking


def parse_grid_label(value):
    if pd.isna(value):
        return (np.nan, np.nan)
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*[_/, ]\s*(-?\d+(?:\.\d+)?)", str(value))
    if not match:
        return (np.nan, np.nan)
    return float(match.group(1)), float(match.group(2))


@st.cache_data(show_spinner=False)
def load_rainfall(parquet_path: str, file_mtime: float) -> pd.DataFrame:
    raw = pd.read_parquet(parquet_path)
    if raw.empty:
        raise ValueError("The rainfall Parquet file is empty.")

    lower = {str(c).strip().lower(): c for c in raw.columns}
    date_col = next((lower[k] for k in ["date", "day", "datetime", "time"] if k in lower), None)
    rain_col = next((lower[k] for k in ["rain_mm", "rainfall_mm", "rainfall", "precipitation", "value"] if k in lower), None)
    if date_col is None:
        raise ValueError(f"Cannot identify a date column. Found columns: {list(raw.columns)[:15]}")
    if rain_col is None:
        raise ValueError(f"Cannot identify a rainfall column. Found columns: {list(raw.columns)[:15]}")

    date_values = pd.to_datetime(raw[date_col], errors="coerce")
    lat_col = next((lower[k] for k in ["latitude", "lat"] if k in lower), None)
    lon_col = next((lower[k] for k in ["longitude", "lon", "long"] if k in lower), None)
    grid_col = next((lower[k] for k in ["grid_id", "grid", "cell", "gridpoint", "grid_point", "location", "coordinates", "coord"] if k in lower), None)

    if lat_col and lon_col:
        out = pd.DataFrame({
            "Date": date_values.dt.normalize(),
            "Latitude": safe_float(raw[lat_col]),
            "Longitude": safe_float(raw[lon_col]),
            "Rainfall_mm": safe_float(raw[rain_col]),
        })
    elif grid_col:
        coords = raw[grid_col].apply(parse_grid_label)
        out = pd.DataFrame({
            "Date": date_values.dt.normalize(),
            "Latitude": [x[0] for x in coords],
            "Longitude": [x[1] for x in coords],
            "Rainfall_mm": safe_float(raw[rain_col]),
        })
    else:
        # Some exports are wide: each coordinate pair is a rainfall column.
        coord_cols = []
        for col in raw.columns:
            if parse_grid_label(col)[0] == parse_grid_label(col)[0] and np.isfinite(parse_grid_label(col)[0]):
                coord_cols.append(col)
        if not coord_cols:
            raise ValueError(
                "Could not identify grid coordinates in the rainfall file. "
                f"Columns found: {list(raw.columns)[:20]}"
            )
        wide = raw[[date_col] + coord_cols].copy()
        wide[date_col] = date_values
        out = wide.melt(id_vars=[date_col], var_name="grid_label", value_name="Rainfall_mm")
        coords = out["grid_label"].apply(parse_grid_label)
        out["Latitude"] = [x[0] for x in coords]
        out["Longitude"] = [x[1] for x in coords]
        out["Date"] = pd.to_datetime(out[date_col], errors="coerce").dt.normalize()
        out["Rainfall_mm"] = safe_float(out["Rainfall_mm"])
        out = out[["Date", "Latitude", "Longitude", "Rainfall_mm"]]

    out = out.dropna(subset=["Date", "Latitude", "Longitude", "Rainfall_mm"])
    out = out[(out["Rainfall_mm"] >= 0) & (out["Rainfall_mm"] < 2000)]
    # Do not group the full national rainfall table here: pandas' groupby can create
    # very large temporary hash arrays on 16-GB laptops. Duplicate date/grid rows
    # are harmless for nearest_grid_rain(), which selects the first matching
    # observation for the nearest coordinate. Keep the parsed rows in their
    # original order to avoid a high-memory aggregation step.
    if out.empty:
        raise ValueError("No valid date / grid coordinate / rainfall records were parsed.")
    return out


def get_state_rain(rain: pd.DataFrame, state: str) -> pd.DataFrame:
    lat_min, lat_max, lon_min, lon_max = STATE_BOUNDS[state]
    subset = rain[
        rain["Latitude"].between(lat_min, lat_max)
        & rain["Longitude"].between(lon_min, lon_max)
    ].copy()
    if subset.empty:
        # Fall back to nearest available grid point to approximate state centroid.
        clat, clon = STATE_CENTROIDS[state]
        cells = rain[["Latitude", "Longitude"]].drop_duplicates().copy()
        cells["distance"] = (cells["Latitude"] - clat) ** 2 + (cells["Longitude"] - clon) ** 2
        nearest = cells.nsmallest(min(5, len(cells)), "distance")[["Latitude", "Longitude"]]
        subset = rain.merge(nearest, on=["Latitude", "Longitude"], how="inner")
    return subset


def nearest_grid_rain(rain_state: pd.DataFrame, lat: float, lon: float, date: pd.Timestamp):
    if rain_state.empty or pd.isna(date):
        return np.nan, np.nan, np.nan
    day = pd.Timestamp(date).normalize()
    day_data = rain_state[rain_state["Date"] == day]
    if day_data.empty:
        return np.nan, np.nan, np.nan
    cells = day_data[["Latitude", "Longitude"]].drop_duplicates().copy()
    cells["distance"] = (cells["Latitude"] - lat) ** 2 + (cells["Longitude"] - lon) ** 2
    nearest = cells.sort_values("distance").iloc[0]
    row = day_data[
        (day_data["Latitude"] == nearest["Latitude"])
        & (day_data["Longitude"] == nearest["Longitude"])
    ].iloc[0]
    return float(row["Rainfall_mm"]), float(row["Latitude"]), float(row["Longitude"])


def add_rainfall_severity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Rainfall_Percentile"] = np.nan
    df["Rainfall_Severity_Proxy"] = "Unavailable"
    for state in STATES:
        state_mask = df["State"] == state
        values = df.loc[state_mask, "Rainfall_mm"].dropna()
        if values.empty:
            continue
        p50, p75, p95 = values.quantile([0.50, 0.75, 0.95]).tolist()
        vals = df.loc[state_mask, "Rainfall_mm"]
        df.loc[state_mask, "Rainfall_Percentile"] = vals.rank(pct=True) * 100
        conditions = [
            vals.isna(),
            vals < p50,
            (vals >= p50) & (vals < p75),
            (vals >= p75) & (vals < p95),
            vals >= p95,
        ]
        choices = ["Unavailable", "Low", "Moderate", "High", "Extreme"]
        df.loc[state_mask, "Rainfall_Severity_Proxy"] = np.select(conditions, choices, default="Unavailable")
    return df


def generate_synthetic_rows(
    state: str,
    count: int,
    rain_state: pd.DataFrame,
    empirical: pd.DataFrame,
    rng: np.random.Generator,
    state_rain_percentiles: Optional[dict] = None,
) -> pd.DataFrame:
    if count <= 0:
        return pd.DataFrame()

    if rain_state.empty:
        raise ValueError(f"No rainfall grid records found for {state}.")

    sampled_rain = rain_state.sample(n=count, replace=len(rain_state) < count, random_state=int(rng.integers(0, 2**31-1))).reset_index(drop=True)
    dates = sampled_rain["Date"].to_numpy()
    rainfall = sampled_rain["Rainfall_mm"].to_numpy(dtype=float)

    # Bootstrap water-quality values from observed FWI measurements.
    valid_emp = empirical.dropna(subset=["Water_Temperature_C", "Dissolved_Oxygen_mg_L", "pH"])
    if len(valid_emp) >= 10:
        base = valid_emp.sample(n=count, replace=True, random_state=int(rng.integers(0, 2**31-1))).reset_index(drop=True)
        temp = base["Water_Temperature_C"].to_numpy(dtype=float)
        do = base["Dissolved_Oxygen_mg_L"].to_numpy(dtype=float)
        ph = base["pH"].to_numpy(dtype=float)
    else:
        temp = rng.normal(29.5, 2.0, count)
        do = rng.normal(5.0, 1.2, count)
        ph = rng.normal(7.6, 0.45, count)

    # Scenario perturbations: rainfall can slightly cool water and increase
    # turbidity/organic load risk; these are simulated relationships, not measured facts.
    rain_q = pd.Series(rainfall).rank(pct=True).to_numpy()
    rain_z = np.clip((rain_q - 0.5) * 2, -1, 1)
    temp = np.clip(temp - 0.45 * rain_z + rng.normal(0, 0.35, count), 20, 38)
    do = np.clip(do - 0.35 * rain_z + rng.normal(0, 0.25, count), 0.5, 12)
    ph = np.clip(ph + rng.normal(0, 0.12, count) - 0.04 * rain_z, 5.5, 10.0)

    low_do = (do < 4.0).astype(float)
    ph_stress = ((ph < 6.5) | (ph > 8.5)).astype(float)
    hot_water = (temp > 31.0).astype(float)
    heavy_rain = (rain_q >= 0.75).astype(float)

    # Transparent scenario-only probability rule. Not a fitted biological law.
    logit = -1.65 + 1.05 * low_do + 0.75 * ph_stress + 0.40 * hot_water + 0.65 * heavy_rain
    mortality_probability = 1 / (1 + np.exp(-logit))
    mortality_event = rng.binomial(1, mortality_probability, count)

    n_ponds = max(8, min(20, int(np.ceil(count / 20))))
    pond_ids = np.array([f"SYN-{state[:2].upper()}-{i+1:02d}" for i in range(n_ponds)])
    pond_assign = rng.choice(pond_ids, size=count, replace=True)

    # Synthetic fish-stock and fish-death figures are generated for the SAME
    # state/district/pond rows used by the Event / No Event experiment.
    # Mortality_Event is reused unchanged, so the classifier target is untouched.
    initial_stock = rng.integers(3000, 15001, size=count)
    synthetic_mortality_rate = np.where(
        mortality_event == 1,
        rng.uniform(0.2, 8.0, size=count),
        0.0
    )
    dead_fish = np.where(
        mortality_event == 1,
        np.maximum(1, np.rint(initial_stock * synthetic_mortality_rate / 100)).astype(int),
        0
    )
    synthetic_mortality_rate = dead_fish / initial_stock * 100.0
    district_choices = DISTRICTS_BY_STATE.get(state, [f"{state} district"])
    districts = rng.choice(district_choices, size=count, replace=True)

    out = pd.DataFrame({
        "State": state,
        "District": districts,
        "Pond_ID": pond_assign,
        "Date": pd.to_datetime(dates),
        "Rainfall_mm": rainfall,
        "Rainfall_Latitude": sampled_rain["Latitude"].to_numpy(dtype=float),
        "Rainfall_Longitude": sampled_rain["Longitude"].to_numpy(dtype=float),
        "Water_Temperature_C": temp,
        "Dissolved_Oxygen_mg_L": do,
        "pH": ph,
        "Dead_Fish_Count_Observed": dead_fish.astype(int),
        "Initial_Fish_Stock_Reference": initial_stock.astype(int),
        "Fish_Stock_Event_Date": pd.to_datetime(dates),
        "Fish_Stock_Event_Type": "Synthetic stocking scenario",
        "Days_Since_Fish_Stock_Event": 0,
        "Mortality_Rate_Proxy_Percent": synthetic_mortality_rate,
        "Mortality_Rate_Status": "SYNTHETIC scenario value; not observed farm data",
        "Mortality_Event": mortality_event.astype(int),
        "Mortality_Probability_Scenario": mortality_probability,
        "row_type": "FULL_SYNTHETIC_SCENARIO",
        "rainfall_source": "IMD-derived daily grid Parquet; sampled grid cell/date",
        "rainfall_spatial_resolution": "0.25-degree grid point; simulated location",
        "water_quality_source": "Synthetic bootstrap from FWI distribution + documented perturbation",
        "mortality_source": "Synthetic fish-count scenario; generated consistently with existing Mortality_Event label",
        "label_is_observed": False,
        "label_definition": "Scenario-generated binary event; synthetic fish counts are illustrative only",
    })
    return out



def add_observed_mortality_details(ap_real: pd.DataFrame, stocking: pd.DataFrame) -> pd.DataFrame:
    """
    Add observed dead-fish counts and a clearly labelled mortality-rate proxy.
    Event/No Event target and classifier features are deliberately untouched.
    Denominator is the latest preceding recorded pond population (within 30 days).
    """
    out = ap_real.copy()
    out["Initial_Fish_Stock_Reference"] = np.nan
    out["Fish_Stock_Event_Date"] = pd.NaT
    out["Fish_Stock_Event_Type"] = ""
    out["Days_Since_Fish_Stock_Event"] = np.nan
    out["Mortality_Rate_Proxy_Percent"] = np.nan
    out["Mortality_Rate_Status"] = "No reliable population denominator"

    s = stocking.copy()
    required = ["pond_id", "Event date", "Type"]
    if any(c not in s.columns for c in required):
        out["Mortality_Rate_Status"] = "Stocking data fields unavailable"
        return out

    s["Event_Date_Parsed"] = parse_dates(s["Event date"])
    s["Population_Count"] = np.nan
    # Full stocking: use the reported whole-pond fish stocking count.
    if "Fish stocking density (entire pond)" in s.columns:
        full_stock = s["Type"].astype(str).str.strip().eq("Stocking")
        s.loc[full_stock, "Population_Count"] = safe_float(
            s.loc[full_stock, "Fish stocking density (entire pond)"]
        )
    # Harvest events: use the reported number of fish left in the pond,
    # which is a post-harvest population count when explicitly recorded.
    if "Fish left in the pond (total, in individuals)" in s.columns:
        harvest = s["Type"].astype(str).str.strip().isin(["Harvest", "Partial harvest"])
        s.loc[harvest, "Population_Count"] = safe_float(
            s.loc[harvest, "Fish left in the pond (total, in individuals)"]
        )

    s["pond_id"] = s["pond_id"].astype(str)
    s = s.dropna(subset=["Event_Date_Parsed", "Population_Count"])
    s = s[s["Population_Count"] > 0].sort_values("Event_Date_Parsed")

    # Per pond, select latest preceding recorded population event within 30 days.
    lookup = {}
    for pond_id, group in s.groupby("pond_id"):
        lookup[pond_id] = group[["Event_Date_Parsed", "Type", "Population_Count"]].sort_values("Event_Date_Parsed")

    for idx, row in out.iterrows():
        pond_id = str(row.get("Pond_ID", ""))
        obs_date = pd.to_datetime(row.get("Date"), errors="coerce")
        events = lookup.get(pond_id)
        if events is None or pd.isna(obs_date):
            continue
        prior = events[events["Event_Date_Parsed"] <= obs_date]
        if prior.empty:
            continue
        event = prior.iloc[-1]
        days = (obs_date - event["Event_Date_Parsed"]).days
        if days < 0 or days > 30:
            continue
        stock_count = float(event["Population_Count"])
        dead_count = pd.to_numeric(row.get("Dead_Fish_Count_Observed"), errors="coerce")
        out.at[idx, "Initial_Fish_Stock_Reference"] = stock_count
        out.at[idx, "Fish_Stock_Event_Date"] = event["Event_Date_Parsed"]
        out.at[idx, "Fish_Stock_Event_Type"] = str(event["Type"])
        out.at[idx, "Days_Since_Fish_Stock_Event"] = days
        if pd.notna(dead_count) and 0 <= dead_count <= stock_count:
            out.at[idx, "Mortality_Rate_Proxy_Percent"] = dead_count / stock_count * 100.0
            out.at[idx, "Mortality_Rate_Status"] = (
                "Proxy: event date may not match previous-visit mortality interval"
            )
        elif pd.notna(dead_count) and dead_count > stock_count:
            out.at[idx, "Mortality_Rate_Status"] = "Excluded: dead-fish count exceeds reference stock"
    return out

def build_master_dataset(
    wq: pd.DataFrame,
    rain: pd.DataFrame,
    records_per_state: int = 250,
    seed: int = 42,
    stocking: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q = wq.copy()

    required = ["pond_id", "region", "Date of data collection", "DO (mg/L)", "pH", "Temp (in °C)", "Dead fish"]
    missing = [c for c in required if c not in q.columns]
    if missing:
        raise ValueError(f"FWI water_quality.csv is missing required columns: {missing}")

    q["Date"] = parse_dates(q["Date of data collection"])
    for col in ["DO (mg/L)", "pH", "Temp (in °C)", "Dead fish"]:
        q[col] = safe_float(q[col])

    # Explicitly exclude the FWI-retracted Nellore period even if it appears in an altered copy.
    retracted = (q["region"].astype(str).str.lower().str.contains("nellore")) & (q["Date"] >= pd.Timestamp("2024-11-01"))
    q = q.loc[~retracted].copy()

    q = q.dropna(subset=["Date", "DO (mg/L)", "pH", "Temp (in °C)"])
    q = q[
        q["DO (mg/L)"].between(0, 20)
        & q["pH"].between(0, 14)
        & q["Temp (in °C)"].between(0, 45)
    ].copy()

    empirical = pd.DataFrame({
        "Water_Temperature_C": q["Temp (in °C)"],
        "Dissolved_Oxygen_mg_L": q["DO (mg/L)"],
        "pH": q["pH"],
    }).dropna()

    # Use only FWI records whose observed dead-fish count is present to form
    # the real supervised target; the count is NOT converted to a mortality rate.
    q_real = q.dropna(subset=["Dead fish"]).copy()
    q_real = q_real[q_real["Date"].dt.year.between(2015, 2025)]
    ap_real = q_real.copy()
    ap_real["State"] = "Andhra Pradesh"
    ap_real["District"] = ap_real["region"].map({
        "Eluru": "Eluru (FWI region)",
        "Nellore": "Nellore (FWI region)",
    }).fillna("District not published")
    ap_real["Pond_ID"] = ap_real["pond_id"].astype(str)
    ap_real["Rainfall_Latitude"] = np.nan
    ap_real["Rainfall_Longitude"] = np.nan
    ap_real["Water_Temperature_C"] = ap_real["Temp (in °C)"]
    ap_real["Dissolved_Oxygen_mg_L"] = ap_real["DO (mg/L)"]
    ap_real["Dead_Fish_Count_Observed"] = ap_real["Dead fish"]
    ap_real["Mortality_Event"] = (ap_real["Dead fish"] > 0).astype(int)
    ap_real["Mortality_Probability_Scenario"] = np.nan
    ap_real["row_type"] = "REAL_FARM_OBSERVATION"
    ap_real["water_quality_source"] = "FWI Farm Data — India; water_quality.csv"
    ap_real["mortality_source"] = "FWI observed dead-fish count since previous visit"
    ap_real["label_is_observed"] = True
    ap_real["label_definition"] = "1 if reported dead-fish count > 0; otherwise 0 (not a mortality rate)"
    ap_real["rainfall_source"] = "IMD-derived daily grid; nearest regional representative grid point on same date"
    ap_real["rainfall_spatial_resolution"] = "0.25-degree grid near region centroid; pond GPS not public"
    ap_real["Rainfall_mm"] = np.nan

    # Match each real FWI record to the nearest grid point to its region centroid,
    # on the same date only. No cross-date substitution.
    ap_rain = get_state_rain(rain, "Andhra Pradesh")
    matched_rain, matched_lat, matched_lon = [], [], []
    for row in ap_real[["region", "Date"]].itertuples(index=False):
        centroid = FWI_REGION_CENTROIDS.get(str(row.region), STATE_CENTROIDS["Andhra Pradesh"])
        r, la, lo = nearest_grid_rain(ap_rain, centroid[0], centroid[1], row.Date)
        matched_rain.append(r); matched_lat.append(la); matched_lon.append(lo)
    ap_real["Rainfall_mm"] = matched_rain
    ap_real["Rainfall_Latitude"] = matched_lat
    ap_real["Rainfall_Longitude"] = matched_lon
    ap_real = ap_real.rename(columns={"pH": "pH"})
    ap_real["Date"] = pd.to_datetime(ap_real["Date"]).dt.normalize()
    # Extra mortality information only; does NOT alter Mortality_Event or FEATURES.
    if stocking is not None:
        ap_real = add_observed_mortality_details(ap_real, stocking)
    else:
        ap_real["Initial_Fish_Stock_Reference"] = np.nan
        ap_real["Fish_Stock_Event_Date"] = pd.NaT
        ap_real["Fish_Stock_Event_Type"] = ""
        ap_real["Days_Since_Fish_Stock_Event"] = np.nan
        ap_real["Mortality_Rate_Proxy_Percent"] = np.nan
        ap_real["Mortality_Rate_Status"] = "Stocking data unavailable"

    # Select a reproducible sample spread across the date range to reach the target.
    ap_real = ap_real.sort_values("Date").reset_index(drop=True)
    if len(ap_real) > records_per_state:
        take = np.linspace(0, len(ap_real) - 1, records_per_state).round().astype(int)
        ap_real = ap_real.iloc[take].copy()

    parts = [ap_real]
    for state in STATES:
        if state == "Andhra Pradesh":
            need = max(0, records_per_state - len(ap_real))
        else:
            need = records_per_state
        if need:
            state_rain = get_state_rain(rain, state)
            parts.append(generate_synthetic_rows(state, need, state_rain, empirical, rng))

    df = pd.concat(parts, ignore_index=True, sort=False)
    # Normalize field types and keep one row per selected record.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Rainfall_mm"] = safe_float(df["Rainfall_mm"])
    df["Water_Temperature_C"] = safe_float(df["Water_Temperature_C"])
    df["Dissolved_Oxygen_mg_L"] = safe_float(df["Dissolved_Oxygen_mg_L"])
    df["pH"] = safe_float(df["pH"])
    df["Mortality_Event"] = pd.to_numeric(df["Mortality_Event"], errors="coerce")
    df = add_rainfall_severity(df)
    # Four Markov water-stress states. These are transparent rule-based categories.
    df["Environmental_Stress_State"] = np.select(
        [
            (df["Dissolved_Oxygen_mg_L"] < 2.0) | (df["pH"] < 5.5) | (df["pH"] > 9.5),
            (df["Dissolved_Oxygen_mg_L"] < 3.0) | (df["pH"] < 6.0) | (df["pH"] > 9.0)
                | (df["Rainfall_Severity_Proxy"] == "Extreme"),
            (df["Dissolved_Oxygen_mg_L"] < 5.0) | (df["pH"] < 6.5) | (df["pH"] > 8.5)
                | (df["Rainfall_Severity_Proxy"] == "High"),
        ],
        ["Critical", "High", "Moderate"],
        default="Low",
    )
    df["Mortality_Risk_Level"] = df["Mortality_Rate_Proxy_Percent"].apply(mortality_risk_level)
    df["row_type"] = df["row_type"].fillna("UNKNOWN")
    df["rainfall_source"] = df["rainfall_source"].fillna("No same-date rainfall grid match")
    df["water_quality_source"] = df["water_quality_source"].fillna("Not available")
    df["mortality_source"] = df["mortality_source"].fillna("Not available")
    df["label_is_observed"] = df["label_is_observed"].fillna(False).astype(bool)
    preferred = [
        "State", "District", "Pond_ID", "Date", "Rainfall_mm",
        "Rainfall_Percentile", "Rainfall_Severity_Proxy",
        "Rainfall_Latitude", "Rainfall_Longitude",
        "Water_Temperature_C", "Dissolved_Oxygen_mg_L", "pH",
        "Dead_Fish_Count_Observed", "Initial_Fish_Stock_Reference",
        "Fish_Stock_Event_Date", "Fish_Stock_Event_Type",
        "Days_Since_Fish_Stock_Event", "Mortality_Rate_Proxy_Percent",
        "Mortality_Rate_Status", "Mortality_Event", "Mortality_Probability_Scenario",
        "Environmental_Stress_State", "row_type", "rainfall_source",
        "rainfall_spatial_resolution", "water_quality_source", "mortality_source",
        "label_is_observed", "label_definition",
    ]
    return df[[c for c in preferred if c in df.columns]].sort_values(["State", "Date"]).reset_index(drop=True)


def probability_summary(df: pd.DataFrame) -> pd.DataFrame:
    x = df.dropna(subset=["Mortality_Event", "Rainfall_Severity_Proxy"]).copy()
    x["Mortality_Event"] = x["Mortality_Event"].astype(int)
    rows = []
    for level in ["Low", "Moderate", "High", "Extreme"]:
        part = x[x["Rainfall_Severity_Proxy"] == level]
        rows.append({
            "Rainfall proxy": level,
            "Records": len(part),
            "P(Mortality event)": part["Mortality_Event"].mean() if len(part) else np.nan,
        })
    return pd.DataFrame(rows)


def joint_probability_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empirical joint/conditional probabilities for environmental event combinations.

    Thresholds reuse the app's existing rainfall categories and transparent
    water-stress thresholds. High temperature is defined relative to the 75th
    percentile of available project observations (a dataset-relative indicator).
    """
    cols = ["Rainfall_Severity_Proxy", "Water_Temperature_C",
            "Dissolved_Oxygen_mg_L", "pH", "Mortality_Risk_Level"]
    x = df.dropna(subset=cols).copy()
    if x.empty:
        return pd.DataFrame(), pd.DataFrame()

    temp_cutoff = float(x["Water_Temperature_C"].quantile(0.75))
    x["Heavy rainfall"] = x["Rainfall_Severity_Proxy"].isin(["High", "Extreme"])
    x["High temperature"] = x["Water_Temperature_C"] >= temp_cutoff
    x["Low dissolved oxygen"] = x["Dissolved_Oxygen_mg_L"] < 5.0
    x["Abnormal pH"] = (x["pH"] < 6.5) | (x["pH"] > 8.5)

    combinations = [
        ("Heavy rainfall AND low DO", "Heavy rainfall", "Low dissolved oxygen"),
        ("Heavy rainfall AND high temperature", "Heavy rainfall", "High temperature"),
        ("Low DO AND abnormal pH", "Low dissolved oxygen", "Abnormal pH"),
        ("High temperature AND low DO", "High temperature", "Low dissolved oxygen"),
    ]
    n = len(x)
    joint_rows, risk_rows = [], []
    for label, a, b in combinations:
        mask = x[a] & x[b]
        count = int(mask.sum())
        joint_rows.append({
            "Environmental combination": label,
            "Records with both": count,
            "Total valid records": n,
            "Joint probability": count / n,
        })
        subset = x.loc[mask, "Mortality_Risk_Level"]
        for risk in ["Low", "Moderate", "High", "Critical"]:
            risk_rows.append({
                "Environmental combination": label,
                "Mortality risk class": risk,
                "Records": int((subset == risk).sum()),
                "P(risk class | combination)": float((subset == risk).mean()) if count else np.nan,
            })
    return pd.DataFrame(joint_rows), pd.DataFrame(risk_rows)


def joint_pmf_matrices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pairwise empirical JPMF matrices for the four environmental inputs.

    Each continuous input is divided into four equal-frequency bins. Every
    matrix cell is the joint relative frequency P(X-bin=i, Y-bin=j).
    """
    labels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
    pairs = [
        ("Rainfall_mm", "Water_Temperature_C"),
        ("Rainfall_mm", "Dissolved_Oxygen_mg_L"),
        ("Rainfall_mm", "pH"),
        ("Water_Temperature_C", "Dissolved_Oxygen_mg_L"),
        ("Water_Temperature_C", "pH"),
        ("Dissolved_Oxygen_mg_L", "pH"),
    ]
    matrices = {}
    for a, b in pairs:
        pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 8:
            continue
        # rank(method='first') avoids duplicate quantile-edge failures.
        a_bin = pd.qcut(pair[a].rank(method="first"), 4, labels=labels)
        b_bin = pd.qcut(pair[b].rank(method="first"), 4, labels=labels)
        table = pd.crosstab(a_bin, b_bin, normalize="all").reindex(
            index=labels, columns=labels, fill_value=0
        )
        matrices[f"{a} × {b}"] = table
    return matrices


def joint_pdf_density_matrices(df: pd.DataFrame, grid_size: int = 28) -> dict:
    """Pairwise Gaussian-kernel joint density estimates on a 2D grid.

    The returned values are density estimates, not cell probabilities. A
    numerical grid integral is approximately one for each non-degenerate pair.
    """
    pairs = [
        ("Rainfall_mm", "Water_Temperature_C"),
        ("Rainfall_mm", "Dissolved_Oxygen_mg_L"),
        ("Rainfall_mm", "pH"),
        ("Water_Temperature_C", "Dissolved_Oxygen_mg_L"),
        ("Water_Temperature_C", "pH"),
        ("Dissolved_Oxygen_mg_L", "pH"),
    ]
    results = {}
    for a, b in pairs:
        pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 10:
            continue
        # Bound runtime for large datasets while retaining reproducibility.
        if len(pair) > 1800:
            pair = pair.sample(1800, random_state=42)
        values = pair.to_numpy(dtype=float)
        means = values.mean(axis=0)
        stds = values.std(axis=0, ddof=1)
        if np.any(stds <= 1e-12):
            continue
        z = (values - means) / stds
        # Scott's rule for a 2D Gaussian KDE.
        bandwidth = len(z) ** (-1.0 / 6.0)
        gx = np.linspace(z[:, 0].min() - 0.5, z[:, 0].max() + 0.5, grid_size)
        gy = np.linspace(z[:, 1].min() - 0.5, z[:, 1].max() + 0.5, grid_size)
        xx, yy = np.meshgrid(gx, gy)
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        density = np.zeros(len(grid), dtype=float)
        norm = 1.0 / (2.0 * np.pi * bandwidth**2 * len(z))
        # Chunk the grid to keep peak memory use small.
        for start in range(0, len(grid), 100):
            g = grid[start:start + 100]
            delta = (g[:, None, :] - z[None, :, :]) / bandwidth
            density[start:start + len(g)] = norm * np.exp(-0.5 * np.sum(delta**2, axis=2)).sum(axis=1)
        density = density.reshape(grid_size, grid_size) / (stds[0] * stds[1])
        x_grid = means[0] + gx * stds[0]
        y_grid = means[1] + gy * stds[1]
        results[f"{a} × {b}"] = (x_grid, y_grid, density)
    return results


def markov_transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    x = df.dropna(subset=["Date", "Pond_ID", "Environmental_Stress_State"]).copy()
    x = x.sort_values(["State", "Pond_ID", "Date"])
    x["Next_State"] = x.groupby(["State", "Pond_ID"])["Environmental_Stress_State"].shift(-1)
    pairs = x.dropna(subset=["Next_State"])
    counts = pd.crosstab(pairs["Environmental_Stress_State"], pairs["Next_State"]).reindex(
        index=MARKOV_STATES, columns=MARKOV_STATES, fill_value=0
    )
    denom = counts.sum(axis=1).replace(0, np.nan)
    return counts.div(denom, axis=0).fillna(0)


def make_quantum_states(X: np.ndarray, n_qubits: int = 4) -> np.ndarray:
    """Four-qubit phase feature map, simulated as a statevector in NumPy."""
    if X.shape[1] != n_qubits:
        raise ValueError(f"Quantum feature map expects {n_qubits} features.")
    n_states = 2 ** n_qubits
    bitstrings = ((np.arange(n_states)[:, None] >> np.arange(n_qubits)) & 1).astype(float)
    states = np.empty((len(X), n_states), dtype=np.complex128)
    norm = np.sqrt(n_states)
    for i, x in enumerate(X):
        phase = bitstrings @ x
        for a in range(n_qubits):
            for b in range(a + 1, n_qubits):
                phase += (np.pi - x[a]) * (np.pi - x[b]) * bitstrings[:, a] * bitstrings[:, b]
        states[i] = np.exp(1j * phase) / norm
    return states


def quantum_kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    states1 = make_quantum_states(X1)
    states2 = make_quantum_states(X2)
    return np.abs(states1 @ states2.conj().T) ** 2


def split_by_pond(X, y, groups, test_size=0.2, random_state=42):
    # Prefer group split so the same pond is not present in both partitions.
    required = set(CLASS_ORDER)
    for seed in range(random_state, random_state + 100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(splitter.split(X, y, groups))
        if set(y.iloc[tr].unique()) == required and set(y.iloc[te].unique()) == required:
            return tr, te, "Group split by State + Pond_ID"
    tr, te = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y
    )
    return tr, te, "Stratified row split fallback (four classes retained)"


def train_models(df: pd.DataFrame):
    data = df.dropna(subset=FEATURES + [TARGET]).copy()
    data[TARGET] = data[TARGET].astype(str)
    data = data[data[TARGET].isin(CLASS_ORDER)].copy()
    if set(data[TARGET].unique()) != set(CLASS_ORDER):
        raise ValueError("Four mortality classes are required. Rebuild the dataset so all four classes are represented.")
    X = data[FEATURES].astype(float)
    y = data[TARGET]
    groups = data["State"].astype(str) + "::" + data["Pond_ID"].astype(str)
    tr, te, split_name = split_by_pond(X, y, groups)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X.iloc[tr])
    X_test = scaler.transform(X.iloc[te])
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", decision_function_shape="ovr")
    t0 = time.perf_counter()
    svm.fit(X_train, y.iloc[tr])
    svm_train_seconds = time.perf_counter() - t0
    pred_svm = svm.predict(X_test)
    score_svm = svm.decision_function(X_test)

    q_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    Q_train = q_scaler.fit_transform(X.iloc[tr])
    Q_test = q_scaler.transform(X.iloc[te])
    t0 = time.perf_counter()
    K_train = quantum_kernel(Q_train, Q_train)
    K_test = quantum_kernel(Q_test, Q_train)
    qsvm = SVC(kernel="precomputed", C=0.3, class_weight="balanced", decision_function_shape="ovr")
    qsvm.fit(K_train, y.iloc[tr])
    qsvm_train_seconds = time.perf_counter() - t0
    pred_qsvm = qsvm.predict(K_test)
    score_qsvm = qsvm.decision_function(K_test)
    y_test = y.iloc[te].to_numpy()

    def metrics(y_true, pred, score, model_classes):
        # SVC decision_function scores are margins, not probabilities. Compute
        # one-vs-rest AUC per class directly from each class margin.
        auc_values = [
            roc_auc_score(np.asarray(y_true) == cls, score[:, i])
            for i, cls in enumerate(model_classes)
        ]
        return {
            "Accuracy": accuracy_score(y_true, pred),
            "Precision (macro)": precision_score(y_true, pred, labels=CLASS_ORDER, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_true, pred, labels=CLASS_ORDER, average="macro", zero_division=0),
            "F1-score (macro)": f1_score(y_true, pred, labels=CLASS_ORDER, average="macro", zero_division=0),
            "ROC-AUC (macro OVR)": float(np.mean(auc_values)),
        }

    results = pd.DataFrame([
        {"Model": "Classical SVM", **metrics(y_test, pred_svm, score_svm, svm.classes_), "Training time (s)": svm_train_seconds},
        {"Model": "Quantum Kernel SVM (simulator)", **metrics(y_test, pred_qsvm, score_qsvm, qsvm.classes_), "Training time (s)": qsvm_train_seconds},
    ])
    return {
        "results": results, "y_test": y_test, "pred_svm": pred_svm, "pred_qsvm": pred_qsvm,
        "score_svm": score_svm, "score_qsvm": score_qsvm, "split": split_name,
        "train_rows": len(tr), "test_rows": len(te),
        "observed_test_rows": int(data.iloc[te]["label_is_observed"].sum()),
        "synthetic_test_rows": int((~data.iloc[te]["label_is_observed"]).sum()), "data": data,
    }


def save_comparison_graphs(out: dict) -> list[Path]:
    """Save multiclass comparison plots and metrics in outputs/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    saved = []
    metric_cols = [c for c in out["results"].columns if c not in ["Model", "Training time (s)"]]
    fig, ax = plt.subplots(figsize=(11, 6))
    out["results"].set_index("Model")[metric_cols].T.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Four-Class Classical SVM vs Quantum Kernel SVM")
    ax.legend(title="Model", loc="lower right"); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); p = OUTPUT_DIR / f"{stamp}_01_metric_comparison.png"
    fig.savefig(p, dpi=220, bbox_inches="tight"); saved.append(p); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, title, pred in [(axes[0], "Classical SVM", out["pred_svm"]), (axes[1], "Quantum Kernel SVM", out["pred_qsvm"])]:
        cm = confusion_matrix(out["y_test"], pred, labels=CLASS_ORDER)
        ax.imshow(cm, interpolation="nearest", cmap="Blues"); ax.set_title(title)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
        ax.set_xticks(range(4), CLASS_ORDER, rotation=25); ax.set_yticks(range(4), CLASS_ORDER)
        for (i, j), v in np.ndenumerate(cm): ax.text(j, i, str(v), ha="center", va="center")
    fig.suptitle("Four-Class Confusion Matrices"); fig.tight_layout()
    p = OUTPUT_DIR / f"{stamp}_02_confusion_matrices.png"; fig.savefig(p, dpi=220, bbox_inches="tight"); saved.append(p); plt.close(fig)
    out["results"].to_csv(OUTPUT_DIR / f"{stamp}_model_metrics.csv", index=False)
    return saved



def save_country_comparison_graphs(india_out: dict, japan_out: dict) -> list[Path]:
    """Save cross-country metric comparison without changing either country's model run."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    saved = []
    metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)", "ROC-AUC (macro OVR)"]
    frames = []
    for country, result in [("India", india_out), ("Japan", japan_out)]:
        part = result["results"].copy()
        part["Country"] = country
        frames.append(part)
    compare = pd.concat(frames, ignore_index=True)
    compare.to_csv(OUTPUT_DIR / f"{stamp}_india_japan_model_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    compare.set_index(["Country", "Model"])[metric_cols].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("India vs Japan — Classical SVM and Quantum Kernel SVM")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = OUTPUT_DIR / f"{stamp}_india_japan_model_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    saved.append(path)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (country, result, pred, model) in zip(
        axes.flat,
        [
            ("India", india_out, india_out["pred_svm"], "Classical SVM"),
            ("India", india_out, india_out["pred_qsvm"], "Quantum Kernel SVM"),
            ("Japan", japan_out, japan_out["pred_svm"], "Classical SVM"),
            ("Japan", japan_out, japan_out["pred_qsvm"], "Quantum Kernel SVM"),
        ],
    ):
        cm = confusion_matrix(result["y_test"], pred, labels=CLASS_ORDER)
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{country} — {model}")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_xticks(range(4), CLASS_ORDER, rotation=25)
        ax.set_yticks(range(4), CLASS_ORDER)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
    fig.suptitle("Country-wise confusion matrices")
    fig.tight_layout()
    path = OUTPUT_DIR / f"{stamp}_india_japan_confusion_matrices.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    saved.append(path)
    plt.close(fig)
    return saved



def save_country_data_graphs(india_df: pd.DataFrame, japan_df: pd.DataFrame) -> list[Path]:
    """Save descriptive environmental/probability comparisons for the two datasets."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    saved = []

    means = []
    for country, frame in [("India", india_df), ("Japan", japan_df)]:
        for feature in FEATURES:
            means.append({
                "Country": country, "Variable": feature,
                "Mean": pd.to_numeric(frame[feature], errors="coerce").mean()
            })
    means_df = pd.DataFrame(means)
    fig, ax = plt.subplots(figsize=(11, 5))
    means_df.pivot(index="Variable", columns="Country", values="Mean").plot(kind="bar", ax=ax)
    ax.set_title("India vs Japan — mean environmental measurements")
    ax.set_ylabel("Mean value (native units)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = OUTPUT_DIR / f"{stamp}_india_japan_environmental_means.png"
    fig.savefig(path, dpi=220, bbox_inches="tight"); saved.append(path); plt.close(fig)

    probs = pd.concat([
        probability_summary(india_df).assign(Country="India"),
        probability_summary(japan_df).assign(Country="Japan"),
    ], ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    probs.pivot(index="Rainfall proxy", columns="Country", values="P(Mortality event)").reindex(
        ["Low", "Moderate", "High", "Extreme"]
    ).plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(Mortality event)")
    ax.set_title("India vs Japan — mortality-event probability by rainfall category")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = OUTPUT_DIR / f"{stamp}_india_japan_rainfall_probability.png"
    fig.savefig(path, dpi=220, bbox_inches="tight"); saved.append(path); plt.close(fig)

    stress = pd.concat([
        india_df["Environmental_Stress_State"].value_counts(normalize=True).rename("Proportion").rename_axis("Stress").reset_index().assign(Country="India"),
        japan_df["Environmental_Stress_State"].value_counts(normalize=True).rename("Proportion").rename_axis("Stress").reset_index().assign(Country="Japan"),
    ], ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    stress.pivot(index="Stress", columns="Country", values="Proportion").reindex(MARKOV_STATES).plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion of records")
    ax.set_title("India vs Japan — environmental stress-state distribution")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = OUTPUT_DIR / f"{stamp}_india_japan_stress_distribution.png"
    fig.savefig(path, dpi=220, bbox_inches="tight"); saved.append(path); plt.close(fig)
    return saved


# ------------------------------ UI ------------------------------------
st.set_page_config(page_title="Aquaculture Flood Impact Lab", page_icon="🐟", layout="wide")
st.title("🐟 Aquaculture Flood Impact Lab")
st.caption("Probability Theory • Markov Chain • Classical SVM • Quantum-Kernel SVM")

with st.sidebar:
    st.header("Project controls")
    records_per_state = st.number_input(
        "Target records per state",
        min_value=100, max_value=1000, value=250, step=50,
        help="Choose how many rows the combined dataset should contain for each state."
    )
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    st.caption(f"Target dataset size: {int(records_per_state):,} × 5 states = {int(records_per_state) * 5:,} records.")
    rebuild_dataset = st.button(
        "Rebuild saved dataset now",
        help="Force regeneration from the original source files, using the selected record count and random seed."
    )

try:
    saved_dataset_matches_target = False
    if MASTER_CSV.exists() and not rebuild_dataset:
        # Check the saved CSV's per-state row counts before reusing it.
        saved_preview = pd.read_csv(MASTER_CSV, nrows=1)
        saved_counts = pd.read_csv(MASTER_CSV, usecols=["State"])["State"].value_counts()
        mortality_columns_present = {
            "Dead_Fish_Count_Observed", "Initial_Fish_Stock_Reference",
            "Mortality_Rate_Proxy_Percent", "Mortality_Rate_Status"
        }.issubset(saved_preview.columns)
        saved_dataset_matches_target = mortality_columns_present and all(
            int(saved_counts.get(state, 0)) == int(records_per_state) for state in STATES
        )

    if MASTER_CSV.exists() and saved_dataset_matches_target and not rebuild_dataset:
        with st.spinner("Loading saved master dataset CSV..."):
            master = pd.read_csv(MASTER_CSV, parse_dates=["Date"])
            if "label_is_observed" in master.columns:
                master["label_is_observed"] = master["label_is_observed"].astype(str).str.lower().isin(["true", "1", "yes"])
        st.success(f"Loaded saved dataset: {MASTER_CSV.name} ({len(master):,} records)")
    else:
        if not FWI_ZIP.exists() or not RAIN_PARQUET.exists():
            st.error(
                "The selected record count differs from the saved CSV, but the original source files are missing. "
                "Keep the FWI ZIP and rainfall Parquet files inside the project's data/ folder to rebuild."
            )
            st.stop()
        with st.spinner(f"Building dataset with {int(records_per_state)} records per state..."):
            wq, ponds, stocking = load_fwi_files(FWI_ZIP.read_bytes())
            rain = load_rainfall(str(RAIN_PARQUET), RAIN_PARQUET.stat().st_mtime)
            master = build_master_dataset(wq, rain, int(records_per_state), int(seed), stocking=stocking)
            master.to_csv(MASTER_CSV, index=False)
        st.success(
            f"Dataset rebuilt and saved: {len(master):,} records "
            f"({int(records_per_state)} per state) in {MASTER_CSV.name}"
        )
except Exception as exc:
    st.exception(exc)
    st.info("If the error says a Parquet engine is missing, run: `pip install pyarrow`.")
    st.stop()

# Derive four mortality classes from the mortality-rate percentage proxy.
# Rows without a valid denominator/rate are retained in the dataset but excluded from SVM training.
master["Mortality_Risk_Level"] = master["Mortality_Rate_Proxy_Percent"].apply(mortality_risk_level)

# Japan is loaded as a separate country dataset. The India builder, saved master,
# labels, features, and India model pipeline above remain unchanged.
if not JAPAN_MASTER_CSV.exists():
    st.error(f"Japan dataset is missing: {JAPAN_MASTER_CSV}")
    st.stop()
japan_master = pd.read_csv(JAPAN_MASTER_CSV, parse_dates=["Date"])
if not JAPAN_SOURCE_CSV.exists():
    st.error(f"Japan source-period dataset is missing: {JAPAN_SOURCE_CSV}")
    st.stop()
japan_source = pd.read_csv(JAPAN_SOURCE_CSV, parse_dates=["Date"])
# Preserve the explicitly generated synthetic benchmark target when present.
if "Risk_Label_Generation" not in japan_master.columns:
    japan_master["Mortality_Risk_Level"] = japan_master["Mortality_Rate_Proxy_Percent"].apply(mortality_risk_level)
for required_col in FEATURES + [TARGET, "State", "Pond_ID", "Date", "Environmental_Stress_State"]:
    if required_col not in japan_master.columns:
        st.error(f"Japan dataset is missing required column: {required_col}")
        st.stop()

# Header metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Combined records", f"{len(master):,}")
c2.metric("States", master["State"].nunique())
c3.metric("Real FWI records", f"{int(master['label_is_observed'].sum()):,}")
c4.metric("Synthetic records", f"{int((~master['label_is_observed']).sum()):,}")

tabs = st.tabs(["Overview", "Dataset", "Probability & Markov", "SVM vs QSVM", "Mortality Details"])

with tabs[0]:
    st.subheader("Dataset composition")
    counts = master.groupby(["State", "row_type"]).size().unstack(fill_value=0)
    st.bar_chart(counts)
    st.subheader("Rainfall and aquaculture variables")
    st.dataframe(master.groupby("State")[FEATURES + ["Mortality_Event"]].agg(["count", "mean"]).round(3), use_container_width=True)
    st.warning(
        "Rainfall severity is a percentile-based rainfall proxy, not verified flood depth or flood extent. "
        "FWI publishes anonymised pond IDs without pond GPS coordinates."
    )
    st.markdown(
        "**Additional mortality output:** fish counts and mortality percentages are shown in the Mortality Details tab for the same experiment areas. Synthetic fish-count fields are separate from and do not alter the classifier."
    )
    st.markdown(
        "**Target used by both classifiers:** `Mortality_Risk_Level` with four classes: Low (0%), "
        "Moderate (>0–2%), High (>2–5%), and Critical (>5%) mortality-rate proxy. Real FWI percentages "
        "are proxies because the stock denominator may not align perfectly with the previous-visit mortality interval; "
        "synthetic values are simulated."
    )


    st.subheader("India vs Japan — environmental variable comparison")
    overview_rows = []
    for country, frame in [("India", master), ("Japan", japan_master)]:
        for feature in FEATURES:
            overview_rows.append({
                "Country": country,
                "Variable": feature,
                "Mean": pd.to_numeric(frame[feature], errors="coerce").mean(),
            })
    overview_compare = pd.DataFrame(overview_rows)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    overview_compare.pivot(index="Variable", columns="Country", values="Mean").plot(kind="bar", ax=ax)
    ax.set_title("Mean environmental measurements — India vs Japan")
    ax.set_ylabel("Mean value (native units)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("The variables have different physical units; compare India and Japan within each variable, not across variables.")

with tabs[1]:
    st.subheader("Combined master dataset (saved CSV)")
    st.caption(f"Persistent dataset file: {MASTER_CSV}")
    state_filter = st.multiselect("Filter states", STATES, default=STATES)
    type_filter = st.multiselect("Record provenance", sorted(master["row_type"].unique()), default=sorted(master["row_type"].unique()))
    view = master[master["State"].isin(state_filter) & master["row_type"].isin(type_filter)]
    st.dataframe(view, use_container_width=True, height=430)
    st.download_button(
        "Download combined dataset (CSV)",
        data=master.to_csv(index=False).encode("utf-8"),
        file_name="aquaculture_flood_master_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.download_button(
        "Download data dictionary (CSV)",
        data=pd.DataFrame([
            ["Rainfall_mm", "Daily IMD-derived grid rainfall in mm; exact date and nearest available grid cell."],
            ["Rainfall_Severity_Proxy", "Within-state percentile category; not confirmed flood severity."],
            ["Water_Temperature_C", "FWI measurement for real rows; synthetic bootstrap/perturbation otherwise."],
            ["Dissolved_Oxygen_mg_L", "FWI measurement for real rows; synthetic bootstrap/perturbation otherwise."],
            ["pH", "FWI measurement for real rows; synthetic bootstrap/perturbation otherwise."],
            ["Dead_Fish_Count_Observed", "Observed FWI dead-fish count for real rows; synthetic scenario dead-fish count for synthetic rows."],
            ["Initial_Fish_Stock_Reference", "Latest preceding recorded whole-pond stocking count or post-harvest fish-left count, matched by pond ID within 30 days."],
            ["Mortality_Rate_Proxy_Percent", "Dead_Fish_Count_Observed / Initial_Fish_Stock_Reference × 100. Real FWI rows are a proxy; synthetic rows are simulated scenario values."],
            ["Mortality_Rate_Status", "Explains whether a proxy rate was calculated and its limitation."],
            ["Mortality_Risk_Level", "Four classes derived from mortality-rate proxy: Low (0%), Moderate (>0–2%), High (>2–5%), Critical (>5%)."],
            ["row_type", "REAL_FARM_OBSERVATION or FULL_SYNTHETIC_SCENARIO; synthetic fish counts are simulated."],
            ["label_is_observed", "True only when the target comes from FWI observed dead-fish count."],
            ["Environmental_Stress_State", "Four rule-based Low/Moderate/High/Critical water-stress states used for Markov transitions."],
        ], columns=["Column", "Definition"]).to_csv(index=False).encode("utf-8"),
        file_name="aquaculture_dataset_dictionary.csv",
        mime="text/csv",
        use_container_width=True,
    )


    st.subheader("Japan master dataset")
    st.caption(
        f"Japan data file: {JAPAN_MASTER_CSV.name} | {len(japan_master):,} rows. "
        "The 1,250-row file is an augmented scenario dataset derived from 245 source-period calendar dates; "
        "repeated/augmented rows are not 1,250 independent field observations."
    )
    st.dataframe(japan_master, use_container_width=True, height=350)
    st.download_button(
        "Download Japan dataset (CSV)",
        data=japan_master.to_csv(index=False).encode("utf-8"),
        file_name="japan_aquaculture_master_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("**Japan source-period time series (245 dates)**")
    st.caption("This is the chronological Lake Kasumigaura source-period table. It is used for Japan's Markov transition matrix.")
    st.dataframe(japan_source, use_container_width=True, height=260)
    st.download_button(
        "Download Japan 245-date source-period dataset (CSV)",
        data=japan_source.to_csv(index=False).encode("utf-8"),
        file_name="japan_source_period_245_dates.csv",
        mime="text/csv",
        use_container_width=True,
    )

with tabs[2]:
    st.subheader("Probability analysis")
    probs = probability_summary(master)
    st.dataframe(probs.round(3), use_container_width=True)
    fig, ax = plt.subplots()
    ax.bar(probs["Rainfall proxy"], probs["P(Mortality event)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Estimated probability")
    ax.set_title("P(Mortality event | rainfall proxy category)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("These are empirical proportions in the combined dataset, including synthetic labels; they are not causal estimates.")

    st.subheader("Joint and conditional probabilities of environmental conditions")
    st.caption(
        "Joint probability measures how often two input conditions occur together. "
        "Heavy rainfall = High/Extreme rainfall percentile category; low DO = below 5 mg/L; "
        "abnormal pH = below 6.5 or above 8.5. High temperature = at or above the "
        "75th percentile of the available project records. These are analysis thresholds, "
        "not universal biological limits."
    )
    joint_probs, conditional_risks = joint_probability_summary(master)
    if not joint_probs.empty:
        st.dataframe(joint_probs.round(3), use_container_width=True)
        st.caption("Joint probability = records satisfying both conditions / all records with complete values for the four inputs and mortality-risk class.")
        st.markdown("**Conditional probability of each mortality-risk class given the environmental combination**")
        risk_pivot = conditional_risks.pivot(
            index="Environmental combination", columns="Mortality risk class",
            values="P(risk class | combination)"
        ).reindex(columns=["Low", "Moderate", "High", "Critical"])
        st.dataframe(risk_pivot.round(3), use_container_width=True)
        st.caption("These conditional proportions describe the observed/simulated dataset; they do not establish causation. Synthetic records are included and should be distinguished from real farm observations when interpreting results.")
    else:
        st.info("Not enough complete records to calculate joint probabilities.")

    st.subheader("Joint Probability Mass Function (JPMF) — matrix form")
    st.caption(
        "For each pair of environmental inputs, continuous measurements are grouped into four "
        "equal-frequency ranges (Q1–Q4). Each 4 × 4 cell shows the empirical joint probability "
        "of the two input ranges occurring together; all cells in a matrix sum to 1."
    )
    pmf_matrices = joint_pmf_matrices(master)
    if pmf_matrices:
        for matrix_name, matrix in pmf_matrices.items():
            st.markdown(f"**{matrix_name}**")
            st.dataframe(matrix.round(4), use_container_width=True)
    else:
        st.info("Not enough paired environmental measurements to estimate JPMF matrices.")

    st.subheader("Joint Probability Density Function (JPDF) — density matrices")
    st.caption(
        "JPDF is estimated for continuous input pairs using a Gaussian kernel density estimate. "
        "Each heatmap is a sampled density matrix over the two variables. Density values are not "
        "individual probabilities; probabilities are obtained by integrating density over a region."
    )
    pdf_matrices = joint_pdf_density_matrices(master)
    if pdf_matrices:
        for matrix_name, (x_grid, y_grid, density) in pdf_matrices.items():
            st.markdown(f"**{matrix_name}**")
            density_matrix = pd.DataFrame(
                density,
                index=pd.Index(np.round(y_grid, 4), name=matrix_name.split(" × ")[1]),
                columns=pd.Index(np.round(x_grid, 4), name=matrix_name.split(" × ")[0]),
            )
            st.dataframe(density_matrix.round(6), use_container_width=True)
    else:
        st.info("Not enough varied paired measurements to estimate JPDF matrices.")

    st.subheader("Four-state mortality risk distribution")
    st.dataframe(master["Mortality_Risk_Level"].value_counts(dropna=False).rename_axis("Class").to_frame("Records"), use_container_width=True)

    st.subheader("Four-state Markov chain: water-stress transitions")
    transition = markov_transition_matrix(master)
    st.dataframe(transition.round(3), use_container_width=True)
    st.caption(
        "States are assigned by explicit DO/pH/rainfall-proxy thresholds. Transitions are counted between "
        "consecutive dated records within each pond ID. Synthetic pond sequences are simulated."
    )


    st.subheader("Japan probability and Markov analysis")
    japan_probs = probability_summary(japan_master)
    st.markdown("**Japan: P(Mortality event | rainfall proxy category)**")
    st.dataframe(japan_probs.round(3), use_container_width=True)

    # Side-by-side country comparison of the same conditional probability calculation.
    probability_compare = pd.concat([
        probability_summary(master).assign(Country="India"),
        japan_probs.assign(Country="Japan"),
    ], ignore_index=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    probability_compare.pivot(index="Rainfall proxy", columns="Country", values="P(Mortality event)").reindex(
        ["Low", "Moderate", "High", "Extreme"]
    ).plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(Mortality event)")
    ax.set_title("India vs Japan — mortality-event probability by rainfall category")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Japan: joint and conditional probabilities**")
    japan_joint, japan_conditional = joint_probability_summary(japan_master)
    if not japan_joint.empty:
        st.dataframe(japan_joint.round(4), use_container_width=True)
        japan_risk_pivot = japan_conditional.pivot(
            index="Environmental combination", columns="Mortality risk class",
            values="P(risk class | combination)"
        ).reindex(columns=CLASS_ORDER)
        st.dataframe(japan_risk_pivot.round(4), use_container_width=True)

    st.markdown("**Japan: Joint Probability Mass Function (JPMF)**")
    japan_pmf = joint_pmf_matrices(japan_master)
    for matrix_name, matrix in japan_pmf.items():
        st.markdown(f"**{matrix_name}**")
        st.dataframe(matrix.round(4), use_container_width=True)

    st.markdown("**Japan: Joint Probability Density Function (JPDF) — density matrices**")
    japan_pdf = joint_pdf_density_matrices(japan_master)
    for matrix_name, (x_grid, y_grid, density) in japan_pdf.items():
        st.markdown(f"**{matrix_name}**")
        density_matrix = pd.DataFrame(
            density,
            index=pd.Index(np.round(y_grid, 4), name=matrix_name.split(" × ")[1]),
            columns=pd.Index(np.round(x_grid, 4), name=matrix_name.split(" × ")[0]),
        )
        st.dataframe(density_matrix.round(6), use_container_width=True)

    st.markdown("**Japan: four-state Markov transition matrix**")
    st.caption("For Japan, transitions use the 245-date source-period Lake Kasumigaura time series (one monitoring series), not the 1,250-row augmented scenario sample. This avoids treating resampled duplicate rows as consecutive observations.")
    st.dataframe(markov_transition_matrix(japan_source).round(3), use_container_width=True)

    st.markdown("**India vs Japan: environmental stress-state distribution**")
    stress_compare = pd.concat([
        master["Environmental_Stress_State"].value_counts(normalize=True).rename("Proportion").rename_axis("State").reset_index().assign(Country="India"),
        japan_master["Environmental_Stress_State"].value_counts(normalize=True).rename("Proportion").rename_axis("State").reset_index().assign(Country="Japan"),
    ], ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    stress_compare.pivot(index="State", columns="Country", values="Proportion").reindex(MARKOV_STATES).plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion of records")
    ax.set_title("Environmental stress-state distribution")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Japan's environmental source is Lake Kasumigaura monitoring data. Japan mortality counts/rates and mortality labels in this file are synthetic scenario values, not observed aquaculture-farm deaths.")

with tabs[4]:
    st.subheader("Extra output: fish counts and mortality rate for the same experiment areas")
    st.caption("This is an additional output based on the exact same master rows, states, districts and ponds used by the Event / No Event experiment. The Event / No Event classifier, its features, labels, training and graphs are not changed.")

    mortality_view = master.copy()
    for c in ["Dead_Fish_Count_Observed", "Initial_Fish_Stock_Reference", "Mortality_Rate_Proxy_Percent"]:
        if c not in mortality_view.columns:
            mortality_view[c] = np.nan
    mortality_view["Fish_Record_Type"] = np.where(
        mortality_view["row_type"].eq("REAL_FARM_OBSERVATION"),
        "REAL FWI RECORD",
        "SYNTHETIC FISH RECORD"
    )
    mortality_view["Dead_Fish_Count"] = pd.to_numeric(mortality_view["Dead_Fish_Count_Observed"], errors="coerce")
    mortality_view["Initial_Fish_Stock"] = pd.to_numeric(mortality_view["Initial_Fish_Stock_Reference"], errors="coerce")
    mortality_view["Mortality_Rate_Percent"] = pd.to_numeric(mortality_view["Mortality_Rate_Proxy_Percent"], errors="coerce")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fish records in experiment", f"{len(mortality_view):,}")
    m2.metric("States", f"{mortality_view['State'].nunique():,}")
    m3.metric("Districts", f"{mortality_view['District'].nunique():,}")
    m4.metric("Records with fish counts", f"{int(mortality_view['Dead_Fish_Count'].notna().sum()):,}")

    st.info("Real FWI fish counts are shown where available for Andhra Pradesh. For Telangana, Karnataka, Kerala and Tamil Nadu, fish stock and dead-fish counts are synthetic scenarios assigned to the same districts and ponds used in the Event / No Event experiment. Synthetic values are not real farm measurements.")
    state_pick = st.multiselect("Filter fish records by state", STATES, default=STATES, key="mortality_state_filter")
    type_pick = st.multiselect(
        "Record type",
        ["REAL FWI RECORD", "SYNTHETIC FISH RECORD"],
        default=["REAL FWI RECORD", "SYNTHETIC FISH RECORD"],
        key="mortality_type_filter"
    )
    view = mortality_view[
        mortality_view["State"].isin(state_pick) &
        mortality_view["Fish_Record_Type"].isin(type_pick)
    ].copy()
    display_cols = [
        "State", "District", "Pond_ID", "Date", "Fish_Record_Type",
        "Dead_Fish_Count", "Initial_Fish_Stock", "Mortality_Rate_Percent",
        "Mortality_Rate_Status", "Mortality_Event"
    ]
    display_cols = [c for c in display_cols if c in view.columns]
    st.caption(f"Showing {len(view):,} fish records. Synthetic fish counts are generated to remain consistent with the existing Event / No Event label.")
    st.dataframe(view[display_cols], use_container_width=True, height=440)
    st.download_button(
        "Download fish records for all experiment areas (CSV)",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="aquaculture_fish_records_all_experiment_areas.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.warning("Mortality percentage = dead fish / initial fish stock × 100. For synthetic rows this is a simulated scenario output. For real FWI rows, it remains a proxy because the previous-visit death-count interval may not exactly match the stock-reference date.")


    st.subheader("Japan fish-stock and mortality scenario records")
    japan_mortality = japan_master.copy()
    japan_mortality["Fish_Record_Type"] = "SYNTHETIC JAPAN SCENARIO"
    japan_display_cols = [
        "Country", "State", "District", "Pond_ID", "Date",
        "Dead_Fish_Count_Observed", "Initial_Fish_Stock_Reference",
        "Mortality_Rate_Proxy_Percent", "Mortality_Rate_Status",
        "Mortality_Risk_Level", "Mortality_Event", "mortality_source",
    ]
    japan_display_cols = [c for c in japan_display_cols if c in japan_mortality.columns]
    st.caption("Japan fish-stock and dead-fish values are synthetic scenarios because the Lake Kasumigaura environmental source does not provide observed aquaculture mortality counts.")
    st.dataframe(japan_mortality[japan_display_cols], use_container_width=True, height=320)
    st.download_button(
        "Download Japan fish records (CSV)",
        data=japan_mortality.to_csv(index=False).encode("utf-8"),
        file_name="japan_fish_mortality_scenario_records.csv",
        mime="text/csv",
        use_container_width=True,
    )

with tabs[3]:
    st.subheader("Four-class experiment: Classical SVM vs Quantum Kernel SVM")
    st.write("Both models use the same four input variables and the same pond-group-aware train/test split. Japan includes Ibaraki source-period rows plus clearly labelled synthetic Chiba and Tochigi scenarios.")
    st.info("Target classes: Low, Moderate, High, Critical. Japan labels are a difficulty-controlled synthetic benchmark target; they are not observed mortality outcomes. Chiba and Tochigi are scenario groups derived from Ibaraki distributions, not direct local measurements. Accuracy is not field validation.")
    if st.button("▶ Run comparison & save graphs as PNG", type="primary"):
        try:
            with st.spinner("Running the original India experiment and the same independent Japan experiment..."):
                # Keep the original India model call and its inputs unchanged.
                india_output = train_models(master)
                japan_output = train_models(japan_master)
                graph_paths = save_comparison_graphs(india_output)
                country_graph_paths = save_country_comparison_graphs(india_output, japan_output)
                country_data_graph_paths = save_country_data_graphs(master, japan_master)
            st.session_state["model_output"] = india_output
            st.session_state["india_model_output"] = india_output
            st.session_state["japan_model_output"] = japan_output
            st.success(
                f"Both country experiments completed. India graphs: {len(graph_paths)}; "
                f"country comparison graphs: {len(country_graph_paths) + len(country_data_graph_paths)}. Saved in: {OUTPUT_DIR}"
            )
        except Exception as exc:
            st.error(str(exc))

    if "india_model_output" in st.session_state and "japan_model_output" in st.session_state:
        india_out = st.session_state["india_model_output"]
        japan_out = st.session_state["japan_model_output"]

        st.subheader("India — original four-class SVM vs QSVM results")
        st.dataframe(india_out["results"].set_index("Model").round(4), use_container_width=True)
        st.caption(
            f"Split: {india_out['split']} | Train: {india_out['train_rows']} | Test: {india_out['test_rows']} | "
            f"Observed-label test rows: {india_out['observed_test_rows']} | Synthetic-label test rows: {india_out['synthetic_test_rows']}"
        )

        st.subheader("Japan — same four-class SVM vs QSVM analysis")
        st.caption("Japan mortality-risk labels and fish-count fields are synthetic scenarios; the Japan model scores are not validated real-farm mortality performance. Each augmented scenario row has its own synthetic Pond_ID, so the split is not equivalent to testing on independent real farms.")
        st.dataframe(japan_out["results"].set_index("Model").round(4), use_container_width=True)
        st.caption(
            f"Split: {japan_out['split']} | Train: {japan_out['train_rows']} | Test: {japan_out['test_rows']} | "
            f"Observed-label test rows: {japan_out['observed_test_rows']} | Synthetic-label test rows: {japan_out['synthetic_test_rows']}"
        )

        st.subheader("India vs Japan — model performance comparison")
        country_results = pd.concat([
            india_out["results"].assign(Country="India"),
            japan_out["results"].assign(Country="Japan"),
        ], ignore_index=True)
        st.dataframe(country_results.set_index(["Country", "Model"]).round(4), use_container_width=True)
        metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)", "ROC-AUC (macro OVR)"]
        fig, ax = plt.subplots(figsize=(12, 5.5))
        country_results.set_index(["Country", "Model"])[metric_cols].plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("India vs Japan — classification metrics")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Country-wise confusion matrices")
        cm_panels = [
            ("India — Classical SVM", india_out, india_out["pred_svm"]),
            ("India — Quantum Kernel SVM", india_out, india_out["pred_qsvm"]),
            ("Japan — Classical SVM", japan_out, japan_out["pred_svm"]),
            ("Japan — Quantum Kernel SVM", japan_out, japan_out["pred_qsvm"]),
        ]
        matrix_cols = st.columns(2)
        for i, (title, result, pred) in enumerate(cm_panels):
            with matrix_cols[i % 2]:
                fig, ax = plt.subplots(figsize=(5.2, 4.2))
                cm = confusion_matrix(result["y_test"], pred, labels=CLASS_ORDER)
                ax.imshow(cm, interpolation="nearest", cmap="Blues")
                ax.set_title(title)
                ax.set_xlabel("Predicted class")
                ax.set_ylabel("Actual class")
                ax.set_xticks(range(4), CLASS_ORDER, rotation=25)
                ax.set_yticks(range(4), CLASS_ORDER)
                for (r, c), value in np.ndenumerate(cm):
                    ax.text(c, r, str(value), ha="center", va="center")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        st.subheader("Per-class classification reports")
        report_cols = st.columns(2)
        with report_cols[0]:
            st.markdown("**India — Classical SVM**")
            st.code(classification_report(
                india_out["y_test"], india_out["pred_svm"],
                labels=CLASS_ORDER, zero_division=0
            ), language="text")
        with report_cols[1]:
            st.markdown("**Japan — Classical SVM**")
            st.code(classification_report(
                japan_out["y_test"], japan_out["pred_svm"],
                labels=CLASS_ORDER, zero_division=0
            ), language="text")
        st.caption(
            "Precision, recall and F1 are macro-averaged across the four classes; ROC-AUC is macro one-vs-rest. "
            "SVC decision scores are margins, not calibrated probabilities. The quantum-kernel SVM is a classical "
            "statevector simulation, not quantum hardware."
        )
        st.success("India outputs are calculated by the original India pipeline. Japan is evaluated independently with the same model code.")
    else:
        st.info("Click **Run comparison & save graphs as PNG** to calculate India and Japan independently and generate country-comparison graphs.")
