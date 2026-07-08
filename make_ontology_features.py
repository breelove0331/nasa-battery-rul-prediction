from pathlib import Path
import os

import numpy as np
import pandas as pd


# =========================
# 0. Settings
# =========================

BASE_DATA_PATH = "battery_discharge_impedance_dataset.csv"
PROTOCOL_MAP_PATH = "battery_protocol_map.csv"
RAW_DATA_DIR = "data"
OUTPUT_PATH = "battery_ontology_features.csv"

MIN_VALID_CAPACITY = 0.1
MIN_ELAPSED_DAYS_FOR_CYCLE_RATE = 1.0
REST_CURRENT_THRESHOLD = 0.1
EOL_CONSECUTIVE_COUNT = 5
EOL_TOLERANCE_AH = 0.01
USE_FINAL_NEAR_EOL_FALLBACK = True
RUL_DOCUMENTED_BATTERIES = {
    "B0005",
    "B0006",
    "B0007",
    "B0018",
}

DROP_PROTOCOL_SUMMARY_COLS = [
    "observed_capacity_min",
    "observed_capacity_max",
    "observed_capacity_first",
]

FILE_COL_CANDIDATES = [
    "discharge_file",
    "filename",
    "file",
    "metadata_file_value",
]

CURRENT_COL_CANDIDATES = [
    "Current_load",
    "current_load",
    "Current_measured",
    "current_measured",
]


# =========================
# 1. Load Data
# =========================

def load_base_dataset():
    df = pd.read_csv(BASE_DATA_PATH)

    required_cols = [
        "battery_id",
        "cycle",
        "start_time",
        "Capacity",
        "ambient_temperature",
    ]

    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Base dataset missing required columns: {missing_cols}")

    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")

    numeric_cols = [
        "cycle",
        "Capacity",
        "ambient_temperature",
        "Re",
        "Rct",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["battery_id", "cycle", "start_time", "Capacity"]).copy()
    df = df.sort_values(["battery_id", "start_time", "cycle"]).reset_index(drop=True)

    return df


def load_protocol_map():
    protocol_df = pd.read_csv(PROTOCOL_MAP_PATH)

    required_cols = [
        "battery_id",
        "protocol_group",
        "discharge_method",
        "discharge_current_type",
        "nominal_discharge_current",
        "cutoff_voltage",
        "eol_threshold",
        "analysis_role",
        "usable_for_rul",
        "exclude_reason",
    ]

    missing_cols = [col for col in required_cols if col not in protocol_df.columns]

    if missing_cols:
        raise ValueError(f"Protocol map missing required columns: {missing_cols}")

    protocol_df["usable_for_rul"] = protocol_df["usable_for_rul"].astype(bool)

    return protocol_df


# =========================
# 2. Raw Current Estimation
# =========================

def find_file_column(df):
    for col in FILE_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


def build_raw_file_index(raw_data_dir):
    raw_dir = Path(raw_data_dir)
    file_index = {}

    if not raw_dir.exists():
        return file_index

    for path in raw_dir.rglob("*.csv"):
        file_index[path.name] = path

    return file_index


def find_current_column(raw_df):
    for col in CURRENT_COL_CANDIDATES:
        if col in raw_df.columns:
            return col
    return None


def classify_current(estimated_current):
    if pd.isna(estimated_current):
        return np.nan

    candidates = np.array([1.0, 2.0, 4.0])
    nearest = candidates[np.argmin(np.abs(candidates - estimated_current))]

    return f"{nearest:.0f}A"


def estimate_current_from_file(file_path):
    try:
        raw_df = pd.read_csv(file_path)
    except Exception as exc:
        return {
            "estimated_discharge_current": np.nan,
            "estimated_discharge_current_group": np.nan,
            "active_current_max": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": f"read_error: {exc}",
        }

    current_col = find_current_column(raw_df)

    if current_col is None:
        return {
            "estimated_discharge_current": np.nan,
            "estimated_discharge_current_group": np.nan,
            "active_current_max": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": "current_column_not_found",
        }

    current = pd.to_numeric(raw_df[current_col], errors="coerce").abs()
    valid_current = current.dropna()

    if len(valid_current) == 0:
        return {
            "estimated_discharge_current": np.nan,
            "estimated_discharge_current_group": np.nan,
            "active_current_max": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": "valid_current_not_found",
        }

    active_current = valid_current[valid_current > REST_CURRENT_THRESHOLD]

    if len(active_current) == 0:
        return {
            "estimated_discharge_current": np.nan,
            "estimated_discharge_current_group": np.nan,
            "active_current_max": np.nan,
            "active_current_ratio": 0.0,
            "current_estimation_error": "active_current_not_found",
        }

    estimated_current = active_current.median()

    return {
        "estimated_discharge_current": estimated_current,
        "estimated_discharge_current_group": classify_current(estimated_current),
        "active_current_max": active_current.max(),
        "active_current_ratio": len(active_current) / len(valid_current),
        "current_estimation_error": "",
    }


def add_estimated_current_features(df):
    df = df.copy()
    file_col = find_file_column(df)

    if file_col is None:
        df["raw_file_name"] = np.nan
        df["estimated_discharge_current"] = np.nan
        df["estimated_discharge_current_group"] = np.nan
        df["active_current_max"] = np.nan
        df["active_current_ratio"] = np.nan
        df["current_estimation_error"] = "file_column_not_found"
        return df

    file_index = build_raw_file_index(RAW_DATA_DIR)

    raw_file_names = []
    feature_rows = []

    for _, row in df.iterrows():
        raw_file_name = os.path.basename(str(row[file_col]))
        raw_file_names.append(raw_file_name)

        file_path = file_index.get(raw_file_name)

        if file_path is None:
            feature_rows.append(
                {
                    "estimated_discharge_current": np.nan,
                    "estimated_discharge_current_group": np.nan,
                    "active_current_max": np.nan,
                    "active_current_ratio": np.nan,
                    "current_estimation_error": "raw_file_not_found",
                }
            )
            continue

        feature_rows.append(estimate_current_from_file(file_path))

    current_df = pd.DataFrame(feature_rows)

    df["raw_file_name"] = raw_file_names

    for col in current_df.columns:
        df[col] = current_df[col].values

    return df


# =========================
# 3. Ontology Features
# =========================

def merge_protocol_map(df, protocol_df):
    merged_df = df.merge(
        protocol_df,
        on="battery_id",
        how="left",
        validate="many_to_one",
    )

    missing_protocol = merged_df["protocol_group"].isna()

    if missing_protocol.any():
        missing_ids = sorted(merged_df.loc[missing_protocol, "battery_id"].unique())
        print("\nWarning: protocol map missing for battery IDs:")
        print(missing_ids)

    return merged_df


def add_time_features(df):
    df = df.copy()

    first_time = df.groupby("battery_id")["start_time"].transform("min")

    df["elapsed_time_hours"] = (df["start_time"] - first_time).dt.total_seconds() / 3600
    df["elapsed_time_days"] = df["elapsed_time_hours"] / 24

    elapsed_days_safe = df["elapsed_time_days"].clip(lower=MIN_ELAPSED_DAYS_FOR_CYCLE_RATE)
    df["cycle_per_day"] = df["cycle"] / elapsed_days_safe

    return df


def add_capacity_health_features(df):
    df = df.copy()

    valid_capacity = df["Capacity"].where(df["Capacity"] > MIN_VALID_CAPACITY)
    df["valid_capacity_for_initial"] = valid_capacity

    initial_capacity = (
        df.dropna(subset=["valid_capacity_for_initial"])
        .sort_values(["battery_id", "cycle", "start_time"])
        .groupby("battery_id")["valid_capacity_for_initial"]
        .first()
    )

    df["initial_capacity"] = df["battery_id"].map(initial_capacity)
    df["SOH"] = df["Capacity"] / df["initial_capacity"]
    df["capacity_fade"] = df["initial_capacity"] - df["Capacity"]
    df["capacity_fade_ratio"] = df["capacity_fade"] / df["initial_capacity"]

    cycle_safe = df["cycle"].replace(0, np.nan)
    elapsed_days_safe = df["elapsed_time_days"].replace(0, np.nan)

    df["capacity_fade_per_cycle"] = df["capacity_fade"] / cycle_safe
    df["capacity_fade_per_day"] = df["capacity_fade"] / elapsed_days_safe

    return df


def find_consecutive_eol_cycle(
    bdf,
    threshold_value,
    consecutive_count,
    allow_final_fallback=False,
):
    bdf = bdf.sort_values(["cycle", "start_time"]).copy()
    below_eol = (bdf["Capacity"] <= threshold_value).fillna(False).tolist()
    cycles = bdf["cycle"].tolist()

    for start_idx in range(0, len(below_eol) - consecutive_count + 1):
        window = below_eol[start_idx:start_idx + consecutive_count]

        if all(window):
            return cycles[start_idx]

    if allow_final_fallback and len(bdf) > 0:
        final_row = bdf.iloc[-1]

        if final_row["Capacity"] <= threshold_value:
            return final_row["cycle"]

    return np.nan


def add_eol_state_features(df):
    df = df.copy()

    df["eol_defined"] = df["eol_threshold"].notna()
    df["eol_tolerance_ah"] = EOL_TOLERANCE_AH
    df["eol_effective_threshold"] = df["eol_threshold"] + EOL_TOLERANCE_AH
    df.loc[~df["eol_defined"], "eol_effective_threshold"] = np.nan
    df["below_eol"] = (
        df["eol_defined"]
        & (df["Capacity"] <= df["eol_effective_threshold"])
    )
    df["capacity_margin_to_eol"] = df["Capacity"] - df["eol_effective_threshold"]
    df["eol_consecutive_count_used"] = EOL_CONSECUTIVE_COUNT

    eol_cycle_map = {}

    for battery_id, bdf in df.groupby("battery_id"):
        threshold = bdf["eol_effective_threshold"].dropna()

        if len(threshold) == 0:
            eol_cycle_map[battery_id] = np.nan
            continue

        threshold_value = threshold.iloc[0]
        sorted_bdf = bdf.sort_values(["cycle", "start_time"]).copy()

        if battery_id in RUL_DOCUMENTED_BATTERIES:
            near_eol = sorted_bdf[
                sorted_bdf["Capacity"] <= threshold_value
            ]

            if len(near_eol) > 0:
                eol_cycle_map[battery_id] = near_eol["cycle"].iloc[0]
                continue

        eol_cycle_map[battery_id] = find_consecutive_eol_cycle(
            bdf=sorted_bdf,
            threshold_value=threshold_value,
            consecutive_count=EOL_CONSECUTIVE_COUNT,
            allow_final_fallback=False,
        )

    df["eol_cycle_observed"] = df["battery_id"].map(eol_cycle_map)
    df["after_observed_eol"] = (
        df["eol_cycle_observed"].notna()
        & (df["cycle"] > df["eol_cycle_observed"])
    )

    return df


def add_current_feature_fallback(df):
    df = df.copy()

    df["model_discharge_current"] = df["estimated_discharge_current"]

    missing_estimated = df["model_discharge_current"].isna()
    df.loc[missing_estimated, "model_discharge_current"] = df.loc[
        missing_estimated,
        "nominal_discharge_current",
    ]

    df["model_discharge_current_group"] = df["estimated_discharge_current_group"]

    missing_group = df["model_discharge_current_group"].isna()
    df.loc[missing_group, "model_discharge_current_group"] = df.loc[
        missing_group,
        "discharge_current_type",
    ]

    return df


def add_protocol_interaction_features(df):
    df = df.copy()

    numeric_cols = [
        "ambient_temperature",
        "model_discharge_current",
        "Re",
        "Rct",
        "cutoff_voltage",
        "capacity_margin_to_eol",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["current_x_temperature"] = (
        df["model_discharge_current"] * df["ambient_temperature"]
    )
    df["current_x_cutoff_voltage"] = (
        df["model_discharge_current"] * df["cutoff_voltage"]
    )
    df["current_x_capacity_margin"] = (
        df["model_discharge_current"] * df["capacity_margin_to_eol"]
    )

    if "Re" in df.columns:
        df["Re_x_current"] = df["Re"] * df["model_discharge_current"]
        df["Re_x_temperature"] = df["Re"] * df["ambient_temperature"]

    if "Rct" in df.columns:
        df["Rct_x_current"] = df["Rct"] * df["model_discharge_current"]
        df["Rct_x_temperature"] = df["Rct"] * df["ambient_temperature"]

    return df


def build_ontology_features(base_df, protocol_df):
    df = merge_protocol_map(base_df, protocol_df)
    df = add_estimated_current_features(df)
    df = add_time_features(df)
    df = add_capacity_health_features(df)
    df = add_eol_state_features(df)
    df = add_current_feature_fallback(df)
    df = add_protocol_interaction_features(df)
    df = df.drop(
        columns=[
            col for col in DROP_PROTOCOL_SUMMARY_COLS
            if col in df.columns
        ]
    )

    df = df.sort_values(["battery_id", "cycle", "start_time"]).reset_index(drop=True)

    return df


# =========================
# 4. Summary
# =========================

def print_summary(df):
    print("\nOntology feature dataset shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(df["battery_id"].value_counts().sort_index())

    print("\nAnalysis role counts:")
    print(df["analysis_role"].value_counts(dropna=False))

    print("\nUsable for RUL row counts:")
    print(df["usable_for_rul"].value_counts(dropna=False))

    print("\nProtocol group row counts:")
    print(df["protocol_group"].value_counts(dropna=False))

    print("\nCurrent estimation errors:")
    print(df["current_estimation_error"].value_counts(dropna=False))

    print("\nMissing values in key features:")
    key_cols = [
        "Capacity",
        "SOH",
        "capacity_fade",
        "elapsed_time_days",
        "cycle_per_day",
        "ambient_temperature",
        "model_discharge_current",
        "cutoff_voltage",
        "eol_threshold",
        "Re",
        "Rct",
    ]

    existing_cols = [col for col in key_cols if col in df.columns]
    print(df[existing_cols].isna().sum())

    print("\nRUL candidate batteries:")
    print(sorted(df.loc[df["usable_for_rul"], "battery_id"].unique().tolist()))


# =========================
# 5. Main
# =========================

def main():
    base_df = load_base_dataset()
    protocol_df = load_protocol_map()

    ontology_df = build_ontology_features(base_df, protocol_df)

    print_summary(ontology_df)

    ontology_df.to_csv(OUTPUT_PATH, index=False)

    print("\nOntology feature dataset saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
