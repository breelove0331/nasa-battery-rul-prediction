import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# 0. Settings
# =========================

METADATA_PATH = "metadata.csv"

# If csv files are stored under a specific folder, set it here.
# Example: DATA_ROOT = "data"
DATA_ROOT = "."

OUTPUT_PATH = "battery_voltage_recovery_features.csv"

DISCHARGE_TYPE_NAME = "discharge"

VOLTAGE_COL = "Voltage_measured"
CURRENT_COL = "Current_measured"
TEMP_COL = "Temperature_measured"
TIME_COL = "Time"

RECOVERY_RATIO = 0.9
INITIAL_SLOPE_POINTS = 5

FILE_PATH_CANDIDATES = [
    "file_path",
    "filepath",
    "path",
    "filename",
    "file_name",
    "data_file",
    "csv_file",
]


# =========================
# 1. Helpers
# =========================

def find_file_column(metadata):
    for col in FILE_PATH_CANDIDATES:
        if col in metadata.columns:
            return col

    raise ValueError(
        "metadata.csv에서 csv 파일 경로 컬럼을 찾지 못했습니다. "
        f"가능한 컬럼명: {FILE_PATH_CANDIDATES}"
    )


def resolve_csv_path(raw_path, data_root="."):
    if pd.isna(raw_path):
        return None

    raw_path = str(raw_path).strip()
    if raw_path == "":
        return None

    path = Path(raw_path)

    if path.exists():
        return path

    root_path = Path(data_root) / raw_path
    if root_path.exists():
        return root_path

    if path.suffix.lower() != ".csv":
        csv_path = Path(str(path) + ".csv")
        if csv_path.exists():
            return csv_path

        root_csv_path = Path(data_root) / (raw_path + ".csv")
        if root_csv_path.exists():
            return root_csv_path

    return root_path


def normalize_cycle_csv(df):
    expected_cols = [
        VOLTAGE_COL,
        CURRENT_COL,
        TEMP_COL,
        "Current_load",
        "Voltage_load",
        TIME_COL,
    ]

    if set([VOLTAGE_COL, CURRENT_COL, TIME_COL]).issubset(df.columns):
        return df.copy()

    # Some NASA-derived csv files have no header.
    if df.shape[1] >= 6:
        renamed = df.iloc[:, :6].copy()
        renamed.columns = expected_cols
        return renamed

    raise ValueError(
        "cycle csv에서 필요한 컬럼을 찾지 못했습니다. "
        f"필수 컬럼: {VOLTAGE_COL}, {CURRENT_COL}, {TIME_COL}"
    )


def read_cycle_csv(file_path):
    try:
        df = pd.read_csv(file_path)
        df = normalize_cycle_csv(df)
    except Exception:
        df = pd.read_csv(file_path, header=None)
        df = normalize_cycle_csv(df)

    for col in [VOLTAGE_COL, CURRENT_COL, TEMP_COL, TIME_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[VOLTAGE_COL, CURRENT_COL, TIME_COL]).copy()
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    return df


def extract_voltage_recovery_features(file_path):
    df = read_cycle_csv(file_path)

    if len(df) < 3:
        return {
            "recovery_feature_available": False,
            "recovery_error": "too_few_rows",
        }

    voltage = df[VOLTAGE_COL]
    time = df[TIME_COL]

    recovery_start_idx = int(voltage.idxmin())

    if recovery_start_idx >= len(df) - 1:
        return {
            "recovery_feature_available": False,
            "recovery_error": "min_voltage_at_last_row",
            "v_recovery_start": float(voltage.iloc[recovery_start_idx]),
            "t_recovery_start_sec": float(time.iloc[recovery_start_idx]),
        }

    recovery_df = df.loc[recovery_start_idx:].copy()
    recovery_df = recovery_df.reset_index(drop=True)

    t_start = recovery_df[TIME_COL].iloc[0]
    v_start = recovery_df[VOLTAGE_COL].iloc[0]

    t_final = recovery_df[TIME_COL].iloc[-1]
    v_final = recovery_df[VOLTAGE_COL].iloc[-1]

    max_idx = int(recovery_df[VOLTAGE_COL].idxmax())
    t_max = recovery_df.loc[max_idx, TIME_COL]
    v_max = recovery_df.loc[max_idx, VOLTAGE_COL]

    recovery_duration_sec = t_final - t_start
    voltage_recovery_final = v_final - v_start
    voltage_recovery_max = v_max - v_start
    time_to_recovery_max_sec = t_max - t_start

    if voltage_recovery_max > 0:
        target_voltage = v_start + RECOVERY_RATIO * voltage_recovery_max
        reached = recovery_df[
            recovery_df[VOLTAGE_COL] >= target_voltage
        ].copy()

        if len(reached) > 0:
            recovery_time_90_sec = reached[TIME_COL].iloc[0] - t_start
        else:
            recovery_time_90_sec = np.nan
    else:
        recovery_time_90_sec = np.nan

    slope_end_idx = min(INITIAL_SLOPE_POINTS, len(recovery_df) - 1)
    dt = recovery_df.loc[slope_end_idx, TIME_COL] - t_start
    dv = recovery_df.loc[slope_end_idx, VOLTAGE_COL] - v_start

    if dt > 0:
        recovery_slope_initial = dv / dt
    else:
        recovery_slope_initial = np.nan

    time_after_start = recovery_df[TIME_COL] - t_start
    voltage_above_start = recovery_df[VOLTAGE_COL] - v_start
    recovery_area = np.trapz(voltage_above_start, time_after_start)

    return {
        "recovery_feature_available": True,
        "recovery_error": "",
        "t_recovery_start_sec": float(t_start),
        "t_recovery_final_sec": float(t_final),
        "recovery_duration_sec": float(recovery_duration_sec),
        "v_recovery_start": float(v_start),
        "v_recovery_final": float(v_final),
        "v_recovery_max": float(v_max),
        "voltage_recovery_final": float(voltage_recovery_final),
        "voltage_recovery_max": float(voltage_recovery_max),
        "time_to_recovery_max_sec": float(time_to_recovery_max_sec),
        "recovery_time_90_sec": (
            float(recovery_time_90_sec)
            if not pd.isna(recovery_time_90_sec)
            else np.nan
        ),
        "recovery_slope_initial": (
            float(recovery_slope_initial)
            if not pd.isna(recovery_slope_initial)
            else np.nan
        ),
        "recovery_area": float(recovery_area),
        "n_cycle_rows": int(len(df)),
        "n_recovery_rows": int(len(recovery_df)),
    }


def main():
    metadata = pd.read_csv(METADATA_PATH)
    metadata["metadata_row_order"] = np.arange(len(metadata))

    file_col = find_file_column(metadata)

    discharge_meta = metadata[
        metadata["type"].astype(str).str.lower() == DISCHARGE_TYPE_NAME
    ].copy()

    results = []

    print("metadata shape:", metadata.shape)
    print("file column:", file_col)
    print("discharge rows:", len(discharge_meta))

    for _, row in discharge_meta.iterrows():
        battery_id = row.get("battery_id", np.nan)
        raw_file_path = row.get(file_col, np.nan)
        csv_path = resolve_csv_path(raw_file_path, data_root=DATA_ROOT)

        base_result = {
            "battery_id": battery_id,
            "metadata_row_order": row["metadata_row_order"],
            "metadata_file_value": raw_file_path,
            "resolved_file_path": str(csv_path) if csv_path is not None else "",
            "Capacity": row.get("Capacity", np.nan),
            "ambient_temperature": row.get("ambient_temperature", np.nan),
            "start_time": row.get("start_time", np.nan),
        }

        if csv_path is None or not Path(csv_path).exists():
            base_result.update({
                "recovery_feature_available": False,
                "recovery_error": "file_not_found",
            })
            results.append(base_result)
            continue

        try:
            features = extract_voltage_recovery_features(csv_path)
        except Exception as exc:
            features = {
                "recovery_feature_available": False,
                "recovery_error": str(exc),
            }

        base_result.update(features)
        results.append(base_result)

    feature_df = pd.DataFrame(results)

    feature_df.to_csv(OUTPUT_PATH, index=False)

    print("\nVoltage recovery feature 저장 완료:")
    print(OUTPUT_PATH)
    print("shape:", feature_df.shape)

    print("\nfeature 생성 가능 여부:")
    print(feature_df["recovery_feature_available"].value_counts(dropna=False))

    if "recovery_error" in feature_df.columns:
        print("\nrecovery_error 요약:")
        print(feature_df["recovery_error"].value_counts(dropna=False).head(20))

    if "battery_id" in feature_df.columns:
        print("\n배터리별 feature 생성 개수:")
        print(
            feature_df[
                feature_df["recovery_feature_available"] == True
            ]["battery_id"]
            .value_counts()
            .sort_index()
        )


if __name__ == "__main__":
    main()
