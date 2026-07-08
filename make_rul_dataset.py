import numpy as np
import pandas as pd


# =========================
# 0. Settings
# =========================

INPUT_PATH = "battery_ontology_features.csv"
OUTPUT_PATH = "battery_rul_dataset.csv"

GROUP_COL = "battery_id"
TARGET_COL = "RUL"
MIN_ROWS_PER_BATTERY = 10

# RUL label 생성에 직접 필요한 컬럼입니다.
REQUIRED_COLS = [
    "battery_id",
    "cycle",
    "start_time",
    "Capacity",
    "usable_for_rul",
    "eol_threshold",
    "eol_effective_threshold",
    "eol_cycle_observed",
    "after_observed_eol",
]

# 모델 입력 후보 feature입니다.
# eol_cycle_observed, below_eol, after_observed_eol 같은 label 관련 컬럼은
# 모델 feature에 넣지 않습니다.
FEATURE_COLS = [
    "cycle",
    "Capacity",
    "SOH",
    "capacity_fade",
    "capacity_fade_ratio",
    "elapsed_time_days",
    "cycle_per_day",
    "ambient_temperature",
    "model_discharge_current",
    "model_discharge_current_group",
    "cutoff_voltage",
    "eol_effective_threshold",
    "capacity_margin_to_eol",
    "current_x_temperature",
    "current_x_cutoff_voltage",
    "current_x_capacity_margin",
    "Re_x_current",
    "Re_x_temperature",
    "Rct_x_current",
    "Rct_x_temperature",
    "protocol_group",
    "discharge_method",
]

# Re/Rct는 EDA상 핵심 feature 여부가 애매하므로 보류 feature로 포함합니다.
# train_model.py에서 넣은 모델/뺀 모델을 비교하면 됩니다.
OPTIONAL_FEATURE_COLS = [
    "Re",
    "Rct",
]


# =========================
# 1. Load
# =========================

def load_ontology_features():
    df = pd.read_csv(INPUT_PATH)

    missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]

    if missing_cols:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_cols}")

    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")

    numeric_cols = [
        "cycle",
        "Capacity",
        "SOH",
        "capacity_fade",
        "capacity_fade_ratio",
        "elapsed_time_days",
        "cycle_per_day",
        "ambient_temperature",
        "model_discharge_current",
        "cutoff_voltage",
        "eol_threshold",
        "eol_effective_threshold",
        "eol_cycle_observed",
        "Re",
        "Rct",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["usable_for_rul"] = df["usable_for_rul"].astype(bool)

    if "after_observed_eol" in df.columns:
        df["after_observed_eol"] = df["after_observed_eol"].astype(bool)

    return df


# =========================
# 2. Filter RUL-usable Rows
# =========================

def filter_rul_rows(df):
    rul_df = df.copy()

    # 1. EDA에서 RUL 학습 가능하다고 판단한 배터리만 사용
    rul_df = rul_df[rul_df["usable_for_rul"]].copy()

    # 2. 관측된 EOL cycle이 있어야 RUL label을 만들 수 있음
    rul_df = rul_df[rul_df["eol_cycle_observed"].notna()].copy()

    # 3. EOL 이후 row는 RUL 예측 학습에서 제외
    rul_df = rul_df[~rul_df["after_observed_eol"]].copy()

    # 4. cycle, capacity 등 핵심 값 결측 제거
    rul_df = rul_df.dropna(
        subset=[
            "battery_id",
            "cycle",
            "Capacity",
            "eol_cycle_observed",
        ]
    ).copy()

    return rul_df


# =========================
# 3. Create RUL Label
# =========================

def add_rul_label(rul_df):
    rul_df = rul_df.copy()

    rul_df[TARGET_COL] = rul_df["eol_cycle_observed"] - rul_df["cycle"]

    # 이론상 filter 후 음수가 없어야 하지만, 안전하게 제거합니다.
    rul_df = rul_df[rul_df[TARGET_COL] >= 0].copy()

    rul_df[TARGET_COL] = rul_df[TARGET_COL].astype(int)

    return rul_df


# =========================
# 4. Filter Batteries with Too Few RUL Rows
# =========================

def filter_short_trajectories(rul_df):
    rul_df = rul_df.copy()

    row_counts = rul_df["battery_id"].value_counts()
    valid_batteries = row_counts[
        row_counts >= MIN_ROWS_PER_BATTERY
    ].index

    excluded_batteries = row_counts[
        row_counts < MIN_ROWS_PER_BATTERY
    ].sort_index()

    if len(excluded_batteries) > 0:
        print(
            f"\nRUL row가 {MIN_ROWS_PER_BATTERY}개 미만이라 제외한 배터리:"
        )
        print(excluded_batteries)

    rul_df = rul_df[rul_df["battery_id"].isin(valid_batteries)].copy()

    return rul_df


# =========================
# 5. Select Final Columns
# =========================

def build_final_rul_dataset(rul_df):
    available_feature_cols = [
        col for col in FEATURE_COLS + OPTIONAL_FEATURE_COLS
        if col in rul_df.columns
    ]

    meta_cols = [
        "battery_id",
        "start_time",
        "eol_threshold",
        "eol_effective_threshold",
        "eol_cycle_observed",
        "analysis_role",
        "exclude_reason",
    ]

    available_meta_cols = [
        col for col in meta_cols
        if col in rul_df.columns
    ]

    final_cols = (
        available_meta_cols
        + available_feature_cols
        + [TARGET_COL]
    )
    final_cols = list(dict.fromkeys(final_cols))

    final_df = rul_df[final_cols].copy()
    final_df = final_df.sort_values(["battery_id", "cycle"]).reset_index(drop=True)

    return final_df


# =========================
# 6. Summary
# =========================

def print_summary(final_df, source_df):
    print("\nSource ontology dataset shape:")
    print(source_df.shape)

    print("\nRUL dataset shape:")
    print(final_df.shape)

    print("\nRUL 학습에 사용된 배터리:")
    print(sorted(final_df["battery_id"].unique().tolist()))

    print("\n배터리별 RUL 데이터 개수:")
    print(final_df["battery_id"].value_counts().sort_index())

    print("\nRUL range by battery:")
    print(
        final_df.groupby("battery_id")[TARGET_COL]
        .agg(["min", "max", "count"])
        .sort_index()
    )

    print("\nMissing values:")
    print(final_df.isna().sum())

    if "protocol_group" in final_df.columns:
        print("\nProtocol group counts:")
        print(final_df["protocol_group"].value_counts(dropna=False))


# =========================
# 7. Main
# =========================

def main():
    source_df = load_ontology_features()
    rul_rows = filter_rul_rows(source_df)
    rul_rows = add_rul_label(rul_rows)
    rul_rows = filter_short_trajectories(rul_rows)
    final_df = build_final_rul_dataset(rul_rows)

    print_summary(final_df, source_df)

    final_df.to_csv(OUTPUT_PATH, index=False)

    print("\nRUL dataset 저장 완료:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
