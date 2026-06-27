import pandas as pd
import numpy as np
import re
from datetime import datetime

# =========================
# 0. 설정
# =========================

METADATA_PATH = "metadata.csv"

OUTPUT_PATH = "battery_discharge_impedance_dataset.csv"
RUL_OUTPUT_PATH = "battery_rul_dataset.csv"
EOL_SUMMARY_PATH = "battery_eol_summary.csv"
QUALITY_SUMMARY_PATH = "battery_quality_summary.csv"

EXCLUDE_BATTERIES = ["B0049", "B0050", "B0051", "B0052"]

EOL_14_BATTERIES = [
    "B0005", "B0006", "B0007", "B0018",
    "B0041", "B0042", "B0043", "B0044",
    "B0045", "B0046", "B0047", "B0048",
    "B0053", "B0054", "B0055", "B0056"
]

EOL_16_BATTERIES = [
    "B0033", "B0034", "B0036",
    "B0038", "B0039", "B0040"
]

FALLBACK_INITIAL_CAPACITY_MIN = 1.0

CAPACITY_ZERO_THRESHOLD = 0.1
LONG_ZERO_RUN_MIN = 3
MIN_VALID_START_WINDOW = 3
EOL_CONFIRM_WINDOW = 3


def get_eol_threshold(battery_id):
    if battery_id in EOL_14_BATTERIES:
        return 1.4
    elif battery_id in EOL_16_BATTERIES:
        return 1.6
    else:
        return np.nan


def parse_start_time(value):
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()

    parsed = pd.to_datetime(text, errors="coerce")
    if not pd.isna(parsed):
        return parsed

    nums = re.findall(r"\d+(?:\.\d+)?", text)

    if len(nums) >= 6:
        year = int(float(nums[0]))
        month = int(float(nums[1]))
        day = int(float(nums[2]))
        hour = int(float(nums[3]))
        minute = int(float(nums[4]))
        second_float = float(nums[5])

        second = int(second_float)
        microsecond = int(round((second_float - second) * 1_000_000))

        try:
            return datetime(
                year,
                month,
                day,
                hour,
                minute,
                second,
                microsecond
            )
        except ValueError:
            return pd.NaT

    return pd.NaT


def find_low_capacity_runs(df, threshold=0.1):
    is_low = (df["Capacity"] <= threshold).reset_index(drop=True)

    runs = []
    start = None

    for i, flag in enumerate(is_low):
        if flag and start is None:
            start = i

        if start is not None and ((not flag) or i == len(is_low) - 1):
            end = i if flag and i == len(is_low) - 1 else i - 1
            runs.append({
                "start_idx": start,
                "end_idx": end,
                "length": end - start + 1
            })
            start = None

    return runs


def has_recovery_after_run(df, run, recovery_threshold):
    after = df.iloc[run["end_idx"] + 1:]

    if len(after) == 0:
        return False

    return (after["Capacity"] > recovery_threshold).any()


def find_valid_start_idx(capacity_series, threshold, window_size):
    capacity_series = capacity_series.reset_index(drop=True)

    if len(capacity_series) < window_size:
        valid_idx = capacity_series[capacity_series > threshold].index

        if len(valid_idx) == 0:
            return None

        return int(valid_idx[0])

    for i in range(len(capacity_series) - window_size + 1):
        window = capacity_series.iloc[i:i + window_size]

        if (window > threshold).all():
            return i

    return None


def find_confirmed_eol_cycle(df, eol_threshold, window_size=3):
    df = df.sort_values("cycle").reset_index(drop=True)

    if len(df) < window_size:
        eol_rows = df[df["Capacity"] <= eol_threshold]

        if len(eol_rows) == 0:
            return np.nan

        return eol_rows["cycle"].iloc[0]

    for i in range(len(df) - window_size + 1):
        window = df.loc[i:i + window_size - 1, "Capacity"]

        if (window <= eol_threshold).all():
            return df.loc[i, "cycle"]

    return np.nan


# =========================
# 1. 데이터 읽기
# =========================

battery = pd.read_csv(METADATA_PATH)

battery["row_order"] = np.arange(len(battery))

if "start_time" in battery.columns:
    battery["start_time"] = battery["start_time"].apply(parse_start_time)

print("\nstart_time parsing 확인:")
print("start_time NaT 개수:", battery["start_time"].isna().sum())

battery_ids = [
    b for b in battery["battery_id"].unique()
    if b not in EXCLUDE_BATTERIES
]

all_datasets = []
quality_results = []

# =========================
# 2. 배터리별 discharge 기준 cycle 생성 + impedance 병합
# =========================

for battery_id in battery_ids:

    b = battery[
        battery["battery_id"] == battery_id
    ].copy()

    b = b.sort_values("row_order").reset_index(drop=True)

    eol_threshold = get_eol_threshold(battery_id)

    if not np.isnan(eol_threshold):
        normal_capacity_threshold = eol_threshold
    else:
        normal_capacity_threshold = FALLBACK_INITIAL_CAPACITY_MIN

    # -------------------------
    # discharge 데이터
    # -------------------------
    discharge = b[
        b["type"] == "discharge"
    ].copy()

    discharge["Capacity"] = pd.to_numeric(
        discharge["Capacity"],
        errors="coerce"
    )

    discharge = discharge.dropna(
        subset=["Capacity"]
    ).copy()

    if len(discharge) == 0:
        continue

    discharge = discharge.sort_values("row_order").reset_index(drop=True)

    # -------------------------
    # Capacity <= 0.1 구간 진단
    # -------------------------
    low_runs = find_low_capacity_runs(
        discharge,
        threshold=CAPACITY_ZERO_THRESHOLD
    )

    long_low_runs = [
        run for run in low_runs
        if run["length"] >= LONG_ZERO_RUN_MIN
    ]

    long_low_run_with_recovery = False

    for run in long_low_runs:
        if has_recovery_after_run(
            discharge,
            run,
            recovery_threshold=normal_capacity_threshold
        ):
            long_low_run_with_recovery = True

    n_low_capacity = (discharge["Capacity"] <= CAPACITY_ZERO_THRESHOLD).sum()

    if n_low_capacity > 0:
        print(
            f"{battery_id}: "
            f"Capacity <= {CAPACITY_ZERO_THRESHOLD} 값 {n_low_capacity}개 발견"
        )

    if long_low_run_with_recovery:
        print(
            f"{battery_id}: "
            f"연속 low-capacity 구간 이후 정상 capacity 회복 감지. "
            f"RUL 학습용에서는 제외 권장."
        )

    # Capacity <= 0.1은 측정 이상치/비정상 discharge로 제거
    discharge = discharge[
        discharge["Capacity"] > CAPACITY_ZERO_THRESHOLD
    ].copy()

    if len(discharge) == 0:
        continue

    discharge = discharge.sort_values("row_order").reset_index(drop=True)

    # -------------------------
    # 초반 비정상 capacity 제거
    # -------------------------
    first_valid_idx = find_valid_start_idx(
        discharge["Capacity"],
        threshold=normal_capacity_threshold,
        window_size=MIN_VALID_START_WINDOW
    )

    if first_valid_idx is None:
        print(
            f"{battery_id}: "
            f"초기 정상 capacity 구간을 찾지 못해 제외 "
            f"(연속 {MIN_VALID_START_WINDOW}개 Capacity > {normal_capacity_threshold})"
        )
        continue

    if first_valid_idx > 0:
        removed_part = discharge.loc[
            :first_valid_idx - 1,
            "Capacity"
        ].tolist()

        valid_window = discharge.loc[
            first_valid_idx:first_valid_idx + MIN_VALID_START_WINDOW - 1,
            "Capacity"
        ].tolist()

        print(
            f"{battery_id}: "
            f"초반 비정상 capacity {first_valid_idx}개 제거 "
            f"(첫 정상 window={valid_window}, 제거값={removed_part})"
        )

    discharge = discharge.loc[first_valid_idx:].copy()
    discharge = discharge.reset_index(drop=True)

    if len(discharge) == 0:
        continue

    # -------------------------
    # discharge 기준 cycle 정의
    # -------------------------
    discharge = discharge.sort_values("row_order").reset_index(drop=True)
    discharge["cycle"] = np.arange(1, len(discharge) + 1)

    capacity_by_cycle = discharge[
        [
            "battery_id",
            "cycle",
            "start_time",
            "ambient_temperature",
            "Capacity"
        ]
    ].copy()

    if battery_id == "B0005":
        print("\n[B0005 discharge 기준 cycle 확인]")
        print(
            capacity_by_cycle[
                ["cycle", "start_time", "Capacity"]
            ].head(10)
        )

    # -------------------------
    # impedance 데이터
    # -------------------------
    impedance = b[
        b["type"] == "impedance"
    ].copy()

    impedance["Re"] = pd.to_numeric(
        impedance["Re"],
        errors="coerce"
    )

    impedance["Rct"] = pd.to_numeric(
        impedance["Rct"],
        errors="coerce"
    )

    impedance = impedance.dropna(
        subset=["Re", "Rct", "start_time"]
    ).copy()

    impedance = impedance.sort_values("start_time").reset_index(drop=True)

    # -------------------------
    # impedance를 이후 가장 가까운 discharge cycle에 병합
    # -------------------------
    if len(impedance) > 0:

        discharge_cycle_map = capacity_by_cycle[
            ["cycle", "start_time"]
        ].dropna(
            subset=["start_time"]
        ).copy()

        discharge_cycle_map = discharge_cycle_map.sort_values(
            "start_time"
        ).reset_index(drop=True)

        if len(discharge_cycle_map) > 0:

            impedance_matched = pd.merge_asof(
                impedance.sort_values("start_time"),
                discharge_cycle_map,
                on="start_time",
                direction="forward"
            )

            impedance_matched = impedance_matched.dropna(
                subset=["cycle"]
            ).copy()

            impedance_matched["cycle"] = impedance_matched["cycle"].astype(int)

            impedance_by_cycle = (
                impedance_matched
                .groupby("cycle", as_index=False)
                .agg({
                    "Re": "mean",
                    "Rct": "mean"
                })
            )

        else:
            impedance_by_cycle = pd.DataFrame(
                columns=["cycle", "Re", "Rct"]
            )

    else:
        impedance_by_cycle = pd.DataFrame(
            columns=["cycle", "Re", "Rct"]
        )

    # -------------------------
    # discharge 기준 merge
    # -------------------------
    dataset = pd.merge(
        capacity_by_cycle.drop(columns=["start_time"]),
        impedance_by_cycle,
        on="cycle",
        how="left"
    )

    dataset["has_long_low_capacity_recovery"] = long_low_run_with_recovery

    all_datasets.append(dataset)

    quality_results.append({
        "battery_id": battery_id,
        "raw_discharge_count": len(b[b["type"] == "discharge"]),
        "clean_discharge_count": len(dataset),
        "n_low_capacity_le_0_1": int(n_low_capacity),
        "n_low_capacity_runs": len(low_runs),
        "n_long_low_capacity_runs": len(long_low_runs),
        "long_low_capacity_recovery": long_low_run_with_recovery,
        "rul_training_recommended": not long_low_run_with_recovery
    })


# =========================
# 3. 전체 데이터셋 생성
# =========================

if len(all_datasets) == 0:
    raise ValueError(
        "생성된 dataset이 없습니다. "
        "metadata.csv의 battery_id, type, Capacity, start_time 컬럼을 확인하세요."
    )

all_dataset = pd.concat(
    all_datasets,
    ignore_index=True
)

quality_df = pd.DataFrame(quality_results)

# =========================
# 4. 확인 및 저장
# =========================

summary = (
    all_dataset
    .groupby("battery_id")
    .agg(
        n_samples=("cycle", "count"),
        max_cycle=("cycle", "max"),
        first_capacity=("Capacity", "first"),
        max_capacity=("Capacity", "max"),
        min_capacity=("Capacity", "min"),
        last_capacity=("Capacity", "last"),
        n_missing_Re=("Re", lambda x: x.isna().sum()),
        n_missing_Rct=("Rct", lambda x: x.isna().sum()),
        has_long_low_capacity_recovery=(
            "has_long_low_capacity_recovery",
            "max"
        )
    )
    .reset_index()
)

print("\n전체 데이터셋 shape:")
print(all_dataset.shape)

print("\n배터리별 요약:")
print(summary)

print("\n품질 요약:")
print(quality_df)

print("\n전체 결측치:")
print(all_dataset.isna().sum())

all_dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

quality_df.to_csv(
    QUALITY_SUMMARY_PATH,
    index=False
)

print(f"\n저장 완료: {OUTPUT_PATH}")
print(f"품질 요약 저장 완료: {QUALITY_SUMMARY_PATH}")


# =========================
# 5. B0005 확인
# =========================

df_b0005 = all_dataset[
    all_dataset["battery_id"] == "B0005"
].copy()

if len(df_b0005) > 0:
    print("\nB0005 head:")
    print(df_b0005[["cycle", "Capacity", "Re", "Rct"]].head(10))

    print("\nB0005 첫 번째 cycle 확인:")
    print(df_b0005[["cycle", "Capacity", "Re", "Rct"]].iloc[0])

    print("\nB0005 확인:")
    print("첫 번째 Capacity:", df_b0005["Capacity"].iloc[0])
    print("n_samples:", len(df_b0005))
    print("max_cycle:", df_b0005["cycle"].max())
    print("missing Re:", df_b0005["Re"].isna().sum())
    print("missing Rct:", df_b0005["Rct"].isna().sum())


# =========================
# 6. EOL 생성
# =========================

eol_results = []

for battery_id in sorted(all_dataset["battery_id"].unique()):

    df = all_dataset[
        all_dataset["battery_id"] == battery_id
    ].copy()

    df = df.sort_values("cycle").reset_index(drop=True)

    initial_capacity = df["Capacity"].iloc[0]
    eol_threshold = get_eol_threshold(battery_id)

    quality_row = quality_df[
        quality_df["battery_id"] == battery_id
    ]

    if len(quality_row) > 0:
        long_low_capacity_recovery = bool(
            quality_row["long_low_capacity_recovery"].iloc[0]
        )
        rul_training_recommended = bool(
            quality_row["rul_training_recommended"].iloc[0]
        )
    else:
        long_low_capacity_recovery = False
        rul_training_recommended = True

    if np.isnan(eol_threshold):
        eol_results.append({
            "battery_id": battery_id,
            "initial_capacity": initial_capacity,
            "eol_threshold": np.nan,
            "eol_defined": False,
            "eol_cycle": np.nan,
            "eol_reached": False,
            "max_cycle": df["cycle"].max(),
            "last_capacity": df["Capacity"].iloc[-1],
            "min_capacity": df["Capacity"].min(),
            "n_samples": len(df),
            "long_low_capacity_recovery": long_low_capacity_recovery,
            "rul_training_recommended": False
        })
        continue

    eol_cycle = find_confirmed_eol_cycle(
        df,
        eol_threshold,
        window_size=EOL_CONFIRM_WINDOW
    )

    if np.isnan(eol_cycle):
        eol_reached = False
    else:
        eol_reached = True

    eol_results.append({
        "battery_id": battery_id,
        "initial_capacity": initial_capacity,
        "eol_threshold": eol_threshold,
        "eol_cycle": eol_cycle,
        "eol_defined": True,
        "eol_reached": eol_reached,
        "max_cycle": df["cycle"].max(),
        "last_capacity": df["Capacity"].iloc[-1],
        "min_capacity": df["Capacity"].min(),
        "n_samples": len(df),
        "long_low_capacity_recovery": long_low_capacity_recovery,
        "rul_training_recommended": rul_training_recommended
    })

eol_df = pd.DataFrame(eol_results)

eol_df["status"] = np.where(
    eol_df["eol_reached"],
    "Reached EOL",
    "Not reached EOL"
)

eol_df["capacity_gap_to_eol"] = (
    eol_df["last_capacity"] - eol_df["eol_threshold"]
)

eol_df["cycle_after_eol"] = (
    eol_df["max_cycle"] - eol_df["eol_cycle"]
)

print("\nEOL 도달 여부 요약:")
print(
    eol_df[
        [
            "battery_id",
            "initial_capacity",
            "eol_threshold",
            "eol_cycle",
            "max_cycle",
            "last_capacity",
            "capacity_gap_to_eol",
            "cycle_after_eol",
            "status",
            "long_low_capacity_recovery",
            "rul_training_recommended"
        ]
    ]
)

print("\nEOL 도달 배터리 수:")
print(eol_df["eol_reached"].value_counts())

print("\nRUL 학습 권장 여부:")
print(eol_df["rul_training_recommended"].value_counts())

eol_df.to_csv(
    EOL_SUMMARY_PATH,
    index=False
)

print(f"\nEOL summary 저장 완료: {EOL_SUMMARY_PATH}")


# =========================
# 7. RUL dataset 생성
# =========================

valid_batteries = eol_df[
    (eol_df["eol_defined"] == True) &
    (eol_df["eol_reached"] == True) &
    (eol_df["rul_training_recommended"] == True)
]["battery_id"].tolist()

rul_dataset = all_dataset[
    all_dataset["battery_id"].isin(valid_batteries)
].copy()

rul_dataset = rul_dataset.merge(
    eol_df[
        [
            "battery_id",
            "initial_capacity",
            "eol_threshold",
            "eol_cycle"
        ]
    ],
    on="battery_id",
    how="left"
)

rul_dataset["RUL"] = (
    rul_dataset["eol_cycle"] - rul_dataset["cycle"]
)

# EOL 이후 데이터 제거
rul_dataset = rul_dataset[
    rul_dataset["RUL"] >= 0
].copy()

rul_dataset.to_csv(
    RUL_OUTPUT_PATH,
    index=False
)

print("\nRUL dataset 저장 완료:")
print(RUL_OUTPUT_PATH)
print("RUL dataset shape:", rul_dataset.shape)

print("\nRUL 학습에 사용된 배터리:")
print(sorted(valid_batteries))

print("\n배터리별 RUL 데이터 개수:")
print(
    rul_dataset["battery_id"]
    .value_counts()
    .sort_index()
)