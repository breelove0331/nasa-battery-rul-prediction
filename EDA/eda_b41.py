import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 0. Settings
# =========================

DATA_PATH = "battery_discharge_impedance_dataset.csv"
RAW_DATA_DIR = "data"
OUTPUT_DIR = "figures"
OUTPUT_NAME = "eda_b0041_b0044_protocol_check.png"

TARGET_GROUP_NAME = "B0041_B0042_B0043_B0044_mixed_load_low_temp"
TARGET_BATTERIES = ["B0041", "B0042", "B0043", "B0044"]

GROUP_DESCRIPTION = (
    "Documented as 4C / multiple fixed load current levels 1A and 4A"
)

CUTOFF_VOLTAGE_MAP = {
    "B0041": 2.0,
    "B0042": 2.2,
    "B0043": 2.5,
    "B0044": 2.7,
}

EOL_THRESHOLD = 1.4
EXPECTED_TEMPERATURE = 4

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

REST_CURRENT_THRESHOLD = 0.1


# =========================
# 1. Load and Prepare
# =========================

def load_dataset():
    df = pd.read_csv(DATA_PATH)

    required_cols = [
        "battery_id",
        "cycle",
        "start_time",
        "Capacity",
        "ambient_temperature",
    ]

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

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

    df = df[df["battery_id"].isin(TARGET_BATTERIES)].copy()
    df = df.dropna(subset=["battery_id", "cycle", "start_time", "Capacity"]).copy()
    df = df.sort_values(["battery_id", "start_time", "cycle"]).reset_index(drop=True)

    first_time = df.groupby("battery_id")["start_time"].transform("min")
    df["elapsed_time_hours"] = (df["start_time"] - first_time).dt.total_seconds() / 3600
    df["elapsed_time_days"] = df["elapsed_time_hours"] / 24

    df["cutoff_voltage"] = df["battery_id"].map(CUTOFF_VOLTAGE_MAP)
    df["eol_threshold"] = EOL_THRESHOLD
    df["documented_temperature"] = EXPECTED_TEMPERATURE
    df["documented_discharge_method"] = "multiple_fixed_load_1A_4A"

    return df


def find_file_column(df):
    for col in FILE_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


# =========================
# 2. Raw CSV Current Check
# =========================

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

    candidates = np.array([1.0, 4.0])
    nearest = candidates[np.argmin(np.abs(candidates - estimated_current))]

    return f"{nearest:.0f}A"


def estimate_current_features_from_file(file_path):
    try:
        raw_df = pd.read_csv(file_path)
    except Exception as exc:
        return {
            "active_current_median": np.nan,
            "active_current_max": np.nan,
            "active_current_group": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": f"read_error: {exc}",
        }

    current_col = find_current_column(raw_df)

    if current_col is None:
        return {
            "active_current_median": np.nan,
            "active_current_max": np.nan,
            "active_current_group": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": "current_column_not_found",
        }

    current = pd.to_numeric(raw_df[current_col], errors="coerce").abs()
    valid_current = current.dropna()

    if len(valid_current) == 0:
        return {
            "active_current_median": np.nan,
            "active_current_max": np.nan,
            "active_current_group": np.nan,
            "active_current_ratio": np.nan,
            "current_estimation_error": "valid_current_not_found",
        }

    active_current = valid_current[valid_current > REST_CURRENT_THRESHOLD]

    if len(active_current) == 0:
        return {
            "active_current_median": np.nan,
            "active_current_max": np.nan,
            "active_current_group": np.nan,
            "active_current_ratio": 0.0,
            "current_estimation_error": "active_current_not_found",
        }

    active_current_median = active_current.median()

    return {
        "active_current_median": active_current_median,
        "active_current_max": active_current.max(),
        "active_current_group": classify_current(active_current_median),
        "active_current_ratio": len(active_current) / len(valid_current),
        "current_estimation_error": "",
    }


def add_current_features(df):
    df = df.copy()

    file_col = find_file_column(df)

    if file_col is None:
        df["raw_file_name"] = np.nan
        df["active_current_median"] = np.nan
        df["active_current_max"] = np.nan
        df["active_current_group"] = np.nan
        df["active_current_ratio"] = np.nan
        df["current_estimation_error"] = "file_column_not_found"
        return df

    file_index = build_raw_file_index(RAW_DATA_DIR)

    raw_file_names = []
    current_features = []

    for _, row in df.iterrows():
        raw_file_name = os.path.basename(str(row[file_col]))
        raw_file_names.append(raw_file_name)

        file_path = file_index.get(raw_file_name)

        if file_path is None:
            current_features.append(
                {
                    "active_current_median": np.nan,
                    "active_current_max": np.nan,
                    "active_current_group": np.nan,
                    "active_current_ratio": np.nan,
                    "current_estimation_error": "raw_file_not_found",
                }
            )
            continue

        current_features.append(estimate_current_features_from_file(file_path))

    current_df = pd.DataFrame(current_features)

    df["raw_file_name"] = raw_file_names

    for col in current_df.columns:
        df[col] = current_df[col].values

    return df


# =========================
# 3. Plot Helpers
# =========================

def make_label(bdf):
    battery_id = bdf["battery_id"].iloc[0]
    cutoff = bdf["cutoff_voltage"].dropna()
    cutoff_text = f"{cutoff.iloc[0]:.1f}V" if len(cutoff) > 0 else "cutoff unknown"

    return f"{battery_id} (cutoff {cutoff_text})"


def scatter_by_battery(ax, df, x_col, y_col, title, x_label, y_label):
    for _, bdf in df.groupby("battery_id"):
        ax.scatter(
            bdf[x_col],
            bdf[y_col],
            s=24,
            alpha=0.78,
            label=make_label(bdf),
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend(
        title="Battery / cutoff",
        fontsize=8,
        title_fontsize=9,
        loc="best",
    )


def add_eol_line(ax):
    ax.axhline(
        y=EOL_THRESHOLD,
        color="black",
        linestyle="--",
        linewidth=1.25,
        alpha=0.85,
    )

    ax.text(
        0.01,
        EOL_THRESHOLD,
        f"EOL {EOL_THRESHOLD:.1f}Ah",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=9,
        color="black",
        backgroundcolor="white",
    )


def add_expected_temperature_line(ax):
    ax.axhline(
        y=EXPECTED_TEMPERATURE,
        color="red",
        linestyle=":",
        linewidth=1.4,
        alpha=0.9,
    )

    ax.text(
        0.01,
        EXPECTED_TEMPERATURE,
        f"documented {EXPECTED_TEMPERATURE}C",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=9,
        color="red",
        backgroundcolor="white",
    )


def plot_group(df):
    if len(df) == 0:
        print("No data for target batteries.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(21, 11))

    scatter_by_battery(
        axes[0, 0],
        df,
        "cycle",
        "Capacity",
        "Capacity vs cycle",
        "Discharge cycle",
        "Capacity (Ah)",
    )
    add_eol_line(axes[0, 0])

    scatter_by_battery(
        axes[0, 1],
        df,
        "elapsed_time_days",
        "Capacity",
        "Capacity vs elapsed time",
        "Elapsed time from first discharge (days)",
        "Capacity (Ah)",
    )
    add_eol_line(axes[0, 1])

    scatter_by_battery(
        axes[0, 2],
        df,
        "cycle",
        "ambient_temperature",
        "Actual ambient temperature vs cycle",
        "Discharge cycle",
        "Ambient temperature",
    )
    add_expected_temperature_line(axes[0, 2])

    if df["active_current_median"].notna().any():
        scatter_by_battery(
            axes[1, 0],
            df.dropna(subset=["active_current_median"]),
            "cycle",
            "active_current_median",
            "Estimated discharge current vs cycle",
            "Discharge cycle",
            "Estimated discharge current (A)",
        )
    else:
        axes[1, 0].text(
            0.5,
            0.5,
            "Raw current not available",
            ha="center",
            va="center",
            fontsize=12,
        )
        axes[1, 0].set_axis_off()

    if "Re" in df.columns and df["Re"].notna().any():
        scatter_by_battery(
            axes[1, 1],
            df.dropna(subset=["Re"]),
            "cycle",
            "Re",
            "Re vs cycle",
            "Discharge cycle",
            "Re",
        )
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Re not available",
            ha="center",
            va="center",
            fontsize=12,
        )
        axes[1, 1].set_axis_off()

    if "Rct" in df.columns and df["Rct"].notna().any():
        scatter_by_battery(
            axes[1, 2],
            df.dropna(subset=["Rct"]),
            "cycle",
            "Rct",
            "Rct vs cycle",
            "Discharge cycle",
            "Rct",
        )
    else:
        axes[1, 2].text(
            0.5,
            0.5,
            "Rct not available",
            ha="center",
            va="center",
            fontsize=12,
        )
        axes[1, 2].set_axis_off()

    fig.suptitle(
        f"{TARGET_GROUP_NAME}\n{GROUP_DESCRIPTION}\n"
        "Actual metadata shows B0042-B0044 may contain both 4C and 22C rows",
        fontsize=15,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Saved: {save_path}")


# =========================
# 4. Summary
# =========================

def print_summary(df):
    print("\nTarget batteries:")
    print(TARGET_BATTERIES)

    print("\nProtocol:")
    print(GROUP_DESCRIPTION)

    print("\nDataset shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(df["battery_id"].value_counts().sort_index())

    print("\nProtocol summary:")
    protocol_summary = (
        df[
            [
                "battery_id",
                "documented_discharge_method",
                "cutoff_voltage",
                "eol_threshold",
            ]
        ]
        .drop_duplicates()
        .sort_values("battery_id")
    )
    print(protocol_summary.to_string(index=False))

    print("\nActual ambient temperature values by battery:")
    temp_summary = (
        df.groupby("battery_id")["ambient_temperature"]
        .apply(lambda x: sorted(x.dropna().unique().tolist()))
        .sort_index()
    )
    print(temp_summary)

    print("\nRows by battery and ambient temperature:")
    print(
        df.groupby(["battery_id", "ambient_temperature"])
        .size()
        .rename("count")
    )

    print("\nCapacity range by battery:")
    cap_summary = (
        df.groupby("battery_id")["Capacity"]
        .agg(["count", "min", "max"])
        .sort_index()
    )
    print(cap_summary)

    print("\nEstimated current group counts:")
    if "active_current_group" in df.columns:
        print(
            df.groupby(["battery_id", "active_current_group"])
            .size()
            .rename("count")
        )

    print("\nRaw current feature median by battery:")
    current_summary = (
        df.groupby("battery_id")[
            [
                "active_current_median",
                "active_current_max",
                "active_current_ratio",
            ]
        ]
        .median(numeric_only=True)
        .sort_index()
    )
    print(current_summary)

    print("\nCurrent estimation errors:")
    print(df["current_estimation_error"].value_counts(dropna=False))


# =========================
# 5. Main
# =========================

def main():
    df = load_dataset()
    df = add_current_features(df)
    print_summary(df)
    plot_group(df)


if __name__ == "__main__":
    main()
