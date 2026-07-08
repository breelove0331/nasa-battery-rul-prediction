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
OUTPUT_NAME = "eda_b0033_b0034_protocol_check.png"

TARGET_BATTERIES = ["B0033", "B0034"]

CUTOFF_VOLTAGE_MAP = {
    "B0033": 2.0,
    "B0034": 2.2,
}

EXPECTED_AMBIENT_TEMPERATURE = 24
EXPECTED_DISCHARGE_CURRENT = 4
EOL_THRESHOLD = 1.6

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
# 1. Load Base Dataset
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

    df["cutoff_voltage"] = df["battery_id"].map(CUTOFF_VOLTAGE_MAP)
    df["eol_threshold"] = EOL_THRESHOLD

    first_time = df.groupby("battery_id")["start_time"].transform("min")
    df["elapsed_time_hours"] = (df["start_time"] - first_time).dt.total_seconds() / 3600
    df["elapsed_time_days"] = df["elapsed_time_hours"] / 24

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


def estimate_discharge_current_from_file(file_path):
    try:
        raw_df = pd.read_csv(file_path)
    except Exception as exc:
        return np.nan, f"read_error: {exc}"

    current_col = find_current_column(raw_df)

    if current_col is None:
        return np.nan, "current_column_not_found"

    current = pd.to_numeric(raw_df[current_col], errors="coerce").abs()
    active_current = current[current > REST_CURRENT_THRESHOLD]

    if len(active_current) == 0:
        return np.nan, "active_current_not_found"

    return active_current.median(), ""


def add_estimated_current(df):
    df = df.copy()

    file_col = find_file_column(df)

    if file_col is None:
        df["raw_file_name"] = np.nan
        df["estimated_discharge_current"] = np.nan
        df["current_estimation_error"] = "file_column_not_found"
        return df

    file_index = build_raw_file_index(RAW_DATA_DIR)

    raw_file_names = []
    estimated_values = []
    error_values = []

    for _, row in df.iterrows():
        raw_file_name = os.path.basename(str(row[file_col]))
        raw_file_names.append(raw_file_name)

        file_path = file_index.get(raw_file_name)

        if file_path is None:
            estimated_values.append(np.nan)
            error_values.append("raw_file_not_found")
            continue

        estimated_current, error = estimate_discharge_current_from_file(file_path)

        estimated_values.append(estimated_current)
        error_values.append(error)

    df["raw_file_name"] = raw_file_names
    df["estimated_discharge_current"] = estimated_values
    df["current_estimation_error"] = error_values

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


def add_expected_line(ax, y_value, label):
    ax.axhline(
        y=y_value,
        color="red",
        linestyle=":",
        linewidth=1.5,
        alpha=0.9,
    )

    ax.text(
        0.01,
        y_value,
        label,
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=9,
        color="red",
        backgroundcolor="white",
    )


def plot_protocol_eda(df):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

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
        axes[1, 0],
        df,
        "cycle",
        "ambient_temperature",
        "Ambient temperature by cycle",
        "Discharge cycle",
        "Ambient temperature",
    )
    add_expected_line(
        axes[1, 0],
        EXPECTED_AMBIENT_TEMPERATURE,
        f"expected {EXPECTED_AMBIENT_TEMPERATURE}C",
    )

    if df["estimated_discharge_current"].notna().any():
        scatter_by_battery(
            axes[1, 1],
            df.dropna(subset=["estimated_discharge_current"]),
            "cycle",
            "estimated_discharge_current",
            "Estimated discharge current by cycle",
            "Discharge cycle",
            "Estimated discharge current (A)",
        )
        add_expected_line(
            axes[1, 1],
            EXPECTED_DISCHARGE_CURRENT,
            f"expected {EXPECTED_DISCHARGE_CURRENT}A",
        )
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Raw CSV current not available\nCheck RAW_DATA_DIR or discharge_file",
            ha="center",
            va="center",
            fontsize=12,
        )
        axes[1, 1].set_axis_off()

    fig.suptitle(
        "B0033-B0034 protocol EDA\n"
        "Expected protocol: 24C / 4A discharge / EOL 1.6Ah",
        fontsize=15,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])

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

    print("\nDataset shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(df["battery_id"].value_counts().sort_index())

    print("\nCutoff voltage by battery:")
    cutoff_summary = (
        df.groupby("battery_id")["cutoff_voltage"]
        .apply(lambda x: sorted(x.dropna().unique().tolist()))
        .sort_index()
    )
    print(cutoff_summary)

    print("\nActual ambient temperature values by battery:")
    temp_summary = (
        df.groupby("battery_id")["ambient_temperature"]
        .apply(lambda x: sorted(x.dropna().unique().tolist()))
        .sort_index()
    )
    print(temp_summary)

    print("\nEstimated discharge current summary by battery:")
    if "estimated_discharge_current" in df.columns:
        current_summary = (
            df.groupby("battery_id")["estimated_discharge_current"]
            .agg(["count", "min", "median", "max"])
            .sort_index()
        )
        print(current_summary)

    print("\nCapacity range by battery:")
    cap_summary = (
        df.groupby("battery_id")["Capacity"]
        .agg(["count", "min", "max"])
        .sort_index()
    )
    print(cap_summary)

    print("\nCurrent estimation errors:")
    if "current_estimation_error" in df.columns:
        print(df["current_estimation_error"].value_counts(dropna=False))


# =========================
# 5. Main
# =========================

def main():
    df = load_dataset()
    df = add_estimated_current(df)
    print_summary(df)
    plot_protocol_eda(df)


if __name__ == "__main__":
    main()
