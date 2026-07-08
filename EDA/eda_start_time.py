import os
import re
import math
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 0. Settings
# =========================

DATA_PATH = "battery_discharge_impedance_dataset.csv"
OUTPUT_DIR = "figures"

TARGET_BATTERIES = None

N_ROWS = 4
N_COLS = 4
N_PER_FIG = N_ROWS * N_COLS


# =========================
# 1. Helpers
# =========================

def make_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def parse_start_time(value):
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()

    parsed = pd.to_datetime(text, errors="coerce")
    if not pd.isna(parsed):
        return parsed

    nums = re.findall(
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
        text
    )

    if len(nums) >= 6:
        year = int(float(nums[0]))
        month = int(float(nums[1]))
        day = int(float(nums[2]))
        hour = int(float(nums[3]))
        minute = int(float(nums[4]))
        second_float = float(nums[5])

        second = int(second_float)
        microsecond = int(round((second_float - second) * 1_000_000))

        if microsecond >= 1_000_000:
            second += 1
            microsecond -= 1_000_000

        try:
            return datetime(
                year,
                month,
                day,
                hour,
                minute,
                second,
                microsecond,
            )
        except ValueError:
            return pd.NaT

    return pd.NaT


def get_plot_df(df):
    if TARGET_BATTERIES is None:
        return df.copy()

    return df[
        df["battery_id"].isin(TARGET_BATTERIES)
    ].copy()


def chunk_list(values, chunk_size):
    for i in range(0, len(values), chunk_size):
        yield values[i:i + chunk_size]


# =========================
# 2. Load
# =========================

def load_data():
    df = pd.read_csv(DATA_PATH)

    required_cols = [
        "battery_id",
        "cycle",
        "start_time",
        "ambient_temperature",
        "Capacity",
        "Re",
        "Rct",
    ]

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_cols}")

    df = df.copy()
    df["battery_id"] = df["battery_id"].astype(str)

    for col in [
        "cycle",
        "ambient_temperature",
        "Capacity",
        "Re",
        "Rct",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["start_time"] = df["start_time"].apply(parse_start_time)

    print("\nRaw data shape:", df.shape)
    print("start_time NaT count:", df["start_time"].isna().sum())

    df = df.dropna(
        subset=["battery_id", "cycle", "start_time", "Capacity"]
    ).copy()

    df = df.sort_values(
        ["battery_id", "start_time", "cycle"]
    ).reset_index(drop=True)

    return df


# =========================
# 3. Time columns
# =========================

def add_time_eda_columns(df):
    df = df.copy()

    df["first_start_time"] = (
        df.groupby("battery_id")["start_time"]
        .transform("min")
    )

    df["elapsed_time_hours"] = (
        df["start_time"] - df["first_start_time"]
    ).dt.total_seconds() / 3600

    df["elapsed_time_days"] = df["elapsed_time_hours"] / 24

    df["time_since_prev_discharge_hours"] = (
        df.groupby("battery_id")["start_time"]
        .diff()
        .dt.total_seconds() / 3600
    )

    df["time_since_prev_discharge_hours"] = (
        df["time_since_prev_discharge_hours"].fillna(0)
    )

    return df


# =========================
# 4. Summary
# =========================

def print_summary(df):
    print("\nEDA start_time data shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(
        df["battery_id"]
        .value_counts()
        .sort_index()
    )

    print("\nTime interval summary by battery:")
    summary = (
        df.groupby("battery_id")
        .agg(
            n_rows=("cycle", "count"),
            first_time=("start_time", "min"),
            last_time=("start_time", "max"),
            max_cycle=("cycle", "max"),
            total_elapsed_days=("elapsed_time_days", "max"),
            mean_interval_hours=("time_since_prev_discharge_hours", "mean"),
            median_interval_hours=("time_since_prev_discharge_hours", "median"),
            max_interval_hours=("time_since_prev_discharge_hours", "max"),
            first_capacity=("Capacity", "first"),
            last_capacity=("Capacity", "last"),
            min_capacity=("Capacity", "min"),
            max_capacity=("Capacity", "max"),
        )
        .reset_index()
    )

    print(summary)

    print("\nAmbient temperature by battery:")
    print(
        df.groupby("battery_id")["ambient_temperature"]
        .unique()
    )


# =========================
# 5. 4x4 subplot helper
# =========================

def plot_4x4_by_battery(
    df,
    x_col,
    y_col,
    title,
    x_label,
    y_label,
    output_prefix,
    plot_kind="scatter",
):
    plot_df = get_plot_df(df)
    batteries = sorted(plot_df["battery_id"].unique())

    if len(batteries) == 0:
        print(f"\n{title}: plot 대상 배터리가 없습니다.")
        return

    for page, battery_chunk in enumerate(
        chunk_list(batteries, N_PER_FIG),
        start=1
    ):
        fig, axes = plt.subplots(
            N_ROWS,
            N_COLS,
            figsize=(18, 13),
            sharex=False,
            sharey=False,
        )

        axes = axes.flatten()

        for ax, battery_id in zip(axes, battery_chunk):
            bdf = plot_df[
                plot_df["battery_id"] == battery_id
            ].sort_values(x_col)

            if plot_kind == "line":
                ax.plot(
                    bdf[x_col],
                    bdf[y_col],
                    marker="o",
                    linewidth=1.2,
                    markersize=3,
                )
            else:
                ax.scatter(
                    bdf[x_col],
                    bdf[y_col],
                    s=18,
                    alpha=0.8,
                )

            ax.set_title(battery_id, fontsize=10)
            ax.set_xlabel(x_label, fontsize=8)
            ax.set_ylabel(y_label, fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="both", labelsize=8)

        for ax in axes[len(battery_chunk):]:
            ax.axis("off")

        plt.suptitle(f"{title} - Page {page}", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.97])

        save_path = os.path.join(
            OUTPUT_DIR,
            f"{output_prefix}_page_{page}.png"
        )

        plt.savefig(save_path, dpi=300)
        plt.show()

        print(f"저장 완료: {save_path}")


# =========================
# 6. Plots
# =========================

def plot_all_start_time_eda(df):
    plot_4x4_by_battery(
        df=df,
        x_col="cycle",
        y_col="elapsed_time_days",
        title="Elapsed Time vs Cycle",
        x_label="Cycle",
        y_label="Elapsed time (days)",
        output_prefix="eda_4x4_elapsed_time_vs_cycle",
        plot_kind="line",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="cycle",
        y_col="time_since_prev_discharge_hours",
        title="Time Since Previous Discharge vs Cycle",
        x_label="Cycle",
        y_label="Interval (hours)",
        output_prefix="eda_4x4_interval_vs_cycle",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="elapsed_time_days",
        y_col="Capacity",
        title="Capacity vs Elapsed Time",
        x_label="Elapsed time (days)",
        y_label="Capacity (Ah)",
        output_prefix="eda_4x4_capacity_vs_elapsed_time",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="time_since_prev_discharge_hours",
        y_col="Capacity",
        title="Capacity vs Time Since Previous Discharge",
        x_label="Interval (hours)",
        y_label="Capacity (Ah)",
        output_prefix="eda_4x4_capacity_vs_interval",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="elapsed_time_days",
        y_col="Re",
        title="Re vs Elapsed Time",
        x_label="Elapsed time (days)",
        y_label="Re",
        output_prefix="eda_4x4_re_vs_elapsed_time",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="elapsed_time_days",
        y_col="Rct",
        title="Rct vs Elapsed Time",
        x_label="Elapsed time (days)",
        y_label="Rct",
        output_prefix="eda_4x4_rct_vs_elapsed_time",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="time_since_prev_discharge_hours",
        y_col="Re",
        title="Re vs Time Since Previous Discharge",
        x_label="Interval (hours)",
        y_label="Re",
        output_prefix="eda_4x4_re_vs_interval",
        plot_kind="scatter",
    )

    plot_4x4_by_battery(
        df=df,
        x_col="time_since_prev_discharge_hours",
        y_col="Rct",
        title="Rct vs Time Since Previous Discharge",
        x_label="Interval (hours)",
        y_label="Rct",
        output_prefix="eda_4x4_rct_vs_interval",
        plot_kind="scatter",
    )


# =========================
# 7. Main
# =========================

def main():
    make_output_dir()

    df = load_data()
    df = add_time_eda_columns(df)

    print_summary(df)

    plot_all_start_time_eda(df)


if __name__ == "__main__":
    main()