# battery 45 ~ 48 : 방전 1A
# battery 53 ~ 56 : 방전 2A

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 0. Settings
# =========================

DATA_PATH = "battery_discharge_impedance_dataset.csv"
OUTPUT_DIR = "figures"
OUTPUT_NAME = "eda_low_temp_1A_vs_2A_compare.png"

EOL_THRESHOLD = 1.4

GROUPS = {
    "B0045-B0048 / 1A discharge": {
        "batteries": ["B0045", "B0046", "B0047", "B0048"],
        "discharge_current": "1A",
        "cutoff_map": {
            "B0045": "2.0V",
            "B0046": "2.2V",
            "B0047": "2.5V",
            "B0048": "2.7V",
        },
    },
    "B0053-B0056 / 2A discharge": {
        "batteries": ["B0053", "B0054", "B0055", "B0056"],
        "discharge_current": "2A",
        "cutoff_map": {
            "B0053": "2.0V",
            "B0054": "2.2V",
            "B0055": "2.5V",
            "B0056": "2.7V",
        },
    },
}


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

    df = df.dropna(subset=["battery_id", "cycle", "start_time", "Capacity"]).copy()
    df = df.sort_values(["battery_id", "start_time", "cycle"]).reset_index(drop=True)

    return df


def add_elapsed_time(df):
    df = df.copy()
    first_time = df.groupby("battery_id")["start_time"].transform("min")

    df["elapsed_time_hours"] = (df["start_time"] - first_time).dt.total_seconds() / 3600
    df["elapsed_time_days"] = df["elapsed_time_hours"] / 24

    return df


def add_group_columns(df):
    df = df.copy()

    battery_to_group = {}
    battery_to_current = {}
    battery_to_cutoff = {}

    for group_name, group_info in GROUPS.items():
        for battery_id in group_info["batteries"]:
            battery_to_group[battery_id] = group_name
            battery_to_current[battery_id] = group_info["discharge_current"]
            battery_to_cutoff[battery_id] = group_info["cutoff_map"].get(battery_id)

    df["protocol_group"] = df["battery_id"].map(battery_to_group)
    df["discharge_current_group"] = df["battery_id"].map(battery_to_current)
    df["cutoff_voltage"] = df["battery_id"].map(battery_to_cutoff)
    df["eol_threshold"] = EOL_THRESHOLD

    return df


def prepare_dataset():
    target_batteries = []

    for group_info in GROUPS.values():
        target_batteries.extend(group_info["batteries"])

    df = load_dataset()
    df = df[df["battery_id"].isin(target_batteries)].copy()
    df = add_elapsed_time(df)
    df = add_group_columns(df)

    return df


# =========================
# 2. Plot Helpers
# =========================

def scatter_by_battery(ax, df, x_col, y_col, title, x_label, y_label):
    for battery_id, bdf in df.groupby("battery_id"):
        cutoff = bdf["cutoff_voltage"].dropna().iloc[0]
        label = f"{battery_id} ({cutoff})"

        ax.scatter(
            bdf[x_col],
            bdf[y_col],
            s=24,
            alpha=0.78,
            label=label,
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend(
        title="Battery / cutoff",
        fontsize=7,
        title_fontsize=8,
        loc="best",
    )


def add_eol_line(ax):
    ax.axhline(
        y=EOL_THRESHOLD,
        color="black",
        linestyle="--",
        linewidth=1.3,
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


def plot_compare(df):
    fig, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(24, 11),
        sharex=False,
        sharey=False,
    )

    for row_idx, (group_name, group_info) in enumerate(GROUPS.items()):
        group_df = df[df["protocol_group"] == group_name].copy()

        if len(group_df) == 0:
            for col_idx in range(4):
                axes[row_idx, col_idx].axis("off")
            continue

        scatter_by_battery(
            axes[row_idx, 0],
            group_df,
            "cycle",
            "Capacity",
            f"{group_name}\nCapacity vs cycle",
            "Discharge cycle",
            "Capacity (Ah)",
        )
        add_eol_line(axes[row_idx, 0])

        scatter_by_battery(
            axes[row_idx, 1],
            group_df,
            "elapsed_time_days",
            "Capacity",
            f"{group_name}\nCapacity vs elapsed time",
            "Elapsed time from first discharge (days)",
            "Capacity (Ah)",
        )
        add_eol_line(axes[row_idx, 1])

        if "Re" in group_df.columns:
            scatter_by_battery(
                axes[row_idx, 2],
                group_df.dropna(subset=["Re"]),
                "elapsed_time_days",
                "Re",
                f"{group_name}\nRe vs elapsed time",
                "Elapsed time from first discharge (days)",
                "Re",
            )
        else:
            axes[row_idx, 2].axis("off")

        if "Rct" in group_df.columns:
            scatter_by_battery(
                axes[row_idx, 3],
                group_df.dropna(subset=["Rct"]),
                "elapsed_time_days",
                "Rct",
                f"{group_name}\nRct vs elapsed time",
                "Elapsed time from first discharge (days)",
                "Rct",
            )
        else:
            axes[row_idx, 3].axis("off")

    fig.suptitle(
        "Low-temperature discharge load comparison: 1A vs 2A\n"
        "B0045-B0048 and B0053-B0056, EOL 1.4Ah",
        fontsize=17,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Saved: {save_path}")


# =========================
# 3. Summary
# =========================

def print_summary(df):
    print("\nTarget groups:")

    for group_name, group_info in GROUPS.items():
        print(f"\n{group_name}")
        print("batteries:", group_info["batteries"])
        print("discharge current:", group_info["discharge_current"])
        print("cutoff map:", group_info["cutoff_map"])

    print("\nDataset shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(df["battery_id"].value_counts().sort_index())

    print("\nAmbient temperature values by battery:")
    temp_summary = (
        df.groupby("battery_id")["ambient_temperature"]
        .apply(lambda x: sorted(x.dropna().unique().tolist()))
        .sort_index()
    )
    print(temp_summary)

    print("\nCapacity range by battery:")
    cap_summary = (
        df.groupby("battery_id")["Capacity"]
        .agg(["count", "min", "max"])
        .sort_index()
    )
    print(cap_summary)


# =========================
# 4. Main
# =========================

def main():
    df = prepare_dataset()
    print_summary(df)
    plot_compare(df)


if __name__ == "__main__":
    main()
