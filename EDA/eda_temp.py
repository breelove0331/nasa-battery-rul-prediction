# 배터리 29 ~ 32 : 방전 4A 43C
# 배터리 33, 34 : 방전 4A 24C

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# 0. Settings
# =========================

DATA_PATH = "battery_discharge_impedance_dataset.csv"
OUTPUT_DIR = "figures"
OUTPUT_NAME = "eda_4a_43C_vs_24C_compare.png"


# =========================
# 1. Groups
# =========================

GROUPS = {
    "Group 1: 43C / 4A discharge": {
        "batteries": ["B0029", "B0030", "B0031", "B0032"],
        "temperature": "43C",
        "discharge_current": "4A",
        "eol_map": {
            "B0029": np.nan,
            "B0030": np.nan,
            "B0031": np.nan,
            "B0032": np.nan,
        },
        "cutoff_map": {
            "B0029": "2.0V",
            "B0030": "2.2V",
            "B0031": "2.5V",
            "B0032": "2.7V",
        },
    },
    "Group 2: 24C / 4A discharge": {
        "batteries": ["B0033", "B0034"],
        "temperature": "24C",
        "discharge_current": "4A",
        "eol_map": {
            "B0033": 1.6,
            "B0034": 1.6,
        },
        "cutoff_map": {
            "B0033": "2.0V",
            "B0034": "2.2V",
        },
    },
}


# =========================
# 2. Load and Prepare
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
    battery_to_temp = {}
    battery_to_current = {}
    battery_to_cutoff = {}
    battery_to_eol = {}

    for group_name, group_info in GROUPS.items():
        for battery_id in group_info["batteries"]:
            battery_to_group[battery_id] = group_name
            battery_to_temp[battery_id] = group_info["temperature"]
            battery_to_current[battery_id] = group_info["discharge_current"]
            battery_to_cutoff[battery_id] = group_info["cutoff_map"].get(battery_id)
            battery_to_eol[battery_id] = group_info["eol_map"].get(battery_id)

    df["eda_group"] = df["battery_id"].map(battery_to_group)
    df["temperature_group"] = df["battery_id"].map(battery_to_temp)
    df["discharge_current_group"] = df["battery_id"].map(battery_to_current)
    df["cutoff_voltage"] = df["battery_id"].map(battery_to_cutoff)
    df["eol_threshold"] = df["battery_id"].map(battery_to_eol)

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
# 3. Plot Helpers
# =========================

def get_battery_label(bdf):
    battery_id = bdf["battery_id"].iloc[0]
    cutoff = bdf["cutoff_voltage"].dropna()
    eol = bdf["eol_threshold"].dropna()

    cutoff_text = cutoff.iloc[0] if len(cutoff) > 0 else "cutoff unknown"
    eol_text = f"EOL {eol.iloc[0]:.1f}Ah" if len(eol) > 0 else "EOL undefined"

    return f"{battery_id} ({cutoff_text}, {eol_text})"


def scatter_by_battery(ax, df, x_col, y_col, title, x_label, y_label):
    for _, bdf in df.groupby("battery_id"):
        ax.scatter(
            bdf[x_col],
            bdf[y_col],
            s=24,
            alpha=0.78,
            label=get_battery_label(bdf),
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend(
        title="Battery / condition",
        fontsize=7,
        title_fontsize=8,
        loc="best",
    )


def add_eol_lines(ax, df):
    thresholds = (
        df["eol_threshold"]
        .dropna()
        .unique()
        .tolist()
    )

    for threshold in sorted(thresholds):
        ax.axhline(
            y=threshold,
            color="black",
            linestyle="--",
            linewidth=1.25,
            alpha=0.85,
        )

        ax.text(
            0.01,
            threshold,
            f"EOL {threshold:.1f}Ah",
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
        group_df = df[df["eda_group"] == group_name].copy()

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
        add_eol_lines(axes[row_idx, 0], group_df)

        scatter_by_battery(
            axes[row_idx, 1],
            group_df,
            "elapsed_time_days",
            "Capacity",
            f"{group_name}\nCapacity vs elapsed time",
            "Elapsed time from first discharge (days)",
            "Capacity (Ah)",
        )
        add_eol_lines(axes[row_idx, 1], group_df)

        if "Re" in group_df.columns:
            scatter_by_battery(
                axes[row_idx, 2],
                group_df.dropna(subset=["Re"]),
                "cycle",
                "Re",
                f"{group_name}\nRe vs cycle",
                "Discharge cycle",
                "Re",
            )
        else:
            axes[row_idx, 2].axis("off")

        if "Rct" in group_df.columns:
            scatter_by_battery(
                axes[row_idx, 3],
                group_df.dropna(subset=["Rct"]),
                "cycle",
                "Rct",
                f"{group_name}\nRct vs cycle",
                "Discharge cycle",
                "Rct",
            )
        else:
            axes[row_idx, 3].axis("off")

    fig.suptitle(
        "4A discharge temperature comparison\n"
        "Group 1: B0029-B0032 / 43C vs Group 2: B0033-B0034 / 24C",
        fontsize=17,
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
    print("\nTarget groups:")

    for group_name, group_info in GROUPS.items():
        print(f"\n{group_name}")
        print("batteries:", group_info["batteries"])
        print("temperature:", group_info["temperature"])
        print("discharge current:", group_info["discharge_current"])
        print("cutoff map:", group_info["cutoff_map"])
        print("eol map:", group_info["eol_map"])

    print("\nDataset shape:")
    print(df.shape)

    print("\nBattery counts:")
    print(df["battery_id"].value_counts().sort_index())

    print("\nActual ambient temperature values by battery:")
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
# 5. Main
# =========================

def main():
    df = prepare_dataset()
    print_summary(df)
    plot_compare(df)


if __name__ == "__main__":
    main()
