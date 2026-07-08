from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 0. Settings
# ============================================================

METADATA_PATH = Path("metadata.csv")
OUTPUT_PATH = Path("battery_protocol_map.csv")


# ============================================================
# 1. Helpers
# ============================================================

def normalize_battery_id(value):
    """
    Convert values such as 5, '5', 'B5', 'B0005' to 'B0005'.
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    if text.startswith("B"):
        number = "".join(ch for ch in text if ch.isdigit())
        return f"B{int(number):04d}"

    if text.isdigit():
        return f"B{int(text):04d}"

    return text


def find_column(df, candidates):
    """
    Find a column by candidate names.
    """
    lower_map = {
        col.lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def load_discharge_summary(metadata_path):
    """
    Read metadata.csv and summarize observed discharge information.

    This summary is not used to decide the protocol itself.
    It is used to check what is actually observed in the raw metadata.
    """
    if not metadata_path.exists():
        print(f"metadata.csv not found: {metadata_path}")
        return pd.DataFrame()

    metadata = pd.read_csv(metadata_path)

    battery_col = find_column(
        metadata,
        ["battery_id", "Battery_ID", "battery", "battery_name"]
    )
    type_col = find_column(
        metadata,
        ["type", "operation", "cycle_type"]
    )
    temp_col = find_column(
        metadata,
        ["ambient_temperature", "temperature", "ambient_temp"]
    )
    capacity_col = find_column(
        metadata,
        ["Capacity", "capacity"]
    )

    if battery_col is None:
        raise ValueError("metadata.csv에서 battery_id 컬럼을 찾지 못했습니다.")

    metadata["battery_id"] = metadata[battery_col].apply(
        normalize_battery_id
    )

    if type_col is not None:
        discharge = metadata[
            metadata[type_col].astype(str).str.lower().eq("discharge")
        ].copy()
    else:
        discharge = metadata.copy()

    if len(discharge) == 0:
        print("discharge row가 없습니다.")
        return pd.DataFrame()

    summary = (
        discharge
        .groupby("battery_id")
        .size()
        .reset_index(name="observed_discharge_cycle_count")
    )

    if capacity_col is not None:
        discharge["Capacity_numeric"] = pd.to_numeric(
            discharge[capacity_col],
            errors="coerce"
        )

        cap_summary = (
            discharge
            .groupby("battery_id")["Capacity_numeric"]
            .agg(
                observed_capacity_first="first",
                observed_capacity_min="min",
                observed_capacity_max="max"
            )
            .reset_index()
        )

        summary = summary.merge(
            cap_summary,
            on="battery_id",
            how="left"
        )

    if temp_col is not None:
        discharge["temperature_numeric"] = pd.to_numeric(
            discharge[temp_col],
            errors="coerce"
        )

        temp_summary = (
            discharge
            .groupby("battery_id")["temperature_numeric"]
            .agg(
                observed_temperature_min="min",
                observed_temperature_max="max"
            )
            .reset_index()
        )

        summary = summary.merge(
            temp_summary,
            on="battery_id",
            how="left"
        )

    return summary


def make_protocol_rows():
    """
    Manual protocol map based on NASA battery dataset descriptions
    and project-level EDA decisions.

    Important:
    - use_for_next_capacity and use_for_rul are intentionally separated.
    - A battery can be unusable for RUL but usable for next-cycle capacity prediction.
    """
    rows = []

    def add(
        battery_id,
        temperature_group,
        documented_temperature_c,
        discharge_current_pattern,
        nominal_discharge_current_a,
        cutoff_voltage_v,
        eol_threshold,
        use_for_next_capacity,
        use_for_rul,
        analysis_role,
        note
    ):
        rows.append(
            {
                "battery_id": battery_id,
                "temperature_group": temperature_group,
                "documented_temperature_c": documented_temperature_c,
                "discharge_current_pattern": discharge_current_pattern,
                "nominal_discharge_current_a": nominal_discharge_current_a,
                "cutoff_voltage_v": cutoff_voltage_v,
                "eol_threshold": eol_threshold,
                "use_for_next_capacity": use_for_next_capacity,
                "use_for_rul": use_for_rul,
                "analysis_role": analysis_role,
                "note": note,
            }
        )

    # --------------------------------------------------------
    # B0005-B0018
    # Room temperature, 2A constant-current discharge.
    # EOL: 1.4Ah, according to 30% fade from rated 2Ah.
    # --------------------------------------------------------

    add(
        "B0005", "room_temperature", 24.0,
        "constant_current", 2.0, 2.7, 1.4,
        True, True, "clean_next_capacity_and_rul",
        "24C / 2A / cutoff 2.7V / relatively clean RUL candidate"
    )

    add(
        "B0006", "room_temperature", 24.0,
        "constant_current", 2.0, 2.5, 1.4,
        True, True, "clean_next_capacity_and_rul",
        "24C / 2A / cutoff 2.5V / relatively clean RUL candidate"
    )

    add(
        "B0007", "room_temperature", 24.0,
        "constant_current", 2.0, 2.2, 1.4,
        True, False, "sensitivity_analysis",
        "24C / 2A / cutoff 2.2V / can be used for next-capacity, but RUL label sensitivity is high"
    )

    add(
        "B0018", "room_temperature", 24.0,
        "constant_current", 2.0, 2.5, 1.4,
        True, True, "clean_next_capacity_and_rul",
        "24C / 2A / cutoff 2.5V / relatively clean RUL candidate"
    )

    # --------------------------------------------------------
    # B0025-B0028
    # Pulse discharge group.
    # Short cycle count. EOL not clearly defined for RUL.
    # Useful for protocol-aware next-capacity analysis.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0025", 2.0),
        ("B0026", 2.2),
        ("B0027", 2.5),
        ("B0028", 2.7),
    ]:
        add(
            battery_id, "room_temperature", 24.0,
            "square_wave_pulse_4A_50pct_duty", 4.0, cutoff, np.nan,
            True, False, "protocol_eda_next_capacity",
            "0.05Hz square-wave pulse discharge, 4A amplitude, 50% duty; short-cycle group; EOL not reliable for RUL"
        )

    # --------------------------------------------------------
    # B0029-B0032
    # Elevated temperature, 4A constant-current discharge.
    # EOL not clearly defined in project decision.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0029", 2.0),
        ("B0030", 2.2),
        ("B0031", 2.5),
        ("B0032", 2.7),
    ]:
        add(
            battery_id, "high_temperature", 43.0,
            "constant_current", 4.0, cutoff, np.nan,
            True, False, "protocol_eda_next_capacity",
            "43C / 4A group; useful for current-temperature protocol analysis, not clean RUL label"
        )

    # --------------------------------------------------------
    # B0033-B0036
    # Room temperature.
    # B0033/B0034: 4A, EOL 1.6Ah, label-sensitive.
    # B0036: 2A, cutoff 2.7V, EOL 1.6Ah, different trajectory.
    # --------------------------------------------------------

    add(
        "B0033", "room_temperature", 24.0,
        "constant_current", 4.0, 2.0, 1.6,
        True, False, "label_sensitivity_next_capacity",
        "24C / 4A / cutoff 2.0V / EOL label sensitive; next-capacity analysis only"
    )

    add(
        "B0034", "room_temperature", 24.0,
        "constant_current", 4.0, 2.2, 1.6,
        True, False, "label_sensitivity_next_capacity",
        "24C / 4A / cutoff 2.2V / EOL label sensitive; next-capacity analysis only"
    )

    add(
        "B0036", "room_temperature", 24.0,
        "constant_current", 2.0, 2.7, 1.6,
        True, False, "ood_or_external_validation",
        "24C / 2A / cutoff 2.7V / different EOL threshold and degradation behavior"
    )

    # --------------------------------------------------------
    # B0038-B0040
    # Mixed temperature and mixed current.
    # Useful for protocol-aware modeling, risky for clean RUL.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0038", 2.2),
        ("B0039", 2.5),
        ("B0040", 2.7),
    ]:
        add(
            battery_id, "mixed_temperature", "24_and_44",
            "mixed_current_1A_2A_4A", np.nan, cutoff, 1.6,
            True, False, "mixed_protocol_next_capacity",
            "24C/44C and 1A/2A/4A mixed protocol; useful for protocol-aware capacity prediction, not clean RUL"
        )

    # --------------------------------------------------------
    # B0041-B0044
    # Described as low temperature, but actual metadata may include 4C and 22C.
    # Multiple fixed load current levels.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0041", 2.0),
        ("B0042", 2.2),
        ("B0043", 2.5),
        ("B0044", 2.7),
    ]:
        add(
            battery_id, "low_or_mixed_temperature", "4_or_22",
            "multiple_fixed_current_1A_4A", np.nan, cutoff, 1.4,
            True, False, "temperature_mismatch_analysis",
            "Description says 4C, but metadata may contain mixed 4C/22C; use for next-capacity/protocol analysis only"
        )

    # --------------------------------------------------------
    # B0045-B0048
    # Low temperature, 1A discharge group.
    # Some batteries have low capacity behavior.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0045", 2.0),
        ("B0046", 2.2),
        ("B0047", 2.5),
        ("B0048", 2.7),
    ]:
        add(
            battery_id, "low_temperature", 4.0,
            "constant_current", 1.0, cutoff, 1.4,
            True, False, "low_temperature_next_capacity",
            "4C / 1A group; some cells show below-EOL or abnormal capacity behavior; not clean RUL"
        )

    # --------------------------------------------------------
    # B0049-B0052
    # Software crash group.
    # Excluded from both RUL and next-capacity modeling.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0049", 2.0),
        ("B0050", 2.2),
        ("B0051", 2.5),
        ("B0052", 2.7),
    ]:
        add(
            battery_id, "low_temperature", 4.0,
            "constant_current", 1.0, cutoff, 1.4,
            False, False, "exclude",
            "Excluded due to software crash / unreliable experiment record"
        )

    # --------------------------------------------------------
    # B0053-B0056
    # Low temperature, 2A discharge group.
    # Initial capacity may already be below EOL.
    # --------------------------------------------------------

    for battery_id, cutoff in [
        ("B0053", 2.0),
        ("B0054", 2.2),
        ("B0055", 2.5),
        ("B0056", 2.7),
    ]:
        add(
            battery_id, "low_temperature", 4.0,
            "constant_current", 2.0, cutoff, 1.4,
            True, False, "below_eol_next_capacity_analysis",
            "4C / 2A group; initial observed capacity may already be below EOL; next-capacity analysis only"
        )

    return pd.DataFrame(rows)


# ============================================================
# 2. Add observed metadata summary
# ============================================================

def attach_observed_summary(protocol_df, observed_summary):
    if observed_summary.empty:
        protocol_df["observed_discharge_cycle_count"] = np.nan
        protocol_df["observed_capacity_first"] = np.nan
        protocol_df["observed_capacity_min"] = np.nan
        protocol_df["observed_capacity_max"] = np.nan
        protocol_df["observed_temperature_min"] = np.nan
        protocol_df["observed_temperature_max"] = np.nan
        return protocol_df

    merged = protocol_df.merge(
        observed_summary,
        on="battery_id",
        how="left"
    )

    return merged


def add_quality_flags(df):
    df["observed_all_capacity_below_eol"] = False
    df["observed_initial_capacity_below_eol"] = False
    df["observed_eol_reached"] = False

    has_eol = df["eol_threshold"].notna()

    if "observed_capacity_max" in df.columns:
        df.loc[
            has_eol,
            "observed_all_capacity_below_eol"
        ] = (
            df.loc[has_eol, "observed_capacity_max"]
            < df.loc[has_eol, "eol_threshold"]
        )

    if "observed_capacity_first" in df.columns:
        df.loc[
            has_eol,
            "observed_initial_capacity_below_eol"
        ] = (
            df.loc[has_eol, "observed_capacity_first"]
            < df.loc[has_eol, "eol_threshold"]
        )

    if "observed_capacity_min" in df.columns:
        df.loc[
            has_eol,
            "observed_eol_reached"
        ] = (
            df.loc[has_eol, "observed_capacity_min"]
            <= df.loc[has_eol, "eol_threshold"]
        )

    return df


# ============================================================
# 3. Summary
# ============================================================

def print_summary(df):
    print("\nProtocol map shape:")
    print(df.shape)

    print("\nuse_for_next_capacity:")
    print(
        df["use_for_next_capacity"]
        .value_counts(dropna=False)
    )

    print("\nuse_for_rul:")
    print(
        df["use_for_rul"]
        .value_counts(dropna=False)
    )

    print("\nanalysis_role:")
    print(
        df["analysis_role"]
        .value_counts(dropna=False)
    )

    print("\nBattery list by role:")
    for role, group in df.groupby("analysis_role"):
        batteries = group["battery_id"].tolist()
        print(f"{role}: {batteries}")

    if "observed_discharge_cycle_count" in df.columns:
        print("\nObserved discharge cycle count:")
        print(
            df[
                [
                    "battery_id",
                    "observed_discharge_cycle_count",
                    "observed_capacity_first",
                    "observed_capacity_min",
                    "observed_capacity_max",
                    "observed_eol_reached",
                ]
            ].to_string(index=False)
        )


# ============================================================
# 4. Main
# ============================================================

def main():
    protocol_df = make_protocol_rows()

    observed_summary = load_discharge_summary(
        METADATA_PATH
    )

    protocol_df = attach_observed_summary(
        protocol_df,
        observed_summary
    )

    protocol_df = add_quality_flags(
        protocol_df
    )

    protocol_df = protocol_df.sort_values(
        "battery_id"
    ).reset_index(drop=True)

    protocol_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nBattery protocol map saved:")
    print(OUTPUT_PATH)

    print_summary(protocol_df)


if __name__ == "__main__":
    main()