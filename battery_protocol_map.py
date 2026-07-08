import numpy as np
import pandas as pd


# =========================
# 0. Settings
# =========================

BASE_DATA_PATH = "battery_discharge_impedance_dataset.csv"
OUTPUT_PATH = "battery_protocol_map.csv"


# =========================
# 1. Protocol Map
# =========================

BATTERY_PROTOCOL_ROWS = [
    # Room temperature / 2A constant-current group
    {
        "battery_id": "B0005",
        "protocol_group": "24C_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },
    {
        "battery_id": "B0006",
        "protocol_group": "24C_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },
    {
        "battery_id": "B0007",
        "protocol_group": "24C_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },
    {
        "battery_id": "B0018",
        "protocol_group": "24C_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },

    # Square-wave discharge group: EOL undefined
    {
        "battery_id": "B0025",
        "protocol_group": "square_wave_4A_0p05Hz_50pct_duty",
        "discharge_method": "square_wave",
        "documented_temperature": np.nan,
        "discharge_current_type": "pulse_4A_amplitude",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.0,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0026",
        "protocol_group": "square_wave_4A_0p05Hz_50pct_duty",
        "discharge_method": "square_wave",
        "documented_temperature": np.nan,
        "discharge_current_type": "pulse_4A_amplitude",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0027",
        "protocol_group": "square_wave_4A_0p05Hz_50pct_duty",
        "discharge_method": "square_wave",
        "documented_temperature": np.nan,
        "discharge_current_type": "pulse_4A_amplitude",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0028",
        "protocol_group": "square_wave_4A_0p05Hz_50pct_duty",
        "discharge_method": "square_wave",
        "documented_temperature": np.nan,
        "discharge_current_type": "pulse_4A_amplitude",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },

    # High temperature / 4A group: EOL undefined
    {
        "battery_id": "B0029",
        "protocol_group": "43C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 43,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.0,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0030",
        "protocol_group": "43C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 43,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0031",
        "protocol_group": "43C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 43,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },
    {
        "battery_id": "B0032",
        "protocol_group": "43C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 43,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": np.nan,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "eol_undefined",
    },

    # Room temperature / 4A and 2A group, EOL 1.6Ah
    {
        "battery_id": "B0033",
        "protocol_group": "24C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.0,
        "eol_threshold": 1.6,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "unstable_capacity_under_4A_protocol",
    },
    {
        "battery_id": "B0034",
        "protocol_group": "24C_4A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_4A",
        "nominal_discharge_current": 4.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.6,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "unstable_capacity_under_4A_protocol",
    },
    {
        "battery_id": "B0036",
        "protocol_group": "24C_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 24,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.6,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },

    # Mixed temperature/current group, EOL 1.6Ah
    {
        "battery_id": "B0038",
        "protocol_group": "mixed_24C_44C_1A_2A_4A",
        "discharge_method": "mixed_constant_current",
        "documented_temperature": np.nan,
        "discharge_current_type": "mixed_1A_2A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.6,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },
    {
        "battery_id": "B0039",
        "protocol_group": "mixed_24C_44C_1A_2A_4A",
        "discharge_method": "mixed_constant_current",
        "documented_temperature": np.nan,
        "discharge_current_type": "mixed_1A_2A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.6,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },
    {
        "battery_id": "B0040",
        "protocol_group": "mixed_24C_44C_1A_2A_4A",
        "discharge_method": "mixed_constant_current",
        "documented_temperature": np.nan,
        "discharge_current_type": "mixed_1A_2A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.6,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },

    # Low temperature / mixed load group, EOL 1.4Ah
    {
        "battery_id": "B0041",
        "protocol_group": "low_temp_mixed_1A_4A",
        "discharge_method": "multiple_fixed_load",
        "documented_temperature": 4,
        "discharge_current_type": "mixed_1A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.0,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
    {
        "battery_id": "B0042",
        "protocol_group": "low_temp_mixed_1A_4A",
        "discharge_method": "multiple_fixed_load",
        "documented_temperature": 4,
        "discharge_current_type": "mixed_1A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.4,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },
    {
        "battery_id": "B0043",
        "protocol_group": "low_temp_mixed_1A_4A",
        "discharge_method": "multiple_fixed_load",
        "documented_temperature": 4,
        "discharge_current_type": "mixed_1A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.4,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },
    {
        "battery_id": "B0044",
        "protocol_group": "low_temp_mixed_1A_4A",
        "discharge_method": "multiple_fixed_load",
        "documented_temperature": 4,
        "discharge_current_type": "mixed_1A_4A",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.4,
        "analysis_role": "advanced_modeling_or_eda",
        "usable_for_rul": False,
        "exclude_reason": "mixed_temperature_and_current_protocol",
    },

    # Low temperature / fixed 1A group, EOL 1.4Ah
    {
        "battery_id": "B0045",
        "protocol_group": "low_temp_1A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_1A",
        "nominal_discharge_current": 1.0,
        "cutoff_voltage": 2.0,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
    {
        "battery_id": "B0046",
        "protocol_group": "low_temp_1A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_1A",
        "nominal_discharge_current": 1.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },
    {
        "battery_id": "B0047",
        "protocol_group": "low_temp_1A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_1A",
        "nominal_discharge_current": 1.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },
    {
        "battery_id": "B0048",
        "protocol_group": "low_temp_1A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_1A",
        "nominal_discharge_current": 1.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.4,
        "analysis_role": "rul_training_candidate",
        "usable_for_rul": True,
        "exclude_reason": "",
    },

    # Software crash group
    {
        "battery_id": "B0049",
        "protocol_group": "software_crash",
        "discharge_method": "unknown",
        "documented_temperature": np.nan,
        "discharge_current_type": "unknown",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": np.nan,
        "eol_threshold": np.nan,
        "analysis_role": "excluded",
        "usable_for_rul": False,
        "exclude_reason": "software_crash",
    },
    {
        "battery_id": "B0050",
        "protocol_group": "software_crash",
        "discharge_method": "unknown",
        "documented_temperature": np.nan,
        "discharge_current_type": "unknown",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": np.nan,
        "eol_threshold": np.nan,
        "analysis_role": "excluded",
        "usable_for_rul": False,
        "exclude_reason": "software_crash",
    },
    {
        "battery_id": "B0051",
        "protocol_group": "software_crash",
        "discharge_method": "unknown",
        "documented_temperature": np.nan,
        "discharge_current_type": "unknown",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": np.nan,
        "eol_threshold": np.nan,
        "analysis_role": "excluded",
        "usable_for_rul": False,
        "exclude_reason": "software_crash",
    },
    {
        "battery_id": "B0052",
        "protocol_group": "software_crash",
        "discharge_method": "unknown",
        "documented_temperature": np.nan,
        "discharge_current_type": "unknown",
        "nominal_discharge_current": np.nan,
        "cutoff_voltage": np.nan,
        "eol_threshold": np.nan,
        "analysis_role": "excluded",
        "usable_for_rul": False,
        "exclude_reason": "software_crash",
    },

    # Low temperature / fixed 2A group, all below EOL in observed data
    {
        "battery_id": "B0053",
        "protocol_group": "low_temp_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.0,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
    {
        "battery_id": "B0054",
        "protocol_group": "low_temp_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.2,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
    {
        "battery_id": "B0055",
        "protocol_group": "low_temp_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.5,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
    {
        "battery_id": "B0056",
        "protocol_group": "low_temp_2A_constant_current",
        "discharge_method": "constant_current",
        "documented_temperature": 4,
        "discharge_current_type": "fixed_2A",
        "nominal_discharge_current": 2.0,
        "cutoff_voltage": 2.7,
        "eol_threshold": 1.4,
        "analysis_role": "eda_only",
        "usable_for_rul": False,
        "exclude_reason": "capacity_below_eol_from_beginning",
    },
]


# =========================
# 2. Build Protocol Map
# =========================

def build_protocol_map():
    protocol_df = pd.DataFrame(BATTERY_PROTOCOL_ROWS)

    protocol_df["usable_for_rul"] = protocol_df["usable_for_rul"].astype(bool)

    protocol_df = protocol_df.sort_values("battery_id").reset_index(drop=True)

    return protocol_df


# =========================
# 3. Optional Data Check
# =========================

def load_base_dataset():
    try:
        return pd.read_csv(BASE_DATA_PATH)
    except FileNotFoundError:
        print(f"\nBase dataset not found: {BASE_DATA_PATH}")
        print("Protocol map will still be created.")
        return None


def add_observed_capacity_check(protocol_df, base_df):
    if base_df is None:
        return protocol_df

    required_cols = ["battery_id", "Capacity", "ambient_temperature"]
    missing_cols = [col for col in required_cols if col not in base_df.columns]

    if missing_cols:
        print(f"\nBase dataset missing columns: {missing_cols}")
        return protocol_df

    checked_df = protocol_df.copy()

    base_df = base_df.copy()
    base_df["Capacity"] = pd.to_numeric(base_df["Capacity"], errors="coerce")
    base_df["ambient_temperature"] = pd.to_numeric(
        base_df["ambient_temperature"],
        errors="coerce",
    )

    cap_summary = (
        base_df.groupby("battery_id")["Capacity"]
        .agg(
            observed_n="count",
            observed_capacity_min="min",
            observed_capacity_max="max",
            observed_capacity_first="first",
        )
        .reset_index()
    )

    temp_summary = (
        base_df.groupby("battery_id")["ambient_temperature"]
        .apply(lambda x: sorted(x.dropna().unique().tolist()))
        .rename("observed_temperature_values")
        .reset_index()
    )

    checked_df = checked_df.merge(
        cap_summary,
        on="battery_id",
        how="left",
    )

    checked_df = checked_df.merge(
        temp_summary,
        on="battery_id",
        how="left",
    )

    checked_df["observed_all_capacity_below_eol"] = (
        checked_df["eol_threshold"].notna()
        & checked_df["observed_capacity_max"].notna()
        & (checked_df["observed_capacity_max"] < checked_df["eol_threshold"])
    )

    checked_df["observed_initial_capacity_below_eol"] = (
        checked_df["eol_threshold"].notna()
        & checked_df["observed_capacity_first"].notna()
        & (checked_df["observed_capacity_first"] < checked_df["eol_threshold"])
    )

    return checked_df


# =========================
# 4. Summary
# =========================

def print_summary(protocol_df):
    print("\nProtocol map shape:")
    print(protocol_df.shape)

    print("\nAnalysis role counts:")
    print(protocol_df["analysis_role"].value_counts(dropna=False))

    print("\nUsable for RUL counts:")
    print(protocol_df["usable_for_rul"].value_counts(dropna=False))

    print("\nExclude reason counts:")
    print(protocol_df["exclude_reason"].replace("", "usable").value_counts())

    print("\nRUL training candidate batteries:")
    print(protocol_df.loc[protocol_df["usable_for_rul"], "battery_id"].tolist())

    print("\nEDA only / excluded batteries:")
    print(protocol_df.loc[~protocol_df["usable_for_rul"], "battery_id"].tolist())

    if "observed_all_capacity_below_eol" in protocol_df.columns:
        print("\nObserved all capacity below EOL:")
        print(
            protocol_df.loc[
                protocol_df["observed_all_capacity_below_eol"].fillna(False),
                [
                    "battery_id",
                    "eol_threshold",
                    "observed_capacity_max",
                    "exclude_reason",
                ],
            ].to_string(index=False)
        )


# =========================
# 5. Main
# =========================

def main():
    protocol_df = build_protocol_map()
    base_df = load_base_dataset()
    protocol_df = add_observed_capacity_check(protocol_df, base_df)

    print_summary(protocol_df)

    protocol_df.to_csv(OUTPUT_PATH, index=False)

    print("\nProtocol map saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
