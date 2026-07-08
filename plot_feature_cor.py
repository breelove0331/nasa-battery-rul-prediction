import pandas as pd
import matplotlib.pyplot as plt


CORRELATION_PATH = "voltage_recovery_feature_correlation.csv"


FEATURE_NAME_MAP = {
    "recovery_duration_sec": "Recovery Duration",
    "voltage_recovery_final": "Final Voltage Recovery",
    "voltage_recovery_max": "Max Voltage Recovery",
    "time_to_recovery_max_sec": "Time to Max Recovery",
    "recovery_time_90_sec": "Time to 90% Recovery",
    "recovery_slope_initial": "Initial Recovery Slope",
    "recovery_area": "Recovery Area",
    "v_recovery_start": "Recovery Start Voltage",
    "v_recovery_final": "Recovery Final Voltage",
    "v_recovery_max": "Recovery Max Voltage"
}


def main():
    corr_df = pd.read_csv(CORRELATION_PATH)

    corr_df["feature_label"] = corr_df["feature"].map(
        FEATURE_NAME_MAP
    ).fillna(corr_df["feature"])

    corr_df = corr_df.sort_values(
        "corr_with_RUL_spearman",
        key=lambda x: x.abs(),
        ascending=True
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        corr_df["feature_label"],
        corr_df["corr_with_RUL_spearman"]
    )

    plt.axvline(
        x=0,
        color="black",
        linewidth=1
    )

    plt.xlabel("Spearman Correlation with RUL")
    plt.ylabel("Voltage Recovery Feature")
    plt.title("Correlation between Voltage Recovery Features and RUL")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "voltage_recovery_feature_correlation.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()