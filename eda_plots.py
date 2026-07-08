import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


RUL_DATA_PATH = "battery_rul_dataset.csv"
OUTPUT_DIR = "figures"


def make_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_rul_dataset():
    df = pd.read_csv(RUL_DATA_PATH)

    required_cols = ["battery_id", "cycle", "Capacity", "RUL"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_cols}")

    df = df.copy()
    df["battery_id"] = df["battery_id"].astype(str)
    df["cycle"] = pd.to_numeric(df["cycle"], errors="coerce")
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")
    df["RUL"] = pd.to_numeric(df["RUL"], errors="coerce")

    df = df.dropna(subset=["battery_id", "cycle", "Capacity", "RUL"])

    return df


def plot_capacity_vs_rul_all(df):
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="Capacity",
        y="RUL",
        hue="battery_id",
        alpha=0.8,
        s=45
    )

    plt.title("Capacity vs RUL")
    plt.xlabel("Capacity (Ah)")
    plt.ylabel("RUL (cycles)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Battery ID", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "capacity_vs_rul_all_batteries.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"저장 완료: {save_path}")


def plot_capacity_vs_rul_by_battery(df):
    batteries = sorted(df["battery_id"].unique())

    n_cols = 3
    n_rows = (len(batteries) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(15, 4 * n_rows),
        sharex=False,
        sharey=False
    )

    axes = axes.flatten()

    for ax, battery_id in zip(axes, batteries):
        battery_df = df[df["battery_id"] == battery_id].copy()

        ax.scatter(
            battery_df["Capacity"],
            battery_df["RUL"],
            alpha=0.8,
            s=35
        )

        ax.set_title(f"{battery_id}: Capacity vs RUL")
        ax.set_xlabel("Capacity (Ah)")
        ax.set_ylabel("RUL (cycles)")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(batteries):]:
        ax.axis("off")

    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "capacity_vs_rul_by_battery.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"저장 완료: {save_path}")


def plot_cycle_vs_capacity_by_battery(df):
    batteries = sorted(df["battery_id"].unique())

    n_cols = 3
    n_rows = (len(batteries) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(15, 4 * n_rows),
        sharex=False,
        sharey=False
    )

    axes = axes.flatten()

    for ax, battery_id in zip(axes, batteries):
        battery_df = df[df["battery_id"] == battery_id].copy()
        battery_df = battery_df.sort_values("cycle")

        ax.plot(
            battery_df["cycle"],
            battery_df["Capacity"],
            marker="o",
            linewidth=1.5,
            markersize=4
        )

        ax.set_title(f"{battery_id}: Capacity vs Cycle")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Capacity (Ah)")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(batteries):]:
        ax.axis("off")

    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "capacity_vs_cycle_by_battery.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"저장 완료: {save_path}")


def main():
    make_output_dir()

    df = load_rul_dataset()

    print("RUL dataset shape:", df.shape)
    print("\n배터리별 데이터 개수:")
    print(df["battery_id"].value_counts().sort_index())

    # Cycle vs RUL은 RUL 정의상 거의 직선이므로 메인 분석 그래프로 사용하지 않는다.
    # 대신 Capacity vs RUL을 통해 현재 열화 상태와 잔여수명 관계를 확인한다.
    plot_capacity_vs_rul_all(df)
    plot_capacity_vs_rul_by_battery(df)
    plot_cycle_vs_capacity_by_battery(df)


if __name__ == "__main__":
    main()