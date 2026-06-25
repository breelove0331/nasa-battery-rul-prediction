import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 데이터 읽기
battery = pd.read_csv("metadata.csv")
battery_ids = battery["battery_id"].unique()
all_datasets=[]
exclude_batteries = [
    "B0049",
    "B0050",
    "B0051",
    "B0052"
]

battery_ids = [
    b for b in battery["battery_id"].unique()
    if b not in exclude_batteries
]

for battery_id in battery_ids:

    # 배터리 선택
    b = battery[battery["battery_id"] == battery_id].copy()
    
    # 3. discharge가 나올 때마다 cycle 번호 증가
    # 핵심: cycle은 discharge 횟수로 정의한다
    b["cycle"] = (b["type"] == "discharge").cumsum()
    b = b[b["cycle"] > 0].copy()


    # 6. discharge에서 Capacity 추출
    discharge_cycle = b[b["type"] == "discharge"].copy()
    discharge_cycle["Capacity"] = pd.to_numeric(discharge_cycle["Capacity"], errors="coerce")

    capacity_by_cycle = discharge_cycle[["battery_id", "cycle", "ambient_temperature", "Capacity"]].dropna(subset=["Capacity"]).copy()
    

    # 7. impedance에서 Re, Rct 추출
    impedance_cycle = b[b["type"] == "impedance"].copy()
    impedance_cycle["Re"] = pd.to_numeric(impedance_cycle["Re"], errors="coerce")
    impedance_cycle["Rct"] = pd.to_numeric(impedance_cycle["Rct"], errors="coerce")

    impedance_cycle = impedance_cycle.dropna(subset=["Re", "Rct"]).copy()
    

    # 8-A. 같은 cycle에 impedance가 여러 개 있으면 평균
    impedance_mean_by_cycle = (
    impedance_cycle
    .groupby("cycle", as_index=False)
    .agg({
        "Re": "mean",
        "Rct": "mean"
    })
    )

# # 8-B. 같은 cycle에 impedance가 여러 개 있으면 마지막값
# impedance_last_by_cycle = (
#     impedance_cycle
#     .sort_values("start_time")
#     .groupby("cycle", as_index=False)
#     .last()[["cycle", "Re", "Rct"]]
# )

    # 9-A. Capacity + 평균 impedance 병합
    dataset = pd.merge(
    capacity_by_cycle,
    impedance_mean_by_cycle,
    on="cycle",
    how="left"
    )
    all_datasets.append(dataset)

all_dataset = pd.concat(all_datasets, ignore_index=True)
print(all_dataset.head())

# 10. 전체 데이터셋 확인
print("전체 데이터셋 shape:", all_dataset.shape)
print("\n컬럼:")
print(all_dataset.columns)

print("\n배터리별 discharge cycle 수:")
print(
    all_dataset["battery_id"]
    .value_counts()
    .sort_index()
)

print("\n결측치 개수:")
print(all_dataset.isna().sum())

print("\n배터리별 Re/Rct 결측 개수:")
missing_impedance = (
    all_dataset
    .groupby("battery_id")[["Re", "Rct"]]
    .apply(lambda x: x.isna().sum())
)

print(missing_impedance)


# 11. 배터리별 cycle 범위 확인
cycle_summary = (
    all_dataset
    .groupby("battery_id")
    .agg(
        n_samples=("cycle", "count"),
        min_cycle=("cycle", "min"),
        max_cycle=("cycle", "max"),
        min_capacity=("Capacity", "min"),
        max_capacity=("Capacity", "max"),
        last_capacity=("Capacity", "last")
    )
    .reset_index()
)

print("\n배터리별 요약:")
print(cycle_summary)


# 12. 정제 데이터 저장
all_dataset.to_csv(
    "battery_discharge_cycle_dataset.csv",
    index=False
)

cycle_summary.to_csv(
    "battery_cycle_summary.csv",
    index=False
)

print("\n저장 완료:")
print("- battery_discharge_cycle_dataset.csv")
print("- battery_cycle_summary.csv")

# Step 2. 배터리별 EOL cycle 계산

eol_16_batteries = [
    "B0033", "B0034", "B0036",
    "B0038", "B0039", "B0040"
]

def get_eol_threshold(battery_id):
    if battery_id in eol_16_batteries:
        return 1.6
    return 1.4


eol_results = []

for battery_id in sorted(all_dataset["battery_id"].unique()):

    df = all_dataset[
        all_dataset["battery_id"] == battery_id
    ].copy()

    df = df.sort_values("cycle")

    threshold = get_eol_threshold(battery_id)

    # 핵심: Capacity가 0 이하인 값은 EOL 판단에서 제외
    valid_df = df[df["Capacity"] > 0].copy()

    eol_rows = valid_df[valid_df["Capacity"] <= threshold]

    if len(eol_rows) > 0:
        eol_cycle = eol_rows["cycle"].iloc[0]
        eol_reached = True
    else:
        eol_cycle = None
        eol_reached = False

    eol_results.append({
        "battery_id": battery_id,
        "eol_threshold": threshold,
        "eol_cycle": eol_cycle,
        "eol_reached": eol_reached,
        "max_cycle": df["cycle"].max(),
        "min_capacity_raw": df["Capacity"].min(),
        "min_capacity_valid": valid_df["Capacity"].min(),
        "last_capacity": df["Capacity"].iloc[-1],
        "n_zero_capacity": (df["Capacity"] <= 0).sum()
    })

eol_df = pd.DataFrame(eol_results)

print(eol_df)

eol_df.to_csv("battery_eol_summary.csv", index=False)

print("\n저장 완료: battery_eol_summary.csv")






    ####################################################
#     # 1행 3열 그래프
#     ####################################################

#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))

#     axes[0].plot(
#         dataset["cycle"],
#         dataset["Capacity"],
#         marker="o"
#     )
#     axes[0].set_title(f"{battery_id}: Cycle vs Capacity")
#     axes[0].set_xlabel("Cycle")
#     axes[0].set_ylabel("Capacity")
#     axes[0].grid(True)

#     axes[1].plot(
#         dataset["cycle"],
#         dataset["Re"],
#         marker="o"
#     )
#     axes[1].set_title(f"{battery_id}: Cycle vs Re")
#     axes[1].set_xlabel("Cycle")
#     axes[1].set_ylabel("Re")
#     axes[1].grid(True)

#     axes[2].plot(
#         dataset["cycle"],
#         dataset["Rct"],
#         marker="o"
#     )
#     axes[2].set_title(f"{battery_id}: Cycle vs Rct")
#     axes[2].set_xlabel("Cycle")
#     axes[2].set_ylabel("Rct")
#     axes[2].grid(True)

#     plt.tight_layout()
#     plt.show()

#     ####################################################
#     # 산점도
#     ####################################################

#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))

#     axes[0].scatter(
#         dataset["Re"],
#         dataset["Capacity"]
#     )
#     axes[0].set_title(f"{battery_id}: Capacity vs Re")
#     axes[0].set_xlabel("Re")
#     axes[0].set_ylabel("Capacity")
#     axes[0].grid(True)

#     axes[1].scatter(
#         dataset["Rct"],
#         dataset["Capacity"]
#     )
#     axes[1].set_title(f"{battery_id}: Capacity vs Rct")
#     axes[1].set_xlabel("Rct")
#     axes[1].set_ylabel("Capacity")
#     axes[1].grid(True)

#     plt.tight_layout()
#     plt.show()

#     corr = dataset[
#     ["Capacity", "Re", "Rct"]
#     ].corr()

#     print(corr)
#     # data 차분
#     # why? capacity가 증가한 구간에서 실제로 Re, Rct의 변화를 알고 싶고, 전위 회복 현상이 실제로 일어났는지 확인

#     dataset["cap_diff"] = dataset["Capacity"].diff()
#     dataset[dataset["cap_diff"] > 0]

#     dataset["fade_rate"] = (
#     -dataset["Capacity"].diff())

#     dataset["dRe"] = dataset["Re"].diff()

#     dataset["dRct"] = dataset["Rct"].diff()

#     corr()
#     sns.heatmap()




# # dataset["dCapacity"] = (
# #     dataset["Capacity"].diff()
# # )

# # dataset["dRe"] = (
# #     dataset["Re"].diff()
# # )

# # dataset["dRct"] = (
# #     dataset["Rct"].diff()
# # )

# # increase_cycles = dataset[
# #     dataset["dCapacity"] > 0
# # ]

# # print(
# #     increase_cycles[
# #         [
# #             "cycle",
# #             "Capacity",
# #             "dCapacity",
# #             "Re",
# #             "dRe",
# #             "Rct",
# #             "dRct"
# #         ]
# #     ]
# # )
