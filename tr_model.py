import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# =========================
# 1. RUL dataset 읽기
# =========================

DATA_PATH = "battery_rul_dataset.csv"

rul_dataset = pd.read_csv(DATA_PATH)

# =========================
# 2. battery_id 기준 train/test split
# =========================

test_battery = "B0036"

train_df = rul_dataset[
    rul_dataset["battery_id"] != test_battery
].copy()

test_df = rul_dataset[
    rul_dataset["battery_id"] == test_battery
].copy()

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

print("\nTrain batteries:")
print(train_df["battery_id"].value_counts().sort_index())

print("\nTest batteries:")
print(test_df["battery_id"].value_counts().sort_index())

# =========================
# 3. Feature / Target 정의
# =========================

feature_cols = [
    "cycle",
    "Capacity",
    "ambient_temperature",
    "Re",
    "Rct",
    "initial_capacity",
    "eol_threshold"
]

target_col = "RUL"

X_train = train_df[feature_cols].copy()
y_train = train_df[target_col].copy()

X_test = test_df[feature_cols].copy()
y_test = test_df[target_col].copy()

# Re, Rct 결측치 처리
X_train = X_train.fillna(X_train.median())
X_test = X_test.fillna(X_train.median())

# =========================
# 4. 모델 학습
# =========================

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 5. 예측 및 평가
# =========================

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("\nEvaluation")
print("MAE:", mae)
print("RMSE:", rmse)

# =========================
# 6. 결과 시각화
# =========================

result_df = test_df.copy()
result_df["pred_RUL"] = pred

result_df = result_df.sort_values("cycle")

plt.figure(figsize=(10, 5))
plt.plot(
    result_df["cycle"],
    result_df["RUL"],
    marker="o",
    label="Actual RUL"
)
plt.plot(
    result_df["cycle"],
    result_df["pred_RUL"],
    marker="o",
    label="Predicted RUL"
)

plt.xlabel("Cycle")
plt.ylabel("RUL")
plt.title(f"RUL Prediction - Test Battery {test_battery}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"rul_prediction_{test_battery}.png", dpi=300)
plt.show()

# =========================
# 7. Feature importance
# =========================

importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nFeature Importance:")
print(importance_df)