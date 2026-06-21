import pandas as pd
import matplotlib.pyplot as plt

# 1. 데이터 읽기
battery = pd.read_csv("metadata.csv")

# 2. discharge만 선택
discharge = battery[battery["type"] == "discharge"].copy()

# 3. B0005만 선택
b5 = discharge[discharge["battery_id"] == "B0005"].copy()

# 4. Capacity를 숫자로 변환
b5["Capacity"] = pd.to_numeric(b5["Capacity"], errors="coerce")

# 5. Capacity가 없는 행 제거
b5 = b5.dropna(subset=["Capacity"])

# 6. cycle 번호 생성
b5["cycle"] = range(1, len(b5) + 1)

# 7. 확인
print(b5[["cycle", "Capacity"]].head())
print(b5[["cycle", "Capacity"]].tail())
print(b5["Capacity"].dtype)

# 8. 그래프
plt.figure(figsize=(10, 5))
plt.plot(b5["cycle"], b5["Capacity"], marker="o")

plt.title("B0005 Cycle vs Capacity")
plt.xlabel("Cycle")
plt.ylabel("Capacity (Ah)")
plt.grid(True)
plt.show()