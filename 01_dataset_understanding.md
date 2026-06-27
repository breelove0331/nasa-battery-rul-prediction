# NASA Battery Dataset Understanding

## Dataset Overview

### 목적

* Remaining Useful Life (RUL) 예측

---

## Battery Information

### Dataset 1

Battery:

* B0005
* B0006
* B0007
* B0018

Temperature:

* Room Temperature(24도씨)

---

### Dataset 2

Battery:

* B0045
* B0046
* B0047
* B0048

Temperature:

* 4°C

---

## Charge Protocol

### CC

* Current = 1.5A
* End Condition = Voltage reaches 4.2V

### CV

* Voltage = 4.2V
* End Condition = Current decreases to 20mA

---

## Discharge Protocol

### Dataset 1

B0005 = 2.7V

B0006 = 2.5V

B0007 = 2.2V

B0018 = 2.5V

---

### Dataset 2

B0045 = 2.0V

B0046 = 2.2V

B0047 = 2.5V

B0048 = 2.7V

---

## EOL Definition

Capacity Fade: 30%

---


# 05_06_07_18
preprocessing 
- cycle은 discharge로 결정함. (discharge~charge)
- impedance가 존재하지 않는 cycle에 대해서 제거함. 
(Re와 Rct가 열화를 나타내는 현상으로 보았기 때문에,feature 설정 때문임.)

추가 관찰
Capacity Recovery 현상 존재
일부 배터리에서 비선형 열화 패턴 관찰
B0018은 다른 배터리와 다른 impedance-capacity 관계를 보임
머신러닝 모델이 비선형 패턴을 학습할 가능성 존재



| Group           | Temperature | Load Profile            | End Condition        |
| --------------- | ----------- | ----------------------- | -------------------- |
| B0005~B0018     | 24°C        | 2A Constant Current     | Capacity 1.4Ah (EOL) |
| B0025~B0028     | 24°C        | 4A Square Wave          | Capacity 1.4Ah (EOL) |
| B0029~B0032     | 43°C        | 4A Constant Current     | Capacity 1.4Ah (EOL) |
| **B0049~B0052** | **4°C**     | **2A Constant Current** | **Software Crash**   |  => dataset에서 제외하기로 결정함. (용량이 0이다가 충전하면서 갑자기 증가하는 경우가 발생함. )


eol_reached=False인 배터리
→ RUL label이 불명확하므로 RUL 학습에서는 제외
→ 대신 capacity prediction 또는 external validation에는 사용 가능