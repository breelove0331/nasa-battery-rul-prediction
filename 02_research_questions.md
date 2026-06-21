# Research Questions

## Question 1

왜 CC만 사용하지 않고 CV를 사용하는가?

Status:

* Thinking

---

## Question 2

배터리가 열화될수록 CV Time은 증가하는가?

Status:

* To Verify

---

## Question 3

Capacity 감소와 CV Time은 상관관계가 있는가?

Status:

* To Verify

---

## Question 4

Internal Resistance 증가와 CV Time은 관련이 있는가?

Status:

* To Verify

---

## Question 5

Capacity는 왜 Discharge에서 측정하는가?

Status:

* Thinking

---

## Question 6

Impedance 데이터는 RUL 예측에 유용한가?

Status:

* To Verify
# EDA Notes

## Project Goal

Predict RUL (Remaining Useful Life) using NASA Battery Dataset.

---

## EOL Definition

NASA defines EOL as:

Capacity = 70% of initial capacity

Example:

Initial Capacity = 2.0 Ah

EOL Capacity = 1.4 Ah

RUL = EOL Cycle - Current Cycle

---

## Observation 1: Capacity Degradation

Cycle vs Capacity graph shows:

* Capacity decreases as cycle increases.
* Degradation is not perfectly linear.
* Several local increases are observed.
* Capacity fade is the primary indicator used for EOL definition.

---

## Current Hypothesis

Battery degradation may be reflected by:

1. Capacity decrease
2. Re increase
3. Rct increase
4. CV Time increase

These variables may contain information related to battery aging.

---

## Important Note

Capacity decrease, Re increase, and Rct increase may not necessarily have a direct causal relationship.

Instead, they may all be different manifestations of the same underlying degradation process.

This hypothesis needs to be verified through EDA.
