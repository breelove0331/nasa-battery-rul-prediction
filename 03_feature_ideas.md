# Feature Ideas

## Basic Features

* Cycle
* Voltage
* Current
* Temperature
* Capacity

---

## Charge Features

* CC Time
* CV Time
* Total Charge Time
* CV/CC Ratio

---

## Discharge Features

* Capacity
* Discharge Time
* Average Voltage

---

## Impedance Features

* Re
* Rct

---

## Candidate Target

* Capacity
* RUL

## Impedance Alignment Assumption

Impedance measurements are not available for every discharge cycle.

When multiple impedance measurements are matched to the same discharge cycle, Re and Rct are averaged to create one representative impedance feature for that cycle.

This is an approximation and may affect model performance.
(평균 or 마지막 측정값을 기준으로 한 모델을 총 2개 만들 수 있을 것 같으나, 우선적으로 평균에 대응시킴.)