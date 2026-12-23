# Are Sales Targets Fair? A Territory Target-Setting Back-Test

**Interactive simulator:** https://arijit2772-dev.github.io/target-fairness/ · **Excel simulator:** [`Target_Simulator.xlsx`](Target_Simulator.xlsx)

**Question.** If a sales team sets territory targets mostly from past sales, are the targets fair? Do other methods do better?

**Data.** Medicaid State Drug Utilization Data (public): 73 million prescriptions for 10 brands in 5 drug markets,
51 territories (50 US states and DC), 2021 Q1 to 2026 Q1. The model is Territory × Brand × Team × Quarter.

## Results (2025 Q1 to 2026 Q1, average of 10 brands)

| Method | Target error (WMAPE) | Territories within 90–110% of target | Worst bias R² | Brands passing R² < 0.30 | Boom to bust* |
|---|---|---|---|---|---|
| Historical contribution | 11.1% | 55% | 0.36 | 3 of 10 | 14% |
| Fair Share | 30.1% | 27% | 0.70 | 0 of 10 | 3% |
| Fair Share + market share | 18.3% | 39% | 0.49 | 1 of 10 | 7% |
| Fair Share + KPIs | 10.1% | 57% | 0.29 | 4 of 10 | 14% |
| Trend | 8.5% | 63% | 0.23 | 8 of 10 | 34% |
| Regression | 9.1% | 60% | 0.23 | 7 of 10 | 22% |

\* Top-quarter territories that fall to the bottom quarter a year later, over all test quarters since 2023 Q2. Chance is 25%.

1. **Historical targets favour territories that were already growing.** Past growth alone explains 36% of the variation in performance to plan (PTP = sales ÷ target).
2. **Pure Fair Share was the least fair method on this data.** It expects every territory to reach the national market share, so low-share territories keep missing.
3. **Regression is fairer and more accurate than history.** Error fell from 11.1% to 9.1% (lower for 9 of 10 brands) and growth bias from R² 0.36 to 0.22 (lower for 8 of 10). Rexulti got worse on both.
   Picking a method per brand on 2023–2024 data cut error further, to 8.9%, but did not reliably improve fairness: Jardiance and Farxiga became more biased.
4. **Accuracy has a cost.** Trend has the lowest error but the most boom-to-bust swings.
5. **Floors and caps trade fairness for stability.** With Regression, a ±10% limit cuts movement from historical targets (2.6% to 1.9% of volume) but raises error (9.1% to 9.7%).

## How it works

- **Targets** for a quarter use data up to two quarters earlier. A unit test checks that no later data leaks in.
- **National goal** is the real national total, the same for every method. The study tests how a goal is split, not how it is forecast.
- **Fairness test:** R² between each territory's average PTP and size, past growth, market share, market size, market growth and region. Above 0.30 on any factor fails. Shuffled data gives about 0.08.
- **Uncertainty:** 2,000 bootstrap samples of territories. Against Historical, the 95% interval for the error change is −3.6 to −1.7 points for Trend and −2.8 to −1.3 for Regression. For growth-bias R², Regression's interval is −0.20 to −0.07.
- **Floor and cap:** targets stay within a set range of the historical target and still add up to the national goal.

## Limits

- US states stand in for sales territories, and Medicaid prescriptions stand in for company sales.
- No company publishes its targets. These are the targets each method would have set.
- There is no data on reps, calls or doctors, so effort cannot be separated from luck.
- The held-out period is five quarters. States with fewer than 11 prescriptions for a product are hidden in the source and counted as zero.
- Blend weights (50/50, 90/10) and trend damping (half) were fixed in advance and not tuned.

## Run it

```bash
pip install -r requirements.txt
python src/fetch_data.py   # optional, the data file is included
python src/run.py          # results/
python src/build_site.py && python src/build_excel.py
pytest
```
