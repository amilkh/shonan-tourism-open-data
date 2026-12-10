# Results: Shonan open-data experiments (full rerun, 10 December 2026)

Every number below is in `results/key_numbers.csv` or `results/tables/`, written by `make all` from an empty
checkout on 10 December 2026. Effects are percent changes, 100 x (exp(coef) - 1). All results are retrospective and
associational. The rerun reproduced the earlier S1 and S2 outputs; the only changes are corrections of unit
conversion in the earlier summary (log points had been quoted as percent; see "Corrections").

## S1 Monthly visitors

**Forecast transfer.** Rolling-origin MAPE (%), horizons 1 to 12, COVID months skipped:

| City | SN 2015-2019 | Combination 2015-2019 | SN 2024-2025 | Combination 2024-2025 |
|---|---|---|---|---|
| Kamakura | 13.0 | 12.3 | 15.7 | 12.9 |
| Fujisawa | 19.0 | 17.1 | 7.6 | 7.7 |
| Odawara | 24.5 | 23.3 | 5.9 | 5.6 |
| Hakone | 15.9 | 16.2 | 5.0 | 4.4 |
| Chigasaki | 32.4 | 27.9 | 42.1 | 37.1 |

The combination beats seasonal naive in 30 of 36 series for 2015-2019 (median relative MAE 0.93) and in 25 of 36
series for 2024-2025 (median relative MAE 0.95). Moving-block bootstrap 95% intervals for the MAPE difference (combination minus SN, points) exclude
zero for Fujisawa 2015-2019 (-1.94, interval -3.72 to -0.15), Chigasaki 2015-2019 (-4.59, -7.11 to -2.26) and Kamakura
2024-2025 (-2.78, -4.62 to -0.63), and for Fukui guest nights in both windows (-1.08 and -1.74); for Kamakura 2015-2019,
Odawara, Hakone and Fujisawa 2024-2025 they include zero. The gain is small and not uniform.

**Rainy weekend days.** Per extra rainy (1 mm or more) weekend or holiday day in a month, year-on-year model with
HAC errors:

| Site | % per day | 95% CI | p |
|---|---|---|---|
| Kamakura | -2.02 | -3.39 to -0.63 | 0.005 |
| Fujisawa (outside July and August) | -2.67 | -4.31 to -1.01 | 0.002 |
| Odawara | -2.41 | -3.87 to -0.93 | 0.002 |
| Chigasaki | -1.64 | -4.23 to 1.01 | 0.22 |
| Hakone | -0.01 | -0.73 to 0.72 | 0.98 |
| Fujisawa beaches (July and August) | -4.51 | -8.47 to -0.37 | 0.03 |

Rainy weekdays show no detectable association (all p of 0.10 or more). Robustness of the rainy-off-day effect:

- *Alternative station* (Yokohama for Kamakura, Fujisawa and Chigasaki; Tsujido for Odawara; Odawara for Hakone):
  Kamakura -2.49, Fujisawa -2.13, Odawara -2.03, Chigasaki -1.56, Hakone -0.56.
- *Permutation placebo* (weather shuffled across years within calendar month, 1000 draws): two-sided p = 0.005
  for Kamakura, 0.015 for Fujisawa, 0.04 for Odawara, 0.30 for Chigasaki and 0.98 for Hakone.
- *Leave one year out*: Kamakura stays between -2.43 and -1.42 and Fujisawa between -3.12 and -2.10, with p below
  0.05 in all 15 fits; Odawara -2.73 to -1.96 (15 of 15); Hakone -0.24 to 0.28 (0 of 13).
- *COVID window to April 2023*: Kamakura -1.99, Fujisawa -2.57, Odawara -2.51.

The association seems robust for Kamakura, Fujisawa and Odawara and absent for Hakone; Chigasaki is inconclusive.

**Large vs small.** Across 31 municipalities, visitors per resident correlates with SN error (Spearman rho -0.43,
p = 0.015), but with log annual visitors in the same model, size predicts error (p = 0.009) and visitors per resident
adds nothing (p = 0.34). This is consistent with counting noise in small series rather than crowding behaviour.

## S2 Daily and hourly road counts (2018-2019, 2022-2025)

**Rain.** Daily vehicles relative to dry days (year-month fixed effects, HAC):

| Group | Light rain (1-9 mm) | Heavy rain (10 mm or more) | Next-day rain (placebo) |
|---|---|---|---|
| Enoshima | -2.31 | -7.12 | 0.17 |
| Kamakura | -1.36 | -5.89 | 0.12 |
| Kokomae (Route 134) | -1.66 | -6.08 | 0.31 |

With Yokohama or Odawara weather instead of Tsujido, heavy rain stays between -5.14 and -7.06 across groups; leaving
out any one year keeps Enoshima heavy rain between -7.64 and -6.74; weather permuted within year-month gives p = 0.001
for every group and both intensities.

**Hour of day.** On rainy off days, Enoshima traffic is lower by 16.5% at 6:00 and 14 to 16% from 19:00 to 22:00,
and Kamakura by 14.6% at 6:00 and 11 to 14% from 19:00 to 22:00, while midday hours (11:00 to 15:00) show no clear
change. After Holm correction 21 of the 34 hourly coefficients remain below 0.05 (25 with Benjamini-Hochberg); all
those that drop out are between 10:00 and 16:00. Heavy-rain off days show a deeper version of the same shape
(Enoshima -26.5% at 5:00 and -24.3% at 6:00). Because weather is a daily total, this describes rainy days, not rain
at that hour; early-morning and evening leisure trips (for example surfing and beach visits) are one hypothesis.

**Kamakura vs Enoshima.** Daily residuals correlate at 0.92, so spillover cannot be identified. On cool off days
(maximum below 15 C) the Kamakura/Enoshima ratio is 1.47% higher than on 20-25 C days; above 30 C it is -0.47%
(not significant). Temperature tilts traffic only slightly.

**Road counts vs visitors.** Seasonal agreement within years is 0.54 for Fujisawa and 0.06 for Kamakura. In 2025
Fujisawa visitors were 1.12 times their 2019 level and road counts 0.89 times; Kamakura 0.88 and 0.95. Near
Tsurugaoka Hachimangu, road counts on 1-3 January are 45% to 52% below ordinary January weekdays. In the monthly
evaluation, road counts are worse than seasonal naive in three of four cells (Fujisawa 2024 +4.75 points, interval
0.39 to 10.01; Fujisawa 2025 +11.21; Kamakura 2025 +15.64) and better only for Kamakura 2024 (-3.07, interval -4.59
to -1.59).

## Corrections to the earlier summary

- Road-count effects had been quoted in log points as percent. Correct values: heavy rain -7.1% (Enoshima), -5.9%
  (Kamakura), -6.1% (Kokomae); rainy off-day evenings and early mornings about 14 to 17% lower; Hachimangu on 1-3
  January 45% to 52% lower.
- Crowding vs size: rho -0.43 and p = 0.34 for visitors per resident given size (heteroskedasticity-robust errors).
