# Shonan tourism open-data experiments

Reproducible experiments on weather, visitor counts and road sensors in the Shonan area of Kanagawa, Japan
(Kamakura, Fujisawa and Enoshima, Odawara, Hakone, Chigasaki), using public data only.

- **S1, monthly visitors.** Rolling-origin forecasts of municipal visitor counts (seasonal naive baseline vs a simple
  combination of models), transferred from a method first built for Fukui prefecture; year-on-year models of how
  rainy weekend days relate to monthly visitors.
- **S2, daily and hourly road counts.** Police road-detector counts near Enoshima and Kamakura (2018-19, 2022-25)
  against weather, holidays, events and the monthly visitor series.
- **Robustness.** Alternative weather stations, permutation placebos, leave-one-year-out, moving-block bootstrap CIs
  for forecast-error differences, Holm and Benjamini-Hochberg correction for the hourly coefficients, an hour by
  rain-intensity profile and the Kamakura/Enoshima ratio by temperature.

All results are retrospective and associational. Effects are reported in percent, 100 x (exp(coef) - 1).

## Reproduce

Needs Python 3.12, `poppler-utils` (`pdftotext`) and `curl`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make PY=.venv/bin/python all      # download -> s1 -> s2 -> robustness -> figures -> results
```

`make all` downloads about 1,000 JMA pages (0.4 s apart) and 72 monthly detector files, so a full run takes about an
hour, most of it polite downloading and SARIMA refits. Stages can be run alone (`make s1`, `make robustness`, ...).
Raw and intermediate data go to `raw/`, `data/`, `data_s2/`, `out/`, `out_s2/`, `out_rob/` (all gitignored). Small
result tables are copied to `results/tables/`, every number quoted below is in `results/key_numbers.csv`, and the
figures are in `figures/`. Random steps use a fixed seed (20261210).

| Stage | Scripts | Main outputs |
|---|---|---|
| Download | `src/s1_download.py`, `src/s2_download.py` | `raw/`, `data_s2/` |
| S1 | `s1_parse_kanagawa.py`, `s1_parse_fujisawa.py`, `s1_jta_panel.py`, `s1_features.py`, `s1_experiments.py`, `s1_jtta_compare.py`, `s1_report.py` | `out/forecast_summary.csv`, `out/sensitivity.csv`, `out/s1_tables.md` |
| S2 | `s2_features.py`, `s2_experiments.py` | `out_s2/e1_*.csv` to `out_s2/e7_*.csv` |
| Robustness | `robustness.py` | `out_rob/r1_*.csv` to `out_rob/r9_*.csv` |
| Figures and tables | `figures.py`, `collect_results.py` | `figures/*.png`, `results/` |

## Data sources

No raw data are committed: the scripts download each source from its publisher. Only derived aggregates
(coefficients, error summaries) are in `results/`.

| Source | Use | URL | Terms |
|---|---|---|---|
| Kanagawa Prefecture, 入込観光客調査 (tables 3 and 4), 2007-2025 | Monthly visitors by municipality | https://www.pref.kanagawa.jp/docs/b6m/cnt/f80022/p27746.html | Prefecture website terms; not redistributed here |
| Fujisawa City tourism statistics (観光客数統計, 海水浴客統計) | Fujisawa monthly visitors 1999-2025, beach counts | https://www.fujisawa-kanko.jp/info/stat.html | Not redistributed here |
| Japan Tourism Agency, 宿泊旅行統計調査 推移表 | Prefecture guest nights (Fukui, Kanagawa) | https://www.mlit.go.jp/kankocho/tokei_hakusyo/shukuhakutokei.html | MLIT website terms; not redistributed here |
| JTTA デジタル観光統計 (location-based visitor counts) | Same-source check, 2021-2026 | https://www.nihon-kankou.or.jp/home/jigyou/research/d-toukei/ | Not redistributed here |
| Japan Meteorological Agency, past daily weather (Tsujido, Yokohama, Odawara, Hakone) | Rain, temperature, sunshine | https://www.data.jma.go.jp/obd/stats/etrn/ | JMA website terms (compatible with CC BY 4.0) |
| Cabinet Office national holidays CSV | Calendar | https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv | Government of Japan standard terms |
| Kanagawa Prefecture population by municipality, 1 Jan 2026 | Visitors per resident | https://catalog.opendata.pref.kanagawa.jp/dataset/946b0d0704790f56927cac0ae6b343eb | Kanagawa open data catalogue |
| JARTIC police traffic counts (断面交通量情報), via the archive github.com/yasumorishima/japan-road-traffic | Hourly vehicles near Enoshima and Kamakura | https://github.com/yasumorishima/japan-road-traffic | Source: Japan Road Traffic Information Center (JARTIC); JARTIC terms state CC BY 4.0 compatibility; the archive is not endorsed by MLIT or JARTIC |
| Wikimedia pageviews API (ja.wikipedia) | Daily attention | https://wikimedia.org/api/rest_v1/ | CC0 |

Download URLs for Fujisawa and the JTA workbook point to the files current on 10 December 2026; publishers replace
them when new years are added, so later runs may need the new link and can extend the series.

## Results

Full write-up with every robustness check: [`results/RESULTS.md`](results/RESULTS.md). Generated tables:
[`results/tables.md`](results/tables.md).

| Finding | Estimate (95% CI) | Robustness |
|---|---|---|
| Monthly visitors per extra rainy weekend or holiday day, Kamakura | -2.02% (-3.39 to -0.63) | second station -2.49%; permutation p = 0.005; all 15 leave-one-year-out fits p < 0.05 |
| Same, Fujisawa (outside July and August) | -2.67% (-4.31 to -1.01) | second station -2.13%; permutation p = 0.015 |
| Same, Odawara | -2.41% (-3.87 to -0.93) | second station -2.03%; permutation p = 0.04 |
| Same, Hakone (hot springs) | -0.01% (-0.73 to 0.72) | no effect in any check |
| Fujisawa beaches, July and August | -4.51% (-8.47 to -0.37) | |
| Daily vehicles on heavy-rain days (Enoshima / Kamakura / Kokomae) | -7.12% / -5.89% / -6.08% | -5.14% to -7.06% across three stations; permutation p = 0.001 |
| Combination vs seasonal naive forecasts | better in 30 of 36 series (2015-2019), 25 of 36 (2024-2025) | bootstrap intervals exclude zero for only some cities |
| Seasonal agreement of road counts with visitors | Fujisawa 0.54, Kamakura 0.06 | road counts near Hachimangu fall 45% to 52% on 1-3 January |

![Forecast error by city](figures/fig1_mape_by_city.png)
![Rain effect on road counts](figures/fig2_rain_effect_roads.png)
![Rain effect on monthly visitors](figures/fig3_rain_effect_visitors.png)
![Road counts vs visitors](figures/fig4_roads_vs_visitors.png)
![Hour of day by rain intensity, off days (degree mark = not significant after Benjamini-Hochberg)](figures/fig5_hour_rain_heatmap.png)

## Limitations

- Monthly survey counts are estimates from counting points that change over time (Ebina and Ayase are unusable).
- Road counts are vehicles on trunk roads, residents and commuters included, so they are a weak visitor proxy by
  design; the detector set is fixed by coverage, not fitted.
- Weather is the daily total at one station (three in the robustness checks), so hourly results are about rainy days,
  not rain at that hour.
- COVID and shock windows were set with hindsight, publication lags are ignored, and there are only two post-COVID
  test years.

## Google Trends check

`inputs/google_trends/` holds Google Trends interest-over-time CSVs downloaded by hand from the Trends website on
10 December 2026 (Japan, monthly 2004 onwards, for 江ノ島, 鎌倉, 箱根, 小田原 and 茅ヶ崎; 江ノ島 weekly for the past
five years; "Kamakura" worldwide). They are committed because the website download cannot be scripted (Trends
robots.txt disallows automated access). Data source: Google Trends (https://www.google.com/trends).

`python src/trends_cities.py` compares each series with official monthly visitors (within-year seasonal
correlation, year-on-year correlation excluding 2020-22, and a one-month nowcast with no look-ahead). Output:
`results/tables/trends_cities.csv`. Only the specific place name 江ノ島 tracks the visitor season (r = 0.78);
broad city names such as 鎌倉 and 箱根 do not, and no series improved the nowcast.

## Licence

All rights reserved; no licence is granted for the code at this stage. Data remain under their publishers' terms above.
