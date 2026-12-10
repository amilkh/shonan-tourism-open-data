#!/usr/bin/env python3
"""Google Trends (website CSV downloads, 10 Dec 2026; inputs/google_trends) vs official monthly visitors, five Shonan-area cities.
Visitors: Kanagawa visitor survey (Kamakura, Hakone, Odawara, Chigasaki) and Fujisawa City (Enoshima term).
Per city: within-year seasonal correlation, YoY change correlation (excl. 2020-22), and a nowcast test:
seasonal naive (same month last year) vs a shrunk Trends adjustment SN * (trend YoY ratio)^b, with b fitted on
earlier years only (expanding window), so no look-ahead. Targets 2012-2019 and 2023-2025. Dec 2026 dropped."""
import numpy as np
import pandas as pd

G = "inputs/google_trends/"
def trend(f):
    t = pd.read_csv(G + f, skiprows=2)
    t.columns = ["ym", "trend"]
    t["ym"] = pd.PeriodIndex(t.ym, freq="M")
    return t[t.ym < pd.Period("2026-12", "M")].set_index("ym").trend.replace(0, np.nan)

k = pd.read_csv("data/kanagawa_monthly.csv")
k = k[k.month.between(1, 12)]
def kana(muni):
    s = k[k.muni == muni]
    return pd.Series(s.total.values, index=pd.PeriodIndex.from_fields(year=s.year, month=s.month, freq="M"))
f = pd.read_csv("data/fujisawa_monthly.csv"); f = f[f.month.between(1, 12)]
fuj = pd.Series(f.total.values, index=pd.PeriodIndex.from_fields(year=f.year, month=f.month, freq="M"))

cities = [("Kamakura", "kamakura_jp_monthly.csv", kana("鎌倉市")), ("Fujisawa (江ノ島)", "enoshima_monthly", fuj),
          ("Hakone", "hakone_jp_monthly.csv", kana("箱根町")), ("Odawara", "odawara_jp_monthly.csv", kana("小田原市")),
          ("Chigasaki", "chigasaki_jp_monthly.csv", kana("茅ヶ崎市")),
          ("Kamakura (worldwide 'Kamakura')", "kamakura_world_monthly.csv", kana("鎌倉市"))]
eno = pd.read_csv(G + "enoshima_jp_monthly.csv"); eno.columns = ["ym", "trend"]
eno["ym"] = pd.to_datetime(eno.ym).dt.to_period("M"); eno = eno.set_index("ym").trend.replace(0, np.nan)

rows = []
for name, fn, vis in cities:
    tr = eno if fn == "enoshima_monthly" else trend(fn)
    d = pd.concat([tr.rename("trend"), vis.rename("vis")], axis=1).dropna()
    d = d[d.vis > 0]
    sh = d.groupby(d.index.year).transform(lambda s: s / s.sum())
    seas = sh.trend.corr(sh.vis)
    y = np.log(d).diff(12).dropna()
    y = y[~y.index.year.isin([2020, 2021, 2022])]
    yoy = y.trend.corr(y.vis)
    # nowcast with shrinkage b fitted on past YoY pairs only
    res = []
    for p in d.index:
        if not ((2012 <= p.year <= 2019) or (2023 <= p.year <= 2025)) or (p - 12) not in d.index:
            continue
        past = y[y.index < p - 1]
        if len(past) < 24:
            continue
        b = np.clip((past.trend * past.vis).sum() / (past.trend ** 2).sum(), 0, 1)
        sn = d.vis[p - 12]
        nc = sn * (d.trend[p] / d.trend[p - 12]) ** b
        a = d.vis[p]
        res.append((abs(sn - a) / a, abs(nc - a) / a))
    r = np.array(res)
    rows.append(dict(city=name, months=len(d), seasonal_r=round(seas, 2), yoy_r=round(yoy, 2),
                     mape_sn=round(100 * r[:, 0].mean(), 1), mape_trends=round(100 * r[:, 1].mean(), 1),
                     trends_better_share=round(100 * (r[:, 1] < r[:, 0]).mean()), n_targets=len(r)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("results/tables/trends_cities.csv", index=False)
