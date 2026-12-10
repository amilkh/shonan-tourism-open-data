#!/usr/bin/env python3
"""Same-source comparison on JTTA デジタル観光統計 (観光来訪者数, monthly by municipality, 2021-01 to 2026-10).

1. Agreement with the Kanagawa survey (2021-2025) for every Kanagawa municipality in both: correlation of
   monthly log levels and of year-on-year log changes (2022-2025).
2. Seasonal-naive accuracy (DHDE baseline) for 2026-01..2026-10 targets with 2025 bases, h = 1..12 from
   rolling origins, Shonan focus cities vs Fukui DHDE node towns. Fukui is comparable from 2025-01 only
   (JTTA re-issued 2025 after Fukui revised its tourism points), so only 2026 targets are scored there.
Outputs: out/jtta_agreement.csv, out/jtta_sn_2026.csv
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("out")
OUT.mkdir(exist_ok=True)
FUKUI = {"18201": "Fukui city", "18210": "Sakai (Tojinbo)", "18206": "Katsuyama", "18208": "Awara",
         "18322": "Eiheiji", "18442+18501": "Mihama+Wakasa"}
SHONAN = {"14204": "Kamakura", "14205": "Fujisawa", "14207": "Chigasaki", "14206": "Odawara", "14382": "Hakone"}


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob("raw/jtta/*.csv"))])
    d["n"] = pd.to_numeric(d["人数"], errors="coerce")
    d["ym"] = d["年"] + "-" + d["月"].str.zfill(2)
    # later files (re-issued) override earlier ones for the same month
    d = d.drop_duplicates(["地域コード", "ym"], keep="last")
    return d[["地域コード", "地域名称", "ym", "n"]].rename(columns={"地域コード": "code", "地域名称": "name"})


def series(d: pd.DataFrame, code: str) -> pd.Series:
    codes = code.split("+")
    w = d[d.code.isin(codes)].pivot_table(index="ym", columns="code", values="n").dropna()
    if set(w.columns) != set(codes):
        return pd.Series(dtype=float)
    s = w.sum(axis=1)
    s.index = pd.PeriodIndex(s.index, freq="M")
    return s.sort_index()


def main() -> None:
    d = load()
    panel = pd.read_csv("data/panel.csv")
    agree = []
    names = d[d.code.str.startswith("14")].drop_duplicates("code").set_index("name").code
    for muni, g in panel[panel.year >= 2021].groupby("muni"):
        if muni not in names.index:
            continue
        j = series(d, names[muni])
        s = pd.Series(g.total.to_numpy(float), index=pd.PeriodIndex(g.ym, freq="M"))
        both = pd.concat([np.log(s), np.log(j)], axis=1, keys=["survey", "jtta"]).dropna()
        if len(both) < 36:
            continue
        dy = (both - both.shift(12)).dropna()
        agree.append({"muni": muni, "months": len(both), "r_level": both.corr().iloc[0, 1],
                      "r_yoy": dy.corr().iloc[0, 1], "n_yoy": len(dy),
                      "ratio_jtta_to_survey_2024": np.exp((both.jtta - both.survey)[[p.year == 2024 for p in both.index]].mean())})
    pd.DataFrame(agree).to_csv(OUT / "jtta_agreement.csv", index=False)

    rows = []
    for region, table in (("Shonan", SHONAN), ("Fukui", FUKUI)):
        for code, name in table.items():
            s = np.log(series(d, code))
            for t in pd.period_range("2026-01", "2026-10", freq="M"):
                b = t - 12
                if t in s.index and b in s.index:
                    ape = abs(np.exp(s[b] - s[t]) - 1) * 100   # |pred/actual - 1|
                    rows.append({"region": region, "series": name, "target": str(t), "ape": ape,
                                 "yoy_pct": (np.exp(s[t] - s[b]) - 1) * 100, "level": float(np.exp(s[t]))})
    sn = pd.DataFrame(rows)
    sn.to_csv(OUT / "jtta_sn_2026.csv", index=False)
    print(pd.DataFrame(agree).round(3).to_string())
    print(sn.groupby(["region", "series"]).agg(mape=("ape", "mean"), mean_level=("level", "mean"), n=("ape", "size")).round(1))


if __name__ == "__main__":
    main()
