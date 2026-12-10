#!/usr/bin/env python3
"""Build the monthly panel for S1: visitors, calendar, weather, events, windows.

Inputs (raw/): kanagawa table 3 (parsed in data/kanagawa_monthly.csv), Fujisawa monthly
(data/fujisawa_monthly.csv), jma/<station>_<y>_<m>.csv, holidays.csv, kanagawa/<year>_t4.*,
population/jinkotosetai_r8_1.xlsx.
Output: data/panel.csv (one row per muni-month), data/weather_monthly.csv,
data/calendar_monthly.csv, data/population.csv, data/events.csv
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAW, DATA = Path("raw"), Path("data")

# nearest of the four Kanagawa stations downloaded
STATION = {
    "鎌倉市": "tsujido", "藤沢市": "tsujido", "茅ヶ崎市": "tsujido", "寒川町": "tsujido", "平塚市": "tsujido",
    "大磯町": "tsujido", "二宮町": "odawara", "逗子市": "tsujido", "葉山町": "tsujido", "綾瀬市": "tsujido",
    "大和市": "tsujido", "海老名市": "tsujido", "座間市": "yokohama",
    "小田原市": "odawara", "南足柄市": "odawara", "開成町": "odawara", "大井町": "odawara", "松田町": "odawara",
    "山北町": "odawara", "中井町": "odawara", "真鶴町": "odawara", "湯河原町": "odawara", "箱根町": "hakone",
    "横浜市": "yokohama", "川崎市": "yokohama", "横須賀市": "yokohama", "三浦市": "yokohama",
    "相模原市": "yokohama", "厚木市": "yokohama", "伊勢原市": "yokohama", "秦野市": "odawara",
    "愛川町": "yokohama", "清川村": "yokohama",
}

# Explicit shock windows (inclusive, YYYY-MM). Documented public events; months inside are excluded
# from sensitivity fits and treated as missing by the "skip" forecast variants.
WINDOWS = {
    "covid": ("2020-03", "2022-12"),
    "covid_long": ("2020-03", "2023-04"),      # sensitivity: until COVID moved to class 5 (8 May 2023)
    "quake2011": ("2011-03", "2011-05"),
}
MUNI_WINDOWS = {
    "箱根町": [("2015-05", "2016-10"),         # Owakudani volcanic alert (level 2-3, raised 6 May 2015, back to 1 Nov 2016)
              ("2019-10", "2020-07")],         # Typhoon Hagibis: Hakone Tozan rail suspended 12 Oct 2019 to 23 Jul 2020
}


def num(x):
    if pd.isna(x):
        return np.nan
    s = str(x).replace(")", "").replace("]", "").replace(" ", "").strip()
    if s in ("--",):
        return 0.0                      # JMA '--': no precipitation observed
    try:
        return float(s)
    except ValueError:
        return np.nan


def weather() -> pd.DataFrame:
    hol = holidays()
    rows = []
    for f in sorted((RAW / "jma").glob("*.csv")):
        st, y, m = f.stem.rsplit("_", 2)
        try:
            d = pd.read_csv(f)
        except Exception:  # noqa: BLE001
            continue
        if d.columns[0] == "ERROR" or d.empty:
            continue
        cols = list(d.columns)
        pc = next(c for c in cols if "降水量" in c and "合計" in c)
        tc = next(c for c in cols if c.startswith("気温") and "平均" in c)
        tx = next((c for c in cols if c.startswith("気温") and "最高" in c), None)
        sc = next((c for c in cols if c.startswith("日照")), None)
        day = pd.to_numeric(d[cols[0]], errors="coerce")
        dd = pd.DataFrame({
            "date": pd.to_datetime(dict(year=int(y), month=int(m), day=day), errors="coerce"),
            "prcp": d[pc].map(num), "tavg": d[tc].map(num),
            "tmax": d[tx].map(num) if tx else np.nan, "sun": d[sc].map(num) if sc else np.nan,
        }).dropna(subset=["date"])
        dd["off"] = dd.date.isin(hol) | (dd.date.dt.dayofweek >= 5)
        dd["wet1"] = dd.prcp >= 1
        dd["wet10"] = dd.prcp >= 10
        rows.append({
            "station": st, "ym": f"{y}-{m}",
            "prcp": dd.prcp.sum(min_count=20), "wet_days": dd.wet1.sum(), "heavy_days": dd.wet10.sum(),
            "wet_off": (dd.wet1 & dd.off).sum(), "wet_work": (dd.wet1 & ~dd.off).sum(),
            "heavy_off": (dd.wet10 & dd.off).sum(),
            "tavg": dd.tavg.mean(), "hot_days": (dd.tmax >= 30).sum() if tx else np.nan,
            "sun": dd.sun.sum(min_count=20), "n_obs": dd.prcp.notna().sum(),
        })
    w = pd.DataFrame(rows)
    w.loc[w.n_obs < 20, ["prcp", "wet_days", "heavy_days", "wet_off", "wet_work", "heavy_off"]] = np.nan
    # Hakone AMeDAS (0390) records precipitation only: borrow temperature and sunshine from Odawara (about 15 km).
    # The fits use year-on-year changes, which are regionally coherent even though Hakone is cooler.
    od = w[w.station == "odawara"].set_index("ym")
    hk = w.station == "hakone"
    for c in ("tavg", "sun", "hot_days"):
        w.loc[hk, c] = w.loc[hk, "ym"].map(od[c]).to_numpy()
    return w


def holidays() -> pd.DatetimeIndex:
    h = pd.read_csv(RAW / "holidays.csv")
    d = pd.to_datetime(h.iloc[:, 0], errors="coerce").dropna()
    # New Year days off by custom (Dec 29 - Jan 3) count as off days for leisure demand
    extra = [pd.Timestamp(y, 12, dd) for y in range(1998, 2027) for dd in (29, 30, 31)] + \
            [pd.Timestamp(y, 1, dd) for y in range(1998, 2027) for dd in (2, 3)]
    return pd.DatetimeIndex(sorted(set(d) | set(extra)))


def calendar() -> pd.DataFrame:
    hol = holidays()
    days = pd.DataFrame({"date": pd.date_range("1998-01-01", "2026-12-31")})
    days["off"] = days.date.isin(hol) | (days.date.dt.dayofweek >= 5)
    days["hol_weekday"] = days.date.isin(hol) & (days.date.dt.dayofweek < 5)
    # runs of consecutive off days; days in runs of 3+ are "long weekend" days
    run_id = (days.off != days.off.shift()).cumsum()
    run_len = days.groupby(run_id).off.transform("size").where(days.off, 0)
    days["long_off"] = run_len >= 3
    days["ym"] = days.date.dt.strftime("%Y-%m")
    c = days.groupby("ym").agg(n_days=("off", "size"), offdays=("off", "sum"), hol_weekday=("hol_weekday", "sum"),
                               long_off=("long_off", "sum")).reset_index()
    return c


EVENTS = {  # event name pattern -> (muni, usual month)
    "鎌倉花火": ("鎌倉市", 7), "江の島花火": ("藤沢市", 10), "ちがさき花火": ("茅ヶ崎市", 8),
    "サザン芸術花火": ("茅ヶ崎市", 10), "酒匂川花火": ("小田原市", 8),
}


def events() -> pd.DataFrame:
    rows = []
    for f in sorted((RAW / "kanagawa").glob("*_t4.*")):
        year = int(f.name[:4])
        if f.suffix == ".pdf":
            txt = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True).stdout.decode("utf-8", "ignore")
        else:
            try:
                txt = "\n".join(" ".join(str(c) for c in r if pd.notna(c))
                                for _, df in pd.read_excel(f, sheet_name=None, header=None).items()
                                for r in df.itertuples(index=False))
            except Exception as e:  # noqa: BLE001 - some old XLS files do not open; events left unknown
                print("t4 unreadable", f.name, type(e).__name__)
                continue
        txt = unicodedata.normalize("NFKC", txt)
        for pat, (muni, month) in EVENTS.items():
            m = re.search(pat + r"[^\n行]{0,30}行事\s+([\d,]+)", txt)
            rows.append({"year": year, "event": pat, "muni": muni, "month": month,
                         "count_k": float(m.group(1).replace(",", "")) if m else np.nan})
    return pd.DataFrame(rows)


def population() -> pd.DataFrame:
    x = pd.read_excel(RAW / "population/jinkotosetai_r8_1.xlsx", header=None)
    rows = []
    for _, r in x.iterrows():
        name = str(r[1]).replace(" ", "").replace("　", "")
        if re.fullmatch(r".+(市|町|村)", name) and pd.notna(r[4]):
            rows.append({"muni": name.replace("茅ケ崎市", "茅ヶ崎市"), "pop_2026": int(r[4])})
    return pd.DataFrame(rows).drop_duplicates("muni")


def in_window(ym: pd.Series, a: str, b: str) -> pd.Series:
    return (ym >= a) & (ym <= b)


def main() -> None:
    k = pd.read_csv(DATA / "kanagawa_monthly.csv")
    k = k[k.month > 0].copy()
    f = pd.read_csv(DATA / "fujisawa_monthly.csv")
    f = f[f.year < 2007].assign(muni="藤沢市")
    v = pd.concat([f, k], ignore_index=True)
    v["ym"] = v.year.astype(str) + "-" + v.month.astype(int).map("{:02d}".format)
    w = weather()
    w.to_csv(DATA / "weather_monthly.csv", index=False)
    c = calendar()
    c.to_csv(DATA / "calendar_monthly.csv", index=False)
    e = events()
    e.to_csv(DATA / "events.csv", index=False)
    p = population()
    p.to_csv(DATA / "population.csv", index=False)

    v["station"] = v.muni.map(STATION)
    panel = v.merge(c, on="ym", how="left").merge(w, on=["station", "ym"], how="left").merge(p, on="muni", how="left")
    for name, (a, b) in WINDOWS.items():
        panel[f"win_{name}"] = in_window(panel.ym, a, b)
    panel["win_local"] = False
    for muni, wins in MUNI_WINDOWS.items():
        for a, b in wins:
            panel.loc[(panel.muni == muni) & in_window(panel.ym, a, b), "win_local"] = True
    # event held flag for the usual month (NaN when the year is outside the table coverage)
    panel["event_k"] = 0.0
    for _, r in e.iterrows():
        sel = (panel.muni == r.muni) & (panel.year == r.year) & (panel.month == r.month)
        panel.loc[sel, "event_k"] = panel.loc[sel, "event_k"] + (0 if np.isnan(r.count_k) else r.count_k)
    panel.to_csv(DATA / "panel.csv", index=False)
    print("panel", panel.shape, "munis", panel.muni.nunique(), "weather missing share",
          round(panel.prcp.isna().mean(), 3))
    print(e.pivot_table(index="year", columns="event", values="count_k").to_string())
    print(p[p.muni.isin(["鎌倉市", "藤沢市", "茅ヶ崎市", "小田原市", "箱根町"])].to_string())


if __name__ == "__main__":
    main()
