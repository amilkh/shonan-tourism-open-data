"""S2 features: daily/hourly traffic groups for Enoshima and Kamakura, JMA daily weather, holidays, Wikipedia views.
Reads data_s2/ (from download.py). Writes out_s2/daily_panel.csv and out_s2/hourly_groups.csv.gz.
Run: python3 features.py"""
import glob, io, os, re
from pathlib import Path
import numpy as np, pandas as pd

D = Path("data_s2"); O = Path("out_s2"); O.mkdir(exist_ok=True)

# point groups by name (inbound/outbound both). Names are Kanagawa police detector names (JARTIC 断面交通量).
GROUPS = {
    "eno": r"国道１３４号.*(?:江ノ島入口|片瀬東浜|腰越橋|小動)|国道４６７号.*(?:江ノ島駅前|片瀬東浜)",
    "kam": r"(?:横浜鎌倉線|藤沢鎌倉線).*(?:鶴岡八幡宮前|鎌倉駅入口|由比ヶ浜二丁目|長谷|坂ノ下)|国道１３４号.*(?:稲村ヶ崎駅入口|由比が浜四丁目|鎌倉高校駅前)",
    "hachiman": r"鶴岡八幡宮前",
    "kokomae": r"国道１３４号.*鎌倉高校駅前",
}

def load_traffic() -> pd.DataFrame:
    fs = sorted(glob.glob(str(D / "traffic" / "hourly_*.csv.gz")))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["name"] = df["name"].str.replace("　", "")
    df["hour"] = pd.to_datetime(df["hour_jst"])
    return df

def num(x):
    """JMA cell to float: '--' (no precipitation observed) is 0; quality marks ')' ']' are stripped; '///' 'x' are NaN."""
    if pd.isna(x):
        return np.nan
    s = str(x).replace(")", "").replace("]", "").replace(" ", "").strip()
    if s == "--":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan

def weather_daily() -> pd.DataFrame:
    out = []
    for f in sorted(glob.glob("raw/jma/*.csv")):
        st, y, m = Path(f).stem.rsplit("_", 2)
        if not 2018 <= int(y) <= 2025:
            continue
        x = pd.read_csv(f)
        if "ERROR" in x.columns[0] or x.empty:
            continue
        cols = list(x.columns)
        pick = lambda f_: next((c for c in cols if f_(c)), None)
        pc = pick(lambda c: "降水量" in c and "合計" in c)
        tc = pick(lambda c: c.startswith("気温") and "平均" in c)
        tx = pick(lambda c: c.startswith("気温") and "最高" in c)
        tn = pick(lambda c: c.startswith("気温") and "最低" in c)
        sc = pick(lambda c: c.startswith("日照"))
        d = pd.DataFrame({"date": pd.to_datetime(f"{y}-{m}-01") + pd.to_timedelta(pd.to_numeric(x[cols[0]], errors="coerce") - 1, unit="D")})
        for name, c in [("prcp", pc), ("tavg", tc), ("tmax", tx), ("tmin", tn), ("sun", sc)]:
            d[name] = x[c].map(num) if c else np.nan
        d["station"] = st
        out.append(d.dropna(subset=["date"]))
    return pd.concat(out, ignore_index=True)

def main():
    t = load_traffic()
    t["vehicles"] = pd.to_numeric(t["vehicles"], errors="coerce")
    t = t[t.n_5min >= 9].copy()  # hours with >= 9 of 12 five-minute slots; scaled up to 12 (missing slots are sporadic)
    t["vehicles"] = t["vehicles"] * 12 / t["n_5min"]
    t["date"] = t.hour.dt.normalize(); t["h"] = t.hour.dt.hour
    rows = []
    for g, pat in GROUPS.items():
        s = t[t.name.str.contains(pat, regex=True)].copy()
        s["pid"] = s.source.astype(str) + "_" + s.point.astype(str)
        # keep points observed in >= 80% of their months' days: composition stability checked by coverage
        cov = s.groupby("pid").date.nunique()
        mon = s.groupby("pid").hour.apply(lambda x: x.dt.strftime("%Y-%m").nunique())
        # fixed point set: detectors present in all 72 months and with complete hours on >= 95% of their days
        s = s[s.pid.isin(mon[mon == mon.max()].index)]
        comp = s.groupby(["date", "pid"]).h.nunique().unstack().ge(24)
        good = comp.mean()[comp.mean() >= 0.95].index
        s = s[s.pid.isin(good)]
        keep = good; npt = len(keep)
        full = comp[good].sum(axis=1)
        okd = full[full == npt].index
        hh = s[s.date.isin(okd)].groupby(["date", "h"]).vehicles.sum().reset_index()
        hh["group"] = g; hh["n_points"] = npt; rows.append(hh)
        print(g, "points", npt, "days", len(okd))
    hg = pd.concat(rows); hg.to_csv(O / "hourly_groups.csv.gz", index=False)
    day = hg.groupby(["group", "date"]).vehicles.sum().unstack(0)
    day.columns = [f"veh_{c}" for c in day.columns]
    # daytime (10-16) share for kam/eno
    dt = hg[hg.h.between(10, 16)].groupby(["group", "date"]).vehicles.sum().unstack(0)
    dt.columns = [f"day_{c}" for c in dt.columns]
    day = day.join(dt)
    day.index = pd.to_datetime(day.index)
    # weather: daily JMA values from raw/jma (S1 download). Main station Tsujido AMeDAS (WX_STATION overrides);
    # all Kanagawa stations are also written to out_s2/weather_daily.csv for the robustness checks.
    wall = weather_daily()
    wall.to_csv(O / "weather_daily.csv", index=False)
    st = os.environ.get("WX_STATION", "tsujido")
    w = wall[wall.station == st].drop(columns="station")
    day = day.join(w.set_index("date"))
    hol = pd.read_csv("raw/holidays.csv"); hol.columns = ["d", "n"]
    hd = set(pd.to_datetime(hol.d))
    day["dow"] = day.index.dayofweek
    day["holiday"] = day.index.isin(hd).astype(int)
    day["offday"] = ((day.dow >= 5) | (day.holiday == 1)).astype(int)
    # wikipedia
    wk = []
    for f in glob.glob(str(D / "wiki" / "*.csv")):
        x = pd.read_csv(f); wk.append(x)
    if wk:
        wk = pd.concat(wk).pivot(index="date", columns="title", values="views")
        wk.index = pd.to_datetime(wk.index.astype(str)); wk.columns = [f"wiki_{c}" for c in wk.columns]
        day = day.join(wk)
    day.to_csv(O / "daily_panel.csv"); print(day.describe().T.head(30))

if __name__ == "__main__":
    main()
