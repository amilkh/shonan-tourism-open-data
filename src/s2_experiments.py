"""S2 experiments on daily road counts near Enoshima and Kamakura (JARTIC police detectors) + JMA + holidays + Wikipedia.
E1 weather and holiday response (day, hour); E2 Kamakura vs Enoshima co-movement; E3 fireworks events;
E4 monthly nowcast of Kanagawa visitor counts from daily road counts; E5 Wikipedia attention vs traffic.
Run after features.py:  python3 experiments.py   -> out_s2/*.csv"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from pathlib import Path

O = Path("out_s2")
day = pd.read_csv(O / "daily_panel.csv", index_col=0, parse_dates=True)
hg = pd.read_csv(O / "hourly_groups.csv.gz", parse_dates=["date"])
day["ym"] = day.index.strftime("%Y-%m"); day["year"] = day.index.year
day["rain1"] = (day.prcp >= 1).astype(int); day["rain10"] = (day.prcp >= 10).astype(int)
day["rain_next"] = day.rain1.reindex(day.index + pd.Timedelta(days=1)).values  # calendar next day, NaN if absent
day["rain_light"] = ((day.prcp >= 1) & (day.prcp < 10)).astype(int); day["rain_heavy"] = (day.prcp >= 10).astype(int)
day["month"] = day.index.month
# --- exclude COVID restriction period from regressions (2020-2021 not in data anyway; 2022 kept with year-month FE)
res = {}

def ols(formula, d, name):
    import re as _re
    need = [c for c in d.columns if _re.search(r"\b" + _re.escape(c) + r"\b", formula)]
    m = smf.ols(formula, d.dropna(subset=need)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return m

# E1 day level
rows = []
for g in ["eno", "kam", "kokomae"]:
    d = day.dropna(subset=[f"veh_{g}"]).copy(); d["y"] = np.log(d[f"veh_{g}"])
    f = "y ~ offday + rain_light + rain_heavy + tmax + sun + rain_next + C(ym)"
    m = ols(f, d, g)
    for k in ["offday", "rain_light", "rain_heavy", "tmax", "sun", "rain_next"]:
        rows.append(dict(group=g, term=k, coef=m.params[k], se=m.bse[k], lo=m.conf_int().loc[k, 0], hi=m.conf_int().loc[k, 1], n=int(m.nobs)))
pd.DataFrame(rows).to_csv(O / "e1_day_response.csv", index=False)
# same on weekends and in beach season only for eno / kam
rows = []
for g in ["eno", "kam"]:
    for lab, sel in [("offday_only", day.offday == 1), ("summer_offday", (day.offday == 1) & day.month.isin([7, 8])),
                     ("jan_offday", (day.offday == 1) & (day.month == 1)), ("weekday_only", day.offday == 0)]:
        d = day[sel].dropna(subset=[f"veh_{g}", "prcp", "tmax", "sun"]).copy(); d["y"] = np.log(d[f"veh_{g}"])
        m = ols("y ~ rain_light + rain_heavy + tmax + sun + C(ym)", d, g)
        for k in ["rain_light", "rain_heavy", "tmax", "sun"]:
            rows.append(dict(group=g, sample=lab, term=k, coef=m.params[k], se=m.bse[k], n=int(m.nobs)))
pd.DataFrame(rows).to_csv(O / "e1_day_subsamples.csv", index=False)
# hourly rain effect on off days
rows = []
for g in ["eno", "kam"]:
    h = hg[hg.group == g].merge(day[["offday", "rain1", "prcp", "tmax", "ym"]], left_on="date", right_index=True).dropna()
    h = h[h.offday == 1]
    for hr in range(6, 23):
        d = h[h.h == hr].copy(); d["y"] = np.log(d.vehicles.clip(lower=1))
        m = ols("y ~ rain1 + tmax + C(ym)", d, g)
        rows.append(dict(group=g, hour=hr, rain_coef=m.params["rain1"], rain_se=m.bse["rain1"], tmax_coef=m.params["tmax"], tmax_se=m.bse["tmax"], n=int(m.nobs)))
pd.DataFrame(rows).to_csv(O / "e1_hour_offday.csv", index=False)

# E2 co-movement and ratio
d = day.dropna(subset=["veh_eno", "veh_kam"]).copy()
for g in ["eno", "kam"]: d[f"y_{g}"] = np.log(d[f"veh_{g}"])
r = {}
for g in ["eno", "kam"]:
    m = smf.ols(f"y_{g} ~ C(ym) + C(dow) + holiday", d).fit(); d[f"r_{g}"] = m.resid
r["corr_resid_all"] = d.r_eno.corr(d.r_kam)
r["corr_resid_offday"] = d[d.offday == 1].r_eno.corr(d[d.offday == 1].r_kam)
r["corr_raw_log"] = d.y_eno.corr(d.y_kam)
r["n_days"] = len(d)
pd.Series(r).to_csv(O / "e2_comovement.csv", header=["value"])
d["lratio"] = d.y_kam - d.y_eno
rows = []
for lab, sel in [("all", d.offday >= 0), ("offday", d.offday == 1), ("summer_offday", (d.offday == 1) & d.month.isin([6, 7, 8, 9]))]:
    x = d[sel].dropna(subset=["prcp", "tmax", "sun"])
    m = ols("lratio ~ offday + rain_light + rain_heavy + tmax + sun + C(ym)", x, lab) if lab == "all" else ols("lratio ~ rain_light + rain_heavy + tmax + sun + C(ym)", x, lab)
    for k in m.params.index:
        if k.startswith("C(") or k == "Intercept": continue
        rows.append(dict(sample=lab, term=k, coef=m.params[k], se=m.bse[k], n=int(m.nobs)))
pd.DataFrame(rows).to_csv(O / "e2_ratio_model.csv", index=False)

# E3 events
EV = [("kamakura_fireworks", "2024-07-17", (18, 22)), ("kamakura_fireworks", "2025-07-18", (18, 22)),
      ("enoshima_fireworks", "2023-10-07", (17, 21)), ("enoshima_fireworks", "2023-10-20", (17, 21)),
      ("enoshima_fireworks", "2024-10-19", (17, 21)), ("enoshima_fireworks", "2025-10-18", (17, 21))]
rows = []
H = hg.pivot_table(index=["group", "date"], columns="h", values="vehicles")
def window_sum(g, dt, w):
    try: return H.loc[(g, dt), list(range(w[0], w[1] + 1))].sum()
    except KeyError: return np.nan
for name, ds, w in EV:
    dt = pd.Timestamp(ds)
    for g in ["eno", "kam"]:
        ev = window_sum(g, dt, w)
        ctrl = []
        for k in [-3, -2, -1, 1, 2, 3]:
            c = dt + pd.Timedelta(weeks=k)
            if c in day.index and day.loc[c, "holiday"] == 0 and day.loc[c, "prcp"] < 10:
                v = window_sum(g, c, w)
                if not np.isnan(v): ctrl.append(v)
        # placebo distribution: log ratio of window sum on other same-dow days vs mean of their own +-1..3 week controls
        rows.append(dict(event=name, date=ds, group=g, event_window=f"{w[0]}-{w[1]}h", event_veh=ev,
                         control_mean=np.mean(ctrl) if ctrl else np.nan, n_controls=len(ctrl),
                         log_ratio=np.log(ev / np.mean(ctrl)) if ctrl else np.nan,
                         rain_mm=day.loc[dt, "prcp"] if dt in day.index else np.nan))
ev = pd.DataFrame(rows)
# placebo spread: same computation for all same-dow days within +-8 weeks excluding event day, same window
pl = []
for name, ds, w in EV:
    dt = pd.Timestamp(ds)
    for g in ["eno", "kam"]:
        for k in range(-8, 9):
            if k == 0: continue
            p = dt + pd.Timedelta(weeks=k)
            if p not in day.index or day.loc[p, "holiday"] == 1: continue
            ctrl = []
            for j in [-3, -2, -1, 1, 2, 3]:
                c = p + pd.Timedelta(weeks=j)
                if c == dt or c not in day.index or day.loc[c, "holiday"] == 1 or day.loc[c, "prcp"] >= 10: continue
                v = window_sum(g, c, w)
                if not np.isnan(v): ctrl.append(v)
            v = window_sum(g, p, w)
            if ctrl and not np.isnan(v): pl.append(dict(event=name, date=ds, group=g, lr=np.log(v / np.mean(ctrl))))
pl = pd.DataFrame(pl)
sd = pl.groupby(["event", "date", "group"]).lr.agg(["std", "count"]).reset_index().rename(columns={"std": "placebo_sd", "count": "n_placebo"})
ev = ev.merge(sd, on=["event", "date", "group"], how="left"); ev["z_descriptive"] = ev.log_ratio / ev.placebo_sd  # not a calibrated test: <= 16 overlapping placebo days
ev.to_csv(O / "e3_events.csv", index=False)

# E4 monthly nowcast
kan = pd.read_csv("data/kanagawa_monthly.csv"); kan = kan[kan.month > 0]
kan["ym"] = kan.year.astype(str) + "-" + kan.month.astype(str).str.zfill(2)
cal = pd.read_csv("data/calendar_monthly.csv").set_index("ym")
mrows = []
for g in ["eno", "kam"]:
    s = day[[f"veh_{g}", "offday", "ym"]].dropna()
    for ym, x in s.groupby("ym"):
        if len(x) < 15: continue
        nd = int(cal.loc[ym, "n_days"]); no = int(cal.loc[ym, "offdays"])
        a = x[x.offday == 1][f"veh_{g}"]; b = x[x.offday == 0][f"veh_{g}"]
        if len(a) < 3 or len(b) < 5: continue
        mrows.append(dict(ym=ym, group=g, traffic=a.mean() * no + b.mean() * (nd - no), n_obs=len(x)))
mt = pd.DataFrame(mrows).pivot(index="ym", columns="group", values="traffic"); mt.columns = [f"tr_{c}" for c in mt.columns]
wk = day[[c for c in day.columns if c.startswith("wiki_")] + ["ym"]].groupby("ym").mean()
mt = mt.join(wk); mt.to_csv(O / "e4_monthly_traffic_index.csv")
PAIR = {"Fujisawa": ("藤沢市", "tr_eno", "wiki_江の島"), "Kamakura": ("鎌倉市", "tr_kam", "wiki_鎌倉市")}
out = []
for city, (muni, tcol, wcol) in PAIR.items():
    v = kan[kan.muni == muni].set_index("ym").total
    df = pd.DataFrame({"v": v}).join(mt[[tcol, wcol]]).dropna()
    df.index = pd.PeriodIndex(df.index, freq="M")
    full = pd.DataFrame({"v": v.copy()}); full.index = pd.PeriodIndex(full.index, freq="M")
    mtt = mt[[tcol, wcol]].copy(); mtt.index = pd.PeriodIndex(mtt.index, freq="M")
    full = full.join(mtt)
    full["dv"] = np.log(full.v) - np.log(full.v.shift(12, freq="M").reindex(full.index).values)
    full["dt"] = np.log(full[tcol]) - np.log(mtt[tcol].reindex(full.index - 12).values)
    full["dw"] = np.log(full[wcol]) - np.log(mtt[wcol].reindex(full.index - 12).values)
    full = full.dropna(subset=["dv", "dt", "dw"])
    full["year"] = full.index.year
    for ty in [2024, 2025]:
        tr = full[full.year < ty]; te = full[full.year == ty]
        for lab, cols in [("sn", []), ("traffic", ["dt"]), ("wiki", ["dw"]), ("traffic+wiki", ["dt", "dw"])]:
            if cols:
                X = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols]); b = np.linalg.lstsq(X, tr.dv, rcond=None)[0]
                pred = np.column_stack([np.ones(len(te))] + [te[c] for c in cols]) @ b
            else: pred = np.zeros(len(te))
            ape = np.abs(np.exp(pred - te.dv.values) - 1)  # |V_hat/V - 1| since V_hat = V_{t-12} exp(pred)
            out.append(dict(city=city, target_year=ty, model=lab, n_train=len(tr), n_test=len(te), mape=100 * ape.mean(), corr_dv_dt=te.dv.corr(te.dt)))
pd.DataFrame(out).to_csv(O / "e4_nowcast.csv", index=False)
# pooled corr of YoY changes
cr = []
for city, (muni, tcol, wcol) in PAIR.items():
    v = kan[kan.muni == muni].set_index("ym").total; v.index = pd.PeriodIndex(v.index, freq="M")
    mtt = mt[[tcol, wcol]].copy(); mtt.index = pd.PeriodIndex(mtt.index, freq="M")
    f = pd.DataFrame({"dv": np.log(v) - np.log(v.shift(12, freq="M").reindex(v.index).values)})
    f["dt"] = np.log(mtt[tcol].reindex(f.index)) - np.log(mtt[tcol].reindex(f.index - 12).values)
    f["dw"] = np.log(mtt[wcol].reindex(f.index)) - np.log(mtt[wcol].reindex(f.index - 12).values)
    f = f.dropna(); f = f[f.index.year.isin([2019, 2023, 2024, 2025])]
    cr.append(dict(city=city, n=len(f), corr_traffic=f.dv.corr(f.dt), corr_wiki=f.dv.corr(f.dw)))
pd.DataFrame(cr).to_csv(O / "e4_yoy_corr.csv", index=False)

# E5 attention vs traffic, daily residuals
rows = []
for g, wc in [("eno", "wiki_江の島"), ("kam", "wiki_鎌倉市"), ("kam", "wiki_鶴岡八幡宮")]:
    d = day.dropna(subset=[f"veh_{g}", wc]).copy(); d["y"] = np.log(d[f"veh_{g}"]); d["w"] = np.log(d[wc].clip(lower=1))
    for v in ["y", "w"]: d["r_" + v] = smf.ols(f"{v} ~ C(ym) + C(dow) + holiday", d).fit().resid
    for lag in [0, 1]:
        wl = d.r_w.reindex(d.index - pd.Timedelta(days=lag)).values
        rows.append(dict(group=g, wiki=wc, lag_days=lag, corr_resid=pd.Series(d.r_y.values).corr(pd.Series(wl)), n=len(d)))
pd.DataFrame(rows).to_csv(O / "e5_attention.csv", index=False)

# E7 missingness: is a valid-detector day related to weather or calendar?
allday = pd.DataFrame(index=pd.date_range("2018-01-01", "2025-12-31"))
allday = allday[(allday.index.year.isin([2018, 2019, 2022, 2023, 2024, 2025]))]
allday = allday.join(day[["offday", "rain1", "rain10", "tmax", "ym", "veh_eno", "veh_kam"]], how="left")
rows = []
for g in ["eno", "kam"]:
    allday["valid"] = allday[f"veh_{g}"].notna().astype(int)
    a = allday.copy(); a["ym"] = a.index.strftime("%Y-%m"); a["offday"] = a.offday.fillna(pd.Series(a.index.dayofweek.isin([5, 6]).astype(int), index=a.index))
    a["rain1"] = day.rain1.reindex(a.index).fillna(0); a["rain10"] = day.rain10.reindex(a.index).fillna(0)
    m = smf.ols("valid ~ offday + rain1 + rain10 + C(ym)", a).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    rows.append(dict(group=g, share_valid=a.valid.mean(), n_days=len(a), offday_coef=m.params["offday"], offday_se=m.bse["offday"], rain1_coef=m.params["rain1"], rain1_se=m.bse["rain1"], rain10_coef=m.params["rain10"], rain10_se=m.bse["rain10"]))
pd.DataFrame(rows).to_csv(O / "e7_missingness.csv", index=False)
# E6 holidays: Hatsumode (Jan 1-3) and Golden Week vs ordinary weekdays, by group, per year
rows = []
for g in ["hachiman", "kam", "eno"]:
    col = f"veh_{g}"
    for y in [2018, 2019, 2022, 2023, 2024, 2025]:
        base_j = day[(day.index >= f"{y}-01-10") & (day.index <= f"{y}-01-31") & (day.offday == 0)][col].dropna()
        base_g = day[(day.index.isin(pd.date_range(f"{y}-04-08", f"{y}-04-26").union(pd.date_range(f"{y}-05-13", f"{y}-05-31")))) & (day.offday == 0)][col].dropna()
        for lab, rng, base in [("jan1_3", pd.date_range(f"{y}-01-01", f"{y}-01-03"), base_j), ("gw_0429_0506", pd.date_range(f"{y}-04-29", f"{y}-05-06"), base_g)]:
            x = day.reindex(rng)[col].dropna()
            if len(x) and len(base): rows.append(dict(group=g, year=y, window=lab, n_days=len(x), log_ratio=np.log(x.mean() / base.mean())))
pd.DataFrame(rows).to_csv(O / "e6_holiday_windows.csv", index=False)
# E6b weekday vs off-day hourly profile
rows = []
for g in ["eno", "kam", "hachiman"]:
    h = hg[hg.group == g].merge(day[["offday", "ym"]], left_on="date", right_index=True)
    for hr in range(0, 24):
        d = h[h.h == hr].copy(); d["y"] = np.log(d.vehicles.clip(lower=1))
        m = smf.ols("y ~ offday + C(ym)", d).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append(dict(group=g, hour=hr, offday_coef=m.params["offday"], se=m.bse["offday"]))
pd.DataFrame(rows).to_csv(O / "e6_offday_profile.csv", index=False)
# E6c seasonal co-movement of monthly traffic index with monthly visitors (year effects removed) and annual level vs 2019
rows = []
for city, (muni, tcol, wcol) in PAIR.items():
    v = kan[kan.muni == muni].set_index("ym").total
    f = pd.DataFrame({"lv": np.log(v)}).join(np.log(mt[[tcol]]).rename(columns={tcol: "lt"})).dropna()
    f["year"] = f.index.str[:4]
    f2 = f.copy()
    for c in ["lv", "lt"]: f2[c] = f[c] - f.groupby("year")[c].transform("mean")
    f2 = f2[f.year.isin(["2018", "2019", "2022", "2023", "2024", "2025"])]
    rows.append(dict(city=city, kind="seasonal_corr_within_year", value=f2["lv"].corr(f2["lt"]), n=len(f2)))
    ann = f.groupby("year")[["lv", "lt"]].mean()
    for y in ["2022", "2023", "2024", "2025"]:
        rows.append(dict(city=city, kind=f"visitors_vs_2019_{y}", value=np.exp(ann.loc[y, "lv"] - ann.loc["2019", "lv"]), n=12))
        rows.append(dict(city=city, kind=f"traffic_vs_2019_{y}", value=np.exp(ann.loc[y, "lt"] - ann.loc["2019", "lt"]), n=12))
pd.DataFrame(rows).to_csv(O / "e6_seasonal_annual.csv", index=False)
print("done")
