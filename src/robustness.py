#!/usr/bin/env python3
"""Robustness checks for S1 (monthly visitors) and S2 (daily and hourly road counts).

R1 alternative weather stations (S1 sensitivity, S2 day-level rain response)
R2 placebo weather: weather permuted within calendar month (S1) or within year-month (S2)
R3 leave-one-year-out (S1 rainy-off-day coefficient, S2 rain coefficients)
R4 moving-block bootstrap CIs for the MAPE difference Combo - SN (S1, skip variant)
R5 multiplicity correction (Holm, Benjamini-Hochberg) for the hourly rainy-off-day coefficients
R6 hour-of-day x rain-intensity response on off days (heatmap data)
R7 Kamakura/Enoshima traffic ratio by daily maximum temperature on off days
R8 longer COVID window (to 2023-04) for the S1 sensitivity fits
R9 bootstrap CI for the S2 monthly evaluation (road counts vs seasonal naive)

Reads out/, data/, out_s2/ written by the S1 and S2 steps. Writes out_rob/*.csv. Fixed seed.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent))
from s1_experiments import CAL_X, EN, FOCUS, WX_X, sensitivity  # noqa: E402

warnings.filterwarnings("ignore")
O = Path("out_rob")
O.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261210)
N_PERM = 1000
N_BOOT = 2000
WIN = ["win_covid", "win_quake2011", "win_local"]


# ── helpers ───────────────────────────────────────────────────────────────────

def s1_design(panel: pd.DataFrame, muni: str, window_cols=WIN, start="2008-01") -> pd.DataFrame:
    """Same construction as s1_experiments.sensitivity: YoY log change on YoY change in calendar and weather."""
    g = panel[panel.muni == muni].sort_values("ym")
    g = g.set_index(pd.PeriodIndex(g.ym, freq="M"))
    g = g[~g.index.duplicated()].asfreq("M")
    y = np.log(g.total.where(g.total > 0))
    excl = g[window_cols].fillna(False).astype(bool).any(axis=1)
    d = pd.DataFrame({"dy": y - y.shift(12)})
    for c in CAL_X + WX_X:
        d["d_" + c] = g[c] - g[c].shift(12)
    d["summer"] = [p.month in (7, 8) for p in d.index]
    d["d_wet_off_summer"] = d["d_wet_off"] * d["summer"]
    bad = excl | excl.shift(12).fillna(False).astype(bool)
    return d[(~bad) & (d.index >= pd.Period(start, "M"))].dropna()


S1_COLS = ["d_" + c for c in CAL_X + WX_X] + ["d_wet_off_summer"]


def s1_fit(d: pd.DataFrame, hac=True):
    X = sm.add_constant(d[S1_COLS].astype(float))
    if hac:
        return sm.OLS(d.dy.astype(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    return sm.OLS(d.dy.astype(float), X).fit()


def demean(df: pd.DataFrame, cols: list[str], by: str) -> pd.DataFrame:
    return df[cols] - df.groupby(by)[cols].transform("mean")


def fe_coefs(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def load_day() -> pd.DataFrame:
    day = pd.read_csv("out_s2/daily_panel.csv", index_col=0, parse_dates=True)
    day["ym"] = day.index.strftime("%Y-%m")
    day["year"] = day.index.year
    day["month"] = day.index.month
    return day


def add_rain(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["rain1"] = (d.prcp >= 1).astype(int)
    d["rain_light"] = ((d.prcp >= 1) & (d.prcp < 10)).astype(int)
    d["rain_heavy"] = (d.prcp >= 10).astype(int)
    return d


E1F = "y ~ offday + rain_light + rain_heavy + tmax + sun + C(ym)"
GROUPS = {"eno": "Enoshima", "kam": "Kamakura", "kokomae": "Kokomae"}


def e1_fit(day: pd.DataFrame, g: str):
    d = add_rain(day).dropna(subset=[f"veh_{g}", "prcp", "tmax", "sun"]).copy()
    d["y"] = np.log(d[f"veh_{g}"])
    return smf.ols(E1F, d).fit(cov_type="HAC", cov_kwds={"maxlags": 3}), d


# ── S1 ────────────────────────────────────────────────────────────────────────

def r1_s1_alt_station(panel: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv("data/weather_monthly.csv")
    alt = {"鎌倉市": "yokohama", "藤沢市": "yokohama", "茅ヶ崎市": "yokohama", "小田原市": "tsujido", "箱根町": "odawara"}
    rows = []
    for muni in FOCUS:
        for label, st in (("main", None), ("alt", alt[muni])):
            p = panel[panel.muni == muni].copy()
            if st:
                ws = w[w.station == st].set_index("ym")
                for c in WX_X:
                    p[c] = p.ym.map(ws[c]).to_numpy()
            d = s1_design(p, muni)
            if len(d) < 48:
                continue
            r = s1_fit(d)
            rows.append({"city": EN[muni], "station": st or p.station.iloc[0], "spec": label, "n": len(d),
                         "coef_wet_off": r.params["d_wet_off"], "se": r.bse["d_wet_off"], "p": r.pvalues["d_wet_off"]})
    return pd.DataFrame(rows)


def r2_s1_placebo(panel: pd.DataFrame) -> pd.DataFrame:
    """Permute the weather deltas (all four jointly) across years within the same calendar month."""
    rows = []
    for muni in FOCUS:
        d = s1_design(panel, muni)
        if len(d) < 48:
            continue
        actual = s1_fit(d, hac=False).params["d_wet_off"]
        months = np.array([p.month for p in d.index])
        wx = ["d_" + c for c in WX_X]
        draws = []
        for _ in range(N_PERM):
            dd = d.copy()
            for m in np.unique(months):
                idx = np.where(months == m)[0]
                dd.iloc[idx, [dd.columns.get_loc(c) for c in wx]] = dd.iloc[RNG.permutation(idx)][wx].to_numpy()
            dd["d_wet_off_summer"] = dd["d_wet_off"] * dd["summer"]
            draws.append(s1_fit(dd, hac=False).params["d_wet_off"])
        draws = np.array(draws)
        rows.append({"city": EN[muni], "actual": actual, "placebo_mean": draws.mean(), "placebo_sd": draws.std(),
                     "perm_p_two_sided": (np.sum(np.abs(draws) >= abs(actual)) + 1) / (N_PERM + 1), "n_perm": N_PERM})
    return pd.DataFrame(rows)


def r3_s1_loyo(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for muni in FOCUS:
        d = s1_design(panel, muni)
        if len(d) < 48:
            continue
        years = sorted({p.year for p in d.index})
        for y in years:
            dd = d[[p.year != y for p in d.index]]
            r = s1_fit(dd)
            rows.append({"city": EN[muni], "dropped_year": y, "coef_wet_off": r.params["d_wet_off"],
                         "se": r.bse["d_wet_off"], "p": r.pvalues["d_wet_off"]})
    return pd.DataFrame(rows)


def r8_s1_covid_long(panel: pd.DataFrame) -> pd.DataFrame:
    a = sensitivity(panel, CAL_X + WX_X, WIN)
    b = sensitivity(panel, CAL_X + WX_X, ["win_covid_long", "win_quake2011", "win_local"])
    keep = ["muni", "n", "d_wet_off", "d_wet_off_se", "d_wet_off_p"]
    m = a[keep].merge(b[keep], on="muni", suffixes=("_main", "_covidlong"))
    m["city"] = m.muni.map(lambda x: EN.get(x, x))
    return m[m.muni.isin(FOCUS)]


def block_boot_mean_diff(diff_by_month: pd.Series, n_cells: pd.Series, block=6) -> np.ndarray:
    """Circular moving-block bootstrap over ordered target months; statistic = cell-weighted mean difference."""
    v = diff_by_month.to_numpy()
    w = n_cells.to_numpy()
    n = len(v)
    nb = int(np.ceil(n / block))
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        starts = RNG.integers(0, n, nb)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        out[b] = np.sum(v[idx] * w[idx]) / np.sum(w[idx])
    return out


def r4_mape_boot() -> pd.DataFrame:
    cells = pd.read_csv("out/forecast_cells.csv.gz")
    series = list(EN.values()) + ["Fujisawa_long", "Fukui_nights", "Kanagawa_nights"]
    cells = cells[(cells.variant == "skip") & cells.series.isin(series) & cells.model.isin(["SN", "Combo"])]
    rows = []
    for (s, w), g in cells.groupby(["series", "window"]):
        p = g.pivot_table(index=["origin", "h", "target"], columns="model", values="ape").dropna().reset_index()
        p["d"] = p.Combo - p.SN
        bym = p.groupby("target").agg(d=("d", "mean"), n=("d", "size")).sort_index()
        boot = block_boot_mean_diff(bym.d, bym.n)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"series": s, "window": w, "cells": len(p), "target_months": len(bym),
                     "mape_sn": p.SN.mean(), "mape_combo": p.Combo.mean(), "diff_pts": p.d.mean(),
                     "ci_lo": lo, "ci_hi": hi, "share_boot_below_0": float(np.mean(boot < 0))})
    return pd.DataFrame(rows)


# ── S2 ────────────────────────────────────────────────────────────────────────

def r1_s2_alt_station(day: pd.DataFrame) -> pd.DataFrame:
    wd = pd.read_csv("out_s2/weather_daily.csv", parse_dates=["date"])
    rows = []
    for st in ("tsujido", "yokohama", "odawara"):
        ws = wd[wd.station == st].set_index("date")
        dd = day.copy()
        for c in ("prcp", "tmax", "sun"):
            dd[c] = ws[c].reindex(dd.index).to_numpy()
        for g in GROUPS:
            m, d = e1_fit(dd, g)
            for k in ("rain_light", "rain_heavy"):
                rows.append({"station": st, "group": GROUPS[g], "term": k, "coef": m.params[k], "se": m.bse[k],
                             "n": int(m.nobs)})
    return pd.DataFrame(rows)


def r2_s2_placebo(day: pd.DataFrame) -> pd.DataFrame:
    """Shuffle whole weather days (prcp, tmax, sun jointly) within year-month; refit E1 by FWL on ym means."""
    rows = []
    for g in GROUPS:
        m, d = e1_fit(day, g)
        d = d.reset_index(drop=True)
        cols = ["offday", "rain_light", "rain_heavy", "tmax", "sun"]
        ytil = (d.y - d.groupby("ym").y.transform("mean")).to_numpy()
        groups = [np.where(d.ym.to_numpy() == k)[0] for k in d.ym.unique()]
        X0 = demean(d, cols, "ym").to_numpy()
        actual = fe_coefs(ytil, X0)
        draws = []
        wcols = ["prcp", "tmax", "sun"]
        base = d[wcols].to_numpy()
        for _ in range(N_PERM):
            perm = np.arange(len(d))
            for idx in groups:
                perm[idx] = RNG.permutation(idx)
            dd = d.copy()
            dd[wcols] = base[perm]
            dd = add_rain(dd)
            draws.append(fe_coefs(ytil, demean(dd, cols, "ym").to_numpy()))
        draws = np.array(draws)
        for j, k in enumerate(cols):
            if k not in ("rain_light", "rain_heavy"):
                continue
            rows.append({"group": GROUPS[g], "term": k, "actual": actual[j], "hac_coef": m.params[k],
                         "placebo_mean": draws[:, j].mean(), "placebo_sd": draws[:, j].std(),
                         "perm_p_two_sided": (np.sum(np.abs(draws[:, j]) >= abs(actual[j])) + 1) / (N_PERM + 1),
                         "n_perm": N_PERM})
    return pd.DataFrame(rows)


def r3_s2_loyo(day: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in GROUPS:
        for y in sorted(day.year.unique()):
            m, d = e1_fit(day[day.year != y], g)
            for k in ("rain_light", "rain_heavy"):
                rows.append({"group": GROUPS[g], "dropped_year": y, "term": k, "coef": m.params[k], "se": m.bse[k]})
    return pd.DataFrame(rows)


def r5_multiplicity() -> pd.DataFrame:
    h = pd.read_csv("out_s2/e1_hour_offday.csv")
    h["z"] = h.rain_coef / h.rain_se
    h["p"] = 2 * stats.norm.sf(h.z.abs())
    h["p_holm"] = multipletests(h.p, method="holm")[1]
    h["p_bh"] = multipletests(h.p, method="fdr_bh")[1]
    h["group"] = h.group.map(GROUPS)
    return h


def r6_hour_rain(day: pd.DataFrame) -> pd.DataFrame:
    hg = pd.read_csv("out_s2/hourly_groups.csv.gz", parse_dates=["date"])
    dd = add_rain(day)
    rows = []
    for g in ("eno", "kam"):
        h = hg[hg.group == g].merge(dd[["offday", "rain_light", "rain_heavy", "tmax", "ym"]], left_on="date",
                                    right_index=True).dropna()
        for off in (1, 0):
            hh = h[h.offday == off]
            for hr in range(5, 24):
                d = hh[hh.h == hr].copy()
                d["y"] = np.log(d.vehicles.clip(lower=1))
                m = smf.ols("y ~ rain_light + rain_heavy + tmax + C(ym)", d).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
                for k in ("rain_light", "rain_heavy"):
                    rows.append({"group": GROUPS[g], "day_type": "off day" if off else "weekday", "hour": hr,
                                 "term": k, "coef": m.params[k], "se": m.bse[k], "p": m.pvalues[k], "n": int(m.nobs)})
    r = pd.DataFrame(rows)
    r["p_bh_within_panel"] = r.groupby(["group", "day_type", "term"]).p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    return r


def r7_ratio_temperature(day: pd.DataFrame) -> pd.DataFrame:
    d = add_rain(day).dropna(subset=["veh_eno", "veh_kam", "tmax", "sun", "prcp"])
    d = d[d.offday == 1].copy()
    d["lratio"] = np.log(d.veh_kam) - np.log(d.veh_eno)
    bins = [-np.inf, 15, 20, 25, 30, np.inf]
    labels = ["<15", "15-20", "20-25", "25-30", ">=30"]
    d["tbin"] = pd.cut(d.tmax, bins=bins, labels=labels, right=False).astype(str)
    m = smf.ols("lratio ~ C(tbin, Treatment('20-25')) + rain_light + rain_heavy + sun + C(ym)", d).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    rows = []
    counts = d.tbin.value_counts()
    for lab in labels:
        if lab == "20-25":
            rows.append({"tmax_bin": lab, "coef": 0.0, "se": 0.0, "n_days": int(counts.get(lab, 0))})
            continue
        k = f"C(tbin, Treatment('20-25'))[T.{lab}]"
        rows.append({"tmax_bin": lab, "coef": m.params[k], "se": m.bse[k], "p": m.pvalues[k], "n_days": int(counts.get(lab, 0))})
    return pd.DataFrame(rows)


def r9_e4_boot() -> pd.DataFrame:
    """Bootstrap the S2 monthly evaluation: resample the 12 test months; MAPE(road counts) - MAPE(seasonal naive)."""
    day = load_day()
    kan = pd.read_csv("data/kanagawa_monthly.csv")
    kan = kan[kan.month > 0]
    kan["ym"] = kan.year.astype(str) + "-" + kan.month.astype(str).str.zfill(2)
    mt = pd.read_csv("out_s2/e4_monthly_traffic_index.csv", index_col=0)
    mt.index = pd.PeriodIndex(mt.index, freq="M")
    pair = {"Fujisawa": ("藤沢市", "tr_eno"), "Kamakura": ("鎌倉市", "tr_kam")}
    rows = []
    for city, (muni, tcol) in pair.items():
        v = kan[kan.muni == muni].set_index("ym").total
        v.index = pd.PeriodIndex(v.index, freq="M")
        f = pd.DataFrame({"dv": np.log(v) - np.log(v.reindex(v.index - 12).to_numpy())})
        f["dt"] = np.log(mt[tcol].reindex(f.index)).to_numpy() - np.log(mt[tcol].reindex(f.index - 12)).to_numpy()
        f = f.dropna()
        f["year"] = f.index.year
        for ty in (2024, 2025):
            tr, te = f[f.year < ty], f[f.year == ty]
            X = np.column_stack([np.ones(len(tr)), tr.dt])
            b = np.linalg.lstsq(X, tr.dv, rcond=None)[0]
            pred = b[0] + b[1] * te.dt.to_numpy()
            ape_tr = np.abs(np.exp(pred - te.dv.to_numpy()) - 1) * 100
            ape_sn = np.abs(np.exp(-te.dv.to_numpy()) - 1) * 100
            dlt = ape_tr - ape_sn
            boot = np.array([dlt[RNG.integers(0, len(dlt), len(dlt))].mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"city": city, "target_year": ty, "n_test": len(te), "mape_sn": ape_sn.mean(),
                         "mape_traffic": ape_tr.mean(), "diff_pts": dlt.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def main() -> None:
    panel = pd.read_csv("data/panel.csv")
    panel = panel[(panel.ym <= "2025-12") & (panel.year >= 2007)]
    day = load_day()
    steps = {
        "r1_s1_alt_station": lambda: r1_s1_alt_station(panel),
        "r2_s1_placebo": lambda: r2_s1_placebo(panel),
        "r3_s1_loyo": lambda: r3_s1_loyo(panel),
        "r4_mape_boot": r4_mape_boot,
        "r8_s1_covid_long": lambda: r8_s1_covid_long(panel),
        "r1_s2_alt_station": lambda: r1_s2_alt_station(day),
        "r2_s2_placebo": lambda: r2_s2_placebo(day),
        "r3_s2_loyo": lambda: r3_s2_loyo(day),
        "r5_multiplicity": r5_multiplicity,
        "r6_hour_rain": lambda: r6_hour_rain(day),
        "r7_ratio_temperature": lambda: r7_ratio_temperature(day),
        "r9_e4_boot": r9_e4_boot,
    }
    only = sys.argv[1:]
    for name, fn in steps.items():
        if only and name not in only:
            continue
        df = fn()
        df.to_csv(O / f"{name}.csv", index=False)
        print(f"== {name}\n{df.round(4).head(40).to_string()}\n", flush=True)


if __name__ == "__main__":
    main()
