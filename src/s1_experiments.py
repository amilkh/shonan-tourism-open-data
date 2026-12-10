#!/usr/bin/env python3
"""S1 experiments: DHDE monthly forecasting transferred to Shonan, sensitivity, crowded vs quiet.

All forecasts are rolling-origin: at origin T a model sees only months <= T (and the calendar,
which is published in advance). Weather enters only (a) the explanatory sensitivity fits and
(b) an explicitly labelled "oracle" variant that uses realised target-month weather (an upper
bound, not a forecast).

Outputs in out/: forecast_cells.csv, forecast_summary.csv, dm_tests.csv, sensitivity.csv,
crowding.csv, nights_summary.csv, jtta_*.csv, and a results md written by the report step.
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
DATA, OUT = Path("data"), Path("out")
OUT.mkdir(exist_ok=True)

FOCUS = ["鎌倉市", "藤沢市", "茅ヶ崎市", "小田原市", "箱根町"]
EN = {"鎌倉市": "Kamakura", "藤沢市": "Fujisawa", "茅ヶ崎市": "Chigasaki", "小田原市": "Odawara", "箱根町": "Hakone"}
HORIZON = 12
GROWTH_MONTHS, DAMP, MIN_PAIRS = 6, 0.5, 3
EVAL = {"pre": ("2015-01", "2019-12"), "post": ("2024-01", "2025-12")}
CAL_X = ["offdays", "long_off"]
WX_X = ["wet_off", "wet_work", "tavg", "sun"]


# ── series helpers ────────────────────────────────────────────────────────────

def to_series(df: pd.DataFrame, value: str) -> pd.Series:
    s = pd.Series(df[value].to_numpy(dtype=float), index=pd.PeriodIndex(df["ym"], freq="M")).sort_index()
    s = s[~s.index.duplicated()]
    return s.asfreq("M") if len(s) else s


def masked(logy: pd.Series, mask: pd.Series | None) -> pd.Series:
    if mask is None:
        return logy
    out = logy.copy()
    out[mask.reindex(out.index).fillna(False).to_numpy(dtype=bool)] = np.nan
    return out


def base_month(y: pd.Series, T: pd.Period, t: pd.Period, skip: bool) -> pd.Period | None:
    for k in range(1, 5 if skip else 2):
        b = t - 12 * k
        if b <= T and b in y.index and not np.isnan(y[b]):
            return b
    return None


def yoy_growth(y: pd.Series, T: pd.Period) -> float | None:
    pairs = []
    for i in range(GROWTH_MONTHS):
        t = T - i
        if t in y.index and (t - 12) in y.index and not np.isnan(y[t]) and not np.isnan(y[t - 12]):
            pairs.append(y[t] - y[t - 12])
    return float(np.mean(pairs)) if len(pairs) >= MIN_PAIRS else None


def fit_delta_beta(y: pd.Series, X: pd.DataFrame, T: pd.Period, cols: list[str]) -> np.ndarray | None:
    """OLS of y[t]-y[t-12] on X[t]-X[t-12] for t <= T (both observed); intercept fitted, not used."""
    # y and X share a contiguous monthly index (asfreq), so shift(12) is the same month last year
    dy_s = (y - y.shift(12))[y.index <= T]
    dX_s = (X[cols] - X[cols].shift(12)).reindex(dy_s.index)
    dy, dX = dy_s.to_numpy(float), dX_s.to_numpy(float)
    ok = ~np.isnan(dy) & ~np.isnan(dX).any(axis=1)
    if ok.sum() < 24:
        return None
    res = sm.OLS(dy[ok], sm.add_constant(dX[ok])).fit()
    return res.params[1:]


# ── models: each returns the log forecast for T+h or None ─────────────────────

def m_sn(y, T, h, **k):
    b = base_month(y, T, T + h, k.get("skip", False))
    return None if b is None else y[b]


def m_own(y, T, h, **k):
    b = base_month(y, T, T + h, k.get("skip", False))
    g = yoy_growth(y, T)
    return None if (b is None or g is None) else y[b] + DAMP * g


def m_nb(y, T, h, nbs=(), **k):
    b = base_month(y, T, T + h, k.get("skip", False))
    gs = [g for g in (yoy_growth(n[n.index <= T], T) for n in nbs) if g is not None]
    return None if (b is None or not gs) else y[b] + DAMP * float(np.mean(gs))


def m_seasidx(y, T, h, **k):
    """Level of the last 12 observed months + average seasonal profile of the last 3 observed years."""
    hist = y[y.index <= T].dropna()
    if len(hist) < 36:
        return None
    level = hist.iloc[-12:].mean()
    t = T + h
    devs = []
    for yr in sorted({p.year for p in hist.index}, reverse=True):
        yr_vals = hist[[p.year == yr for p in hist.index]]
        if len(yr_vals) == 12 and pd.Period(year=yr, month=t.month, freq="M") in yr_vals.index:
            devs.append(yr_vals[pd.Period(year=yr, month=t.month, freq="M")] - yr_vals.mean())
        if len(devs) == 3:
            break
    return None if not devs else level + float(np.mean(devs))


def m_cal(y, T, h, X=None, beta_cache=None, cols=CAL_X, **k):
    b = base_month(y, T, T + h, k.get("skip", False))
    if b is None:
        return None
    key = (T, tuple(cols))
    if key not in beta_cache:
        beta_cache[key] = fit_delta_beta(y, X, T, cols)
    beta = beta_cache[key]
    if beta is None:
        return None
    t = T + h
    dX = X.loc[t, cols].to_numpy(float) - X.loc[b, cols].to_numpy(float)
    if np.isnan(dX).any():
        return None
    return y[b] + float(beta @ dX)


def sarima_paths(y: pd.Series, origins: list[pd.Period]) -> dict:
    """Airline model on logs; NaN (masked) months handled by the Kalman filter. Refit at each origin."""
    out = {}
    for T in origins:
        hist = y[y.index <= T]
        if hist.notna().sum() < 48:
            continue
        try:
            res = SARIMAX(hist.to_numpy(), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12),
                          enforce_invertibility=False).fit(disp=False, maxiter=200)
            fc = res.forecast(HORIZON)
            for h in range(1, HORIZON + 1):
                out[(T, h)] = float(fc[h - 1])
        except Exception:  # noqa: BLE001
            continue
    return out


# ── backtest ──────────────────────────────────────────────────────────────────

def origins_for(window: tuple[str, str]) -> list[pd.Period]:
    a, b = pd.Period(window[0], "M"), pd.Period(window[1], "M")
    return list(pd.period_range(a - HORIZON, b - 1, freq="M"))


def backtest_series(args) -> pd.DataFrame:
    name, y_raw, nbs_raw, X, mask, with_sarima = args
    logy = np.log(y_raw.where(y_raw > 0))
    X = X[~X.index.duplicated()].reindex(logy.index)
    nbs_log = [np.log(n.where(n > 0)) for n in nbs_raw]
    rows = []
    for variant in ("asis", "skip"):
        skip = variant == "skip"
        y = masked(logy, mask) if skip else logy
        nbs = [masked(n, mask) for n in nbs_log] if skip else nbs_log
        beta_cache: dict = {}
        for wname, win in EVAL.items():
            a, b = pd.Period(win[0], "M"), pd.Period(win[1], "M")
            origs = origins_for(win)
            sar = sarima_paths(y, origs) if with_sarima else {}
            for T in origs:
                if T not in y.index:
                    continue
                for h in range(1, HORIZON + 1):
                    t = T + h
                    if t < a or t > b or t not in logy.index or np.isnan(logy[t]):
                        continue
                    preds = {
                        "SN": m_sn(y, T, h, skip=skip),
                        "DHDE_own": m_own(y, T, h, skip=skip),
                        "DHDE_nb": m_nb(y, T, h, nbs=[n[n.index <= T] for n in nbs], skip=skip),
                        "SeasIdx": m_seasidx(y, T, h),
                        "CalSN": m_cal(y, T, h, X=X, beta_cache=beta_cache, skip=skip),
                        "Oracle_wx": m_cal(y, T, h, X=X, beta_cache=beta_cache, cols=CAL_X + WX_X, skip=skip),
                    }
                    if with_sarima:
                        preds["SARIMA"] = sar.get((T, h))
                    comb = [preds[m] for m in ("SN", "CalSN", "SeasIdx", "SARIMA") if preds.get(m) is not None]
                    preds["Combo"] = float(np.mean(comb)) if len(comb) >= 3 else None
                    for m, p in preds.items():
                        if p is not None and not np.isnan(p):
                            rows.append((name, variant, wname, str(T), h, str(t), m, logy[t] - p))
    df = pd.DataFrame(rows, columns=["series", "variant", "window", "origin", "h", "target", "model", "log_error"])
    df["ape"] = (np.exp(-df.log_error) - 1).abs() * 100
    return df


def summarise(cells: pd.DataFrame) -> pd.DataFrame:
    """Pairwise scoring (after the Astra critique): each model is scored on the full grid of (origin, h)
    cells it could forecast, and compared with SN on exactly those cells. An all-model intersection let one
    model's missing forecasts change SN's reported accuracy, so it is no longer used."""
    out = []
    for (s, v, w), g in cells.groupby(["series", "variant", "window"]):
        sn = g[g.model == "SN"].set_index(["origin", "h"])
        for m, gm in g.groupby("model"):
            gm = gm.set_index(["origin", "h"])
            common = gm.index.intersection(sn.index)
            a, b0 = gm.loc[common], sn.loc[common]
            out.append({"series": s, "variant": v, "window": w, "model": m, "cells": len(gm),
                        "targets": gm.target.nunique(), "first_target": gm.target.min(),
                        "mape": gm.ape.mean(), "sn_mape_same_cells": b0.ape.mean(),
                        "mape_h1": gm[gm.index.get_level_values("h") == 1].ape.mean(),
                        "mape_h1_3": gm[gm.index.get_level_values("h") <= 3].ape.mean(),
                        "mape_h4_12": gm[gm.index.get_level_values("h") >= 4].ape.mean(),
                        "rel_mae_vs_sn": a.log_error.abs().mean() / b0.log_error.abs().mean(),
                        "bias_pct": (np.exp(gm.log_error.mean()) - 1) * 100})
    return pd.DataFrame(out)


def dm_tests(cells: pd.DataFrame) -> pd.DataFrame:
    """Diebold-Mariano on absolute log errors vs SN, per horizon (HAC lag h-1)."""
    out = []
    for (s, v, w, m), g in cells[cells.model != "SN"].groupby(["series", "variant", "window", "model"]):
        sn = cells[(cells.series == s) & (cells.variant == v) & (cells.window == w) & (cells.model == "SN")]
        for h in (1, 3, 12):
            a = g[g.h == h].set_index("origin").log_error.abs()
            b = sn[sn.h == h].set_index("origin").log_error.abs()
            d = (a - b).dropna()
            if len(d) < 10:
                continue
            res = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": max(h - 1, 1)})
            out.append({"series": s, "variant": v, "window": w, "model": m, "h": h, "n": len(d),
                        "mean_loss_diff": d.mean(), "dm_t": res.tvalues[0], "p": res.pvalues[0]})
    return pd.DataFrame(out)


# ── sensitivity ───────────────────────────────────────────────────────────────

def sensitivity(panel: pd.DataFrame, X_cols: list[str], window_cols: list[str], start="2008-01") -> pd.DataFrame:
    out = []
    for muni, g in panel.groupby("muni"):
        g = g.sort_values("ym").set_index(pd.PeriodIndex(g.sort_values("ym").ym, freq="M"))
        g = g[~g.index.duplicated()].asfreq("M")
        y = np.log(g.total.where(g.total > 0))
        excl = g[window_cols].fillna(False).any(axis=1)
        d = pd.DataFrame({"dy": y - y.shift(12)})
        for c in X_cols:
            d["d_" + c] = g[c] - g[c].shift(12)
        d["summer"] = [p.month in (7, 8) for p in d.index]
        d["d_wet_off_summer"] = d["d_wet_off"] * d["summer"]
        bad = excl | excl.shift(12).fillna(False).astype(bool)
        d = d[(~bad) & (d.index >= pd.Period(start, "M"))].dropna()
        if len(d) < 48:
            continue
        cols = ["d_" + c for c in X_cols] + ["d_wet_off_summer"]
        res = sm.OLS(d.dy, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        row = {"muni": muni, "n": len(d), "r2": res.rsquared, "resid_sd": np.sqrt(res.scale)}
        for c in cols:
            row[c] = res.params[c]
            row[c + "_se"] = res.bse[c]
            row[c + "_p"] = res.pvalues[c]
        out.append(row)
    return pd.DataFrame(out)


def pooled_crowding(panel: pd.DataFrame, crowd: pd.DataFrame, window_cols: list[str]) -> pd.DataFrame:
    """Pooled panel: dy on calendar and weather deltas, each interacted with standardised crowding.
    Muni-clustered SEs. Tells whether weather/holiday sensitivity falls as crowding rises."""
    frames = []
    for muni, g in panel.groupby("muni"):
        g = g.sort_values("ym").set_index(pd.PeriodIndex(g.sort_values("ym").ym, freq="M"))
        g = g[~g.index.duplicated()].asfreq("M")
        y = np.log(g.total.where(g.total > 0))
        excl = g[window_cols].fillna(False).any(axis=1)
        d = pd.DataFrame({"dy": y - y.shift(12)})
        for c in CAL_X + WX_X:
            d["d_" + c] = g[c] - g[c].shift(12)
        bad = excl | excl.shift(12).fillna(False).astype(bool)
        d = d[(~bad) & (d.index >= pd.Period("2008-01", "M"))].dropna()
        d["muni"] = muni
        d["ym"] = d.index.astype(str)
        frames.append(d)
    d = pd.concat(frames).merge(crowd[["muni", "z_crowd"]], on="muni")
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    cols = []
    for c in CAL_X + WX_X:
        d[f"d_{c}_x_crowd"] = d["d_" + c] * d.z_crowd
        # calendar main effects are common to all munis, so the month fixed effects absorb them; weather
        # main effects are identified only by the four stations' differences. Interactions are the target.
        cols += ([] if c in CAL_X else ["d_" + c]) + [f"d_{c}_x_crowd"]
    Xm = pd.get_dummies(d.ym, prefix="t", drop_first=True, dtype=float)   # common month shocks (region-wide)
    Xf = pd.concat([d[cols], Xm], axis=1)
    res = sm.OLS(d.dy, sm.add_constant(Xf)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.muni)[0]})
    return pd.DataFrame({"term": cols, "coef": res.params[cols].to_numpy(), "se": res.bse[cols].to_numpy(),
                         "p": res.pvalues[cols].to_numpy(), "n": len(d), "munis": d.muni.nunique()})


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    panel = pd.read_csv(DATA / "panel.csv")
    panel = panel[panel.ym <= "2025-12"]
    cal = pd.read_csv(DATA / "calendar_monthly.csv")
    win_cols = ["win_covid", "win_quake2011", "win_local"]

    jobs = []
    # Five focus cities (Kanagawa table, 2007-2025) and Fujisawa long (1999-2025) and the prefecture total
    for muni in FOCUS + sorted(set(panel.muni) - set(FOCUS)):
        g = panel[panel.muni == muni].sort_values("ym")
        if g.year.min() > 2007 and muni != "藤沢市":
            continue
        gg = g[g.year >= 2007] if muni != "藤沢市" else g[g.year >= 2007]
        y = to_series(gg, "total")
        nb_names = [m for m in FOCUS if m != muni] if muni in FOCUS else []
        nbs = [to_series(panel[(panel.muni == m) & (panel.year >= 2007)], "total") for m in nb_names]
        if not nbs:   # non-focus munis: Kanagawa total excluding the muni
            tot = panel[(panel.muni != muni) & (panel.year >= 2007)].groupby("ym").total.sum().reset_index()
            nbs = [to_series(tot, "total")]
        X = gg.set_index(pd.PeriodIndex(gg.ym, freq="M"))[CAL_X + WX_X]
        X = X[~X.index.duplicated()]
        mask = gg.set_index(pd.PeriodIndex(gg.ym, freq="M"))[win_cols].fillna(False).any(axis=1)
        mask = mask[~mask.index.duplicated()]
        jobs.append((EN.get(muni, muni), y, nbs, X, mask, muni in FOCUS))
    # Fujisawa long history (1999-2025) as its own series
    g = panel[panel.muni == "藤沢市"].sort_values("ym")
    Xf = g.set_index(pd.PeriodIndex(g.ym, freq="M"))[CAL_X + WX_X]
    mf = g.set_index(pd.PeriodIndex(g.ym, freq="M"))[win_cols].fillna(False).any(axis=1)
    jobs.append(("Fujisawa_long", to_series(g, "total"), [], Xf, mf, True))

    # JTA guest nights: Fukui vs Kanagawa (prefecture), neighbours as in DHDE (Fukui: Ishikawa, Toyama)
    jta = pd.read_csv(DATA / "jta_pref_month_panel.csv", dtype={"pcode": str})
    jta["ym"] = jta.year.astype(str) + "-" + jta.month.map("{:02d}".format)
    jta = jta[jta.ym <= "2025-12"]
    calX = cal.set_index(pd.PeriodIndex(cal.ym, freq="M"))
    for code, name, nb in (("18", "Fukui_nights", ("17", "16")), ("14", "Kanagawa_nights", ("13", "22"))):
        s = to_series(jta[jta.pcode == code], "total")
        nbs = [to_series(jta[jta.pcode == c], "total") for c in nb]
        X = calX.reindex(s.index)[CAL_X].assign(**{c: np.nan for c in WX_X})
        mask = pd.Series([(str(p) >= "2020-03") and (str(p) <= "2022-12") for p in s.index], index=s.index)
        jobs.append((name, s, nbs, X, mask, True))

    if "sens" in sys.argv[1:] and (OUT / "forecast_cells.csv.gz").exists():
        cells = pd.read_csv(OUT / "forecast_cells.csv.gz")   # reuse saved forecasts; refit sensitivity only
    else:
        with ProcessPoolExecutor(max_workers=4) as ex:
            cells = pd.concat(list(ex.map(backtest_series, jobs)), ignore_index=True)
        cells.to_csv(OUT / "forecast_cells.csv.gz", index=False)
    summ = summarise(cells)
    summ.to_csv(OUT / "forecast_summary.csv", index=False)
    dm = dm_tests(cells[cells.series.isin(list(EN.values()) + ["Fujisawa_long", "Fukui_nights", "Kanagawa_nights"])])
    dm.to_csv(OUT / "dm_tests.csv", index=False)

    # DHDE selection rule, chosen on the pre window, scored on the post window
    sel = []
    for (s, v), g in summ[summ.model.isin(["SN", "DHDE_own", "DHDE_nb"])].groupby(["series", "variant"]):
        pre = g[g.window == "pre"].set_index("model").mape
        post = g[g.window == "post"].set_index("model").mape
        if pre.empty or post.empty or "SN" not in pre:
            continue
        best = pre.idxmin()
        if best != "SN" and pre[best] > pre["SN"] - 1.0:
            best = "SN"
        sel.append({"series": s, "variant": v, "chosen_on_pre": best, "post_mape_chosen": post.get(best, np.nan),
                    "post_mape_sn": post.get("SN", np.nan)})
    pd.DataFrame(sel).to_csv(OUT / "dhde_selection.csv", index=False)

    # Sensitivity per muni and crowding
    sens = sensitivity(panel[panel.year >= 2007], CAL_X + WX_X, win_cols)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    sens_long = sensitivity(panel[panel.muni == "藤沢市"], CAL_X + WX_X, win_cols, start="2000-01")
    sens_long.to_csv(OUT / "sensitivity_fujisawa_long.csv", index=False)
    v19 = panel[panel.year.between(2017, 2019)].groupby("muni").total.sum() / 3
    crowd = pd.DataFrame({"visitors_2017_19": v19}).join(panel.groupby("muni").pop_2026.first())
    crowd["visitors_per_resident"] = crowd.visitors_2017_19 / crowd.pop_2026
    crowd["log_vpr"] = np.log(crowd.visitors_per_resident)
    crowd["z_crowd"] = (crowd.log_vpr - crowd.log_vpr.mean()) / crowd.log_vpr.std()
    crowd = crowd.reset_index().rename(columns={"index": "muni"})
    sn_pre = summ[(summ.model == "SN") & (summ.window == "pre") & (summ.variant == "asis")].set_index("series").mape
    crowd["sn_mape_pre"] = crowd.muni.map(lambda m: sn_pre.get(EN.get(m, m), np.nan))
    cal_pre = summ[(summ.model == "CalSN") & (summ.window == "pre") & (summ.variant == "asis")].set_index("series").rel_mae_vs_sn
    crowd["calsn_rel_pre"] = crowd.muni.map(lambda m: cal_pre.get(EN.get(m, m), np.nan))
    crowd = crowd.merge(sens, on="muni", how="left")
    crowd.to_csv(OUT / "crowding.csv", index=False)
    pooled = pooled_crowding(panel[panel.year >= 2007], crowd, win_cols)
    pooled.to_csv(OUT / "pooled_crowding.csv", index=False)
    print("done", cells.shape, summ.shape)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pooled":   # rerun only the pooled step from saved outputs
        panel = pd.read_csv(DATA / "panel.csv")
        panel = panel[(panel.ym <= "2025-12") & (panel.year >= 2007)]
        crowd = pd.read_csv(OUT / "crowding.csv")
        pooled_crowding(panel, crowd, ["win_covid", "win_quake2011", "win_local"]).to_csv(OUT / "pooled_crowding.csv", index=False)
        print(pd.read_csv(OUT / "pooled_crowding.csv").round(4).to_string())
    else:
        main()
