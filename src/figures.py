#!/usr/bin/env python3
"""Figures for the results note and slides (PNG, 200 dpi). Reads out/, out_s2/, out_rob/; writes figures/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

F = Path("figures")
F.mkdir(exist_ok=True)
NAVY, TEAL, OCHRE, GREY = "#1F4E79", "#2E7D5B", "#B3541E", "#5F6368"
INK, RULE = "#1A1A1A", "#D0D3D6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11, "axes.edgecolor": GREY,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
})
CITIES = ["Kamakura", "Fujisawa", "Odawara", "Hakone", "Chigasaki"]
JA = {"鎌倉市": "Kamakura", "藤沢市": "Fujisawa", "小田原市": "Odawara", "箱根町": "Hakone", "茅ヶ崎市": "Chigasaki"}


def pct(x):
    return 100 * (np.exp(x) - 1)


def label_bars(ax, bars, fmt="{:.1f}", dy=0.3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=10, color=INK)


def fig1_mape() -> None:
    s = pd.read_csv("out/forecast_summary.csv")
    s = s[(s.variant == "skip") & s.series.isin(CITIES) & s.model.isin(["SN", "Combo"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x = np.arange(len(CITIES))
    for ax, (w, title) in zip(axes, [("pre", "Targets 2015-2019"), ("post", "Targets 2024-2025")]):
        g = s[s.window == w].set_index(["series", "model"]).mape
        sn = [g[(c, "SN")] for c in CITIES]
        co = [g[(c, "Combo")] for c in CITIES]
        b1 = ax.bar(x - 0.2, sn, 0.4, color=GREY, label="Seasonal naive (baseline)")
        b2 = ax.bar(x + 0.2, co, 0.4, color=NAVY, label="Simple combination")
        label_bars(ax, b1, "{:.0f}")
        label_bars(ax, b2, "{:.0f}")
        ax.set_xticks(x, CITIES, rotation=25, ha="right")
        ax.set_title(title, color=INK, loc="left")
    axes[0].set_ylabel("Monthly forecast error, MAPE (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(F / "fig1_mape_by_city.png")
    plt.close(fig)


def errbar_chart(ax, labels, coefs, ses, colors, width=0.6, offset=0.0):
    x = np.arange(len(labels)) + offset
    est = pct(np.asarray(coefs))
    lo = pct(np.asarray(coefs) - 1.96 * np.asarray(ses))
    hi = pct(np.asarray(coefs) + 1.96 * np.asarray(ses))
    bars = ax.bar(x, est, width, color=colors)
    ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    return bars, est, lo, hi


def fig2_rain_roads() -> None:
    e = pd.read_csv("out_s2/e1_day_response.csv")
    groups = [("eno", "Enoshima"), ("kam", "Kamakura"), ("kokomae", "Kokomae\n(Route 134)")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for j, (term, lab, col) in enumerate([("rain_light", "Light rain (1-9 mm)", TEAL),
                                          ("rain_heavy", "Heavy rain (10 mm or more)", NAVY)]):
        r = e[e.term == term].set_index("group")
        _, est, lo, hi = errbar_chart(ax, [g for g, _ in groups], [r.loc[g, "coef"] for g, _ in groups],
                                      [r.loc[g, "se"] for g, _ in groups], col, width=0.38, offset=(j - 0.5) * 0.4)
        for k, v in enumerate(est):
            ax.text(k + (j - 0.5) * 0.4, lo[k] - 0.4, f"{v:.1f}%", ha="center", va="top", fontsize=10, color=INK)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(np.arange(len(groups)), [l for _, l in groups])
    ax.set_ylabel("Daily vehicles vs dry days (%)")
    ax.set_ylim(top=1.5)
    ymin = ax.get_ylim()[0]
    ax.set_ylim(bottom=ymin - 1.5)
    ax.legend(handles=[Patch(color=TEAL, label="Light rain (1-9 mm)"), Patch(color=NAVY, label="Heavy rain (10 mm or more)")],
              frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(F / "fig2_rain_effect_roads.png")
    plt.close(fig)


def fig3_rain_visitors() -> None:
    s = pd.read_csv("out/sensitivity.csv")
    s["city"] = s.muni.map(JA)
    s = s.dropna(subset=["city"]).set_index("city")
    b = pd.read_csv("out/beach.csv").set_index("term")
    labels = CITIES + ["Fujisawa\nbeaches"]
    coefs = [s.loc[c, "d_wet_off"] for c in CITIES] + [b.loc["wet_off", "coef"]]
    ses = [s.loc[c, "d_wet_off_se"] for c in CITIES] + [b.loc["wet_off", "se"]]
    cols = [NAVY] * len(CITIES) + [TEAL]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    _, est, lo, hi = errbar_chart(ax, labels, coefs, ses, cols)
    for k, v in enumerate(est):
        ax.text(k, min(lo[k], 0) - 0.3, f"{v:.1f}%".replace("-0.0%", "0.0%"), ha="center", va="top", fontsize=10, color=INK)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Monthly visitors per extra\nrainy weekend or holiday day (%)")
    ax.set_ylim(min(lo) - 1.5, max(hi) + 0.8)
    fig.savefig(F / "fig3_rain_effect_visitors.png")
    plt.close(fig)


def fig4_roads_vs_visitors() -> None:
    a = pd.read_csv("out_s2/e6_seasonal_annual.csv")
    years = ["2023", "2024", "2025"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, city in zip(axes, ["Fujisawa", "Kamakura"]):
        g = a[a.city == city].set_index("kind").value
        vis = [g[f"visitors_vs_2019_{y}"] for y in years]
        rd = [g[f"traffic_vs_2019_{y}"] for y in years]
        x = np.arange(len(years))
        b1 = ax.bar(x - 0.2, vis, 0.4, color=NAVY, label="Visitors (survey)")
        b2 = ax.bar(x + 0.2, rd, 0.4, color=OCHRE, label="Road counts (detectors)")
        label_bars(ax, b1, "{:.2f}", 0.01)
        label_bars(ax, b2, "{:.2f}", 0.01)
        ax.axhline(1, color=GREY, lw=1, ls="--")
        r = g["seasonal_corr_within_year"]
        ax.set_title(f"{city} (seasonal agreement r = {r:.2f})", color=INK, loc="left")
        ax.set_xticks(x, years)
        ax.set_ylim(0, 1.35)
    axes[0].set_ylabel("Annual level relative to 2019")
    fig.legend(handles=[Patch(color=NAVY, label="Visitors (survey)"), Patch(color=OCHRE, label="Road counts (detectors)")],
               frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.savefig(F / "fig4_roads_vs_visitors.png")
    plt.close(fig)


def fig5_hour_heatmap() -> None:
    p = Path("out_rob/r6_hour_rain.csv")
    if not p.exists():
        return
    r = pd.read_csv(p)
    r = r[r.day_type == "off day"]
    hours = list(range(5, 24))
    rows, labels, sig = [], [], []
    for g in ["Enoshima", "Kamakura"]:
        for term, lab in [("rain_light", "light rain"), ("rain_heavy", "heavy rain")]:
            x = r[(r.group == g) & (r.term == term)].set_index("hour")
            rows.append([pct(x.coef.get(h, np.nan)) for h in hours])
            sig.append([x.p_bh_within_panel.get(h, 1) < 0.05 for h in hours])
            labels.append(f"{g}, {lab}")
    m = np.array(rows)
    lim = np.nanmax(np.abs(m))
    fig, ax = plt.subplots(figsize=(10, 2.8))
    im = ax.imshow(m, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            t = f"{v:.0f}".replace("-0", "0") if abs(v) < 0.5 else f"{v:.0f}"
            ax.text(j, i, t + ("" if sig[i][j] else "°"), ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > lim * 0.55 else INK)
    ax.set_xticks(range(len(hours)), [str(h) for h in hours])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Hour of day (off days)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% vs dry day")
    fig.savefig(F / "fig5_hour_rain_heatmap.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_mape()
    fig2_rain_roads()
    fig3_rain_visitors()
    fig4_roads_vs_visitors()
    fig5_hour_heatmap()
    print("figures:", sorted(p.name for p in F.glob("*.png")))
