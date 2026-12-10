#!/usr/bin/env python3
"""Compact versions of the four note figures for a two-per-row layout (about 3.4 in wide each in the Doc).
Same data and code as figures.py; larger fonts and smaller canvases. Writes figures/compact/."""
from pathlib import Path

import matplotlib.pyplot as plt

import figures as f

SIZES = {"fig1_gain": (6.2, 4.0), "fig3_rain_visitors": (6.2, 4.0), "fig3_rain_by_hour": (6.6, 4.0),
         "fig4_monthly_index": (6.6, 4.4)}
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 13})
f.F = Path("figures/compact")
f.F.mkdir(parents=True, exist_ok=True)
_orig = plt.subplots

for name, size in SIZES.items():
    def sub(*a, _s=size, **k):
        k["figsize"] = _s
        return _orig(*a, **k)
    plt.subplots = sub
    getattr(f, name)()
plt.subplots = _orig
print(sorted(p.name for p in f.F.glob("*.png")))
