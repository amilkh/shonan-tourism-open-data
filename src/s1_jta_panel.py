#!/usr/bin/env python3
"""Build the prefecture x month panel of JTA lodging statistics (宿泊旅行統計調査 推移表).

Input: raw/jta/jta_suiihyo.xlsx (s1_download.py jta). Output: data/jta_pref_month_panel.csv
columns: pcode, pref, year, month, total, jp, for, date (guest nights).
"""
import re
from pathlib import Path

import openpyxl
import pandas as pd

wb = openpyxl.load_workbook("raw/jta/jta_suiihyo.xlsx", read_only=True, data_only=True)


def era(s: str) -> int:
    m = re.match(r"(平成|令和)(元|\d+)年", s)
    n = 1 if m.group(2) == "元" else int(m.group(2))
    return (1988 + n) if m.group(1) == "平成" else (2018 + n)


def parse(name: str, var: str) -> pd.DataFrame:
    rows = list(wb[name].iter_rows(values_only=True))
    yrs = {j: era(v) for j, v in enumerate(rows[2]) if isinstance(v, str) and "年" in v}
    out = []
    for r in rows[4:]:
        p = r[0]
        if not isinstance(p, str) or not re.match(r"\d\d", p):
            continue
        for j, y in yrs.items():
            for m in range(12):
                v = r[j + m] if j + m < len(r) else None
                if isinstance(v, (int, float)):
                    out.append((p[:2], p[2:], y, m + 1, v))
    return pd.DataFrame(out, columns=["pcode", "pref", "year", "month", var])


dfs = []
for var, (old, new) in {"total": ("旧1-2", "1-1"), "jp": ("旧2-2", "2-1"), "for": ("旧3-2", "3-1")}.items():
    d = pd.concat([parse(old, var), parse(new, var)]).drop_duplicates(["pcode", "year", "month"], keep="first")
    dfs.append(d.set_index(["pcode", "pref", "year", "month"]))
P = pd.concat(dfs, axis=1).reset_index().sort_values(["pcode", "year", "month"])
P["date"] = pd.to_datetime(dict(year=P.year, month=P.month, day=1))
Path("data").mkdir(exist_ok=True)
P.to_csv("data/jta_pref_month_panel.csv", index=False)
print("jta panel", P.date.min().date(), P.date.max().date(), P.pcode.nunique(), "prefectures")
