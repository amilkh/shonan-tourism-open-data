#!/usr/bin/env python3
"""Parse Fujisawa 観光客数統計 (monthly, 1999-2025) and 海水浴客統計 (July/August by beach, 1999-2026).

Inputs: raw/fujisawa/visitors_1999_2025.pdf, raw/fujisawa/beach_1999_2026.pdf
Outputs: data/fujisawa_monthly.csv (year, month, total, overnight, daytrip)
         data/fujisawa_beach.csv (year, total, jul, aug, katase_higashi, katase_nishi_kugenuma, tsujido)
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

import pandas as pd

RAW = Path("raw/fujisawa")
OUT = Path("data")


def text(p: Path) -> list[str]:
    t = subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, check=True).stdout.decode("utf-8", "ignore")
    return [unicodedata.normalize("NFKC", l) for l in t.splitlines()]


def nums(line: str) -> list[int]:
    return [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", line)]


def monthly() -> pd.DataFrame:
    rows = {"年間観光客数": [], "宿泊客数": [], "日帰り客数": []}
    pending = None  # a label whose numbers wrapped onto the next line
    for l in text(RAW / "visitors_1999_2025.pdf"):
        c = re.sub(r"\s+", "", l)
        hit = next((k for k in rows if k in c), None)
        if hit:
            after = l.split(hit[-2:], 1)[1] if hit[-2:] in l else l
            v = nums(after)
            if len(v) >= 13:
                rows[hit].append(v[-13:])
                pending = None
            else:
                pending = hit
        elif pending:
            v = nums(l)
            if len(v) >= 13:
                rows[pending].append(v[-13:])
                pending = None
    n = len(rows["年間観光客数"])
    assert n == len(rows["宿泊客数"]) == len(rows["日帰り客数"]), {k: len(v) for k, v in rows.items()}
    out = []
    for i in range(n):
        y = 1999 + i
        tot, ov, dt = rows["年間観光客数"][i], rows["宿泊客数"][i], rows["日帰り客数"][i]
        assert abs(sum(tot[1:]) - tot[0]) <= 0.01 * tot[0] + 13, (y, sum(tot[1:]), tot[0])
        for m in range(1, 13):
            out.append((y, m, tot[m], ov[m], dt[m]))
    df = pd.DataFrame(out, columns=["year", "month", "total", "overnight", "daytrip"])
    print("fujisawa monthly years", df.year.min(), df.year.max(), len(df))
    return df


def beach() -> pd.DataFrame:
    out = []
    for l in text(RAW / "beach_1999_2026.pdf"):
        m = re.match(r"\s*(\d{4})年", l)
        if not m:
            continue
        v = nums(l.split("年", 2)[-1]) if l.count("年") >= 2 else []
        v = [x for x in nums(l)[1:]]
        # drop the era year number (e.g. 平成11年 -> 11, 令和8年 -> 8)
        v = v[1:] if len(v) >= 7 else v
        out.append((int(m.group(1)), *v[:6]) if len(v) >= 6 else (int(m.group(1)), *([None] * 6)))
    df = pd.DataFrame(out, columns=["year", "total", "jul", "aug", "katase_higashi", "katase_nishi_kugenuma", "tsujido"])
    print("beach rows", len(df))
    return df


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    monthly().to_csv(OUT / "fujisawa_monthly.csv", index=False)
    b = beach()
    b.to_csv(OUT / "fujisawa_beach.csv", index=False)
    print(b.to_string())
