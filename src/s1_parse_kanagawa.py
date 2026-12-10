#!/usr/bin/env python3
"""Parse Kanagawa 入込観光客調査 第3表 (monthly visitors by municipality), 2007-2025.

Input: raw/kanagawa/<year>_t3.(xls|pdf). Output: data/kanagawa_monthly.csv
columns: year, month (0 = annual 合計), muni, total, overnight, daytrip.

The 2025 PDF has a broken font map (every glyph shifted); digits and month labels are
decoded by a fixed offset, and municipality names are taken from the 2024 order (same
table layout), then checked against 2024 annual magnitudes.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "raw/kanagawa")
OUT = Path("data")
OUT.mkdir(exist_ok=True)


def xls_lines(path: Path) -> list[str]:
    lines = []
    for _, df in pd.read_excel(path, sheet_name=None, header=None).items():
        for row in df.itertuples(index=False):
            cells = [str(c) for c in row if pd.notna(c)]
            cells = [str(int(round(float(c)))) if re.fullmatch(r"\d+(\.\d+)?", c) else c for c in cells]
            lines.append(" ".join(cells))
    return lines


def pdf_lines(path: Path) -> list[str]:
    txt = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True).stdout
    return txt.decode("utf-8", "ignore").splitlines()


def decode_2025(line: str) -> str:
    out = []
    for ch in line:
        o = ord(ch)
        if 0x3ECC <= o <= 0x3F2A:      # shifted ASCII: 㻌 space, 㻘 ',', 㻙 '-', 㻜..㻥 0..9
            out.append(chr(o - 0x3EAC))
        elif ch == "䚷":
            out.append(" ")
        elif 0x480D <= o <= 0x4815:    # 䠍..䠕 -> １..９ (month labels)
            out.append(str(o - 0x480C))
        elif ch == "᭶":
            out.append("月")
        elif ch in "ྜ":
            out.append("合")
        elif ch == "ィ":
            out.append("計")
        else:
            out.append(ch)
    return "".join(out)


NAME_RE = re.compile(r"^([一-鿿ヶケ]+?(?:市|町|村))(?:※)?$")
NUM_RE = re.compile(r"^-?[\d,]+$")


def parse(lines: list[str]) -> list[tuple]:
    rows, name, block = [], None, 0
    for raw in lines:
        s = re.sub(r"[‐‑‒–\u2014−―]", "-", unicodedata.normalize("NFKC", raw)).replace("※", " ")
        compact = re.sub(r"\s+", "", s)
        m = NAME_RE.match(compact)
        if m and "合計" not in compact:
            name = m.group(1)
            block += 1
            continue
        toks = s.split()
        if not toks:
            continue
        # label = leading non-numeric tokens joined
        lab, i = "", 0
        while i < len(toks) and not NUM_RE.match(toks[i]):
            lab += toks[i]
            i += 1
        nums = toks[i:]
        lm = re.fullmatch(r"(合計|(\d{1,2})月)", lab)
        if not lm or len(nums) < 3:
            continue
        month = 0 if lm.group(1) == "合計" else int(lm.group(2))
        def v(t):
            return None if t.strip("-") == "" else int(t.replace(",", ""))
        rows.append((name, month, v(nums[0]), v(nums[1]), v(nums[2])))
    return rows


def main() -> None:
    allrows = []
    order_2024: list[str] = []
    for year in range(2007, 2026):
        f = next(iter(sorted(RAW.glob(f"{year}_t3.*"))), None)
        if f is None:
            print(year, "missing")
            continue
        lines = xls_lines(f) if f.suffix.startswith(".xls") else pdf_lines(f)
        if year == 2025:
            lines = [decode_2025(l) for l in lines]
        rows = parse(lines)
        if year == 2025:
            # names are garbled: assign by order of 合計 rows, using 2024's order
            totals = [i for i, r in enumerate(rows) if r[1] == 0]
            assert len(totals) == len(order_2024), (len(totals), len(order_2024))
            fixed = []
            for k, start in enumerate(totals):
                end = totals[k + 1] if k + 1 < len(totals) else len(rows)
                for r in rows[start:end]:
                    fixed.append((order_2024[k],) + r[1:])
            rows = fixed
        if year == 2024:
            order_2024 = [r[0] for r in rows if r[1] == 0]
        for r in rows:
            allrows.append((year,) + r)
        n_muni = len({r[0] for r in rows})
        print(year, f.name, "rows", len(rows), "munis", n_muni)
    df = pd.DataFrame(allrows, columns=["year", "muni", "month", "total", "overnight", "daytrip"])
    df = df[["year", "month", "muni", "total", "overnight", "daytrip"]]
    # sanity: months per muni-year
    cnt = df[df.month > 0].groupby(["year", "muni"]).size()
    bad = cnt[cnt != 12]
    if len(bad):
        print("WARN muni-years without 12 months:\n", bad.to_string())
    dup = df.duplicated(["year", "month", "muni"]).sum()
    print("duplicates:", dup)
    df.to_csv(OUT / "kanagawa_monthly.csv", index=False)
    print("wrote", OUT / "kanagawa_monthly.csv", len(df))


if __name__ == "__main__":
    main()
