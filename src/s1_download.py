#!/usr/bin/env python3
"""S1 data download. Real public data only.

Writes into ./raw/:
  kanagawa/<year>_t3.<ext>, <year>_t4.<ext>   Kanagawa 入込観光客調査 第3表 (monthly by municipality), 第4表 (sites, events)
  fujisawa/*.pdf                               Fujisawa 観光客数統計, 海水浴客統計, events
  jma/<station>_<yyyy>_<mm>.csv                JMA daily values (view pages), 2006-2025
  holidays.csv                                 Cabinet Office holiday CSV
  population/, jta/                            Kanagawa population (2026-01-01), JTA lodging statistics 推移表
  jtta/city_<stem>.csv                          JTTA digital tourism statistics, Kanagawa (14xxx) and Fukui (18xxx) rows only
"""
from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (research data download)"}
RAW = Path("raw")
KANA = "https://www.pref.kanagawa.jp"
INDEX = KANA + "/docs/b6m/cnt/f80022/p27746.html"
S = requests.Session()
S.headers.update(UA)


def get(url: str, tries: int = 3) -> requests.Response:
    for i in range(tries):
        try:
            r = S.get(url, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3)
    raise RuntimeError


def kanagawa() -> None:
    out = RAW / "kanagawa"
    out.mkdir(parents=True, exist_ok=True)
    idx = get(INDEX).content.decode("utf-8", "ignore")
    pages = re.findall(r'href="(/docs/b6m/cnt/f80022/[^"]+\.html)"[^>]*>([^<]*調査結果)', idx)
    era = {"令和元": 2019, "平成": 1988, "令和": 2018}
    log = []
    for href, label in pages:
        m = re.match(r"(令和元|令和|平成)(\d*)年", label)
        if not m:
            continue
        year = 2019 if m.group(1) == "令和元" else era[m.group(1)] + int(m.group(2))
        t = get(KANA + href).content.decode("utf-8", "ignore")
        links = re.findall(r'href="([^"]+\.(?:pdf|xlsx?))"[^>]*>([^<]{0,90})<', t)
        for link, text in links:
            tag = "t3" if "第3表" in text else "t4" if ("第4表" in text and "主要観光" in text) else "t5" if "第5表" in text else None
            if not tag:
                continue
            ext = link.rsplit(".", 1)[1]
            dest = out / f"{year}_{tag}.{ext}"
            url = link if link.startswith("http") else KANA + link
            if not dest.exists():
                dest.write_bytes(get(url).content)
                time.sleep(0.5)
            log.append((year, tag, url, dest.name))
    pd.DataFrame(log, columns=["year", "table", "url", "file"]).to_csv(out / "sources.csv", index=False)
    print(f"kanagawa: {len(log)} files", flush=True)


FUJISAWA = {
    "visitors_1999_2025.pdf": "https://www.fujisawa-kanko.jp/global-image/units/upfiles/75364-1-20261001093007_b6abda98f6bc3c.pdf",
    "beach_1999_2026.pdf": "https://www.fujisawa-kanko.jp/global-image/units/upfiles/75422-1-20261001132738_b6abde13a600a5.pdf",
    "events_fy2025.pdf": "https://www.fujisawa-kanko.jp/global-image/units/upfiles/240108-1-20260925140905_b6ab601f12f458.pdf",
}


def fujisawa() -> None:
    out = RAW / "fujisawa"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FUJISAWA.items():
        (out / name).write_bytes(get(url).content)
    print("fujisawa: ok", flush=True)


# (name, prec_no, block_no, kind) kind s = 官署 (daily_s1), a = AMeDAS (daily_a1)
STATIONS = [
    ("yokohama", 46, "47670", "s"),
    ("tsujido", 46, "1443", "a"),
    ("odawara", 46, "1008", "a"),
    ("hakone", 46, "0390", "a"),
]
JMA = "https://www.data.jma.go.jp/obd/stats/etrn/view/daily_{k}1.php?prec_no={p}&block_no={b}&year={y}&month={m}&day=&view="


def jma(y0: int = 2006, y1: int = 2025) -> None:
    out = RAW / "jma"
    out.mkdir(parents=True, exist_ok=True)
    for name, p, b, k in STATIONS:
        for y in range(y0, y1 + 1):
            for m in range(1, 13):
                dest = out / f"{name}_{y}_{m:02d}.csv"
                if dest.exists():
                    continue
                html = get(JMA.format(k=k, p=p, b=b, y=y, m=m)).content.decode("utf-8", "ignore")
                try:
                    tabs = pd.read_html(io.StringIO(html), attrs={"id": "tablefix1"})
                    df = tabs[0]
                    df.columns = ["_".join(str(c) for c in col if "Unnamed" not in str(c)) if isinstance(col, tuple) else str(col)
                                  for col in df.columns]
                    df.to_csv(dest, index=False)
                except Exception as e:  # noqa: BLE001 - station not yet open etc.
                    dest.write_text(f"ERROR,{e!r}\n")
                time.sleep(0.4)
        print(f"jma {name}: done", flush=True)


def holidays() -> None:
    r = get("https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv")
    (RAW / "holidays.csv").write_text(r.content.decode("cp932"), encoding="utf-8")
    print("holidays: ok", flush=True)


POP_URL = ("https://catalog.opendata.pref.kanagawa.jp/dataset/5f3215c0-7710-489d-bff5-a92c1a0fbe24/resource/"
           "35172cdd-d107-46bd-b312-c33f3d3bc323/download/jinkotosetai_r8_1.xlsx")
JTA_URL = "https://www.mlit.go.jp/kankocho/content/002048265.xlsx"   # 宿泊旅行統計調査 推移表 (prefecture x month)


def population() -> None:
    out = RAW / "population"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jinkotosetai_r8_1.xlsx").write_bytes(get(POP_URL).content)
    print("population: ok", flush=True)


def jta() -> None:
    out = RAW / "jta"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jta_suiihyo.xlsx").write_bytes(get(JTA_URL).content)
    print("jta: ok", flush=True)


JTTA_PAGE = "https://www.nihon-kankou.or.jp/home/jigyou/research/d-toukei/"
CSV_LINK_RE = re.compile(r'href="(https://[^"]+/city/(city\d{4}(?:\d{2})?)\.csv)"')


def jtta() -> None:
    out = RAW / "jtta"
    out.mkdir(parents=True, exist_ok=True)
    t = get(JTTA_PAGE).text
    files = sorted(set(CSV_LINK_RE.findall(t)))
    for url, stem in files:
        raw = get(url).content
        for enc in ("utf-8-sig", "cp932"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc, dtype=str)
                break
            except Exception:  # noqa: BLE001
                df = None
        if df is None:
            print(f"jtta {stem}: unreadable", flush=True)
            continue
        keep = df[df["都道府県コード"].astype(str).str.lstrip("0").isin(["14", "18"])]
        keep.to_csv(out / f"{stem}.csv", index=False)
        print(f"jtta {stem}: {len(keep)} rows, cols {list(df.columns)[:8]}", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["kanagawa", "fujisawa", "holidays", "population", "jta", "jtta", "jma"]
    failed = []
    for s in steps:
        try:
            globals()[s]()
        except Exception as e:  # noqa: BLE001
            print(f"{s}: FAILED {e!r}", flush=True)
            failed.append(s)
    sys.exit(1 if failed else 0)
