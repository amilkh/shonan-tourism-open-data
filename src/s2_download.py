"""S2 download (run on the jump box): JARTIC police-detector hourly counts for Shonan points, JMA daily weather,
Wikimedia daily pageviews. Output under ./data_s2/. Usage: python download.py {traffic,jma,wiki}...
Traffic source: JARTIC 断面交通量情報 as archived by github.com/yasumorishima/japan-road-traffic (releases police-YYYY),
terms stated there: CC BY 4.0 compatible. Large monthly files are deleted after filtering."""
import io, os, re, subprocess, sys, time, json, urllib.parse
from pathlib import Path
import pandas as pd, requests

OUT = Path("data_s2"); OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "tourism-research-script/1.0 (academic, low volume)"}
REL = "https://github.com/yasumorishima/japan-road-traffic/releases/download/police-{y}/{n}"
KEEP = "江ノ島|江の島|片瀬|腰越|小動|鎌倉|由比|稲村|長谷|坂ノ下|鶴岡|辻堂|鵠沼|逗子|葉山|大船|藤沢|七里|材木座|滑川|川名|常盤|手広|笛田|深沢|下馬"
YEARS = [2018, 2019, 2022, 2023, 2024, 2025]

def dl(url, dest):
    subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(dest), url], check=True)

def traffic():
    tdir = OUT / "traffic"; tdir.mkdir(exist_ok=True)
    pts_all = []
    for y in YEARS:
        for m in range(1, 13):
            ym = f"{y}{m:02d}"; fin = tdir / f"hourly_{ym}.csv.gz"
            if fin.exists(): continue
            try:
                dl(REL.format(y=y, n=f"police_points_{ym}.csv.gz"), tdir / "p.csv.gz")
                dl(REL.format(y=y, n=f"police_hourly_{ym}.parquet"), tdir / "h.parquet")
            except subprocess.CalledProcessError:
                print("missing", ym, flush=True); continue
            p = pd.read_csv(tdir / "p.csv.gz")
            p = p[(p.region == "kanagawa") & p.name.astype(str).str.replace("　", " ").str.contains(KEEP)]
            p = p.assign(ym=ym)[["ym", "source", "point", "name", "mesh2"]]
            h = pd.read_parquet(tdir / "h.parquet")
            h = h.merge(p[["source", "point", "name", "mesh2"]], on=["source", "point"])
            h.to_csv(fin, index=False); pts_all.append(p)
            print(ym, len(p), "points", len(h), "rows", flush=True)
            (tdir / "h.parquet").unlink(); time.sleep(1)
    if pts_all: pd.concat(pts_all).to_csv(tdir / "points_index.csv", index=False)

TITLES = ["鎌倉市", "江の島", "鶴岡八幡宮", "高徳院", "江ノ島電鉄", "江島神社", "箱根町", "湘南"]
def wiki():
    d = OUT / "wiki"; d.mkdir(exist_ok=True)
    for t in TITLES:
        u = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ja.wikipedia/all-access/user/"
             f"{urllib.parse.quote(t.replace(' ', '_'))}/daily/20180101/20251231")
        r = requests.get(u, headers=UA, timeout=60)
        if r.ok:
            rows = [(x["timestamp"][:8], x["views"]) for x in r.json()["items"]]
            pd.DataFrame(rows, columns=["date", "views"]).assign(title=t).to_csv(d / f"{t}.csv", index=False)
        print("wiki", t, r.status_code, flush=True); time.sleep(0.5)

if __name__ == "__main__":
    for s in sys.argv[1:]: globals()[s]()
