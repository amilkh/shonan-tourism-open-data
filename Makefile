# Shonan open-data experiments: download -> parse/features -> experiments -> robustness -> figures -> results.
# `make all` runs everything from an empty checkout (about 1-2 h, mostly polite downloads and SARIMA refits).
PY ?= python3
.PHONY: all download s1 s2 robustness figures results clean

all: download s1 s2 robustness figures results

download:
	$(PY) src/s1_download.py
	$(PY) src/s2_download.py traffic wiki

s1:
	$(PY) src/s1_parse_kanagawa.py
	$(PY) src/s1_parse_fujisawa.py
	$(PY) src/s1_jta_panel.py
	$(PY) src/s1_features.py
	$(PY) src/s1_experiments.py
	$(PY) src/s1_jtta_compare.py
	$(PY) src/s1_report.py

s2:
	$(PY) src/s2_features.py
	$(PY) src/s2_experiments.py

robustness:
	$(PY) src/robustness.py

figures:
	$(PY) src/figures.py

results:
	$(PY) src/collect_results.py

clean:
	rm -rf data out out_s2 out_rob
