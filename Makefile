# The study's reproduction targets. PYTHON is any Python 3.12 with requirements.txt installed.
PYTHON ?= python3
OFFLINE = PYTHONPATH=$(CURDIR)/maint/offline

.PHONY: check numbers figures replay replay-all domains data-check inventory clean

# The paper's numbers, tables and figure data from the shipped result files, compared with the paper's own files.
check: numbers figures
	$(OFFLINE) $(PYTHON) analysis/verify.py

numbers:
	$(OFFLINE) $(PYTHON) analysis/make_numbers.py

figures:
	$(OFFLINE) $(PYTHON) analysis/make_figures.py

# Rerun offline analyses from the recordings (in work/), then regenerate and compare the paper's files.
replay:
	$(PYTHON) analysis/replay.py

# The same with Movies and Products, whose databases `make domains` rebuilds from the original downloads.
replay-all:
	$(PYTHON) analysis/replay.py --all-domains

# Build the Movies and Products databases from the downloads in downloads/ (DATA.md says where to get them). The
# Vehicles database ships; `cd study && python -m decide.bench_nhtsa` rebuilds it with the same contents (a DuckDB file
# is not byte for byte the same, so `make data-check` then reports it).
domains:
	cd study && $(OFFLINE) $(PYTHON) -m decide.bench_movies && $(OFFLINE) $(PYTHON) -m decide.bench_products

# Check the data files against release/MANIFEST.sha256.
data-check:
	shasum -a 256 -c --quiet release/MANIFEST.sha256 && echo "data files match release/MANIFEST.sha256"

inventory:
	$(OFFLINE) $(PYTHON) maint/inventory.py

clean:
	rm -rf out work
