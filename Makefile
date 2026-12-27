.PHONY: check test test-p1 test-review2 report
PYTHON ?= python
BUILD := $(CURDIR)/runs/report

check:
	$(PYTHON) -m orchestrator.routing.check
	$(PYTHON) -m orchestrator.routing.boundaries
	$(PYTHON) -m orchestrator.analysis.verify

test:
	$(PYTHON) -m pytest -q tests

test-p1:
	$(PYTHON) -m pytest -q validation/test_p1.py

test-review2:
	$(PYTHON) -m pytest -q validation/test_review2.py

report:
	mkdir -p "$(BUILD)"
	cd submission && latexmk -lualatex -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)" report.tex
	cp "$(BUILD)/report.pdf" submission/report.pdf
