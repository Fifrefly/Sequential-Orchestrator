.PHONY: check test report
PYTHON ?= python
BUILD := $(CURDIR)/runs/report

check:
	$(PYTHON) -m orchestrator.routing.check
	$(PYTHON) -m orchestrator.routing.boundaries
	$(PYTHON) -m orchestrator.analysis.verify

test:
	$(PYTHON) -m pytest -q tests

report:
	mkdir -p "$(BUILD)"
	cd submission && latexmk -lualatex -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)" report.tex
	cp "$(BUILD)/report.pdf" submission/report.pdf
