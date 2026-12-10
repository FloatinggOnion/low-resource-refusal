# Low-resource refusal: reproduction entrypoint.
#
# Offline targets read the private generations under outputs/ (gitignored) and
# rewrite the aggregate files in results/ and the figures in figures/.
# GPU stages run on Modal and are listed in the README, not here.
#
#   make setup     Install dependencies (uv sync)
#   make test      Offline tests (skips the dataset download test)
#   make test-all  All tests, including pinned dataset downloads
#   make tables    C6/C7/D/E tables (outputs/diagnostics) and the Addendum F deficit (results/)
#   make figures   Cross-size and expansion figures into figures/
#   make paper     tables + figures
#   make help      Print this menu

PY := PYTHONPATH=src uv run python

.DEFAULT_GOAL := help
.PHONY: help setup test test-all tables figures paper check-outputs

help:
	@awk '/^# / { sub(/^# /, "", $$0); print }' $(MAKEFILE_LIST) | sed -n '1,13p'

setup:
	uv sync

test:
	uv run pytest -q --ignore=tests/test_data.py

test-all:
	uv run pytest -q

check-outputs:
	@test -d outputs || { echo "outputs/ is missing: fetch it from the private Modal volume lrr-outputs (see README)"; exit 1; }

tables: check-outputs
	$(PY) -m lrr.diag_interv outputs outputs/diagnostics
	$(PY) -m lrr.diag_layers outputs outputs/diagnostics
	$(PY) -m lrr.action_gap outputs results/diagnostics

figures: check-outputs
	$(PY) -m lrr.summary_figs outputs figures

paper: tables figures
