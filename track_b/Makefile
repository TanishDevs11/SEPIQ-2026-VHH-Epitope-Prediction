# SEPIQ 2026 Track B pipeline.
#
# Run every target from this directory (track_b/). PY is auto-detected for the
# repo's shared .venv on both Windows and POSIX; override it if you use
# another interpreter:  make mock PY=python3
#
# Windows note: if `make` is not installed, every target below is a single
# python command -- copy it out of this file and run it directly, or
# `winget install ezwinports.make`.

VENV_WIN  := ../.venv/Scripts/python.exe
VENV_NIX  := ../.venv/bin/python
PY        := $(shell if [ -x "$(VENV_WIN)" ]; then echo "$(VENV_WIN)"; \
                     elif [ -x "$(VENV_NIX)" ]; then echo "$(VENV_NIX)"; \
                     else echo python; fi)

SOURCE ?= mock

.PHONY: help mock data gates baseline submit-check test hooks clean env

help:
	@echo "SEPIQ 2026 Track B targets (PY=$(PY))"
	@echo ""
	@echo "  make mock          generate the synthetic MOCK corpus (no real data)"
	@echo "  make data          download the real gated dataset (needs HF_TOKEN + approval)"
	@echo "  make gates         run gates G0-G9 in order; FAIL halts, BLOCKED does not"
	@echo "  make baseline      G4 baselines only (floor-to-beat)"
	@echo "  make submit-check   validate a produced submission against SPEC.md (G7)"
	@echo "  make test          pytest"
	@echo "  make hooks         install the licence-protection pre-commit hook"
	@echo "  make env           write pinned library versions to reports/environment.txt"
	@echo ""
	@echo "  Override the data source: make gates SOURCE=hf"
	@echo ""
	@echo "  Not implemented (no target exists): train_cv.py, predict.py -- see README.md"

mock:
	$(PY) scripts/make_mock_data.py

data:
	$(PY) scripts/download_data.py

gates:
	$(PY) scripts/run_gates.py --data-source $(SOURCE)

baseline:
	$(PY) scripts/run_gates.py --data-source $(SOURCE) --only g1_schema g2_labels g3_splits g4_sanity

# sepiq_b is not pip-installed in the shared .venv, so `-m sepiq_b...` cannot
# find it; put src/ on the path explicitly. Exit 2 = contract BLOCKED.
submit-check:
	$(PY) -c "import sys; sys.path.insert(0, 'src'); from sepiq_b.submit.validator import main; raise SystemExit(main(['--check-spec']))"

test:
	$(PY) -m pytest tests -q

hooks:
	$(PY) scripts/install_hooks.py

env:
	$(PY) scripts/write_environment.py

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	@echo "Removed __pycache__. data/, artifacts/ and cache/ are left alone on purpose."
