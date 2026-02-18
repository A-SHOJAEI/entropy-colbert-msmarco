PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
CONFIG ?= configs/full.yaml
PYTHONPATH := src

.PHONY: setup data train eval report all

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	bash scripts/bootstrap_venv.sh $(VENV)
	$(PIP) install -r requirements.txt

data: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m entropy_colbert_msmarco.cli data --config $(CONFIG)

train: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m entropy_colbert_msmarco.cli train --config $(CONFIG)

eval: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m entropy_colbert_msmarco.cli eval --config $(CONFIG)

report: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m entropy_colbert_msmarco.cli report --config $(CONFIG)

all: data train eval report
