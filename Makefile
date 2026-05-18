.PHONY: demo cifar10 clean install

PY := python3
VENV := .venv

install:
	$(PY) -m venv $(VENV)
	. $(VENV)/bin/activate && pip install -r requirements.txt

demo:
	. $(VENV)/bin/activate && $(PY) experiments/run_all.py \
	    --dataset mnist --depth 8 --width 16 \
	    --budget-sec 180 --batch 128 --device auto

cifar10:
	. $(VENV)/bin/activate && $(PY) experiments/run_all.py \
	    --dataset cifar10 --depth 16 --width 32 \
	    --budget-sec 900 --batch 128 --device cuda

clean:
	rm -rf results/*.png results/*.json results/*.md __pycache__ \
	    */__pycache__ */*/__pycache__
