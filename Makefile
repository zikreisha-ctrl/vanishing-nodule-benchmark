.PHONY: help install test sweep sweep-deep figures analyze all clean

help:
	@echo "make install      — pip install -r requirements.txt"
	@echo "make test         — pytest tests/ -v"
	@echo "make sweep        — classical denoisers only (fast, CPU)"
	@echo "make sweep-deep   — adds DnCNN + U-Net (needs GPU, ~10 min on T4)"
	@echo "make figures      — regenerate PNGs from results/tables"
	@echo "make analyze      — paper-ready summary tables (md + tex)"
	@echo "make all          — sweep + figures + analyze"
	@echo "make clean        — delete generated tables/figures"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

sweep:
	python -m src.evaluate --config configs/experiment.yaml --denoisers none,nlm,tv

sweep-deep:
	python -m src.evaluate --config configs/experiment.yaml --denoisers none,nlm,tv,dncnn,unet

figures:
	python -m src.visualize --config configs/experiment.yaml --results results

analyze:
	python -m src.analysis --config configs/experiment.yaml --results results

all: sweep figures analyze

clean:
	rm -f results/tables/*.csv results/tables/*.npz
	rm -f results/tables/*.md results/tables/*.tex
	rm -f results/figures/*.png results/figures/*.svg
