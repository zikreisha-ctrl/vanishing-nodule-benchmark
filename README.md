# The Vanishing Nodule Threshold

*Quantifying small lung nodule loss under low-dose CT denoising.*

## What this repo does
Lowering CT dose is good for patients, but aggressive denoising can erase tiny
early lung nodules. This repository quantifies **exactly at what simulated dose
and nodule size** classical (NLM, TV) and deep-learning (DnCNN, U-Net) denoisers
stop helping and start hiding nodules — using a **2D calibrated lung CT digital
phantom** (fast, no dataset download) and an optional **real-slice benchmark**
from `medmnist.NoduleMNIST3D`.

## Quick start
```bash
git clone https://github.com/zikreisha-ctrl/vanishing-nodule-benchmark vanishing-nodule-benchmark
cd vanishing-nodule-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
python -m src.evaluate --config configs/experiment.yaml --denoisers nlm,tv
python -m src.visualize --results results/tables
```

## One-command reproduction
```bash
# classical denoisers only (CPU, ~2 min)
make all

# with DnCNN + U-Net (needs GPU; ~10 min on Colab T4)
make sweep-deep && make figures analyze

# or via shell wrapper:
bash scripts/reproduce.sh
bash scripts/reproduce.sh deep
```

`make all` runs pytest → evaluate → visualize → analyze.

## Where the headline number lives
- `results/tables/vanishing.csv` — dose (mAs) per (nodule_size_mm, denoiser) below which Contrast Retention < 50 %.
- `results/tables/sensitivity_thresholds.csv` — same at 30 / 50 / 70 % cutoffs.
- `results/tables/summary_for_paper.tex` — drop-in LaTeX table.

## Colab
Open `notebooks/01_phantom_poc.ipynb` (CPU, classical) or
`notebooks/02_lidc_benchmark.ipynb` (T4, includes DnCNN/U-Net).

## Reproducibility guarantees
- Fixed seeds in `configs/experiment.yaml`.
- No mocked numbers — everything from `src/evaluate.py`.
- `tests/test_pipeline.py` re-runs a minimal sweep and asserts reproducibility.

## Repository layout
| Path | Purpose |
|---|---|
| `src/phantom.py` | 512×512 HU-based 2D lung phantom + nodule masks |
| `src/noise.py` | Physically-motivated LDCT quantum noise simulator |
| `src/denoisers.py` | Unified NLM / TV / DnCNN / U-Net interface |
| `src/metrics.py` | Contrast Retention, CNR, PSNR, SSIM, Vanishing Threshold |
| `src/evaluate.py` | CLI: full dose × size × denoiser sweep → CSV |
| `src/visualize.py` | Comparison grids, CNR/survival curves, zoom-ins |
| `src/analysis.py` | Multi-threshold sensitivity + paper-ready tables |
| `src/data_loader.py` | `medmnist.NoduleMNIST3D` 2D slice loader |
| `tests/test_pipeline.py` | Pytest: geometry, reproducibility, metric math |

## Scientific integrity notes
- Vanishing threshold is computed, never hardcoded.
- "No denoiser" control row retained (retention ≈ 100 %, threshold = NaN).
- Citations in `paper/outline.md` are `[CITATION NEEDED — verify]` — fill from PubMed.

## License
MIT.
