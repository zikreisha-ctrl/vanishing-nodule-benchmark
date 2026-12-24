# The Vanishing Nodule Threshold

*Quantifying small lung nodule loss under low-dose CT denoising (Solid vs. Ground-Glass Nodules).*

## What this repo does
Lowering CT dose protects patients, but aggressive denoising can erase subtle early lung nodules—especially **ground-glass nodules (GGNs)** (-650 HU, +200 HU above -850 HU lung parenchyma)—even while global PSNR and SSIM improve dramatically.

This repository quantifies **at what simulated dose (5–200 mAs), nodule type (`solid` vs. `ggn`), and nodule size (3 / 6 / 10 mm)** classical noise-adaptive denoisers (`nlm`, `tv`) and leak-free deep denoisers (`dncnn`, `unet`) drop below a **50% local Contrast Retention** threshold, alongside a `"none"` control row.

## Headline results (full 5-denoiser L4 GPU sweep)

At 10 mAs, classical noise-adaptive denoisers (`nlm`, `tv`) boost global PSNR by ~8–9 dB and preserve 3 mm **solid** nodules (0 HU), yet attenuate 3 mm **ground-glass nodules** (-650 HU) down to 24–31% contrast retention:

![Zoom-in comparison of 3 mm solid vs. GGN at 10 mAs](results/figures/01_comparison_grid.png)

Across all five denoisers (`none`, `nlm`, `tv`, `dncnn`, `unet`), global PSNR and SSIM are nearly identical between solid and GGN phantoms and climb strongly with denoising (e.g., at 5 mAs, `unet` reaches 36.2 dB PSNR / 0.83 SSIM vs. 25.2 dB / 0.22 noisy), yet local 3 mm GGN contrast drops sharply—falling below 50% at **39.5 mAs** (`nlm`) and **57.4 mAs** (`tv`), and dropping to **54.2%** (`unet`) at 5 mAs (crossing 70% at **9.2 mAs**):

![Global PSNR/SSIM vs. Local 3 mm Nodule Contrast Retention](results/figures/05_global_vs_local_tradeoff.png)

## Quick start
```bash
git clone https://github.com/zikreisha-ctrl/vanishing-nodule-benchmark vanishing-nodule-benchmark
cd vanishing-nodule-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
python -m src.evaluate --config configs/experiment.yaml --denoisers none,nlm,tv
python -m src.visualize --config configs/experiment.yaml --results results
python -m src.analysis --config configs/experiment.yaml --results results
```

## One-command reproduction
```bash
# classical denoisers only (CPU, ~30 s)
make all

# with leak-free DnCNN + U-Net (needs GPU; ~10 min on Colab T4)
make sweep-deep && make figures analyze

# or via shell wrapper:
bash scripts/reproduce.sh
bash scripts/reproduce.sh deep
```

## Tracked vs. locally generated outputs
- **Tracked in git:**
  - `results/tables/summary_for_paper.md` — solid vs. GGN vanishing thresholds, global vs. local PSNR/SSIM/retention/CNR tables, and 30 / 50 / 70% cutoff sensitivity.
  - `results/tables/summary_for_paper.tex` — drop-in LaTeX table.
  - `results/figures/01_comparison_grid.png` and `results/figures/05_global_vs_local_tradeoff.png` — headline figures embedded above.
- **Generated locally by `make all` (gitignored):**
  - `results/tables/raw_metrics.csv` — full per-(type, size, dose, denoiser) metrics.
  - `results/tables/vanishing.csv` — dose (mAs) per `(nodule_type, nodule_size_mm, denoiser)` below which Contrast Retention < 50%.
  - `results/tables/sensitivity_thresholds.csv` — thresholds at 30 / 50 / 70% cutoffs.
  - `results/figures/02_retention_curves.png`, `03_cnr_curves.png`, `04_vanishing_summary.png`.

## Colab
- `notebooks/01_phantom_poc.ipynb` — CPU proof of concept (classical denoisers).
- `notebooks/02_lidc_benchmark.ipynb` — T4/L4 GPU repo-backed 5-denoiser sweep + LIDC loader + auto-zip download.
- `notebooks/03_standalone_deep_sweep_colab.ipynb` — **Self-contained single-file T4/L4 Colab notebook** (no `git clone` required; embeds the full corrected pipeline, runs `pytest` + automated sanity checks, generates all tables & figures, and downloads `deep_sweep_results_fixed.zip`).

## Reproducibility & scientific integrity guarantees
- Fixed seeds and `n_repeats: 3` noise-realization averaging in `configs/experiment.yaml`; no mocked or hardcoded numbers.
- `"none"` (no denoiser) control row retained (contrast retention ≈ 100% on expectation; CNR drops with dose).
- Classical (`nlm`, `tv`) and deep (`dncnn`, `unet`) denoisers both use blind 2D Haar-MAD noise-level estimation so filtering adapts smoothly across 5–200 mAs without erasing high-dose GGNs.
- Deep denoisers (`dncnn`, `unet`) train on randomized lung phantoms (balanced GGN/solid nodules, convex partial-volume blending, vessel/nodule clearance, and per-epoch nodule-stratified patch sampling) with a full 48 px exclusion zone around the held-out test ROI.
- Non-monotonic-safe vanishing-threshold classification defines the threshold after the highest sub-cutoff dose (preventing false `n/a` on high-dose drops and false `crossed` on transient low-dose spikes).
- `tests/test_pipeline.py` verifies geometry, solid vs. GGN contrast, noise reproducibility, threshold edge cases, LaTeX escaping, and leak-free training diversity.

## Repository layout
| Path | Purpose |
|---|---|
| `src/phantom.py` | 512×512 HU-based 2D lung phantom (solid & GGN) + leak-free random training generator |
| `src/noise.py` | Calibrated LDCT Poisson quantum + Gaussian electronic noise simulator |
| `src/denoisers.py` | Unified noise-adaptive NLM / TV + PyTorch DnCNN / U-Net interface |
| `src/metrics.py` | Contrast Retention, CNR, PSNR, SSIM, Vanishing Threshold |
| `src/evaluate.py` | CLI: full type × dose × size × denoiser sweep → CSV |
| `src/visualize.py` | Solid vs. GGN comparison grids, retention/CNR curves, global-vs-local plots |
| `src/analysis.py` | Multi-threshold sensitivity + global-vs-local & paper-ready tables |
| `src/data_loader.py` | `medmnist.NoduleMNIST3D` 2D slice loader |
| `tests/test_pipeline.py` | Pytest: geometry, solid/GGN contrast, reproducibility, metric math, leak-free training |

## License
MIT.
