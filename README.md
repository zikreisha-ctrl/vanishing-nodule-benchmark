# The Vanishing Nodule Threshold
> **Read the full manuscript:** [The Vanishing Nodule Threshold (PDF)](paper/manuscript.pdf)


*At what CT dose and nodule size do denoisers start erasing tiny lung nodules?*

## About This Project
I'm a Foundation in Science (Pre-USM Medicine / Life Sciences) student at Kolej MARA Kulim, Malaysia. I plan to study Medicine (MD) and I'm interested in Radiology.

Lowering CT radiation dose protects patients, and dose optimisation is an active goal (for example, Malaysia's KKM 2025 National Diagnostic Reference Levels). But lower dose means noisier images, and denoisers are used to clean them up. That raised a practical clinical worry for me: **at what dose and nodule size do classical and deep-learning denoisers start accidentally erasing tiny early lung nodules?**

To test this I built a simulated 2D lung phantom with solid and ground-glass nodules (GGNs, -650 HU, +200 HU above -850 HU lung) at 3 / 6 / 10 mm. I added CT-like noise at 5-200 mAs and ran four denoisers (`nlm`, `tv`, `dncnn`, `unet`) plus a `none` control. The main metric is **Contrast Retention (%)**: how much of the nodule's original contrast survives. I call it "vanishing" when retention drops below 50%.

## Results
All numbers are from `results/tables/summary_for_paper.md` (latest fixed sweep).

![Solid vs. GGN zoom-in](results/figures/01_comparison_grid.png)
![Global vs. local trade-off](results/figures/05_global_vs_local_tradeoff.png)
![Vanishing summary](results/figures/04_vanishing_summary.png)

**Solid 3 mm nodules (0 HU)** never drop below 50% retention at any tested dose (5-200 mAs). At 5 mAs retention is 85.0% (`dncnn`), 87.2% (`unet`), 92.3% (`nlm`) and 95.3% (`none`).

**Ground-glass 3 mm nodules** are much more fragile. All four denoisers fall below 50% retention, at about 7.0 mAs (`dncnn`), 7.4 mAs (`unet`), 29.1 mAs (`nlm`) and 42.4 mAs (`tv`). The 6 mm GGN also crosses 50% for `nlm`, at 5.1 mAs. Deep denoisers push the vanishing dose roughly 4-6x lower than the classical filters, but they still fail at ultra-low dose.

**Good global scores can hide a lost nodule.** At 5 mAs on the 3 mm GGN:

| Denoiser | PSNR (dB) | SSIM | 3 mm GGN retention |
|---|---:|---:|---:|
| none (noisy) | 25.1 | 0.22 | 92.1% |
| `dncnn` | 44.6 | 0.96 | 36.8% |
| `unet` | 40.8 | 0.93 | 41.1% |
| `nlm` | 34.3 | 0.59 | 14.0% |
| `tv` | 33.6 | 0.60 | 20.9% |

**CNR alone can also be fooled.** At 5 mAs `nlm` erases 86% of the 3 mm GGN's contrast (14.0% retained) and `tv` erases 79% (20.9% retained). Yet both still have CNR above the Rose = 3 threshold (3.45 and 5.23), because heavy smoothing pushes background noise (`bg_std`) close to zero. Reporting Contrast Retention next to CNR catches lesion erasure that PSNR, SSIM and CNR alone miss.

## Real-CT Validation (LIDC-IDRI / NoduleMNIST3D)
To check whether the phantom pattern holds on real patient CT nodules, I ran a parallel validation on `medmnist.NoduleMNIST3D` (`notebooks/02_lidc_benchmark.ipynb`, `src/lidc_benchmark.py`). These are pre-windowed 28×28×28 uint8 LIDC-IDRI crops normalized to `[0, 1]` (no Hounsfield units are claimed; noise is reported as normalized `sigma` from 0.03 to 0.20). `dncnn` and `unet` were trained **only** on the official `train` split (30 epochs) and evaluated on the held-out `test` split, stratified by clean ROI-to-background contrast into **Low-Contrast** (bottom third, `n = 78`) and **High-Contrast** (top third, `n = 78`) nodules. Full tables are in `results/tables/lidc_summary.md` and `results/tables/lidc_summary.csv`.

![Real LIDC-IDRI validation](results/figures/06_lidc_real_ct.png)

*(Note: the top strip shows a single median low-contrast test crop at σ = 0.10, which happens to be juxtapleural, so its individual CR numbers differ from the `n = 78` stratum mean plotted below.)*

- **High-Contrast real nodules (solid-like):** Stay well above 50% retention across all tested noise levels (`σ = 0.03-0.20`). At `σ = 0.20`, mean retention is **98.5 ± 6.9% (`dncnn`)**, **98.1 ± 7.0% (`unet`)**, **74.1 ± 14.6% (`nlm`)**, **73.1 ± 9.0% (`tv`)**, and **99.7 ± 8.2% (`none`)**.
- **Low-Contrast real nodules (subtle / GGN-like):** The Global vs. Local paradox reproduces clearly for classical filters: `nlm` drops below 50% retention by `σ = 0.10` (**47.1 ± 47.9%**) and collapses to **6.3 ± 65.0%** at `σ = 0.20` (while boosting PSNR from 15.7 → 21.5 dB and SSIM from 0.33 → 0.50); `tv` drops to **44.8 ± 48.3%** at `σ = 0.15` and **32.5 ± 46.8%** at `σ = 0.20`. Leak-free `dncnn` and `unet` retain **86.9 ± 43.1%** and **85.8 ± 41.5%** at `σ = 0.20` (25.2 / 24.9 dB PSNR, 0.68 / 0.66 SSIM).
- **Why the CNR-flattening trap did not trigger here:** Unlike the uniform phantom lung, real lung parenchyma in the background ring contains vessels, septa, and pleura, so `bg_std` never collapses near zero—keeping low-contrast mean CNR ≤ 2.18 across all methods (`nlm` 0.70, `tv` 1.12 at `σ = 0.20`).

## How to Run
```bash
git clone https://github.com/zikreisha-ctrl/vanishing-nodule-benchmark
cd vanishing-nodule-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
make all    # classical (nlm, tv) sweep on CPU, plus tables and figures
```
The GPU sweeps run in Colab: `notebooks/03_standalone_deep_sweep_colab.ipynb` (self-contained 5-denoiser phantom sweep → `deep_sweep_results_fixed.zip`) and `notebooks/02_lidc_benchmark.ipynb` (real-CT NoduleMNIST3D validation → `lidc_validation_results.zip`).

**Tracked results:** `results/tables/` (`summary_for_paper.md`, `.tex`, `raw_metrics.csv`, `vanishing.csv`, `sensitivity_thresholds.csv`, `lidc_summary.md`, `lidc_summary.csv`) and `results/figures/` (`01`-`06` PNGs). Re-running `make all` overwrites the phantom outputs.

## Limitations & Next Steps
- The phantom benchmark is 2D rather than full 3D clinical CT volumes, and currently averages over 3 noise repeats per condition (planning to expand to 10-15 repeats with ±SD error bands).
- The blind CNN denoisers (`dncnn`, `unet`) over-smooth slightly at high dose on the phantom: 3 mm GGN retention goes from ~93% at 80 mAs to ~87% at 150-200 mAs, a known trade-off for blind denoisers trained over a wide noise range.
- The LIDC-IDRI validation uses pre-windowed 28×28 crops (`NoduleMNIST3D`) with a fixed central disc ROI and surrounding ring rather than native-HU 3D DICOM volumes and radiologist segmentations.
- Next step: evaluate on full-resolution native-HU LIDC-IDRI DICOM slices with radiologist masks and add an observer/reader check.

## AI Assistance Disclosure
I designed the research question, experimental setup, and analysis, and verified all metrics and outputs; I used AI coding assistants (Claude Code and Antigravity) to help implement the Python/PyTorch pipeline, plotting scripts, and tests.

## Repository Layout
| Path | Purpose |
|---|---|
| `src/phantom.py` | 2D HU-based lung phantom (solid & GGN) |
| `src/noise.py` | Poisson + Gaussian LDCT noise simulator |
| `src/denoisers.py` | NLM / TV and PyTorch DnCNN / U-Net |
| `src/metrics.py` | Contrast Retention, CNR, PSNR, SSIM, vanishing threshold |
| `src/evaluate.py`, `src/visualize.py`, `src/analysis.py` | Phantom sweep, figures, tables |
| `src/data_loader.py`, `src/lidc_benchmark.py` | Real-CT `NoduleMNIST3D` loader & validation pipeline |
| `notebooks/` | Colab notebooks (phantom PoC, LIDC validation, standalone deep sweep) |
| `tests/test_pipeline.py` | pytest checks |

## License
MIT.
