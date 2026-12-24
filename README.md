# The Vanishing Nodule Threshold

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

## How to Run
```bash
git clone https://github.com/zikreisha-ctrl/vanishing-nodule-benchmark
cd vanishing-nodule-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
make all    # classical (nlm, tv) sweep on CPU, plus tables and figures
```
The deep-denoiser (`dncnn`, `unet`) sweep needs a GPU. Run `notebooks/03_standalone_deep_sweep_colab.ipynb` on Colab; it is self-contained and downloads `deep_sweep_results_fixed.zip`.

**Tracked results:** `results/tables/` (`summary_for_paper.md`, `.tex`, `raw_metrics.csv`, `vanishing.csv`, `sensitivity_thresholds.csv`) and `results/figures/` (`01`-`05` PNGs), all from the latest fixed sweep. Re-running `make all` overwrites them.

## Limitations & Next Steps
- This is a 2D calibrated digital phantom, not full 3D clinical CT volumes.
- Results are averaged over only 3 noise repeats per condition. I plan to go to 10-15 repeats and add ±SD error bands.
- The blind CNN denoisers (`dncnn`, `unet`) over-smooth slightly at high dose: 3 mm GGN retention goes from ~93% at 80 mAs to ~87% at 150-200 mAs. This is a known trade-off for blind denoisers trained over a wide noise range.
- Next step: validate on real LIDC-IDRI lung CT slices (`notebooks/02_lidc_benchmark.ipynb`).

## AI Assistance Disclosure
I designed the research question, experimental setup, and analysis, and verified all metrics and outputs; I used AI coding assistants (Claude Code and Antigravity) to help implement the Python/PyTorch pipeline, plotting scripts, and tests.

## Repository Layout
| Path | Purpose |
|---|---|
| `src/phantom.py` | 2D HU-based lung phantom (solid & GGN) |
| `src/noise.py` | Poisson + Gaussian LDCT noise simulator |
| `src/denoisers.py` | NLM / TV and PyTorch DnCNN / U-Net |
| `src/metrics.py` | Contrast Retention, CNR, PSNR, SSIM, vanishing threshold |
| `src/evaluate.py`, `src/visualize.py`, `src/analysis.py` | Sweep, figures, tables |
| `notebooks/` | Colab notebooks (phantom PoC, LIDC, standalone deep sweep) |
| `tests/test_pipeline.py` | pytest checks |

## License
MIT.
