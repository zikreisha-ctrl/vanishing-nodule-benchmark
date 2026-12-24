# Vanishing Nodule Threshold — Summary

Primary Contrast Retention cutoff: **50 %**  
*(Note: `n/a` = contrast retention stayed ≥ cutoff across all tested doses; `>200` = stayed < cutoff even at 200 mAs.)*

## Table 2. Vanishing dose (mAs) per nodule type × size × denoiser

### Solid (0 HU, +850 HU contrast)

| Nodule size | nlm | none | tv |
|---|---:|---:|---:|
| 3 mm | n/a | n/a | n/a |
| 6 mm | n/a | n/a | n/a |
| 10 mm | n/a | n/a | n/a |

### Ground-Glass Nodule (-650 HU, +200 HU contrast)

| Nodule size | nlm | none | tv |
|---|---:|---:|---:|
| 3 mm | 39.5 | n/a | 57.4 |
| 6 mm | n/a | n/a | n/a |
| 10 mm | n/a | n/a | n/a |

## Global vs. Local Metrics at Ultra-Low Dose (5 mAs)

| Type   |   Size (mm) | Denoiser   |   Retention (%) |    CNR |   PSNR (dB) |   SSIM |
|:-------|------------:|:-----------|----------------:|-------:|------------:|-------:|
| solid  |        3.00 | nlm        |           82.29 |  78.15 |       34.35 |   0.59 |
| solid  |        3.00 | none       |           90.96 |   7.00 |       25.12 |   0.22 |
| solid  |        3.00 | tv         |           55.02 |  51.67 |       33.49 |   0.60 |
| solid  |        6.00 | nlm        |          105.65 | 106.60 |       34.29 |   0.59 |
| solid  |        6.00 | none       |          106.63 |   8.29 |       25.14 |   0.22 |
| solid  |        6.00 | tv         |           91.17 |  90.27 |       33.53 |   0.60 |
| solid  |       10.00 | nlm        |          100.08 | 101.74 |       34.33 |   0.59 |
| solid  |       10.00 | none       |          101.70 |   7.78 |       25.12 |   0.22 |
| solid  |       10.00 | tv         |           92.66 |  98.21 |       33.60 |   0.60 |
| ggn    |        3.00 | nlm        |           10.16 |   2.52 |       34.37 |   0.59 |
| ggn    |        3.00 | none       |           80.09 |   1.44 |       25.16 |   0.22 |
| ggn    |        3.00 | tv         |           15.37 |   3.88 |       33.57 |   0.60 |
| ggn    |        6.00 | nlm        |           50.61 |  14.07 |       34.32 |   0.59 |
| ggn    |        6.00 | none       |          112.73 |   2.08 |       25.14 |   0.22 |
| ggn    |        6.00 | tv         |           59.79 |  17.68 |       33.53 |   0.60 |
| ggn    |       10.00 | nlm        |           78.24 |  20.28 |       34.30 |   0.59 |
| ggn    |       10.00 | none       |          107.19 |   1.95 |       25.14 |   0.22 |
| ggn    |       10.00 | tv         |           79.61 |  20.69 |       33.55 |   0.60 |

## Global vs. Local Metrics at Low Dose (20 mAs)

| Type   |   Size (mm) | Denoiser   |   Retention (%) |    CNR |   PSNR (dB) |   SSIM |
|:-------|------------:|:-----------|----------------:|-------:|------------:|-------:|
| solid  |        3.00 | nlm        |          104.53 | 215.57 |       40.71 |   0.75 |
| solid  |        3.00 | none       |          104.51 |  16.13 |       31.14 |   0.48 |
| solid  |        3.00 | tv         |           82.09 | 174.59 |       39.31 |   0.75 |
| solid  |        6.00 | nlm        |          100.25 | 184.60 |       40.62 |   0.75 |
| solid  |        6.00 | none       |          100.72 |  15.78 |       31.16 |   0.48 |
| solid  |        6.00 | tv         |           92.29 | 173.51 |       39.33 |   0.75 |
| solid  |       10.00 | nlm        |          100.07 | 184.68 |       40.64 |   0.75 |
| solid  |       10.00 | none       |          100.03 |  15.47 |       31.14 |   0.48 |
| solid  |       10.00 | tv         |           95.40 | 172.20 |       39.28 |   0.75 |
| ggn    |        3.00 | nlm        |           29.07 |  14.06 |       40.72 |   0.75 |
| ggn    |        3.00 | none       |          102.07 |   3.71 |       31.14 |   0.48 |
| ggn    |        3.00 | tv         |           35.39 |  18.03 |       39.30 |   0.75 |
| ggn    |        6.00 | nlm        |           65.07 |  34.54 |       40.65 |   0.75 |
| ggn    |        6.00 | none       |           88.52 |   3.20 |       31.12 |   0.48 |
| ggn    |        6.00 | tv         |           59.37 |  31.65 |       39.34 |   0.75 |
| ggn    |       10.00 | nlm        |           92.69 |  47.67 |       40.69 |   0.75 |
| ggn    |       10.00 | none       |          100.58 |   3.68 |       31.15 |   0.48 |
| ggn    |       10.00 | tv         |           82.83 |  45.09 |       39.35 |   0.75 |

## Sensitivity to threshold choice

| nodule_type   |   nodule_size_mm | denoiser   |   cutoff_pct |   vanishing_dose_mas | status   |   min_retention_pct |   max_retention_pct |
|:--------------|-----------------:|:-----------|-------------:|---------------------:|:---------|--------------------:|--------------------:|
| solid         |             3.00 | nlm        |        30.00 |               nan    | n/a      |               82.29 |              104.53 |
| solid         |             3.00 | nlm        |        50.00 |               nan    | n/a      |               82.29 |              104.53 |
| solid         |             3.00 | nlm        |        70.00 |               nan    | n/a      |               82.29 |              104.53 |
| solid         |             3.00 | none       |        30.00 |               nan    | n/a      |               89.07 |              104.51 |
| solid         |             3.00 | none       |        50.00 |               nan    | n/a      |               89.07 |              104.51 |
| solid         |             3.00 | none       |        70.00 |               nan    | n/a      |               89.07 |              104.51 |
| solid         |             3.00 | tv         |        30.00 |               nan    | n/a      |               55.02 |               92.02 |
| solid         |             3.00 | tv         |        50.00 |               nan    | n/a      |               55.02 |               92.02 |
| solid         |             3.00 | tv         |        70.00 |                13.34 | crossed  |               55.02 |               92.02 |
| solid         |             6.00 | nlm        |        30.00 |               nan    | n/a      |               96.79 |              105.65 |
| solid         |             6.00 | nlm        |        50.00 |               nan    | n/a      |               96.79 |              105.65 |
| solid         |             6.00 | nlm        |        70.00 |               nan    | n/a      |               96.79 |              105.65 |
| solid         |             6.00 | none       |        30.00 |               nan    | n/a      |               97.92 |              106.63 |
| solid         |             6.00 | none       |        50.00 |               nan    | n/a      |               97.92 |              106.63 |
| solid         |             6.00 | none       |        70.00 |               nan    | n/a      |               97.92 |              106.63 |
| solid         |             6.00 | tv         |        30.00 |               nan    | n/a      |               86.36 |               97.29 |
| solid         |             6.00 | tv         |        50.00 |               nan    | n/a      |               86.36 |               97.29 |
| solid         |             6.00 | tv         |        70.00 |               nan    | n/a      |               86.36 |               97.29 |
| solid         |            10.00 | nlm        |        30.00 |               nan    | n/a      |               99.04 |              100.14 |
| solid         |            10.00 | nlm        |        50.00 |               nan    | n/a      |               99.04 |              100.14 |
| solid         |            10.00 | nlm        |        70.00 |               nan    | n/a      |               99.04 |              100.14 |
| solid         |            10.00 | none       |        30.00 |               nan    | n/a      |               99.46 |              101.70 |
| solid         |            10.00 | none       |        50.00 |               nan    | n/a      |               99.46 |              101.70 |
| solid         |            10.00 | none       |        70.00 |               nan    | n/a      |               99.46 |              101.70 |
| solid         |            10.00 | tv         |        30.00 |               nan    | n/a      |               92.66 |               98.40 |
| solid         |            10.00 | tv         |        50.00 |               nan    | n/a      |               92.66 |               98.40 |
| solid         |            10.00 | tv         |        70.00 |               nan    | n/a      |               92.66 |               98.40 |
| ggn           |             3.00 | nlm        |        30.00 |                20.86 | crossed  |               10.16 |               98.20 |
| ggn           |             3.00 | nlm        |        50.00 |                39.48 | crossed  |               10.16 |               98.20 |
| ggn           |             3.00 | nlm        |        70.00 |                58.68 | crossed  |               10.16 |               98.20 |
| ggn           |             3.00 | none       |        30.00 |               nan    | n/a      |               80.09 |              116.82 |
| ggn           |             3.00 | none       |        50.00 |               nan    | n/a      |               80.09 |              116.82 |
| ggn           |             3.00 | none       |        70.00 |               nan    | n/a      |               80.09 |              116.82 |
| ggn           |             3.00 | tv         |        30.00 |                 9.70 | crossed  |               15.37 |               69.93 |
| ggn           |             3.00 | tv         |        50.00 |                57.37 | crossed  |               15.37 |               69.93 |
| ggn           |             3.00 | tv         |        70.00 |               nan    | >200     |               15.37 |               69.93 |
| ggn           |             6.00 | nlm        |        30.00 |               nan    | n/a      |               50.61 |               99.00 |
| ggn           |             6.00 | nlm        |        50.00 |               nan    | n/a      |               50.61 |               99.00 |
| ggn           |             6.00 | nlm        |        70.00 |                23.79 | crossed  |               50.61 |               99.00 |
| ggn           |             6.00 | none       |        30.00 |               nan    | n/a      |               88.52 |              112.73 |
| ggn           |             6.00 | none       |        50.00 |               nan    | n/a      |               88.52 |              112.73 |
| ggn           |             6.00 | none       |        70.00 |               nan    | n/a      |               88.52 |              112.73 |
| ggn           |             6.00 | tv         |        30.00 |               nan    | n/a      |               58.57 |               87.00 |
| ggn           |             6.00 | tv         |        50.00 |               nan    | n/a      |               58.57 |               87.00 |
| ggn           |             6.00 | tv         |        70.00 |                33.99 | crossed  |               58.57 |               87.00 |
| ggn           |            10.00 | nlm        |        30.00 |               nan    | n/a      |               78.24 |               99.96 |
| ggn           |            10.00 | nlm        |        50.00 |               nan    | n/a      |               78.24 |               99.96 |
| ggn           |            10.00 | nlm        |        70.00 |               nan    | n/a      |               78.24 |               99.96 |
| ggn           |            10.00 | none       |        30.00 |               nan    | n/a      |               97.10 |              107.19 |
| ggn           |            10.00 | none       |        50.00 |               nan    | n/a      |               97.10 |              107.19 |
| ggn           |            10.00 | none       |        70.00 |               nan    | n/a      |               97.10 |              107.19 |
| ggn           |            10.00 | tv         |        30.00 |               nan    | n/a      |               76.89 |               92.69 |
| ggn           |            10.00 | tv         |        50.00 |               nan    | n/a      |               76.89 |               92.69 |
| ggn           |            10.00 | tv         |        70.00 |               nan    | n/a      |               76.89 |               92.69 |

