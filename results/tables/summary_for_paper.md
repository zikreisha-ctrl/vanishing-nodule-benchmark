# Vanishing Nodule Threshold — Summary

Primary Contrast Retention cutoff: **50 %**

## Table 2. Vanishing dose (mAs) per nodule size × denoiser

| Nodule size | dncnn | nlm | none | tv | unet |
|---|---:|---:|---:|---:|---:|
| 3 mm | n/a | n/a | n/a | n/a | n/a |
| 6 mm | n/a | n/a | n/a | n/a | n/a |
| 10 mm | n/a | n/a | n/a | n/a | n/a |

## Sensitivity to threshold choice

|   nodule_size_mm | denoiser   |   cutoff_pct | vanishing_dose_mas   |
|-----------------:|:-----------|-------------:|:---------------------|
|             3.00 | dncnn      |        30.00 |                      |
|             3.00 | dncnn      |        50.00 |                      |
|             3.00 | dncnn      |        70.00 |                      |
|             3.00 | nlm        |        30.00 |                      |
|             3.00 | nlm        |        50.00 |                      |
|             3.00 | nlm        |        70.00 |                      |
|             3.00 | none       |        30.00 |                      |
|             3.00 | none       |        50.00 |                      |
|             3.00 | none       |        70.00 |                      |
|             3.00 | tv         |        30.00 |                      |
|             3.00 | tv         |        50.00 |                      |
|             3.00 | tv         |        70.00 |                      |
|             3.00 | unet       |        30.00 |                      |
|             3.00 | unet       |        50.00 |                      |
|             3.00 | unet       |        70.00 |                      |
|             6.00 | dncnn      |        30.00 |                      |
|             6.00 | dncnn      |        50.00 |                      |
|             6.00 | dncnn      |        70.00 |                      |
|             6.00 | nlm        |        30.00 |                      |
|             6.00 | nlm        |        50.00 |                      |
|             6.00 | nlm        |        70.00 |                      |
|             6.00 | none       |        30.00 |                      |
|             6.00 | none       |        50.00 |                      |
|             6.00 | none       |        70.00 |                      |
|             6.00 | tv         |        30.00 |                      |
|             6.00 | tv         |        50.00 |                      |
|             6.00 | tv         |        70.00 |                      |
|             6.00 | unet       |        30.00 |                      |
|             6.00 | unet       |        50.00 |                      |
|             6.00 | unet       |        70.00 |                      |
|            10.00 | dncnn      |        30.00 |                      |
|            10.00 | dncnn      |        50.00 |                      |
|            10.00 | dncnn      |        70.00 |                      |
|            10.00 | nlm        |        30.00 |                      |
|            10.00 | nlm        |        50.00 |                      |
|            10.00 | nlm        |        70.00 |                      |
|            10.00 | none       |        30.00 |                      |
|            10.00 | none       |        50.00 |                      |
|            10.00 | none       |        70.00 |                      |
|            10.00 | tv         |        30.00 |                      |
|            10.00 | tv         |        50.00 |                      |
|            10.00 | tv         |        70.00 |                      |
|            10.00 | unet       |        30.00 |                      |
|            10.00 | unet       |        50.00 |                      |
|            10.00 | unet       |        70.00 |                      |

