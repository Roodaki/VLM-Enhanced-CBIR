# Results on the clean split

Values are percentages. See the README for the protocol.

## Corel-10K, gallery `test`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| classid | 1 | 84.19 | 58.50 | 85.53 | 85.30 | 84.59 |
| infonce | 1 | 70.29 | 61.23 | 73.13 | 73.40 | 71.59 |
| proxy | 1 | 72.13 | 55.87 | 78.29 | 78.20 | 72.92 |
| shuffled | 1 | 81.79 | 72.71 | 85.26 | 84.49 | 83.76 |
| unicl | 1 | 79.76 | 72.63 | 82.99 | 82.47 | 81.61 |
| zeroshot_extended | 1 | 64.86 | 22.22 | 66.23 | 65.98 | 66.35 |
| zeroshot_primary | 1 | 64.86 | 50.59 | 71.46 | 69.68 | 69.14 |
| zeroshot | 1 | 64.86 | 55.87 | 72.11 | 71.13 | 70.11 |

## Corel-10K, gallery `full`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| classid | 1 | 86.82 | 57.16 | 87.49 | 87.41 | 86.87 |
| infonce | 1 | 69.46 | 59.80 | 72.41 | 72.67 | 70.80 |
| proxy | 1 | 74.31 | 54.58 | 79.07 | 79.26 | 74.82 |
| shuffled | 1 | 83.63 | 72.51 | 86.53 | 85.60 | 84.82 |
| unicl | 1 | 80.77 | 72.24 | 83.46 | 82.78 | 81.81 |
| zeroshot_extended | 1 | 63.55 | 20.17 | 64.98 | 64.71 | 65.17 |
| zeroshot_primary | 1 | 63.55 | 49.42 | 70.35 | 68.50 | 68.03 |
| zeroshot | 1 | 63.55 | 54.58 | 71.15 | 70.03 | 69.01 |

## Corel-10K, gallery `full`, map@10

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| classid | 1 | 90.68 | 72.67 | 91.47 | 91.65 | 90.69 |
| infonce | 1 | 84.70 | 73.56 | 86.15 | 86.45 | 84.79 |
| proxy | 1 | 83.69 | 71.98 | 88.66 | 89.02 | 83.95 |
| shuffled | 1 | 90.04 | 78.06 | 91.57 | 91.46 | 90.14 |
| unicl | 1 | 88.86 | 78.00 | 90.23 | 90.22 | 88.76 |
| zeroshot_extended | 1 | 81.77 | 38.11 | 82.87 | 82.69 | 82.78 |
| zeroshot_primary | 1 | 81.77 | 67.21 | 85.06 | 84.17 | 82.71 |
| zeroshot | 1 | 81.77 | 71.98 | 84.77 | 85.06 | 83.60 |

## Corel-10K, paired differences in mAP (points), gallery `test`

| Comparison | Difference | 95% interval | Range over seeds | Seeds |
|---|---|---|---|---|
| classid fused vs classid image | +1.35 | [+0.69, +2.01] | +1.35 to +1.35 | 1 |
| infonce fused vs infonce image | +2.83 | [+1.74, +3.96] | +2.83 to +2.83 | 1 |
| proxy fused vs proxy image | +6.16 | [+4.33, +8.11] | +6.16 to +6.16 | 1 |
| shuffled fused vs shuffled image | +3.47 | [+2.40, +4.60] | +3.47 to +3.47 | 1 |
| unicl fused vs unicl image | +3.23 | [+2.24, +4.26] | +3.23 to +3.23 | 1 |
| zeroshot_extended fused vs zeroshot_extended image | +1.38 | [+0.81, +1.96] | +1.38 to +1.38 | 1 |
| zeroshot_primary fused vs zeroshot_primary image | +6.60 | [+5.01, +8.23] | +6.60 to +6.60 | 1 |
| zeroshot fused vs zeroshot image | +7.25 | [+5.26, +9.34] | +7.25 to +7.25 | 1 |
| classid gallery_text vs classid image | +0.40 | [+0.13, +0.69] | +0.40 to +0.40 | 1 |
| infonce gallery_text vs infonce image | +1.29 | [+0.66, +1.93] | +1.29 to +1.29 | 1 |
| proxy gallery_text vs proxy image | +0.79 | [+0.33, +1.25] | +0.79 to +0.79 | 1 |
| shuffled gallery_text vs shuffled image | +1.97 | [+1.34, +2.67] | +1.97 to +1.97 | 1 |
| unicl gallery_text vs unicl image | +1.85 | [+1.26, +2.49] | +1.85 to +1.85 | 1 |
| zeroshot_extended gallery_text vs zeroshot_extended image | +1.49 | [+1.02, +1.99] | +1.49 to +1.49 | 1 |
| zeroshot_primary gallery_text vs zeroshot_primary image | +4.28 | [+3.20, +5.37] | +4.28 to +4.28 | 1 |
| zeroshot gallery_text vs zeroshot image | +5.25 | [+4.10, +6.40] | +5.25 to +5.25 | 1 |
| classid image vs zeroshot image | +19.33 | [+16.69, +22.00] | +19.33 to +19.33 | 1 |
| infonce image vs zeroshot image | +5.44 | [+3.84, +7.15] | +5.44 to +5.44 | 1 |
| proxy image vs zeroshot image | +7.27 | [+4.64, +9.95] | +7.27 to +7.27 | 1 |
| shuffled image vs zeroshot image | +16.93 | [+14.36, +19.61] | +16.93 to +16.93 | 1 |
| unicl image vs zeroshot image | +14.90 | [+12.42, +17.48] | +14.90 to +14.90 | 1 |
| unicl image vs infonce image | +9.47 | [+7.68, +11.30] | +9.47 to +9.47 | 1 |
| unicl image vs proxy image | +7.63 | [+4.88, +10.42] | +7.63 to +7.63 | 1 |
| unicl image vs classid image | -4.43 | [-6.25, -2.67] | -4.43 to -4.43 | 1 |
| unicl image vs shuffled image | -2.03 | [-3.04, -1.02] | -2.03 to -2.03 | 1 |
| classid fused vs zeroshot fused | +13.43 | [+11.06, +15.91] | +13.43 to +13.43 | 1 |
| infonce fused vs zeroshot fused | +1.02 | [-0.03, +2.12] | +1.02 to +1.02 | 1 |
| proxy fused vs zeroshot fused | +6.19 | [+4.26, +8.26] | +6.19 to +6.19 | 1 |
| shuffled fused vs zeroshot fused | +13.15 | [+10.87, +15.58] | +13.15 to +13.15 | 1 |
| unicl fused vs zeroshot fused | +10.88 | [+8.91, +13.02] | +10.88 to +10.88 | 1 |
| zeroshot_extended fused vs zeroshot fused | -5.87 | [-7.75, -4.05] | -5.87 to -5.87 | 1 |
| zeroshot_primary fused vs zeroshot fused | -0.65 | [-1.47, +0.15] | -0.65 to -0.65 | 1 |
| unicl fused vs infonce fused | +9.86 | [+8.09, +11.67] | +9.86 to +9.86 | 1 |
| unicl fused vs proxy fused | +4.69 | [+2.66, +6.78] | +4.69 to +4.69 | 1 |
| unicl fused vs classid fused | -2.55 | [-4.21, -0.97] | -2.55 to -2.55 | 1 |
| unicl fused vs shuffled fused | -2.28 | [-3.07, -1.49] | -2.28 to -2.28 | 1 |
| zeroshot fused vs zeroshot_primary fused | +0.65 | [-0.15, +1.47] | +0.65 to +0.65 | 1 |
| zeroshot fused vs zeroshot_extended fused | +5.87 | [+4.05, +7.75] | +5.87 to +5.87 | 1 |

## Corel-10K-unseen, gallery `test`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|

## Corel-10K-unseen, gallery `full`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|

## Corel-10K-unseen, gallery `full`, map@10

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|

## Corel-10K-unseen, paired differences in mAP (points), gallery `test`

| Comparison | Difference | 95% interval | Range over seeds | Seeds |
|---|---|---|---|---|

## GHIM-10K, gallery `test`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| zeroshot_extended | 1 | 84.86 | 44.78 | 86.20 | 85.73 | 86.25 |
| zeroshot_primary | 1 | 84.86 | 74.08 | 89.45 | 87.57 | 88.62 |
| zeroshot | 1 | 84.86 | 82.43 | 91.08 | 89.63 | 89.77 |

## GHIM-10K, gallery `full`, map

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| zeroshot_extended | 1 | 84.72 | 44.34 | 86.07 | 85.62 | 86.03 |
| zeroshot_primary | 1 | 84.72 | 73.87 | 89.36 | 87.41 | 88.39 |
| zeroshot | 1 | 84.72 | 82.32 | 91.00 | 89.58 | 89.66 |

## GHIM-10K, gallery `full`, map@10

| Run | Seeds | image | text | fused | fused_late | gallery_text |
|---|---|---|---|---|---|---|
| zeroshot_extended | 1 | 98.51 | 74.65 | 98.77 | 98.74 | 98.69 |
| zeroshot_primary | 1 | 98.51 | 94.83 | 98.61 | 98.60 | 98.54 |
| zeroshot | 1 | 98.51 | 97.41 | 99.15 | 99.00 | 98.81 |

## GHIM-10K, paired differences in mAP (points), gallery `test`

| Comparison | Difference | 95% interval | Range over seeds | Seeds |
|---|---|---|---|---|
| zeroshot_extended fused vs zeroshot_extended image | +1.35 | [+0.15, +2.72] | +1.35 to +1.35 | 1 |
| zeroshot_primary fused vs zeroshot_primary image | +4.59 | [+3.11, +6.05] | +4.59 to +4.59 | 1 |
| zeroshot fused vs zeroshot image | +6.22 | [+4.16, +8.31] | +6.22 to +6.22 | 1 |
| zeroshot_extended gallery_text vs zeroshot_extended image | +1.39 | [+0.61, +2.25] | +1.39 to +1.39 | 1 |
| zeroshot_primary gallery_text vs zeroshot_primary image | +3.76 | [+1.92, +5.51] | +3.76 to +3.76 | 1 |
| zeroshot gallery_text vs zeroshot image | +4.91 | [+2.98, +6.77] | +4.91 to +4.91 | 1 |
| zeroshot_extended fused vs zeroshot fused | -4.88 | [-6.38, -3.29] | -4.88 to -4.88 | 1 |
| zeroshot_primary fused vs zeroshot fused | -1.63 | [-3.00, -0.43] | -1.63 to -1.63 | 1 |
| zeroshot fused vs zeroshot_primary fused | +1.63 | [+0.43, +3.00] | +1.63 to +1.63 | 1 |
| zeroshot fused vs zeroshot_extended fused | +4.88 | [+3.29, +6.38] | +4.88 to +4.88 | 1 |
