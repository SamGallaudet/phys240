# DomainNet photo-to-sketch transfer: results with uncertainty

All probes: linear classifier on frozen, standardised features; weight decay tuned on a held-out tenth of the training domain; 60 epochs AdamW, cosine schedule. Every number is the mean of 3 probe seeds; '± s' is the std over seeds (in points), '[lo, hi]' the 95% bootstrap interval over test images (1000 resamples, shared across models so model differences are paired). 'bal.' = class-balanced top-1 (mean per-class recall).

## 1. Photo-trained probes (train: real_train, 120,906 images)

| model | wd | real top-1 (95% CI) | real bal. | real top-5 | clipart top-1 (95% CI) | clipart bal. | clipart top-5 | sketch top-1 (95% CI) | sketch bal. | sketch top-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Supervised RN50 | 3 | 79.0 ± 0.04 [78.6, 79.3] | 77.5 [77.2, 78.0] | 93.3 | 32.5 ± 0.04 [31.8, 33.3] | 31.4 [30.6, 32.3] | 50.6 | 23.0 ± 0.02 [22.4, 23.5] | 22.3 [21.7, 23.0] | 38.3 |
| DeepAug+AugMix | 3 | 79.8 ± 0.03 [79.5, 80.1] | 78.4 [78.1, 78.9] | 93.8 | 40.6 ± 0.02 [39.8, 41.4] | 39.7 [38.9, 40.5] | 59.7 | 29.6 ± 0.01 [29.0, 30.1] | 29.2 [28.5, 29.9] | 46.4 |
| SIN | 3 | 71.3 ± 0.04 [70.9, 71.7] | 69.6 [69.1, 70.0] | 89.0 | 35.1 ± 0.04 [34.4, 35.9] | 33.9 [33.1, 34.7] | 55.3 | 30.2 ± 0.01 [29.6, 30.7] | 30.2 [29.4, 30.9] | 48.6 |
| SIN+IN | 3 | 78.2 ± 0.01 [77.8, 78.5] | 76.7 [76.3, 77.1] | 93.0 | 35.4 ± 0.06 [34.7, 36.2] | 34.3 [33.6, 35.1] | 54.6 | 27.0 ± 0.03 [26.4, 27.6] | 26.6 [25.9, 27.2] | 44.0 |
| MoCo v2 | 1 | 77.5 ± 0.03 [77.2, 77.9] | 76.0 [75.6, 76.5] | 92.7 | 28.0 ± 0.04 [27.3, 28.7] | 27.3 [26.6, 28.1] | 44.3 | 20.6 ± 0.03 [20.0, 21.1] | 19.9 [19.3, 20.5] | 34.5 |
| DINO | 3 | 80.7 ± 0.02 [80.4, 81.1] | 79.1 [78.7, 79.5] | 94.0 | 28.9 ± 0.02 [28.2, 29.6] | 28.0 [27.3, 28.7] | 45.6 | 19.8 ± 0.03 [19.3, 20.4] | 19.2 [18.7, 19.8] | 34.5 |
| CLIP (avg-pool) | 3 | 83.1 ± 0.00 [82.8, 83.4] | 81.6 [81.3, 82.0] | 95.6 | 40.5 ± 0.08 [39.7, 41.3] | 40.5 [39.6, 41.3] | 61.2 | 32.2 ± 0.03 [31.6, 32.8] | 32.2 [31.5, 32.9] | 51.9 |
| CLIP (attn-pool) | 3 | 84.4 ± 0.01 [84.0, 84.7] | 83.1 [82.7, 83.5] | 96.4 | 46.4 ± 0.06 [45.6, 47.1] | 45.9 [45.0, 46.7] | 69.5 | 40.9 ± 0.04 [40.3, 41.5] | 40.9 [40.2, 41.6] | 63.3 |

Plain ImageNet-supervised ResNet family (baseline for accuracy on the line):

| model | wd | real top-1 (95% CI) | real bal. | real top-5 | clipart top-1 (95% CI) | clipart bal. | clipart top-5 | sketch top-1 (95% CI) | sketch bal. | sketch top-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| RN18 | 1 | 75.0 ± 0.01 [74.7, 75.4] | 73.4 [73.1, 73.9] | 91.4 | 29.4 ± 0.06 [28.7, 30.1] | 28.4 [27.6, 29.2] | 47.6 | 19.8 ± 0.05 [19.3, 20.3] | 19.2 [18.6, 19.8] | 35.2 |
| RN34 | 1 | 76.8 ± 0.03 [76.5, 77.2] | 75.2 [74.8, 75.6] | 92.4 | 32.8 ± 0.04 [32.0, 33.5] | 31.9 [31.1, 32.6] | 51.3 | 22.9 ± 0.02 [22.4, 23.5] | 22.5 [21.8, 23.1] | 38.4 |
| Supervised RN50 | 3 | 79.0 ± 0.04 [78.6, 79.3] | 77.5 [77.2, 78.0] | 93.3 | 32.5 ± 0.04 [31.8, 33.3] | 31.4 [30.6, 32.3] | 50.6 | 23.0 ± 0.02 [22.4, 23.5] | 22.3 [21.7, 23.0] | 38.3 |
| RN101 | 3 | 79.7 ± 0.01 [79.4, 80.1] | 78.4 [78.1, 78.8] | 93.9 | 35.3 ± 0.02 [34.5, 36.1] | 34.3 [33.5, 35.1] | 54.3 | 25.4 ± 0.05 [24.8, 25.9] | 24.7 [24.0, 25.3] | 41.5 |
| RN152 | 3 | 80.2 ± 0.01 [79.9, 80.6] | 78.8 [78.5, 79.2] | 94.0 | 36.6 ± 0.03 [35.7, 37.3] | 35.6 [34.8, 36.4] | 55.6 | 25.4 ± 0.04 [24.8, 25.9] | 24.6 [23.9, 25.2] | 41.1 |

## 2. Sketch-trained probes (train: sketch_train, 48,212 images), tested on all three domains

| model | wd | sketch top-1 (95% CI) | sketch bal. | sketch top-5 | clipart top-1 (95% CI) | clipart bal. | clipart top-5 | real top-1 (95% CI) | real bal. | real top-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Supervised RN50 | 1 | 50.7 ± 0.03 [50.1, 51.4] | 47.5 [46.7, 48.3] | 71.6 | 31.7 ± 0.00 [30.9, 32.4] | 28.5 [27.8, 29.3] | 52.0 | 42.3 ± 0.02 [41.9, 42.7] | 42.2 [41.8, 42.6] | 65.1 |
| DeepAug+AugMix | 3 | 58.4 ± 0.04 [57.7, 59.0] | 55.6 [54.8, 56.3] | 77.7 | 41.2 ± 0.06 [40.5, 42.0] | 37.8 [37.0, 38.7] | 62.7 | 49.6 ± 0.05 [49.2, 50.0] | 49.6 [49.2, 50.0] | 71.8 |
| SIN | 3 | 51.4 ± 0.09 [50.7, 52.1] | 48.2 [47.5, 48.9] | 72.1 | 34.5 ± 0.05 [33.8, 35.3] | 31.4 [30.7, 32.2] | 55.7 | 42.0 ± 0.02 [41.5, 42.4] | 41.6 [41.2, 42.0] | 64.1 |
| SIN+IN | 3 | 53.8 ± 0.06 [53.2, 54.4] | 50.3 [49.6, 51.0] | 74.3 | 35.9 ± 0.06 [35.0, 36.7] | 32.5 [31.7, 33.3] | 57.2 | 47.1 ± 0.02 [46.7, 47.5] | 46.9 [46.5, 47.2] | 70.1 |
| MoCo v2 | 1 | 52.2 ± 0.04 [51.6, 52.9] | 47.8 [47.1, 48.6] | 72.9 | 29.5 ± 0.07 [28.7, 30.1] | 26.5 [25.8, 27.2] | 49.6 | 38.5 ± 0.02 [38.1, 38.9] | 38.2 [37.9, 38.6] | 59.7 |
| DINO | 3 | 54.1 ± 0.08 [53.4, 54.8] | 49.7 [48.9, 50.4] | 74.6 | 29.8 ± 0.05 [29.1, 30.5] | 26.7 [26.0, 27.4] | 50.3 | 39.1 ± 0.07 [38.7, 39.6] | 39.3 [38.9, 39.7] | 61.9 |
| CLIP (avg-pool) | 3 | 63.2 ± 0.03 [62.6, 63.8] | 58.5 [57.8, 59.2] | 82.9 | 44.9 ± 0.04 [44.1, 45.7] | 41.4 [40.6, 42.3] | 67.7 | 52.5 ± 0.08 [52.0, 52.9] | 52.4 [52.0, 52.8] | 77.4 |
| CLIP (attn-pool) | 3 | 64.0 ± 0.08 [63.3, 64.6] | 59.6 [58.9, 60.4] | 84.0 | 49.1 ± 0.05 [48.4, 49.9] | 45.7 [44.9, 46.5] | 72.5 | 57.9 ± 0.03 [57.5, 58.3] | 57.9 [57.5, 58.2] | 81.3 |

## 3. Sketch accuracy: photo-trained vs sketch-trained probe

| model | sketch, photo-trained | sketch, sketch-trained | gain | clipart, sketch-trained | real, sketch-trained |
|---|---|---|---|---|---|
| Supervised RN50 | 23.0 | 50.7 | +27.7 | 31.7 | 42.3 |
| DeepAug+AugMix | 29.6 | 58.4 | +28.9 | 41.2 | 49.6 |
| SIN | 30.2 | 51.4 | +21.2 | 34.5 | 42.0 |
| SIN+IN | 27.0 | 53.8 | +26.8 | 35.9 | 47.1 |
| MoCo v2 | 20.6 | 52.2 | +31.7 | 29.5 | 38.5 |
| DINO | 19.8 | 54.1 | +34.2 | 29.8 | 39.1 |
| CLIP (avg-pool) | 32.2 | 63.2 | +31.0 | 44.9 | 52.5 |
| CLIP (attn-pool) | 40.9 | 64.0 | +23.1 | 49.1 | 57.9 |

## 4. Paired bootstrap for close comparisons on sketch (photo-trained probes)

Difference in sketch top-1 (points) with its 95% paired-bootstrap interval; 'yes' if the interval excludes 0.

| A | B | A − B | 95% CI | significant |
|---|---|---|---|---|
| DeepAug+AugMix | SIN | -0.6 | [-1.1, -0.1] | yes |
| MoCo v2 | DINO | +0.7 | [+0.3, +1.1] | yes |
| SIN | CLIP (avg-pool) | -2.0 | [-2.7, -1.4] | yes |
| Supervised RN50 | MoCo v2 | +2.4 | [+1.9, +2.8] | yes |
| DeepAug+AugMix | SIN+IN | +2.6 | [+2.1, +3.0] | yes |
| DeepAug+AugMix | CLIP (avg-pool) | -2.6 | [-3.3, -2.0] | yes |
| Supervised RN50 | DINO | +3.1 | [+2.7, +3.6] | yes |
| SIN | SIN+IN | +3.2 | [+2.7, +3.7] | yes |
| Supervised RN50 | SIN+IN | -4.0 | [-4.5, -3.6] | yes |
| SIN+IN | CLIP (avg-pool) | -5.2 | [-5.8, -4.6] | yes |
| SIN+IN | MoCo v2 | +6.4 | [+5.9, +6.9] | yes |
| Supervised RN50 | DeepAug+AugMix | -6.6 | [-7.1, -6.1] | yes |
| SIN+IN | DINO | +7.1 | [+6.7, +7.7] | yes |
| Supervised RN50 | SIN | -7.2 | [-7.7, -6.7] | yes |
| CLIP (avg-pool) | CLIP (attn-pool) | -8.7 | [-9.2, -8.2] | yes |
| DeepAug+AugMix | MoCo v2 | +9.0 | [+8.5, +9.5] | yes |
| Supervised RN50 | CLIP (avg-pool) | -9.2 | [-9.8, -8.6] | yes |
| SIN | MoCo v2 | +9.6 | [+9.0, +10.1] | yes |
| DeepAug+AugMix | DINO | +9.7 | [+9.2, +10.2] | yes |
| SIN | DINO | +10.3 | [+9.7, +10.9] | yes |
| SIN | CLIP (attn-pool) | -10.7 | [-11.4, -10.1] | yes |
| DeepAug+AugMix | CLIP (attn-pool) | -11.3 | [-12.0, -10.7] | yes |
| MoCo v2 | CLIP (avg-pool) | -11.6 | [-12.2, -11.0] | yes |
| DINO | CLIP (avg-pool) | -12.3 | [-12.9, -11.8] | yes |
| SIN+IN | CLIP (attn-pool) | -13.9 | [-14.6, -13.3] | yes |
| Supervised RN50 | CLIP (attn-pool) | -17.9 | [-18.6, -17.3] | yes |
| MoCo v2 | CLIP (attn-pool) | -20.3 | [-20.9, -19.7] | yes |
| DINO | CLIP (attn-pool) | -21.0 | [-21.7, -20.4] | yes |

## 5. Probes at every ResNet-50 stage (photo-trained; single seed, from results_stages.csv)

Top-1 on real / clipart / sketch, and sketch ÷ real.

| model | stage 1 (256-d) | stage 2 (512-d) | stage 3 (1024-d) | stage 4 (2048-d) |
|---|---|---|---|---|
| Supervised RN50 | 37.4 / 8.3 / 4.0 (10.6%) | 55.9 / 15.7 / 8.5 (15.2%) | 76.2 / 32.5 / 21.2 (27.9%) | 78.9 / 32.5 / 23.0 (29.1%) |
| DeepAug+AugMix | 39.0 / 9.2 / 4.3 (11.1%) | 56.3 / 17.6 / 9.1 (16.2%) | 75.4 / 36.5 / 24.9 (33.0%) | 79.8 / 40.6 / 29.5 (37.0%) |
| SIN | 36.1 / 7.9 / 3.7 (10.2%) | 51.8 / 14.9 / 7.4 (14.2%) | 69.9 / 31.0 / 22.4 (32.0%) | 71.3 / 35.0 / 30.2 (42.3%) |
| SIN+IN | 37.5 / 8.2 / 3.8 (10.2%) | 54.6 / 15.5 / 8.4 (15.5%) | 74.3 / 33.0 / 23.0 (30.9%) | 78.1 / 35.4 / 27.0 (34.5%) |
| MoCo v2 | 39.5 / 9.1 / 4.4 (11.1%) | 57.6 / 16.9 / 10.9 (18.9%) | 73.9 / 29.3 / 21.1 (28.6%) | 77.5 / 28.0 / 20.6 (26.5%) |
| DINO | 39.0 / 8.6 / 4.1 (10.4%) | 55.2 / 15.0 / 8.6 (15.6%) | 73.7 / 26.6 / 17.7 (24.0%) | 80.7 / 28.9 / 19.9 (24.6%) |
| CLIP (avg-pool) | 42.6 / 8.8 / 4.9 (11.5%) | 59.7 / 16.7 / 9.9 (16.7%) | 77.2 / 33.3 / 23.9 (30.9%) | 83.1 / 40.6 / 32.1 (38.7%) |

## 6. CLIP zero-shot (no classifier trained)

| classifier | real | clipart | sketch | sketch ÷ real |
|---|---|---|---|---|
| CLIP zero-shot (photo prompt) | 76.5 | 50.8 | 46.8 | 61.2% |
| CLIP zero-shot (80 prompts) | 78.4 | 54.3 | 49.9 | 63.6% |
| CLIP zero-shot (domain prompt) | 76.8 | 55.2 | 49.9 | 65.0% |

## 7. Accuracy on the line: effective robustness

Baseline line fitted in logit space on the plain ResNet family's photo-trained probes. Effective robustness = observed sketch top-1 minus the line's prediction at the model's photo accuracy (points).

| model | probe | photo top-1 | sketch top-1 | predicted by line | effective robustness |
|---|---|---|---|---|---|
| CLIP zero-shot (domain prompt) | zero-shot | 76.8 | 49.9 | 21.9 | +28.0 |
| CLIP zero-shot (80 prompts) | zero-shot | 78.4 | 49.9 | 23.4 | +26.5 |
| CLIP zero-shot (photo prompt) | zero-shot | 76.5 | 46.8 | 21.6 | +25.2 |
| SIN | photo-trained | 71.3 | 30.2 | 17.5 | +12.7 |
| CLIP (attn-pool) | photo-trained | 84.4 | 40.9 | 31.1 | +9.8 |
| DeepAug+AugMix | photo-trained | 79.8 | 29.6 | 24.9 | +4.6 |
| SIN+IN | photo-trained | 78.2 | 27.0 | 23.2 | +3.8 |
| CLIP (avg-pool) | photo-trained | 83.1 | 32.2 | 29.1 | +3.0 |
| RN34 | photo-trained | 76.8 | 22.9 | 21.9 | +1.0 |
| RN101 | photo-trained | 79.7 | 25.4 | 24.8 | +0.6 |
| RN152 | photo-trained | 80.2 | 25.4 | 25.4 | -0.1 |
| RN18 | photo-trained | 75.0 | 19.8 | 20.3 | -0.4 |
| Supervised RN50 | photo-trained | 79.0 | 23.0 | 24.0 | -1.1 |
| MoCo v2 | photo-trained | 77.5 | 20.6 | 22.6 | -2.0 |
| DINO | photo-trained | 80.7 | 19.8 | 26.0 | -6.2 |

Classes that transfer worst / best relative to the per-class line (mean logit residual over the 8 models):

- worst: dresser (93→0), nail (81→0), lightning (84→0), star (55→0), peas (77→0), apple (99→6), pizza (87→3), bandage (73→1), ceiling_fan (75→4), waterslide (80→2), sun (77→6), cow (88→8), campfire (87→13), stitches (30→2), eraser (59→2)
- best: harp (88→89), brain (70→83), pineapple (82→86), feather (79→82), bicycle (90→87), eye (69→72), nose (49→56), postcard (64→61), hexagon (63→60), flamingo (87→72), mosquito (88→76), zebra (94→81), bridge (69→59), owl (89→74), mermaid (79→64)

## 8a. Linear CKA between models on photos (10,000 test images)

| | Supervised RN50 | DeepAug+AugMix | SIN | SIN+IN | MoCo v2 | DINO | CLIP (avg-pool) | CLIP (attn-pool) |
|---|---|---|---|---|---|---|---|---|
| Supervised RN50 | 1.00 | 0.82 | 0.64 | 0.82 | 0.52 | 0.61 | 0.62 | 0.53 |
| DeepAug+AugMix | 0.82 | 1.00 | 0.70 | 0.82 | 0.55 | 0.62 | 0.66 | 0.56 |
| SIN | 0.64 | 0.70 | 1.00 | 0.69 | 0.46 | 0.52 | 0.54 | 0.45 |
| SIN+IN | 0.82 | 0.82 | 0.69 | 1.00 | 0.51 | 0.56 | 0.60 | 0.53 |
| MoCo v2 | 0.52 | 0.55 | 0.46 | 0.51 | 1.00 | 0.61 | 0.58 | 0.47 |
| DINO | 0.61 | 0.62 | 0.52 | 0.56 | 0.61 | 1.00 | 0.63 | 0.45 |
| CLIP (avg-pool) | 0.62 | 0.66 | 0.54 | 0.60 | 0.58 | 0.63 | 1.00 | 0.75 |
| CLIP (attn-pool) | 0.53 | 0.56 | 0.45 | 0.53 | 0.47 | 0.45 | 0.75 | 1.00 |

## 8b. Linear CKA between models on sketches (10,000 test images)

| | Supervised RN50 | DeepAug+AugMix | SIN | SIN+IN | MoCo v2 | DINO | CLIP (avg-pool) | CLIP (attn-pool) |
|---|---|---|---|---|---|---|---|---|
| Supervised RN50 | 1.00 | 0.72 | 0.44 | 0.71 | 0.60 | 0.61 | 0.44 | 0.36 |
| DeepAug+AugMix | 0.72 | 1.00 | 0.54 | 0.72 | 0.62 | 0.57 | 0.47 | 0.41 |
| SIN | 0.44 | 0.54 | 1.00 | 0.57 | 0.39 | 0.37 | 0.38 | 0.32 |
| SIN+IN | 0.71 | 0.72 | 0.57 | 1.00 | 0.55 | 0.54 | 0.44 | 0.39 |
| MoCo v2 | 0.60 | 0.62 | 0.39 | 0.55 | 1.00 | 0.75 | 0.56 | 0.42 |
| DINO | 0.61 | 0.57 | 0.37 | 0.54 | 0.75 | 1.00 | 0.56 | 0.41 |
| CLIP (avg-pool) | 0.44 | 0.47 | 0.38 | 0.44 | 0.56 | 0.56 | 1.00 | 0.71 |
| CLIP (attn-pool) | 0.36 | 0.41 | 0.32 | 0.39 | 0.42 | 0.41 | 0.71 | 1.00 |

## 9. Photo-sketch alignment of class means (probe coordinates: standardised with real_train statistics)

cos(same) = mean over classes of cosine(mean sketch feature of class c, mean photo feature of class c); cos(other) = mean cosine to the other 344 photo class means; NCM = fraction of classes whose sketch mean is closest to its own photo mean.

| model | sketch cos(same) | sketch cos(other) | margin | sketch NCM acc | clipart cos(same) | clipart margin | clipart NCM acc |
|---|---|---|---|---|---|---|---|
| Supervised RN50 | 0.418 | 0.017 | 0.401 | 33.0 | 0.484 | 0.469 | 47.8 |
| DeepAug+AugMix | 0.495 | 0.017 | 0.478 | 45.2 | 0.543 | 0.530 | 55.9 |
| SIN | 0.611 | 0.008 | 0.603 | 73.9 | 0.592 | 0.584 | 66.1 |
| SIN+IN | 0.504 | 0.012 | 0.492 | 49.0 | 0.521 | 0.508 | 54.2 |
| MoCo v2 | 0.362 | 0.065 | 0.297 | 13.0 | 0.381 | 0.310 | 18.8 |
| DINO | 0.274 | 0.026 | 0.249 | 12.5 | 0.318 | 0.292 | 17.1 |
| CLIP (avg-pool) | 0.391 | 0.025 | 0.366 | 27.8 | 0.439 | 0.412 | 28.7 |
| CLIP (attn-pool) | 0.507 | 0.016 | 0.491 | 65.5 | 0.548 | 0.532 | 68.1 |
| RN18 | 0.416 | 0.020 | 0.396 | 28.4 | 0.481 | 0.464 | 47.0 |
| RN34 | 0.435 | 0.013 | 0.421 | 37.4 | 0.501 | 0.486 | 49.9 |
| Supervised RN50 | 0.418 | 0.017 | 0.401 | 33.0 | 0.484 | 0.469 | 47.8 |
| RN101 | 0.435 | 0.015 | 0.420 | 35.9 | 0.505 | 0.492 | 51.0 |
| RN152 | 0.449 | 0.015 | 0.435 | 39.7 | 0.522 | 0.509 | 53.9 |

## 10. Domain classifier: balanced accuracy (%) of a logistic-regression probe predicting the domain from the features


photo vs sketch, trained on n images per domain:

| model | n=10 | n=50 | n=200 | n=1000 | n=5000 |
|---|---|---|---|---|---|
| Supervised RN50 | 66.5 ± 4.6 | 72.3 ± 1.4 | 72.6 ± 0.6 | 79.0 ± 0.5 | 90.0 ± 0.2 |
| DeepAug+AugMix | 66.7 ± 4.1 | 71.1 ± 0.5 | 72.2 ± 1.0 | 78.6 ± 0.8 | 89.1 ± 0.5 |
| SIN | 63.5 ± 4.4 | 68.0 ± 1.4 | 68.9 ± 0.2 | 74.7 ± 0.3 | 85.8 ± 0.4 |
| SIN+IN | 67.8 ± 3.0 | 71.3 ± 1.4 | 71.9 ± 0.3 | 77.4 ± 0.4 | 88.7 ± 0.1 |
| MoCo v2 | 71.1 ± 2.5 | 72.3 ± 0.8 | 75.2 ± 1.3 | 78.8 ± 0.3 | 89.5 ± 0.2 |
| DINO | 69.3 ± 4.2 | 73.5 ± 1.3 | 75.1 ± 0.8 | 76.8 ± 0.3 | 88.4 ± 0.6 |
| CLIP (avg-pool) | 73.7 ± 0.7 | 74.5 ± 0.4 | 76.0 ± 0.9 | 78.5 ± 0.5 | 90.5 ± 0.1 |
| CLIP (attn-pool) | 72.5 ± 0.8 | 72.5 ± 0.5 | 74.6 ± 0.3 | 81.6 ± 0.5 | 94.2 ± 0.1 |
| RN18 | 68.2 ± 1.1 | 71.1 ± 0.1 | 72.9 ± 1.4 | 82.5 ± 0.5 | 89.4 ± 0.2 |
| RN34 | 68.4 ± 1.7 | 70.3 ± 0.7 | 71.2 ± 0.7 | 81.7 ± 0.3 | 89.6 ± 0.2 |
| Supervised RN50 | 66.5 ± 4.6 | 72.3 ± 1.4 | 72.6 ± 0.6 | 79.0 ± 0.5 | 90.0 ± 0.2 |
| RN101 | 67.9 ± 4.9 | 70.7 ± 1.9 | 71.6 ± 1.3 | 77.9 ± 0.9 | 88.5 ± 0.4 |
| RN152 | 68.3 ± 0.6 | 70.9 ± 2.1 | 72.0 ± 0.8 | 78.1 ± 0.7 | 88.7 ± 0.3 |

photo vs clipart, trained on n images per domain:

| model | n=10 | n=50 | n=200 | n=1000 | n=5000 |
|---|---|---|---|---|---|
| Supervised RN50 | 69.0 ± 0.2 | 68.8 ± 1.0 | 70.4 ± 1.6 | 76.7 ± 0.5 | 85.7 ± 0.5 |
| DeepAug+AugMix | 68.9 ± 1.1 | 67.8 ± 1.3 | 69.7 ± 1.3 | 75.6 ± 0.5 | 84.5 ± 0.5 |
| SIN | 63.0 ± 0.7 | 63.6 ± 2.5 | 66.7 ± 1.9 | 73.0 ± 1.2 | 81.7 ± 0.3 |
| SIN+IN | 67.8 ± 1.1 | 68.9 ± 1.8 | 70.1 ± 1.5 | 75.5 ± 0.3 | 84.6 ± 0.1 |
| MoCo v2 | 70.4 ± 1.1 | 69.8 ± 3.4 | 74.0 ± 0.9 | 77.0 ± 0.2 | 87.2 ± 0.6 |
| DINO | 71.5 ± 2.3 | 71.8 ± 2.1 | 74.2 ± 1.1 | 76.0 ± 0.7 | 85.7 ± 0.3 |
| CLIP (avg-pool) | 74.1 ± 1.0 | 73.8 ± 0.8 | 75.5 ± 1.5 | 77.5 ± 0.5 | 87.5 ± 0.7 |
| CLIP (attn-pool) | 72.2 ± 0.6 | 71.3 ± 0.4 | 72.8 ± 1.7 | 79.5 ± 0.4 | 91.5 ± 0.2 |
| RN18 | 68.4 ± 2.1 | 69.1 ± 2.8 | 71.1 ± 1.1 | 81.2 ± 0.3 | 87.2 ± 0.2 |
| RN34 | 67.9 ± 2.1 | 68.7 ± 2.5 | 70.7 ± 1.3 | 80.2 ± 0.9 | 87.3 ± 0.1 |
| Supervised RN50 | 69.0 ± 0.2 | 68.8 ± 1.0 | 70.4 ± 1.6 | 76.7 ± 0.5 | 85.7 ± 0.5 |
| RN101 | 64.9 ± 3.2 | 68.7 ± 1.8 | 70.7 ± 1.2 | 76.2 ± 0.3 | 86.2 ± 0.5 |
| RN152 | 66.9 ± 0.7 | 69.5 ± 1.4 | 71.2 ± 0.9 | 76.3 ± 0.5 | 86.1 ± 0.2 |

## 11. Few-shot sketches: sketch top-1 (%) of a probe trained on all photos + k sketches per class (mean ± std over 3 draws)

| model | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 | k=50 | k=all | sketch-only probe |
|---|---|---|---|---|---|---|---|---|---|
| Supervised RN50 | 23.0 ± 0.0 | 24.0 ± 0.1 | 25.0 ± 0.1 | 27.2 ± 0.1 | 29.8 ± 0.2 | 33.3 ± 0.1 | 38.7 ± 0.1 | 46.3 ± 0.0 | 50.7 |
| DeepAug+AugMix | 29.6 ± 0.0 | 31.3 ± 0.0 | 32.7 ± 0.1 | 35.8 ± 0.3 | 39.1 ± 0.1 | 43.0 ± 0.1 | 48.3 ± 0.0 | 54.9 ± 0.0 | 58.4 |
| SIN | 30.2 ± 0.0 | 30.6 ± 0.1 | 31.1 ± 0.0 | 32.3 ± 0.1 | 34.1 ± 0.2 | 36.7 ± 0.0 | 41.0 ± 0.1 | 47.9 ± 0.0 | 51.4 |
| SIN+IN | 27.0 ± 0.0 | 28.1 ± 0.1 | 29.2 ± 0.2 | 31.6 ± 0.1 | 34.2 ± 0.0 | 38.0 ± 0.1 | 43.2 ± 0.2 | 50.4 ± 0.0 | 53.8 |
| MoCo v2 | 20.6 ± 0.0 | 22.2 ± 0.1 | 23.5 ± 0.1 | 26.6 ± 0.1 | 30.2 ± 0.1 | 34.5 ± 0.1 | 40.6 ± 0.1 | 49.5 ± 0.1 | 52.2 |
| DINO | 19.8 ± 0.0 | 21.7 ± 0.0 | 23.3 ± 0.1 | 26.9 ± 0.2 | 31.0 ± 0.2 | 35.5 ± 0.1 | 42.2 ± 0.1 | 50.5 ± 0.0 | 54.1 |
| CLIP (avg-pool) | 32.2 ± 0.0 | 35.2 ± 0.2 | 37.4 ± 0.1 | 41.0 ± 0.1 | 44.5 ± 0.3 | 48.4 ± 0.2 | 53.7 ± 0.1 | 60.9 ± 0.0 | 63.2 |
| CLIP (attn-pool) | 40.9 ± 0.0 | 42.7 ± 0.1 | 43.9 ± 0.1 | 46.7 ± 0.1 | 49.3 ± 0.1 | 52.0 ± 0.1 | 56.4 ± 0.1 | 62.0 ± 0.0 | 64.0 |
