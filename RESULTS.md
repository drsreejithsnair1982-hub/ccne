# CC-NE results summary (2026-12-11)

## Mean MCC per dataset (10x5 CV), columns ordered by Friedman average rank
|                  |   biopsy |   birthwt |   haberman |   ilpd |   kyphosis |   parkinsons |   pima |   wdbc |
|:-----------------|---------:|----------:|-----------:|-------:|-----------:|-------------:|-------:|-------:|
| MLP-SMOTE-tuned  |    0.935 |     0.2   |      0.28  |  0.342 |      0.465 |        0.328 |  0.496 |  0.951 |
| LR-bal           |    0.929 |     0.227 |      0.305 |  0.358 |      0.348 |        0.247 |  0.51  |  0.947 |
| MLP-SMOTE        |    0.934 |     0.138 |      0.265 |  0.296 |      0.486 |        0.32  |  0.475 |  0.947 |
| SVM-bal          |    0.927 |     0.202 |      0.281 |  0.364 |      0.368 |        0.177 |  0.489 |  0.946 |
| CCNE             |    0.921 |     0.219 |      0.269 |  0.301 |      0.389 |        0.255 |  0.484 |  0.928 |
| NE-noCoevo       |    0.92  |     0.194 |      0.273 |  0.315 |      0.358 |        0.255 |  0.491 |  0.92  |
| CCNE-noFilter    |    0.919 |     0.205 |      0.263 |  0.288 |      0.396 |        0.25  |  0.479 |  0.935 |
| MLP              |    0.931 |     0.12  |      0.196 |  0.212 |      0.394 |        0.321 |  0.472 |  0.948 |
| RF-bal           |    0.933 |     0.142 |      0.191 |  0.289 |      0.448 |        0.188 |  0.502 |  0.916 |
| CCNE-noHoF       |    0.918 |     0.192 |      0.268 |  0.279 |      0.394 |        0.22  |  0.475 |  0.932 |
| CENNT-Castellani |    0.88  |     0.115 |      0.144 |  0.133 |      0.268 |        0.228 |  0.328 |  0.882 |

Average MCC ranks (lower is better):
| model            |   avg_rank |
|:-----------------|-----------:|
| MLP-SMOTE-tuned  |       2.38 |
| LR-bal           |       3.75 |
| MLP-SMOTE        |       5    |
| SVM-bal          |       5.25 |
| CCNE             |       5.62 |
| NE-noCoevo       |       6    |
| CCNE-noFilter    |       6.38 |
| MLP              |       6.5  |
| RF-bal           |       6.62 |
| CCNE-noHoF       |       7.88 |
| CENNT-Castellani |      10.62 |

Friedman chi2 = 33.16, p = 0.0003; Iman-Davenport F = 4.96, p < 0.0001; Nemenyi CD = 5.34 (k = 11, N = 8).

## Post-hoc vs CC-NE (MCC, Holm-adjusted)
| vs               |   rank_diff |       z |      p |   p_wilcoxon_datasets |   ds_wins |   ds_losses |   p_holm |
|:-----------------|------------:|--------:|-------:|----------------------:|----------:|------------:|---------:|
| CENNT-Castellani |       5     |  3.0151 | 0.0026 |                0.0078 |         8 |           0 |   0.0257 |
| MLP-SMOTE-tuned  |      -3.25  | -1.9598 | 0.05   |                0.0547 |         1 |           7 |   0.4501 |
| CCNE-noHoF       |       2.25  |  1.3568 | 0.1748 |                0.1484 |         6 |           2 |   1      |
| LR-bal           |      -1.875 | -1.1307 | 0.2582 |                0.1953 |         2 |           6 |   1      |
| RF-bal           |       1     |  0.603  | 0.5465 |                0.3828 |         5 |           3 |   1      |
| MLP              |       0.875 |  0.5276 | 0.5977 |                0.4609 |         4 |           4 |   1      |
| CCNE-noFilter    |       0.75  |  0.4523 | 0.6511 |                0.3828 |         6 |           2 |   1      |
| MLP-SMOTE        |      -0.625 | -0.3769 | 0.7063 |                0.5469 |         4 |           4 |   1      |
| NE-noCoevo       |       0.375 |  0.2261 | 0.8211 |                0.6406 |         4 |           4 |   1      |
| SVM-bal          |      -0.375 | -0.2261 | 0.8211 |                1      |         3 |           5 |   1      |

## Higher training imbalance (Haberman, ILPD, Pima, WDBC, biopsy; 5x5 CV; mean MCC)
| model            |   natural |   IR5 |   IR10 |
|:-----------------|----------:|------:|-------:|
| CCNE             |     0.579 | 0.569 |  0.527 |
| CCNE-noHoF       |     0.573 | 0.565 |  0.529 |
| CENNT-Castellani |     0.463 | 0.44  |  0.398 |
| LR-bal           |     0.611 | 0.6   |  0.582 |
| MLP-SMOTE-tuned  |     0.605 | 0.584 |  0.547 |
| NE-noCoevo       |     0.578 | 0.564 |  0.53  |
| SVM-bal          |     0.603 | 0.575 |  0.516 |

## Reading
* CC-NE is significantly better than CENNT (Castellani 2026) across datasets (Holm p = 0.026, 8/8 dataset wins).
* CC-NE is not significantly different from any other method; tuned MLP + SMOTE ranks first.
* Competitive coevolution adds no measurable gain over the same neuroevolution without parasites (NE-noCoevo), at natural IR, IR 5 or IR 10.
* The Hall of Fame shows weak evidence of benefit (CC-NE beats the no-HoF ablation on 6/8 datasets; G-mean Wilcoxon p = 0.039 unadjusted).
* Plain accuracy is misleading: the untuned MLP has the highest accuracy on Haberman and ILPD with minority sensitivity of 0.19 and 0.30.
