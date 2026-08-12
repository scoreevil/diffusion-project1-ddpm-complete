# Cosine-s123 NLL/VLB and PCA analysis

> The likelihood metric below is the variational NLL upper bound in bits/dim, not exact NLL. PCA is fitted only on fixed real training features.

## Quantitative summary

| Tag | Epoch | Mean bpd | Std bpd | 2D PCA centroid distance |
|---|---:|---:|---:|---:|
| e050 | 50 | 4.365369 | 0.589480 | 5.6452 |
| e150 | 150 | 3.648423 | 0.635792 | 1.3755 |
| e225 | 225 | 3.617537 | 0.634960 | 1.1597 |

- Lowest mean VLB/bpd: `e225`.
- Closest generated centroid in the displayed 2D PCA: `e225`.
- PC1+PC2 explain `11.47%` of real-feature variance; therefore apparent 2D overlap must not be interpreted as full-distribution equality.

## Paired bpd improvements

| Comparison | Mean bpd improvement | Bootstrap 95% CI | Images improved |
|---|---:|---:|---:|
| e050__to__e150 | 0.716947 | [0.714158, 0.719817] | 100.0% |
| e050__to__e225 | 0.747833 | [0.744882, 0.750761] | 100.0% |
| e150__to__e225 | 0.030886 | [0.030586, 0.031192] | 100.0% |

## Figures

![VLB distributions](figures/vlb_bpd_distribution.png)

![PCA densities](figures/pca_density_comparison.png)

![NLL improvement in PCA](figures/pca_nll_improvement.png)

![Classwise VLB](figures/classwise_vlb_bpd.png)

![Paired checkpoint movement](figures/pca_paired_checkpoint_trajectory.png)

## Interpretation boundary

- Epoch 150→225 combines more optimization with a changed continuation LR schedule.
- PCA is visualization; use full-dimensional FID/Precision/Recall for distribution claims.
- Opposing feature-mean residuals can motivate a mixture screen, but do not prove it will improve FID.
