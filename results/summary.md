# Results summary

Configuration: `none|otsu|none|cc4`  
Images: 2047  |  particles measured: 499,230  |  ground-truth particles (visible >= 10 px): 1,074,882

## Method comparison (top 10, from `compare`)

| config | px_iou | px_precision | px_recall | obj_recall | circularity | runtime_ms |
|---|---|---|---|---|---|---|
| none|otsu|none|cc4 | 0.901 | 0.969 | 0.928 | 0.382 | 0.958 | 121.631 |
| none|otsu|none|cc8 | 0.901 | 0.969 | 0.928 | 0.371 | 0.957 | 17.090 |
| none|otsu|open_close|cc4 | 0.901 | 0.966 | 0.930 | 0.316 | 0.948 | 17.828 |
| none|otsu|open_close|cc8 | 0.901 | 0.966 | 0.930 | 0.311 | 0.947 | 18.812 |
| none|otsu|open|cc4 | 0.900 | 0.970 | 0.926 | 0.382 | 0.956 | 17.316 |
| none|otsu|open|cc8 | 0.900 | 0.970 | 0.926 | 0.372 | 0.956 | 17.836 |
| median|otsu|none|cc4 | 0.893 | 0.968 | 0.920 | 0.296 | 0.944 | 17.235 |
| median|otsu|none|cc8 | 0.893 | 0.968 | 0.920 | 0.294 | 0.944 | 17.062 |
| median|otsu|open|cc4 | 0.892 | 0.969 | 0.919 | 0.297 | 0.940 | 16.861 |
| median|otsu|open|cc8 | 0.892 | 0.969 | 0.919 | 0.296 | 0.940 | 16.962 |

## Overall metrics (per-image mean ± std)

| metric | mean | std | min | max |
|---|---|---|---|---|
| px_precision | 0.968 | 0.007 | 0.943 | 0.981 |
| px_recall | 0.927 | 0.019 | 0.889 | 0.957 |
| px_iou | 0.900 | 0.024 | 0.853 | 0.938 |
| px_accuracy | 0.965 | 0.002 | 0.951 | 0.970 |
| obj_precision | 0.829 | 0.036 | 0.705 | 0.923 |
| obj_recall | 0.385 | 0.101 | 0.193 | 0.614 |
| obj_recall_visible50 | 0.421 | 0.098 | 0.220 | 0.640 |
| count_error_pct | -53.939 | 10.744 | -74.206 | -31.171 |
| matched_mean_iou | 0.761 | 0.011 | 0.729 | 0.789 |
| diameter_mae_px | 1.343 | 0.255 | 0.803 | 2.328 |
| diameter_mape_pct | 9.059 | 0.671 | 6.991 | 11.849 |

## By size-distribution class

| class | px_iou | px_precision | px_recall | obj_recall_visible50 | n_pred | n_gt | diameter_mape_pct |
|---|---|---|---|---|---|---|---|
| a-lognormal-loc0.1-shape0.5 | 0.895 | 0.967 | 0.923 | 0.488 | 279.427 | 531.529 | 9.041 |
| b-lognormal-loc0.1-shape0.6 | 0.908 | 0.970 | 0.934 | 0.450 | 244.633 | 510.590 | 9.035 |
| c-normal-loc0.1-shape0.025 | 0.859 | 0.957 | 0.894 | 0.557 | 343.953 | 557.477 | 8.486 |
| d-lognormal-loc0.1-shape0.25 | 0.864 | 0.958 | 0.898 | 0.538 | 334.395 | 558.707 | 8.606 |
| e-lognormal-loc0.12-shape0.5 | 0.913 | 0.972 | 0.938 | 0.359 | 208.105 | 525.785 | 9.374 |
| f-lognormal-loc0.12-shape0.6 | 0.925 | 0.975 | 0.947 | 0.319 | 172.168 | 500.203 | 9.463 |
| g-weibull_fit-loc0.12-shape0.5 | 0.913 | 0.972 | 0.937 | 0.348 | 202.199 | 520.988 | 9.237 |
| h-weibull_fit-loc0.12-shape0.6 | 0.923 | 0.975 | 0.946 | 0.307 | 166.328 | 495.555 | 9.227 |

## Particle size distribution: measured vs ground truth

| class | measured_median_px | true_visible_median_px | measured_mean_px | true_visible_mean_px | ks_statistic |
|---|---|---|---|---|---|
| a-lognormal-loc0.1-shape0.5 | 12.153 | 10.998 | 15.443 | 12.432 | 0.128 |
| b-lognormal-loc0.1-shape0.6 | 11.888 | 11.113 | 16.672 | 13.179 | 0.105 |
| c-normal-loc0.1-shape0.025 | 12.153 | 10.998 | 13.103 | 11.019 | 0.192 |
| d-lognormal-loc0.1-shape0.25 | 12.361 | 11.056 | 13.639 | 11.300 | 0.196 |
| e-lognormal-loc0.12-shape0.5 | 14.494 | 12.616 | 19.710 | 14.249 | 0.160 |
| f-lognormal-loc0.12-shape0.6 | 13.727 | 12.666 | 21.108 | 15.071 | 0.128 |
| g-weibull_fit-loc0.12-shape0.5 | 15.264 | 13.159 | 20.152 | 14.448 | 0.181 |
| h-weibull_fit-loc0.12-shape0.6 | 14.755 | 13.634 | 21.946 | 15.437 | 0.152 |

Both columns compare 2D visible equivalent diameters (px). Measured sizes run larger than the truth because touching particles merge into one connected component and small, mostly hidden particles are missed.

## Particle features (mean per class)

Area A (px²) = pixel count · Perimeter P = 2πR (px), R = mean centre-to-edge distance · Diameter d = √(4A/π) (px) · Circularity C = 4πA/P²

| class | area | perimeter | equiv_diameter | circularity |
|---|---|---|---|---|
| a-lognormal-loc0.1-shape0.5 | 279.380 | 49.357 | 15.443 | 0.961 |
| b-lognormal-loc0.1-shape0.6 | 379.375 | 53.368 | 16.672 | 0.958 |
| c-normal-loc0.1-shape0.025 | 156.186 | 41.760 | 13.103 | 0.967 |
| d-lognormal-loc0.1-shape0.25 | 170.533 | 43.473 | 13.639 | 0.967 |
| e-lognormal-loc0.12-shape0.5 | 500.380 | 63.079 | 19.710 | 0.958 |
| f-lognormal-loc0.12-shape0.6 | 706.920 | 67.682 | 21.108 | 0.955 |
| g-weibull_fit-loc0.12-shape0.5 | 513.865 | 64.452 | 20.152 | 0.956 |
| h-weibull_fit-loc0.12-shape0.6 | 721.669 | 70.370 | 21.946 | 0.952 |
| all | 374.897 | 53.951 | 16.874 | 0.961 |

## Figures

![architecture](figures/architecture.png)
![effect_of_connectivity](figures/comparison/effect_of_connectivity.png)
![effect_of_filter](figures/comparison/effect_of_filter.png)
![effect_of_morphology](figures/comparison/effect_of_morphology.png)
![effect_of_threshold](figures/comparison/effect_of_threshold.png)
![measured_vs_true_diameter](figures/measured_vs_true_diameter.png)
![metrics_by_class](figures/metrics_by_class.png)
![shape_features](figures/shape_features.png)
![size_distributions](figures/size_distributions.png)