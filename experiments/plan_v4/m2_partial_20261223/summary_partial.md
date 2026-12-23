# Partial M2 + M1 Summary Snapshot (seed 71 pending)

> Generated at `2026-12-23 23:20:11 +0800` from locked source commit `4f78cf8aa7ec7d1f79247bc600728ae15a89bf2a`.
> Complete `mlp_l1` groups included: **E2 16/20**, **E1 3/5** (`seed 71` still training on desktop; **preliminary numbers only**).

## E2 `primary` — Validation-VT Equal-Weighted (`1:1`, Regime Summary)

| regime | method | folds | macro_MAE | macro_P90RE_pct | macro_P99RE_pct | macro_R2 |
|---|---|---|---|---|---|---|
| extrapolation | lgbm | 2 | 21.3686 | 34.0555 | 99.2386 | 0.8615 |
| extrapolation | mlp_l1 | 2 | 6.9459 | 25.4986 | 64.5393 | 0.9805 |
| extrapolation | ref_copy | 2 | 29.2138 | 59.5544 | 203.1823 | 0.6403 |
| extrapolation | ridge_log_linear | 2 | 19.3154 | 45.2555 | 118.3120 | 0.8289 |
| extrapolation | ridge_log_quad | 2 | 13.6431 | 32.8282 | 107.8260 | 0.9135 |
| extrapolation | ridge_plus_A | 2 | 11.3240 | 27.4482 | 88.1249 | 0.9501 |
| extrapolation | vt_ratio | 2 | 5.8365 | 21.0087 | 126.9476 | 0.9823 |
| interpolation | lgbm | 2 | 19.2349 | 35.6913 | 76.8931 | 0.8621 |
| interpolation | mlp_l1 | 2 | 3.9681 | 17.3023 | 39.7017 | 0.9853 |
| interpolation | ref_copy | 2 | 19.2336 | 35.5804 | 77.5742 | 0.8622 |
| interpolation | ridge_log_linear | 2 | 15.2157 | 39.1010 | 63.2140 | 0.8785 |
| interpolation | ridge_log_quad | 2 | 8.5193 | 23.5699 | 45.3072 | 0.9548 |
| interpolation | ridge_plus_A | 2 | 4.1826 | 11.9923 | 34.8207 | 0.9906 |
| interpolation | vt_ratio | 2 | 3.4725 | 13.5509 | 52.1352 | 0.9937 |

## E2 `primary` — Validation-VT Equal-Weighted (`1:1`, Per Fold)

| regime | fold | method | valvt_count | macro_MAE | macro_P90RE_pct | macro_P99RE_pct | macro_R2 |
|---|---|---|---|---|---|---|---|
| extrapolation | SLVT | lgbm | 2 | 11.1055 | 32.3500 | 139.2259 | 0.9208 |
| extrapolation | SLVT | mlp_l1 | 2 | 4.7338 | 34.0969 | 102.1927 | 0.9827 |
| extrapolation | SLVT | ref_copy | 1 | 30.3048 | 87.0071 | 359.0240 | 0.4191 |
| extrapolation | SLVT | ridge_log_linear | 2 | 13.5649 | 44.8621 | 169.1706 | 0.8185 |
| extrapolation | SLVT | ridge_log_quad | 2 | 8.2065 | 32.9983 | 139.5793 | 0.9387 |
| extrapolation | SLVT | ridge_plus_A | 2 | 6.5272 | 27.3650 | 125.8863 | 0.9636 |
| extrapolation | SLVT | vt_ratio | 1 | 5.1211 | 28.6680 | 219.5609 | 0.9758 |
| extrapolation | SRAM | lgbm | 2 | 31.6318 | 35.7609 | 59.2513 | 0.8021 |
| extrapolation | SRAM | mlp_l1 | 2 | 9.1580 | 16.9003 | 26.8859 | 0.9783 |
| extrapolation | SRAM | ref_copy | 1 | 28.1228 | 32.1017 | 47.3406 | 0.8615 |
| extrapolation | SRAM | ridge_log_linear | 2 | 25.0659 | 45.6489 | 67.4534 | 0.8393 |
| extrapolation | SRAM | ridge_log_quad | 2 | 19.0797 | 32.6580 | 76.0728 | 0.8882 |
| extrapolation | SRAM | ridge_plus_A | 2 | 16.1209 | 27.5313 | 50.3634 | 0.9366 |
| extrapolation | SRAM | vt_ratio | 1 | 6.5519 | 13.3494 | 34.3342 | 0.9887 |
| interpolation | LVT | lgbm | 2 | 19.2363 | 41.9691 | 104.9293 | 0.8305 |
| interpolation | LVT | mlp_l1 | 2 | 3.9974 | 22.6513 | 55.5135 | 0.9789 |
| interpolation | LVT | ref_copy | 1 | 19.2336 | 41.8075 | 106.5134 | 0.8308 |
| interpolation | LVT | ridge_log_linear | 2 | 13.7616 | 39.3354 | 71.4029 | 0.8751 |
| interpolation | LVT | ridge_log_quad | 2 | 7.5751 | 24.3316 | 51.8988 | 0.9578 |
| interpolation | LVT | ridge_plus_A | 2 | 4.3765 | 13.1625 | 38.5306 | 0.9880 |
| interpolation | LVT | vt_ratio | 1 | 3.0984 | 14.3814 | 67.4682 | 0.9936 |
| interpolation | RVT | lgbm | 2 | 19.2335 | 29.4135 | 48.8569 | 0.8937 |
| interpolation | RVT | mlp_l1 | 2 | 3.9389 | 11.9534 | 23.8898 | 0.9917 |
| interpolation | RVT | ref_copy | 1 | 19.2336 | 29.3533 | 48.6349 | 0.8937 |
| interpolation | RVT | ridge_log_linear | 2 | 16.6698 | 38.8666 | 55.0252 | 0.8820 |
| interpolation | RVT | ridge_log_quad | 2 | 9.4636 | 22.8081 | 38.7156 | 0.9518 |
| interpolation | RVT | ridge_plus_A | 2 | 3.9887 | 10.8221 | 31.1109 | 0.9932 |
| interpolation | RVT | vt_ratio | 1 | 3.8466 | 12.7205 | 36.8021 | 0.9938 |

## Full `m1.summarize()` Table (3:2 Seed-Weighted for E2)

Note: E2 `macro_MAE_sd` mixes seed variance and validation-VT variance; do not compare directly to Ridge's SD.

| method | experiment | scope | regime | seeds | folds | macro_MAE | macro_MAE_sd | micro_MAE | macro_P90RE_pct | macro_P99RE_pct | macro_R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lgbm | E1 | all | all | 5 | 1 | 1.2116 | 0.0228 | 0.4656 | 3.6309 | 11.1295 | 0.9987 |
| lgbm | E1 | l0_tables | all | 5 | 1 | 1.1652 | 0.0613 | 1.1533 | 3.4437 | 8.4373 | 0.9983 |
| lgbm | E2 | all | extrapolation | 5 | 2 | 21.0372 | 1.9398 | 22.6065 | 33.7556 | 99.4848 | 0.8678 |
| lgbm | E2 | all | interpolation | 5 | 2 | 19.2283 | 0.0009 | 20.8969 | 35.7934 | 77.6195 | 0.8628 |
| lgbm | E2 | common_ratio_sensitivity | extrapolation | 5 | 2 | 21.1964 | 1.9329 | 22.6487 | 33.6310 | 97.8892 | 0.8669 |
| lgbm | E2 | common_ratio_sensitivity | interpolation | 5 | 2 | 19.4059 | 0.0010 | 20.9399 | 35.6005 | 76.1926 | 0.8615 |
| lgbm | E2 | primary | extrapolation | 5 | 2 | 21.0183 | 1.9189 | 22.6123 | 33.6867 | 98.0619 | 0.8674 |
| lgbm | E2 | primary | interpolation | 5 | 2 | 19.2347 | 0.0009 | 20.9054 | 35.6853 | 76.8961 | 0.8621 |
| lgbm | E3 | all | extrapolation | 5 | 34 | 22.4239 | 0.4786 | 21.4043 | 57.4802 | 97.4159 | 0.7271 |
| lgbm | E3 | all | interpolation | 5 | 42 | 11.2765 | 0.0963 | 12.8670 | 32.0130 | 56.8954 | 0.9026 |
| lgbm | E3 | size_matched | extrapolation | 5 | 34 | 22.4239 | 0.4786 | 21.4043 | 57.4802 | 97.4159 | 0.7271 |
| lgbm | E3 | size_matched | interpolation | 5 | 42 | 11.2765 | 0.0963 | 12.8670 | 32.0130 | 56.8954 | 0.9026 |
| lut_linear | E1 | all | all | 5 | 1 | 1.9758 | 0.0105 | 1.5907 | 7.9434 | 31.3176 | 0.9938 |
| lut_linear | E1 | l0_tables | all | 5 | 1 | 1.8204 | 0.0429 | 1.7206 | 7.2753 | 20.6427 | 0.9937 |
| lut_linear_logaxes | E1 | all | all | 5 | 1 | 10.0147 | 0.0360 | 9.6462 | 26.9277 | 85.2702 | 0.9567 |
| lut_linear_logaxes | E1 | l0_tables | all | 5 | 1 | 9.8459 | 0.1957 | 9.9732 | 27.0875 | 61.9200 | 0.9501 |
| mlp_l1 | E1 | all | all | 3 | 1 | 1.0503 | 0.0253 | 0.3419 | 4.2665 | 12.1901 | 0.9994 |
| mlp_l1 | E1 | l0_tables | all | 3 | 1 | 1.0077 | 0.0124 | 1.0540 | 4.1141 | 9.4946 | 0.9993 |
| mlp_l1 | E2 | all | extrapolation | 4 | 2 | 7.0437 | 0.7698 | 6.2248 | 25.7034 | 65.2765 | 0.9797 |
| mlp_l1 | E2 | all | interpolation | 4 | 2 | 4.0848 | 1.5140 | 2.5876 | 17.5873 | 41.3348 | 0.9844 |
| mlp_l1 | E2 | common_ratio_sensitivity | extrapolation | 4 | 2 | 6.9584 | 0.6945 | 6.2240 | 25.2694 | 63.4939 | 0.9809 |
| mlp_l1 | E2 | common_ratio_sensitivity | interpolation | 4 | 2 | 3.9439 | 1.5115 | 2.5742 | 17.1787 | 38.9735 | 0.9855 |
| mlp_l1 | E2 | primary | extrapolation | 4 | 2 | 6.9459 | 0.7360 | 6.2201 | 25.4986 | 64.5393 | 0.9805 |
| mlp_l1 | E2 | primary | interpolation | 4 | 2 | 3.9681 | 1.4924 | 2.5768 | 17.3023 | 39.7017 | 0.9853 |
| ref_copy | E2 | common_ratio_sensitivity | extrapolation | 1 | 2 | 29.4664 | nan | 31.5463 | 59.3489 | 201.9573 | 0.6389 |
| ref_copy | E2 | common_ratio_sensitivity | interpolation | 1 | 2 | 19.4048 | nan | 20.9408 | 35.4901 | 76.8542 | 0.8616 |
| ref_copy | E2 | primary | extrapolation | 1 | 2 | 29.2138 | nan | 31.4965 | 59.5544 | 203.1823 | 0.6403 |
| ref_copy | E2 | primary | interpolation | 1 | 2 | 19.2336 | nan | 20.9062 | 35.5804 | 77.5742 | 0.8622 |
| ridge_log_linear | E1 | all | all | 5 | 1 | 16.8005 | 0.0360 | 16.4510 | 40.5752 | 76.1628 | 0.8731 |
| ridge_log_linear | E1 | l0_tables | all | 5 | 1 | 16.2777 | 0.1891 | 16.4100 | 38.9358 | 71.5458 | 0.8686 |
| ridge_log_linear | E2 | all | extrapolation | 5 | 2 | 19.6094 | 0.0255 | 19.1927 | 45.4888 | 119.6671 | 0.8250 |
| ridge_log_linear | E2 | all | interpolation | 5 | 2 | 15.4483 | 0.0319 | 15.1286 | 39.2525 | 63.3411 | 0.8750 |
| ridge_log_linear | E2 | common_ratio_sensitivity | extrapolation | 5 | 2 | 19.3751 | 0.0242 | 19.2000 | 45.1134 | 117.4248 | 0.8305 |
| ridge_log_linear | E2 | common_ratio_sensitivity | interpolation | 5 | 2 | 15.3437 | 0.0110 | 15.1413 | 39.1883 | 62.7119 | 0.8788 |
| ridge_log_linear | E2 | primary | extrapolation | 5 | 2 | 19.3107 | 0.0258 | 19.1803 | 45.2442 | 118.2525 | 0.8291 |
| ridge_log_linear | E2 | primary | interpolation | 5 | 2 | 15.2139 | 0.0101 | 15.1214 | 39.0922 | 63.0841 | 0.8786 |
| ridge_log_linear | E3 | all | extrapolation | 5 | 34 | 27.5913 | 0.8511 | 23.0944 | 56.5991 | 88.5315 | 0.5528 |
| ridge_log_linear | E3 | all | interpolation | 5 | 42 | 16.5545 | 0.4050 | 15.5794 | 51.9242 | 99.4315 | 0.8625 |
| ridge_log_linear | E3 | size_matched | extrapolation | 5 | 34 | 27.5913 | 0.8511 | 23.0944 | 56.5991 | 88.5315 | 0.5528 |
| ridge_log_linear | E3 | size_matched | interpolation | 5 | 42 | 16.5545 | 0.4050 | 15.5794 | 51.9242 | 99.4315 | 0.8625 |
| ridge_log_quad | E1 | all | all | 5 | 1 | 9.6561 | 0.0418 | 8.6548 | 25.1006 | 57.9113 | 0.9492 |
| ridge_log_quad | E1 | l0_tables | all | 5 | 1 | 9.1887 | 0.1178 | 9.1014 | 22.5947 | 50.2347 | 0.9489 |
| ridge_log_quad | E2 | all | extrapolation | 5 | 2 | 14.0694 | 0.0081 | 13.1778 | 33.2723 | 109.8053 | 0.9076 |
| ridge_log_quad | E2 | all | interpolation | 5 | 2 | 8.8304 | 0.1586 | 7.8237 | 23.9518 | 45.6370 | 0.9506 |
| ridge_log_quad | E2 | common_ratio_sensitivity | extrapolation | 5 | 2 | 13.5296 | 0.0081 | 13.1605 | 32.5954 | 107.3598 | 0.9167 |
| ridge_log_quad | E2 | common_ratio_sensitivity | interpolation | 5 | 2 | 8.4065 | 0.1436 | 7.8078 | 23.4152 | 44.9647 | 0.9577 |
| ridge_log_quad | E2 | primary | extrapolation | 5 | 2 | 13.6442 | 0.0057 | 13.1544 | 32.8157 | 108.0104 | 0.9134 |
| ridge_log_quad | E2 | primary | interpolation | 5 | 2 | 8.4929 | 0.1448 | 7.8047 | 23.5218 | 45.2613 | 0.9553 |
| ridge_log_quad | E3 | all | extrapolation | 5 | 34 | 29.5451 | 1.0747 | 24.3615 | 58.1961 | 102.8121 | 0.5485 |
| ridge_log_quad | E3 | all | interpolation | 5 | 42 | 14.0646 | 0.5594 | 14.8107 | 42.2538 | 84.7512 | 0.8306 |
| ridge_log_quad | E3 | size_matched | extrapolation | 5 | 34 | 29.5451 | 1.0747 | 24.3615 | 58.1961 | 102.8121 | 0.5485 |
| ridge_log_quad | E3 | size_matched | interpolation | 5 | 42 | 14.0646 | 0.5594 | 14.8107 | 42.2538 | 84.7512 | 0.8306 |
| ridge_plus_A | E2 | common_ratio_sensitivity | extrapolation | 5 | 2 | 11.3623 | 0.2267 | 11.3138 | 27.3570 | 86.9097 | 0.9504 |
| ridge_plus_A | E2 | common_ratio_sensitivity | interpolation | 5 | 2 | 4.2156 | 0.0005 | 4.1107 | 11.9572 | 34.3393 | 0.9905 |
| ridge_plus_A | E2 | matched_all | extrapolation | 5 | 2 | 11.3704 | 0.2430 | 11.3048 | 27.6361 | 88.6112 | 0.9501 |
| ridge_plus_A | E2 | matched_all | interpolation | 5 | 2 | 4.1958 | 0.0033 | 4.1069 | 12.0126 | 34.9467 | 0.9906 |
| ridge_plus_A | E2 | primary | extrapolation | 5 | 2 | 11.2816 | 0.2321 | 11.3001 | 27.4291 | 87.3070 | 0.9503 |
| ridge_plus_A | E2 | primary | interpolation | 5 | 2 | 4.1834 | 0.0045 | 4.1065 | 11.9833 | 34.7385 | 0.9906 |
| size_ratio | E3 | all | extrapolation | 1 | 34 | 25.4635 | nan | 23.1550 | 59.6814 | 106.4068 | 0.6558 |
| size_ratio | E3 | all | interpolation | 1 | 42 | 12.8108 | nan | 12.0673 | 29.6072 | 44.1371 | 0.8408 |
| size_ratio | E3 | size_matched | extrapolation | 1 | 34 | 25.4635 | nan | 23.1550 | 59.6814 | 106.4068 | 0.6558 |
| size_ratio | E3 | size_matched | interpolation | 1 | 42 | 12.8108 | nan | 12.0673 | 29.6072 | 44.1371 | 0.8408 |
| vt_ratio | E2 | common_ratio_sensitivity | extrapolation | 1 | 2 | 5.8941 | nan | 6.1892 | 20.9257 | 126.1528 | 0.9821 |
| vt_ratio | E2 | common_ratio_sensitivity | interpolation | 1 | 2 | 3.4977 | nan | 3.2713 | 13.4839 | 51.5171 | 0.9937 |
| vt_ratio | E2 | primary | extrapolation | 1 | 2 | 5.8365 | nan | 6.1809 | 21.0087 | 126.9476 | 0.9823 |
| vt_ratio | E2 | primary | interpolation | 1 | 2 | 3.4725 | nan | 3.2690 | 13.5509 | 52.1352 | 0.9937 |
| vt_ratio_sens_single_inv | E2 | common_ratio_sensitivity | extrapolation | 1 | 2 | 5.6607 | nan | 6.2667 | 23.4724 | 133.5820 | 0.9820 |
| vt_ratio_sens_single_inv | E2 | common_ratio_sensitivity | interpolation | 1 | 2 | 3.8443 | nan | 4.2250 | 15.5523 | 54.3134 | 0.9926 |
| vt_ratio_sens_two_per_family | E2 | common_ratio_sensitivity | extrapolation | 1 | 2 | 5.2544 | nan | 5.2644 | 21.3867 | 128.7835 | 0.9850 |
| vt_ratio_sens_two_per_family | E2 | common_ratio_sensitivity | interpolation | 1 | 2 | 3.2151 | nan | 2.9792 | 13.4273 | 51.7231 | 0.9946 |
| vt_ratio_sens_x1_drive | E2 | common_ratio_sensitivity | extrapolation | 1 | 2 | 6.1941 | nan | 6.4733 | 20.4002 | 122.7809 | 0.9805 |
| vt_ratio_sens_x1_drive | E2 | common_ratio_sensitivity | interpolation | 1 | 2 | 3.7345 | nan | 3.4870 | 13.3291 | 50.3200 | 0.9930 |

