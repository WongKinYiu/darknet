# Cross-version inference: verification results

For every model: a layer-by-layer comparison of darknet (FP32 build, generic attention) with the official PyTorch / Paddle code on the same input (rel error = max error / max(1, max absolute reference value)), and the COCO val2017 AP of the official repository's evaluation vs darknet `detector valid` (FP16 build, automatically selected attention backend), both scored with pycocotools. Evaluation protocols: [`XVER_GUIDE.md`](XVER_GUIDE.md).

TensorRT export results: [`XVER_TRT_RESULTS.md`](XVER_TRT_RESULTS.md); batch 1 / 8 speed and per-stage times: [`XVER_SPEED.md`](XVER_SPEED.md).

216 models in total; 216 pass the forward check and have both APs measured.

## Per family

| Family | Models | Forward pass + AP | AP difference (darknet − official) range | Mean |
|---|---|---|---|---|
| YOLOv8 | 5 | 5 | -0.007 … +0.006 | +0.000 |
| YOLOv3 (ultralytics u) | 3 | 3 | -0.013 … +0.004 | -0.003 |
| YOLOv5 (ultralytics u) | 5 | 5 | -0.003 … +0.002 | -0.000 |
| YOLOv5 P6 (ultralytics u) | 5 | 5 | -0.007 … +0.007 | +0.000 |
| YOLOv9 (ultralytics) | 5 | 5 | -0.009 … +0.006 | -0.002 |
| YOLO11 | 5 | 5 | -0.009 … +0.011 | -0.000 |
| YOLO12 (ultralytics) | 5 | 5 | -0.011 … +0.008 | -0.000 |
| YOLO26 | 5 | 5 | -0.013 … +0.012 | +0.001 |
| YOLO26 e2e | 5 | 5 | -0.012 … +0.012 | +0.001 |
| YOLOv10 (ultralytics) | 6 | 6 | -0.011 … +0.017 | +0.003 |
| YOLOv10 e2e (ultralytics) | 6 | 6 | -0.012 … +0.017 | +0.000 |
| YOLOv5 v7.0 | 5 | 5 | -0.022 … +0.045 | +0.018 |
| YOLOv5 v7.0 P6 | 5 | 5 | -0.002 … +0.030 | +0.014 |
| YOLOv3 (ultralytics/yolov3) | 3 | 3 | +0.026 … +0.064 | +0.049 |
| YOLOv9 (official) | 5 | 5 | -0.007 … +0.001 | -0.002 |
| GELAN (official) | 4 | 4 | -0.002 … +0.011 | +0.004 |
| ScaledYOLOv4 (yolov4-large) | 5 | 5 | +0.000 … +0.036 | +0.017 |
| YOLOv3 / YOLOv4 (darknet) | 12 | 12 | -0.006 … +0.006 | +0.000 |
| YOLOv6 (meituan 0.4.0) | 12 | 12 | -0.008 … +0.009 | +0.001 |
| YOLOv10 (THU-MIG) | 6 | 6 | -0.013 … +0.015 | -0.002 |
| YOLOv12 turbo (sunsmarterjie) | 5 | 5 | -0.003 … +0.004 | +0.001 |
| YOLOv12 v1.0 (sunsmarterjie) | 5 | 5 | -0.007 … +0.007 | +0.000 |
| YOLOv13 (iMoonLab) | 4 | 4 | -0.003 … +0.007 | +0.001 |
| YOLO-Master (Tencent) | 7 | 7 | -0.007 … +0.002 | -0.001 |
| RT-DETRv2 (lyuwenyu) | 18 | 18 | -0.005 … +0.046 | +0.010 |
| RT-DETR v1 (lyuwenyu, from Paddle) | 8 | 8 | -0.016 … +0.029 | +0.011 |
| D-FINE (Peterande) | 5 | 5 | -0.040 … +0.010 | -0.011 |
| D-FINE Objects365 -> COCO (Peterande) | 4 | 4 | -0.016 … +0.014 | -0.002 |
| DEIM D-FINE (ShihuaHuang95) | 6 | 6 | -0.013 … +0.010 | +0.002 |
| DEIM RT-DETRv2 (ShihuaHuang95) | 5 | 5 | -0.003 … +0.011 | +0.004 |
| RT-DETRv4 (RT-DETRs) | 4 | 4 | +0.001 … +0.013 | +0.007 |
| RT-DETR (ultralytics, HGNet) | 2 | 2 | -0.003 … +0.000 | -0.002 |
| RT-DETRv3 (PaddleDetection) | 3 | 3 | +0.007 … +0.012 | +0.009 |
| DEIMv2 HGNetv2 (Intellindust) | 4 | 4 | -0.015 … +0.024 | +0.003 |
| DEIMv2 DINOv3 (Intellindust) | 4 | 4 | +0.003 … +0.021 | +0.010 |
| RF-DETR (Roboflow) | 5 | 5 | -0.009 … +0.028 | +0.007 |
| EdgeCrafter ECDet | 4 | 4 | -0.009 … +0.008 | +0.000 |
| EdgeCrafter ECDet Objects365 -> COCO | 4 | 4 | -0.014 … -0.001 | -0.008 |
| YOLOv7 (WongKinYiu) | 7 | 7 | +0.001 … +0.065 | +0.034 |

## All models

| Family | Model | Size | Forward | Forward error | Official AP | darknet AP | Difference |
|---|---|---|---|---|---|---|---|
| YOLOv8 | yolov8n | 640 | pass | 2.26e-06 | 37.388 | 37.390 | +0.002 |
| YOLOv8 | yolov8s | 640 | pass | 3.20e-06 | 45.005 | 44.998 | -0.007 |
| YOLOv8 | yolov8m | 640 | pass | 3.58e-06 | 50.361 | 50.362 | +0.001 |
| YOLOv8 | yolov8l | 640 | pass | 1.06e-05 | 52.993 | 52.999 | +0.006 |
| YOLOv8 | yolov8x | 640 | pass | 3.95e-06 | 54.044 | 54.042 | -0.002 |
| YOLOv3 (ultralytics u) | yolov3u | 640 | pass | 3.02e-05 | 51.737 | 51.736 | -0.001 |
| YOLOv3 (ultralytics u) | yolov3-sppu | 640 | pass | 4.12e-05 | 51.983 | 51.970 | -0.013 |
| YOLOv3 (ultralytics u) | yolov3-tinyu | 640 | pass | 2.37e-06 | 28.949 | 28.953 | +0.004 |
| YOLOv5 (ultralytics u) | yolov5nu | 640 | pass | 3.60e-06 | 34.341 | 34.340 | -0.001 |
| YOLOv5 (ultralytics u) | yolov5su | 640 | pass | 3.12e-06 | 43.093 | 43.095 | +0.002 |
| YOLOv5 (ultralytics u) | yolov5mu | 640 | pass | 4.05e-06 | 49.131 | 49.128 | -0.003 |
| YOLOv5 (ultralytics u) | yolov5lu | 640 | pass | 5.84e-06 | 52.391 | 52.390 | -0.001 |
| YOLOv5 (ultralytics u) | yolov5xu | 640 | pass | 5.87e-06 | 53.364 | 53.366 | +0.002 |
| YOLOv5 P6 (ultralytics u) | yolov5n6u | 1280 | pass | 4.08e-06 | 42.122 | 42.125 | +0.003 |
| YOLOv5 P6 (ultralytics u) | yolov5s6u | 1280 | pass | 2.74e-06 | 48.693 | 48.692 | -0.001 |
| YOLOv5 P6 (ultralytics u) | yolov5m6u | 1280 | pass | 7.98e-06 | 53.673 | 53.680 | +0.007 |
| YOLOv5 P6 (ultralytics u) | yolov5l6u | 1280 | pass | 1.40e-05 | 55.789 | 55.782 | -0.007 |
| YOLOv5 P6 (ultralytics u) | yolov5x6u | 1280 | pass | 1.19e-05 | 56.895 | 56.895 | +0.000 |
| YOLOv9 (ultralytics) | yolov9t | 640 | pass | 3.84e-06 | 38.053 | 38.057 | +0.004 |
| YOLOv9 (ultralytics) | yolov9s | 640 | pass | 9.96e-06 | 46.558 | 46.564 | +0.006 |
| YOLOv9 (ultralytics) | yolov9m | 640 | pass | 1.09e-05 | 51.561 | 51.552 | -0.009 |
| YOLOv9 (ultralytics) | yolov9c | 640 | pass | 6.36e-06 | 52.911 | 52.905 | -0.006 |
| YOLOv9 (ultralytics) | yolov9e | 640 | pass | 1.10e-04 | 55.178 | 55.175 | -0.003 |
| YOLO11 | yolo11n | 640 | pass | 3.78e-06 | 39.429 | 39.440 | +0.011 |
| YOLO11 | yolo11s | 640 | pass | 3.99e-06 | 46.944 | 46.935 | -0.009 |
| YOLO11 | yolo11m | 640 | pass | 5.29e-06 | 51.546 | 51.544 | -0.002 |
| YOLO11 | yolo11l | 640 | pass | 1.39e-05 | 53.342 | 53.335 | -0.007 |
| YOLO11 | yolo11x | 640 | pass | 9.87e-06 | 54.660 | 54.666 | +0.006 |
| YOLO12 (ultralytics) | yolo12n | 640 | pass | 3.71e-06 | 40.586 | 40.590 | +0.004 |
| YOLO12 (ultralytics) | yolo12s | 640 | pass | 3.48e-06 | 47.988 | 47.996 | +0.008 |
| YOLO12 (ultralytics) | yolo12m | 640 | pass | 5.13e-06 | 52.540 | 52.529 | -0.011 |
| YOLO12 (ultralytics) | yolo12l | 640 | pass | 9.64e-06 | 53.754 | 53.753 | -0.001 |
| YOLO12 (ultralytics) | yolo12x | 640 | pass | 1.80e-05 | 55.213 | 55.212 | -0.001 |
| YOLO26 | yolo26n | 640 | pass | 5.61e-06 | 40.802 | 40.810 | +0.008 |
| YOLO26 e2e | yolo26n-e2e | 640 | pass | 3.32e-06 | 40.063 | 40.075 | +0.012 |
| YOLO26 | yolo26s | 640 | pass | 1.02e-05 | 48.635 | 48.622 | -0.013 |
| YOLO26 e2e | yolo26s-e2e | 640 | pass | 2.08e-05 | 47.794 | 47.782 | -0.012 |
| YOLO26 | yolo26m | 640 | pass | 1.32e-04 | 53.096 | 53.088 | -0.008 |
| YOLO26 e2e | yolo26m-e2e | 640 | pass | 7.03e-05 | 52.502 | 52.508 | +0.006 |
| YOLO26 | yolo26l | 640 | pass | 1.54e-04 | 55.072 | 55.078 | +0.006 |
| YOLO26 e2e | yolo26l-e2e | 640 | pass | 4.10e-05 | 54.349 | 54.351 | +0.002 |
| YOLO26 | yolo26x | 640 | pass | 4.24e-05 | 57.453 | 57.465 | +0.012 |
| YOLO26 e2e | yolo26x-e2e | 640 | pass | 1.22e-04 | 56.887 | 56.886 | -0.001 |
| YOLOv10 (ultralytics) | yolov10nu | 640 | pass | 4.19e-06 | 39.472 | 39.474 | +0.002 |
| YOLOv10 e2e (ultralytics) | yolov10nu-e2e | 640 | pass | 4.98e-06 | 38.504 | 38.498 | -0.006 |
| YOLOv10 (ultralytics) | yolov10su | 640 | pass | 2.68e-06 | 46.785 | 46.774 | -0.011 |
| YOLOv10 e2e (ultralytics) | yolov10su-e2e | 640 | pass | 4.85e-06 | 46.191 | 46.179 | -0.012 |
| YOLOv10 (ultralytics) | yolov10mu | 640 | pass | 5.57e-06 | 51.419 | 51.424 | +0.005 |
| YOLOv10 e2e (ultralytics) | yolov10mu-e2e | 640 | pass | 1.12e-05 | 51.029 | 51.046 | +0.017 |
| YOLOv10 (ultralytics) | yolov10bu | 640 | pass | 1.22e-05 | 52.740 | 52.741 | +0.001 |
| YOLOv10 e2e (ultralytics) | yolov10bu-e2e | 640 | pass | 1.06e-05 | 52.393 | 52.398 | +0.005 |
| YOLOv10 (ultralytics) | yolov10lu | 640 | pass | 1.33e-05 | 53.413 | 53.430 | +0.017 |
| YOLOv10 e2e (ultralytics) | yolov10lu-e2e | 640 | pass | 7.51e-06 | 53.032 | 53.031 | -0.001 |
| YOLOv10 (ultralytics) | yolov10xu | 640 | pass | 1.34e-05 | 54.486 | 54.491 | +0.005 |
| YOLOv10 e2e (ultralytics) | yolov10xu-e2e | 640 | pass | 2.58e-05 | 54.355 | 54.352 | -0.003 |
| YOLOv5 v7.0 | yolov5n | 640 | pass | 5.93e-06 | 28.036 | 28.014 | -0.022 |
| YOLOv5 v7.0 | yolov5s | 640 | pass | 8.46e-06 | 37.435 | 37.447 | +0.012 |
| YOLOv5 v7.0 | yolov5m | 640 | pass | 4.23e-06 | 45.324 | 45.367 | +0.043 |
| YOLOv5 v7.0 | yolov5l | 640 | pass | 2.60e-05 | 48.988 | 49.001 | +0.013 |
| YOLOv5 v7.0 | yolov5x | 640 | pass | 2.02e-05 | 50.647 | 50.692 | +0.045 |
| YOLOv5 v7.0 P6 | yolov5n6 | 1280 | pass | 1.30e-05 | 36.036 | 36.034 | -0.002 |
| YOLOv5 v7.0 P6 | yolov5s6 | 1280 | pass | 1.28e-05 | 44.852 | 44.870 | +0.018 |
| YOLOv5 v7.0 P6 | yolov5m6 | 1280 | pass | 1.91e-05 | 51.260 | 51.290 | +0.030 |
| YOLOv5 v7.0 P6 | yolov5l6 | 1280 | pass | 4.35e-05 | 53.691 | 53.714 | +0.023 |
| YOLOv5 v7.0 P6 | yolov5x6 | 1280 | pass | 7.48e-05 | 55.041 | 55.041 | +0.000 |
| YOLOv3 (ultralytics/yolov3) | yolov3-pt | 640 | pass | 9.24e-06 | 46.684 | 46.741 | +0.057 |
| YOLOv3 (ultralytics/yolov3) | yolov3-spp-pt | 640 | pass | 8.20e-06 | 47.680 | 47.744 | +0.064 |
| YOLOv3 (ultralytics/yolov3) | yolov3-tiny-pt | 640 | pass | 5.01e-06 | 18.879 | 18.905 | +0.026 |
| YOLOv9 (official) | yolov9-t | 640 | pass | 7.96e-06 | 38.251 | 38.251 | +0.000 |
| YOLOv9 (official) | yolov9-s | 640 | pass | 5.26e-05 | 46.846 | 46.844 | -0.002 |
| YOLOv9 (official) | yolov9-m | 640 | pass | 7.06e-06 | 51.430 | 51.426 | -0.004 |
| YOLOv9 (official) | yolov9-c | 640 | pass | 4.42e-05 | 52.989 | 52.982 | -0.007 |
| YOLOv9 (official) | yolov9-e | 640 | pass | 9.27e-05 | 55.594 | 55.595 | +0.001 |
| GELAN (official) | gelan-s | 640 | pass | 1.79e-05 | 46.656 | 46.667 | +0.011 |
| GELAN (official) | gelan-m | 640 | pass | 1.55e-05 | 51.073 | 51.076 | +0.003 |
| GELAN (official) | gelan-c | 640 | pass | 3.14e-05 | 52.545 | 52.543 | -0.002 |
| GELAN (official) | gelan-e | 640 | pass | 2.41e-05 | 54.996 | 55.001 | +0.005 |
| ScaledYOLOv4 (yolov4-large) | yolov4-p5-pt | 896 | pass | 6.56e-06 | 51.237 | 51.237 | +0.000 |
| ScaledYOLOv4 (yolov4-large) | yolov4-p5_-pt | 896 | pass | 1.33e-05 | 51.662 | 51.698 | +0.036 |
| ScaledYOLOv4 (yolov4-large) | yolov4-p6-pt | 1280 | pass | 6.97e-06 | 53.862 | 53.874 | +0.012 |
| ScaledYOLOv4 (yolov4-large) | yolov4-p6_-pt | 1280 | pass | 1.38e-05 | 54.401 | 54.410 | +0.009 |
| ScaledYOLOv4 (yolov4-large) | yolov4-p7-pt | 1536 | pass | 3.47e-05 | 55.049 | 55.079 | +0.030 |
| YOLOv3 / YOLOv4 (darknet) | yolov3-tiny | cfg | n/a | - | 17.118 | 17.120 | +0.002 |
| YOLOv3 / YOLOv4 (darknet) | yolov3 | cfg | n/a | - | 38.423 | 38.421 | -0.002 |
| YOLOv3 / YOLOv4 (darknet) | yolov3-spp | cfg | n/a | - | 43.233 | 43.232 | -0.001 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-tiny | cfg | n/a | - | 22.119 | 22.118 | -0.001 |
| YOLOv3 / YOLOv4 (darknet) | yolov4 | cfg | n/a | - | 51.303 | 51.297 | -0.006 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-csp | cfg | n/a | - | 47.077 | 47.080 | +0.003 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-csp-swish | cfg | n/a | - | 49.525 | 49.525 | +0.000 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-csp-s-mish | cfg | n/a | - | 40.584 | 40.582 | -0.002 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-csp-x-swish | cfg | n/a | - | 51.122 | 51.123 | +0.001 |
| YOLOv3 / YOLOv4 (darknet) | yolov4x-mish | cfg | n/a | - | 50.293 | 50.295 | +0.002 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-p5 | cfg | n/a | - | 51.398 | 51.404 | +0.006 |
| YOLOv3 / YOLOv4 (darknet) | yolov4-p6 | cfg | n/a | - | 53.817 | 53.815 | -0.002 |
| YOLOv6 (meituan 0.4.0) | yolov6n | 640 | pass | 2.14e-05 | 37.510 | 37.505 | -0.005 |
| YOLOv6 (meituan 0.4.0) | yolov6s | 640 | pass | 1.35e-05 | 44.983 | 44.983 | +0.000 |
| YOLOv6 (meituan 0.4.0) | yolov6m | 640 | pass | 1.30e-05 | 49.990 | 49.986 | -0.004 |
| YOLOv6 (meituan 0.4.0) | yolov6l | 640 | pass | 1.42e-05 | 52.797 | 52.798 | +0.001 |
| YOLOv6 (meituan 0.4.0) | yolov6n6 | 1280 | pass | 3.73e-05 | 44.899 | 44.903 | +0.004 |
| YOLOv6 (meituan 0.4.0) | yolov6s6 | 1280 | pass | 1.19e-05 | 50.274 | 50.280 | +0.006 |
| YOLOv6 (meituan 0.4.0) | yolov6m6 | 1280 | pass | 7.36e-06 | 55.152 | 55.151 | -0.001 |
| YOLOv6 (meituan 0.4.0) | yolov6l6 | 1280 | pass | 1.44e-05 | 57.154 | 57.146 | -0.008 |
| YOLOv6 (meituan 0.4.0) | yolov6s_mbla | 640 | pass | 2.31e-05 | 46.998 | 47.003 | +0.005 |
| YOLOv6 (meituan 0.4.0) | yolov6m_mbla | 640 | pass | 1.11e-05 | 50.318 | 50.326 | +0.008 |
| YOLOv6 (meituan 0.4.0) | yolov6l_mbla | 640 | pass | 7.60e-06 | 51.978 | 51.987 | +0.009 |
| YOLOv6 (meituan 0.4.0) | yolov6x_mbla | 640 | pass | 1.91e-05 | 53.479 | 53.479 | +0.000 |
| YOLOv10 (THU-MIG) | yolov10n | 640 | pass | 4.81e-06 | 38.524 | 38.518 | -0.006 |
| YOLOv10 (THU-MIG) | yolov10s | 640 | pass | 5.65e-06 | 46.237 | 46.224 | -0.013 |
| YOLOv10 (THU-MIG) | yolov10m | 640 | pass | 1.10e-05 | 51.082 | 51.097 | +0.015 |
| YOLOv10 (THU-MIG) | yolov10b | 640 | pass | 8.84e-06 | 52.450 | 52.449 | -0.001 |
| YOLOv10 (THU-MIG) | yolov10l | 640 | pass | 7.62e-06 | 53.096 | 53.095 | -0.001 |
| YOLOv10 (THU-MIG) | yolov10x | 640 | pass | 2.58e-05 | 54.426 | 54.421 | -0.005 |
| YOLOv12 turbo (sunsmarterjie) | yolov12n-turbo | 640 | pass | 3.60e-06 | 40.364 | 40.361 | -0.003 |
| YOLOv12 v1.0 (sunsmarterjie) | yolov12n-v1 | 640 | pass | 3.88e-06 | 40.561 | 40.564 | +0.003 |
| YOLOv12 turbo (sunsmarterjie) | yolov12s-turbo | 640 | pass | 3.71e-06 | 47.604 | 47.607 | +0.003 |
| YOLOv12 v1.0 (sunsmarterjie) | yolov12s-v1 | 640 | pass | 4.18e-06 | 47.963 | 47.970 | +0.007 |
| YOLOv12 turbo (sunsmarterjie) | yolov12m-turbo | 640 | pass | 6.11e-06 | 52.491 | 52.495 | +0.004 |
| YOLOv12 v1.0 (sunsmarterjie) | yolov12m-v1 | 640 | pass | 4.28e-06 | 52.500 | 52.493 | -0.007 |
| YOLOv12 turbo (sunsmarterjie) | yolov12l-turbo | 640 | pass | 8.07e-06 | 53.845 | 53.845 | +0.000 |
| YOLOv12 v1.0 (sunsmarterjie) | yolov12l-v1 | 640 | pass | 1.23e-05 | 53.725 | 53.720 | -0.005 |
| YOLOv12 turbo (sunsmarterjie) | yolov12x-turbo | 640 | pass | 1.07e-05 | 55.440 | 55.443 | +0.003 |
| YOLOv12 v1.0 (sunsmarterjie) | yolov12x-v1 | 640 | pass | 1.92e-05 | 55.172 | 55.175 | +0.003 |
| YOLOv13 (iMoonLab) | yolov13n | 640 | pass | 6.47e-06 | 41.603 | 41.610 | +0.007 |
| YOLOv13 (iMoonLab) | yolov13s | 640 | pass | 4.54e-06 | 48.017 | 48.018 | +0.001 |
| YOLOv13 (iMoonLab) | yolov13l | 640 | pass | 5.52e-06 | 53.382 | 53.382 | +0.000 |
| YOLOv13 (iMoonLab) | yolov13x | 640 | pass | 6.94e-06 | 54.817 | 54.814 | -0.003 |
| YOLO-Master (Tencent) | YOLO-Master-EsMoE-N | 640 | pass | 2.57e-06 | 42.843 | 42.836 | -0.007 |
| YOLO-Master (Tencent) | YOLO-Master-EsMoE-S | 640 | pass | 3.42e-06 | 49.051 | 49.052 | +0.001 |
| YOLO-Master (Tencent) | YOLO-Master-EsMoE-M | 640 | pass | 2.91e-06 | 53.054 | 53.052 | -0.002 |
| YOLO-Master (Tencent) | YOLO-Master-v0.1-N | 640 | pass | 1.04e-05 | 43.064 | 43.063 | -0.001 |
| YOLO-Master (Tencent) | YOLO-Master-v0.1-S | 640 | pass | 2.63e-06 | 49.108 | 49.109 | +0.001 |
| YOLO-Master (Tencent) | YOLO-Master-v0.1-M | 640 | pass | 9.80e-06 | 52.715 | 52.717 | +0.002 |
| YOLO-Master (Tencent) | YOLO-Master-v0.1-L | 640 | pass | 6.37e-06 | 54.075 | 54.076 | +0.001 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s | 640 | pass | 2.01e-05 | 48.105 | 48.110 | +0.005 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-m34 | 640 | pass | 2.27e-04 | 49.918 | 49.915 | -0.003 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-m | 640 | pass | 1.03e-05 | 51.941 | 51.955 | +0.014 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-l | 640 | pass | 8.90e-05 | 53.410 | 53.412 | +0.002 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-x | 640 | pass | 7.00e-05 | 54.306 | 54.335 | +0.029 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s-dsp | 640 | pass | 6.47e-06 | 47.358 | 47.404 | +0.046 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-m34-dsp | 640 | pass | 1.51e-05 | 49.190 | 49.197 | +0.007 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-m-dsp | 640 | pass | 7.93e-06 | 51.387 | 51.410 | +0.023 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-l-dsp | 640 | pass | 2.83e-05 | 52.871 | 52.892 | +0.021 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s-sp1 | 640 | pass | 2.23e-05 | 47.329 | 47.347 | +0.018 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s-sp2 | 640 | pass | 1.30e-05 | 47.705 | 47.700 | -0.005 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s-sp3 | 640 | pass | 1.46e-03 | 47.772 | 47.780 | +0.008 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-hgl | 640 | pass | 8.12e-05 | 52.846 | 52.858 | +0.012 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-hgx | 640 | pass | 2.09e-05 | 54.705 | 54.708 | +0.003 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-hgh | 640 | pass | 2.78e-05 | 56.326 | 56.325 | -0.001 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-s-o365 | 640 | pass | 1.55e-05 | 49.018 | 49.024 | +0.006 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-l-o365 | 640 | pass | 2.73e-05 | 55.248 | 55.245 | -0.003 |
| RT-DETRv2 (lyuwenyu) | rtdetrv2-x-o365 | 640 | pass | 4.41e-04 | 56.236 | 56.238 | +0.002 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r18 | 640 | pass | 1.54e-05 | 46.401 | 46.410 | +0.009 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r34 | 640 | pass | 9.81e-05 | 48.851 | 48.880 | +0.029 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r50m | 640 | pass | 8.92e-06 | 51.325 | 51.345 | +0.020 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r50 | 640 | pass | 5.21e-05 | 53.057 | 53.071 | +0.014 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r101 | 640 | pass | 7.00e-05 | 54.306 | 54.335 | +0.029 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r18-o365 | 640 | pass | 1.55e-05 | 49.018 | 49.024 | +0.006 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r50-o365 | 640 | pass | 2.73e-05 | 55.248 | 55.245 | -0.003 |
| RT-DETR v1 (lyuwenyu, from Paddle) | rtdetr-r101-o365 | 640 | pass | 5.06e-04 | 56.236 | 56.220 | -0.016 |
| D-FINE (Peterande) | dfine-n | 640 | pass | 8.62e-03 | 42.789 | 42.799 | +0.010 |
| D-FINE (Peterande) | dfine-s | 640 | pass | 7.55e-03 | 48.536 | 48.496 | -0.040 |
| D-FINE (Peterande) | dfine-m | 640 | pass | 8.78e-05 | 52.281 | 52.270 | -0.011 |
| D-FINE (Peterande) | dfine-l | 640 | pass | 2.09e-03 | 53.977 | 53.974 | -0.003 |
| D-FINE (Peterande) | dfine-x | 640 | pass | 6.46e-03 | 55.755 | 55.745 | -0.010 |
| D-FINE Objects365 -> COCO (Peterande) | dfine-s-o365 | 640 | pass | 1.28e-04 | 50.699 | 50.713 | +0.014 |
| D-FINE Objects365 -> COCO (Peterande) | dfine-m-o365 | 640 | pass | 9.68e-03 | 55.091 | 55.086 | -0.005 |
| D-FINE Objects365 -> COCO (Peterande) | dfine-l-o365 | 640 | pass | 1.39e-04 | 57.258 | 57.242 | -0.016 |
| D-FINE Objects365 -> COCO (Peterande) | dfine-x-o365 | 640 | pass | 1.79e-04 | 59.312 | 59.311 | -0.001 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-n | 640 | pass | 3.56e-03 | 43.040 | 43.044 | +0.004 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-s | 640 | pass | 6.05e-03 | 48.954 | 48.964 | +0.010 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-m | 640 | pass | 3.19e-03 | 52.692 | 52.693 | +0.001 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-l | 640 | pass | 2.76e-03 | 54.737 | 54.745 | +0.008 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-x | 640 | pass | 8.00e-03 | 56.471 | 56.475 | +0.004 |
| DEIM D-FINE (ShihuaHuang95) | deim-dfine-x-o365 | 640 | pass | 2.47e-04 | 59.547 | 59.534 | -0.013 |
| DEIM RT-DETRv2 (ShihuaHuang95) | deim-rtv2-s | 640 | pass | 6.74e-06 | 49.046 | 49.057 | +0.011 |
| DEIM RT-DETRv2 (ShihuaHuang95) | deim-rtv2-m34 | 640 | pass | 5.04e-05 | 50.939 | 50.939 | +0.000 |
| DEIM RT-DETRv2 (ShihuaHuang95) | deim-rtv2-m | 640 | pass | 1.69e-05 | 53.191 | 53.196 | +0.005 |
| DEIM RT-DETRv2 (ShihuaHuang95) | deim-rtv2-l | 640 | pass | 1.53e-05 | 54.294 | 54.291 | -0.003 |
| DEIM RT-DETRv2 (ShihuaHuang95) | deim-rtv2-x | 640 | pass | 5.49e-05 | 55.482 | 55.489 | +0.007 |
| RT-DETRv4 (RT-DETRs) | rtdetrv4-s | 640 | pass | 3.28e-03 | 49.811 | 49.824 | +0.013 |
| RT-DETRv4 (RT-DETRs) | rtdetrv4-m | 640 | pass | 3.18e-03 | 53.646 | 53.647 | +0.001 |
| RT-DETRv4 (RT-DETRs) | rtdetrv4-l | 640 | pass | 1.81e-03 | 55.420 | 55.429 | +0.009 |
| RT-DETRv4 (RT-DETRs) | rtdetrv4-x | 640 | pass | 2.37e-03 | 57.002 | 57.008 | +0.006 |
| RT-DETR (ultralytics, HGNet) | rtdetr-l | 640 | pass | 8.43e-05 | 52.781 | 52.781 | +0.000 |
| RT-DETR (ultralytics, HGNet) | rtdetr-x | 640 | pass | 6.29e-05 | 54.440 | 54.437 | -0.003 |
| RT-DETRv3 (PaddleDetection) | rtdetrv3-r18 | 640 | pass | 1.24e-05 | 48.047 | 48.056 | +0.009 |
| RT-DETRv3 (PaddleDetection) | rtdetrv3-r34 | 640 | pass | 2.56e-05 | 49.860 | 49.867 | +0.007 |
| RT-DETRv3 (PaddleDetection) | rtdetrv3-r50 | 640 | pass | 1.22e-04 | 52.788 | 52.800 | +0.012 |
| DEIMv2 HGNetv2 (Intellindust) | deimv2-atto | 320 | pass | 1.11e-04 | 23.726 | 23.750 | +0.024 |
| DEIMv2 HGNetv2 (Intellindust) | deimv2-femto | 416 | pass | 9.09e-05 | 30.983 | 30.978 | -0.005 |
| DEIMv2 HGNetv2 (Intellindust) | deimv2-pico | 640 | pass | 2.12e-04 | 38.472 | 38.478 | +0.006 |
| DEIMv2 HGNetv2 (Intellindust) | deimv2-n | 640 | pass | 2.53e-04 | 42.983 | 42.968 | -0.015 |
| DEIMv2 DINOv3 (Intellindust) | deimv2-s | 640 | pass | 3.09e-03 | 48.849 | 48.870 | +0.021 |
| DEIMv2 DINOv3 (Intellindust) | deimv2-m | 640 | pass | 3.95e-03 | 51.375 | 51.379 | +0.004 |
| DEIMv2 DINOv3 (Intellindust) | deimv2-l | 640 | pass | 4.59e-03 | 54.631 | 54.643 | +0.012 |
| DEIMv2 DINOv3 (Intellindust) | deimv2-x | 640 | pass | 3.32e-04 | 56.703 | 56.706 | +0.003 |
| RF-DETR (Roboflow) | rfdetr-nano | 384 | pass | 1.18e-04 | 48.416 | 48.414 | -0.002 |
| RF-DETR (Roboflow) | rfdetr-small | 512 | pass | 4.57e-05 | 52.934 | 52.947 | +0.013 |
| RF-DETR (Roboflow) | rfdetr-medium | 576 | pass | 1.26e-04 | 54.740 | 54.768 | +0.028 |
| RF-DETR (Roboflow) | rfdetr-large | 704 | pass | 3.51e-04 | 56.543 | 56.549 | +0.006 |
| RF-DETR (Roboflow) | rfdetr-base | 560 | pass | 1.67e-04 | 53.314 | 53.305 | -0.009 |
| EdgeCrafter ECDet | ecdet-s | 640 | pass | 3.65e-03 | 50.037 | 50.028 | -0.009 |
| EdgeCrafter ECDet Objects365 -> COCO | ecdet-s-o365 | 640 | pass | 8.41e-03 | 51.611 | 51.603 | -0.008 |
| EdgeCrafter ECDet | ecdet-m | 640 | pass | 4.22e-03 | 52.665 | 52.671 | +0.006 |
| EdgeCrafter ECDet Objects365 -> COCO | ecdet-m-o365 | 640 | pass | 2.47e-04 | 55.060 | 55.046 | -0.014 |
| EdgeCrafter ECDet | ecdet-l | 640 | pass | 2.13e-03 | 55.798 | 55.806 | +0.008 |
| EdgeCrafter ECDet Objects365 -> COCO | ecdet-l-o365 | 640 | pass | 2.83e-03 | 57.738 | 57.737 | -0.001 |
| EdgeCrafter ECDet | ecdet-x | 640 | pass | 1.99e-03 | 56.983 | 56.978 | -0.005 |
| EdgeCrafter ECDet Objects365 -> COCO | ecdet-x-o365 | 640 | pass | 3.78e-03 | 58.823 | 58.815 | -0.008 |
| YOLOv7 (WongKinYiu) | yolov7-tiny-pt | 640 | pass | 0.00e+00 | 37.452 | 37.470 | +0.018 |
| YOLOv7 (WongKinYiu) | yolov7-pt | 640 | pass | 0.00e+00 | 51.193 | 51.231 | +0.038 |
| YOLOv7 (WongKinYiu) | yolov7x-pt | 640 | pass | 0.00e+00 | 52.916 | 52.967 | +0.051 |
| YOLOv7 (WongKinYiu) | yolov7-w6-pt | 1280 | pass | 0.00e+00 | 54.590 | 54.591 | +0.001 |
| YOLOv7 (WongKinYiu) | yolov7-e6-pt | 1280 | pass | 0.00e+00 | 55.877 | 55.942 | +0.065 |
| YOLOv7 (WongKinYiu) | yolov7-d6-pt | 1280 | pass | 0.00e+00 | 56.300 | 56.316 | +0.016 |
| YOLOv7 (WongKinYiu) | yolov7-e6e-pt | 1280 | pass | 0.00e+00 | 56.762 | 56.814 | +0.052 |
