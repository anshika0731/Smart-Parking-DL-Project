# Model Card — SmartPark occupancy classifier and forecaster

## Intended use
Estimating free parking spaces from fixed overhead cameras in daylight, and forecasting availability up to 60 minutes ahead, to guide drivers and lot operators.

**Out of scope:** night-time operation, enforcement or fines, identifying vehicles or people, new camera views without validation.

## Models
| Component | Architecture | Input | Output |
|---|---|---|---|
| Space classifier | ResNet-18 / GoogLeNet / compact CNN (best by val F1 used in the app) | 64×64 rectified space patch | P(occupied) |
| Space-map-free alternatives | U-Net / DeepLabV3; Faster R-CNN / RetinaNet / Mask R-CNN / YOLOv8 | 640×360 frame | per-pixel or per-instance labels |
| Forecaster | 2-layer LSTM (vs deep RNN, Transformer, persistence, ridge) | 24 × 11 features (2 h history, time, weather, lot) | occupancy at +15/30/60 min |

## Evaluation (fill in from `experiments/dashboard.html`)
| Metric | Value |
|---|---|
| Test accuracy / F1 (best classifier) | |
| Accuracy on rainy test patches | |
| Cross-lot accuracy (UFPR05 unseen) | |
| Segmentation mIoU | |
| Detection mAP@0.5 | |
| Forecast MAE +60 min (LSTM vs persistence) | |
| Count MAE, camera vs truth (spaces/frame) | |
| Latency per 100-space frame (device) | |

## Risks and mitigations
* **Viewpoint shift** → re-validate on 1–2 labelled days from any new camera before go-live; the cross-lot result bounds expected degradation.
* **Weather** → per-weather metrics are reported; GAN augmentation tested for rain.
* **Over-trust in forecasts** → show forecasts as ranges and fall back to the live count when history is short.
* **Calibration** → ECE reported; thresholds can be tuned for fewer false "free" signals.

## Go / no-go recommendation template
Go for a pilot if: test F1 ≥ 0.97, cross-lot accuracy ≥ 0.90, count MAE ≤ 2 spaces/frame, 60-min forecast beats persistence, and full-frame latency ≤ 1 s on the target device. Otherwise no-go and list which criterion failed.
