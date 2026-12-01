# Technical Report — Smart Parking Occupancy and Vehicle Flow Predictor

*Deep Learning (CSAI3027P) · Project 52 · <your name, roll no.> · <date>*

Fill each bracketed item from `experiments/dashboard.html`. Section weights mirror the assessment rubric.

## 1. Problem framing and dataset governance (10%)
* **Stakeholders:** drivers (time to find a space), lot operators (utilisation, pricing), city (congestion, emissions).
* **Requirements → acceptance tests:** space F1 ≥ 0.97; count MAE ≤ 2 spaces/frame; 60-min forecast beats persistence; full-frame latency ≤ 1 s on CPU.
* **Data:** PKLot (CC BY 4.0) — audit table from `experiments/dataset/results.json` [images, spaces, unknown labels, per lot/weather, days].
* **Splits:** by (lot, day) to avoid near-duplicate leakage; cross-lot hold-out (UFPR05). Ethics & licensing: `docs/dataset_card.md`.

## 2. Neural-network fundamentals and tensor mathematics (20%)
* M-P neuron truth tables; perceptron vs sigmoid neuron accuracy.
* MLP with hand-written backprop; **gradient check** max relative error [ ].
* Tensor sandbox: broadcasting, inner products, reshape/permute, einsum (figure).
* **SVD:** k for 90% variance [ ], eigen-patches, rank-k reconstruction (figures `svd_analysis.png`, `eigen_patches.png`).

## 3. Optimisation, learning rules, regularisation (15%)
* Batch GD vs SGD vs Momentum vs Nesterov vs Adam (curves + table).
* Initialisation (zeros / small / large / Xavier / He): activation std per layer and accuracy — explain symmetry and saturation.
* Overfitting study on 400 patches: baseline vs L2 vs dropout vs BatchNorm vs augmentation (generalisation gap).
* Hebbian (diverges) vs Oja (cosine with PC1 [ ]) vs Sanger; competitive learning purity [ ]; delta rule [ ]; RBM (Boltzmann) reconstruction and read-out accuracy [ ]; Hopfield association. **Discuss:** unsupervised correlational/energy-based rules vs error-correction learning.

## 4. CNN classification, segmentation and detection (20%)
| Model | Acc | F1 | AUROC | Rainy acc | Params | Latency |
|---|---|---|---|---|---|---|
| ResNet-18 | | | | | | |
| GoogLeNet | | | | | | |
| Compact CNN | | | | | | |
| From-scratch MLP | | | | | | |

* Cross-lot (UFPR05 unseen): [ ] — compare with the 89% texture baseline in the PKLot paper.
* Segmentation: U-Net vs DeepLabV3 mIoU/Dice; space-level F1 from pixels.
* Detection: Faster R-CNN vs RetinaNet vs YOLOv8 mAP@0.5 and mAP@0.5:0.95; Mask R-CNN mask IoU; count MAE.
* 2D/3D convolution visualisations; Grad-CAM; error gallery with causes (shadows, occlusion, rain, partial parking).

## 5. Sequence and generative models (15%)
| Horizon | Persistence | Ridge | Deep RNN | LSTM | Transformer |
|---|---|---|---|---|---|
| +15 min | | | | | |
| +30 min | | | | | |
| +60 min | | | | | |

* LSTM gate histograms (sigmoid gates vs tanh candidate) and Transformer attention map.
* VAE: −ELBO, latent space coloured by occupancy/weather, interpolation, linear-probe accuracy.
* cGAN: samples per condition; condition consistency; rainy-test accuracy real-only vs real+GAN.

## 6. Software engineering, testing, performance (10%)
* Package layout, config system, CLI, Streamlit app; 38 unit tests (`pytest`).
* Benchmark table (device, latency p50/p95, throughput, size, memory).

## 7. Integration, reproducibility and responsible use (10%)
* Camera → count → forecast on unseen days: count MAE [ ], forecast MAE from camera vs from labels [ ].
* Reproduce: `pip install -e . && python scripts/download_pklot.py && python -m smartpark.cli prepare && python -m smartpark.cli all` (seed 42).
* Limitations: daylight only, two campuses, fixed viewpoints. **Go / no-go** recommendation with evidence (`docs/model_card.md`).

## Individual contribution record
| Member | Modules | Experiments | Report sections |
|---|---|---|---|
