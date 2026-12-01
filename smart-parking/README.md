# SmartPark — Smart Parking Occupancy and Vehicle Flow Predictor

**Deep Learning PBL (CSAI3027P) · Project 52 · Smart Cities · Python**

SmartPark watches a parking lot through a fixed camera, decides for every
space whether it is **free or occupied**, counts available spaces, and
**forecasts availability 15, 30 and 60 minutes ahead**. It is built on the
real **PKLot** dataset and covers all five units of the syllabus with working,
tested code.

```
camera frame ──► space map ──► CNN per space ──► free-space count ──► LSTM / Transformer ──► forecast
                    │                                   ▲
                    └── detector / segmenter (no map) ──┘
```

## 1. Dataset — PKLot

| | |
|---|---|
| Source | Almeida et al., *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications 42(11), 2015 |
| Licence | Creative Commons Attribution 4.0 |
| Content | 12,416 frames (1280×720) from 3 camera views (PUCPR, UFPR04, UFPR05) at two Brazilian universities, ~695,900 labelled spaces |
| Labels | per-space polygon + rotated rectangle + occupied/vacant; weather (sunny/cloudy/rainy); timestamp (5-minute captures, Sep 2012 – Apr 2013, daylight only) |
| Download | `python scripts/download_pklot.py` (official archive) or `--source hf` (Hugging Face `Voxel51/PKLot`) |

Every task uses the same frames: patches for classification/VAE/GAN, masks for
segmentation, boxes for detection, and the timestamped counts for forecasting.
See `docs/dataset_card.md`.

## 2. Syllabus coverage

| Unit | Where | What |
|---|---|---|
| I | `scratch/neurons.py`, `scratch/mlp.py`, `scratch/optimizers.py` | McCulloch-Pitts neuron & logic gates, perceptron, sigmoid neuron, MLP with hand-written backprop, batch GD / SGD / Momentum / Nesterov (+Adam), parameters vs hyperparameters grid, SVD |
| II | `scratch/tensor_sandbox.py` | tensor creation, broadcasting, inner/outer products, reshape & NHWC↔NCHW, einsum, programmatic expressions, SVD eigen-patches & compression, numerical gradient checking |
| III | `scratch/learning_rules.py`, `scratch/rbm.py`, `scratch/experiments.py`, `vision/conv_viz.py` | Hebbian, Oja (modified Hebbian), Sanger GHA, competitive learning, delta-rule error correction, Hopfield association, Boltzmann learning (RBM, CD-1); activations, losses, initialisation, BatchNorm, dropout, L2, augmentation ablations; 2D & 3D convolution |
| IV | `vision/classifier.py`, `vision/segmentation.py`, `vision/detection.py` | ResNet-18 vs GoogLeNet vs compact CNN; U-Net & DeepLabV3 semantic segmentation; Faster R-CNN, RetinaNet, Mask R-CNN (instance), YOLOv8; Grad-CAM |
| V | `temporal/forecast.py`, `generative/vae.py`, `generative/gan.py` | deep tanh RNN, stacked LSTM (gate analysis: sigmoid vs tanh), causal Transformer (attention maps); convolutional VAE (latent space, interpolation); conditional GAN for rare rainy patches |

## 3. Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                 # + ".[yolo,app]" for YOLOv8 and the Streamlit app

# a) verify the install on synthetic PKLot-format data (~10 min on CPU)
bash scripts/run_smoke.sh

# b) real experiments (GPU recommended — Google Colab T4 is enough)
python scripts/download_pklot.py
python -m smartpark.cli prepare
python -m smartpark.cli all
open experiments/dashboard.html
```

Run a single stage with `python -m smartpark.cli <stage>`:
`scratch · classify · segment · detect · yolo · convviz · forecast · vae · gan · integrate · benchmark · dashboard`.
Override any setting: `-o classifier.epochs=10 -o device=cuda`.

**Product demo**

```bash
streamlit run src/smartpark/app/streamlit_app.py            # replay test days, see free spaces + forecast
python -m smartpark.cli analyze --image frame.jpg --lot PUCPR  # CLI: overlay + free-space count
```

## 4. Experimental design (what makes the results trustworthy)

* **Leakage-safe splits** — frames 5 minutes apart are near-duplicates, so the split is by *(lot, day)*, never by image; `check_no_leakage` enforces it. Every weather appears in the test set.
* **Cross-lot generalisation** — a model trained without UFPR05 is tested on UFPR05 (the open problem noted in the PKLot paper), plus a fully re-split run via `data.split.mode=cross_lot`.
* **Baselines** — forecasts are compared with persistence and ridge regression; classifiers with a from-scratch MLP and the RBM read-out.
* **Error analysis** — per-weather and per-lot metrics, misclassified-patch galleries, Grad-CAM, calibration (ECE).
* **End-to-end evaluation** — `integrate` feeds *camera-derived* occupancy (not labels) into the forecaster on unseen days and compares with label-driven forecasts.
* **Reproducibility** — one seed in `configs/default.yaml` seeds Python/NumPy/PyTorch; each run saves its config, weights, metrics JSON and figures under `experiments/<stage>/`.

## 5. Metrics reported

| Task | Metrics |
|---|---|
| Classification | accuracy, precision, recall, F1, macro-F1, AUROC, ECE, confusion matrix, per-weather / per-lot |
| Segmentation | pixel accuracy, mIoU, Dice, per-class IoU, space-level F1 from pixels |
| Detection | mAP@0.5, mAP@0.5:0.95, per-class AP, occupied-count MAE, mask IoU (Mask R-CNN) |
| Forecasting | MAE, RMSE, peak error at +15/+30/+60 min vs baselines |
| Generative | −ELBO, KL, active latent dims, occupancy linear-probe accuracy; cGAN condition consistency and rainy-test accuracy gain |
| Deployment | latency mean/p50/p95, throughput, parameters, weight size, memory |

## 6. Repository layout

```
configs/            default.yaml (real data) · smoke.yaml (synthetic, CPU)
scripts/            download_pklot.py · run_smoke.sh · run_full.sh
src/smartpark/
  data/             pklot.py (XML & HF parsers) · splits.py · prepare.py · synthetic.py
  scratch/          NumPy-only Units I-III
  vision/           datasets · classifier · segmentation · detection · conv_viz
  temporal/         forecast.py (RNN, LSTM, GRU, Transformer, baselines)
  generative/       vae.py · gan.py
  eval/             metrics.py · benchmark.py · dashboard.py
  app/              pipeline.py (integrated product) · streamlit_app.py
  cli.py
tests/              38 unit tests (gradient checks, leakage, shapes, metrics)
docs/               dataset card · model card · report template · ethics
```

## 7. Hardware guide

| Stage | CPU | Colab T4 |
|---|---|---|
| prepare | ~15 min | ~15 min |
| scratch | ~5 min | — |
| classify (3 archs + cross-lot) | hours | ~25 min |
| segment (2 archs) | hours | ~30 min |
| detect (3 archs) | not practical | ~1.5 h |
| forecast / vae / gan | ~20 min | ~10 min |

Reduce `data.patches.max_per_split`, `data.seg.max_images` or epochs if time is short.

## 8. Synthetic data notice

`smartpark.cli synth` writes images in PKLot's exact folder and XML format so
the full pipeline can be tested without the 4.6 GB download. It is **only for
testing the code**: report results from the real PKLot data.

## Citation

```bibtex
@article{almeida2015pklot,
  title={PKLot--A robust dataset for parking lot classification},
  author={Almeida, Paulo R. L. and Oliveira, Luiz S. and Britto Jr, Alceu S. and Silva Jr, Eunelson J. and Koerich, Alessandro L.},
  journal={Expert Systems with Applications}, volume={42}, number={11}, pages={4937--4949}, year={2015}
}
```
