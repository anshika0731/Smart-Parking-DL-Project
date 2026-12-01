"""Shape/sanity tests for every PyTorch model and the metric implementations."""
import numpy as np
import pytest
import torch

from smartpark.eval.metrics import (average_precision, box_iou, classification_report, roc_auc,
                                    segmentation_scores)
from smartpark.generative.gan import Discriminator, Generator
from smartpark.generative.vae import ConvVAE, elbo
from smartpark.temporal.forecast import build_forecaster
from smartpark.vision.classifier import build_classifier
from smartpark.vision.segmentation import UNet, dice_loss


@pytest.mark.parametrize("arch", ["small_cnn", "resnet18", "googlenet"])
def test_classifiers(arch):
    m = build_classifier(arch, pretrained=False).eval()
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 2)


def test_unet_odd_sizes():
    m = UNet().eval()
    out = m(torch.randn(1, 3, 90, 160))
    assert out.shape == (1, 3, 90, 160)
    assert 0 <= dice_loss(out, torch.randint(0, 3, (1, 90, 160))).item() <= 1


def test_detector_forward():
    from smartpark.vision.detection import build_detector

    m = build_detector("fasterrcnn_mobilenet", (160, 90), pretrained=False)
    m.train()
    t = [{"boxes": torch.tensor([[10.0, 10, 40, 30]]), "labels": torch.tensor([2])}]
    losses = m([torch.rand(3, 90, 160)], t)
    assert all(torch.isfinite(v) for v in losses.values())


@pytest.mark.parametrize("arch", ["rnn", "lstm", "gru", "transformer"])
def test_forecasters(arch):
    m = build_forecaster(arch, 11, 3, {"hidden": 16, "layers": 2})
    x = torch.rand(4, 24, 11)
    assert m(x).shape == (4, 3)


def test_transformer_is_causal():
    m = build_forecaster("transformer", 11, 3, {"hidden": 16, "layers": 1}).eval()
    x = torch.rand(1, 24, 11)
    m(x)
    A = m.attention_maps()[0][0]
    assert torch.allclose(torch.triu(A, 1), torch.zeros_like(A))


def test_vae_and_gan_shapes():
    v = ConvVAE(8, 32)
    xr, mu, lv = v(torch.rand(4, 3, 32, 32))
    assert xr.shape == (4, 3, 32, 32) and mu.shape == (4, 8)
    loss, rec, kl = elbo(xr, torch.rand(4, 3, 32, 32), mu, lv)
    assert kl >= 0
    G, D = Generator(16, 32), Discriminator(32)
    c = torch.tensor([0, 5, 2, 3])
    assert G(torch.randn(4, 16), c).shape == (4, 3, 32, 32)
    assert D(torch.rand(4, 3, 32, 32), c).shape == (4,)


def test_classification_metrics():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])
    r = classification_report(y, p)
    assert r["confusion_matrix"] == [[2, 0], [1, 1]]
    assert np.isclose(roc_auc(y, p), 0.75)


def test_box_iou_and_ap():
    assert np.isclose(box_iou([[0, 0, 2, 2]], [[1, 1, 3, 3]])[0, 0], 1 / 7)
    gts = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), "labels": np.array([1, 2])}]
    perfect = [{"boxes": gts[0]["boxes"], "scores": np.array([0.9, 0.8]), "labels": np.array([1, 2])}]
    assert average_precision(perfect, gts, 1) == 1.0 and average_precision(perfect, gts, 2) == 1.0
    wrong = [{"boxes": np.array([[50, 50, 60, 60]]), "scores": np.array([0.9]), "labels": np.array([1])}]
    assert average_precision(wrong, gts, 1) == 0.0


def test_segmentation_scores():
    conf = np.diag([10, 5, 5])
    s = segmentation_scores(conf)
    assert s["mIoU"] == 1.0 and s["pixel_accuracy"] == 1.0
