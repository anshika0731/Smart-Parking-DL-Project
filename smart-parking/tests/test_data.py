"""Data pipeline tests on a tiny synthetic PKLot tree."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from smartpark.data import prepare as P
from smartpark.data.pklot import load_manifest, parse_timestamp, parse_xml, scan_official, write_manifest
from smartpark.data.splits import assign_splits, check_no_leakage
from smartpark.data.synthetic import generate
from smartpark.utils import load_config

OFFICIAL_XML = """<?xml version="1.0" ?>
<parking id="pucpr">
  <space id="1" occupied="0">
    <rotatedRect><center x="300" y="207" /><size w="55" h="32" /><angle d="-74" /></rotatedRect>
    <contour><point x="278" y="230" /><point x="290" y="186" /><point x="324" y="185" /><point x="308" y="230" /></contour>
  </space>
  <space id="2">
    <rotatedRect><center x="332" y="209" /><size w="56" h="33" /><angle d="-77" /></rotatedRect>
    <contour><point x="325" y="185" /><point x="355" y="185" /><point x="344" y="233" /><point x="310" y="233" /></contour>
  </space>
  <space id="3" occupied="1">
    <rotatedRect><center x="100" y="100" /><size w="40" h="20" /><angle d="0" /></rotatedRect>
  </space>
</parking>"""


def test_parse_official_xml(tmp_path):
    p = tmp_path / "2012-09-11_15_16_58.xml"
    p.write_text(OFFICIAL_XML)
    sp = parse_xml(p)
    assert [s.space_id for s in sp] == [1, 2, 3]
    assert sp[0].occupied == 0 and sp[1].occupied == -1 and sp[2].occupied == 1
    assert len(sp[2].polygon) == 4  # reconstructed from the rotated rectangle
    assert parse_timestamp(p.stem).hour == 15


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("pk")
    generate(root, days=4, start=date(2012, 10, 1), hours=(9.0, 10.0), size=(320, 180), seed=1)
    cfg = load_config(overrides=[f"paths.raw={root/'PKLot'}", f"paths.processed={root/'proc'}",
                                 "data.patches.size=24", "data.patches.image_stride=1",
                                 "data.seg.size=[160,90]", "data.seg.image_stride=1",
                                 "data.split.val_frac=0.25", "data.split.test_frac=0.25"])
    recs = scan_official(cfg["paths"]["raw"])
    write_manifest(recs, cfg["paths"]["processed"])
    df, ann = load_manifest(cfg["paths"]["processed"])
    df = assign_splits(df, cfg)
    return cfg, df, ann, root


def test_manifest(tiny):
    cfg, df, ann, _ = tiny
    assert len(df) > 30 and set(df.lot) == {"PUCPR", "UFPR04", "UFPR05"}
    assert (df.n_known <= df.n_spaces).all()
    assert all(len(ann[i]) == n for i, n in zip(df.image_id, df.n_spaces))


def test_split_is_leakage_free(tiny):
    _, df, _, _ = tiny
    check_no_leakage(df)
    assert set(df.split) == {"train", "val", "test"}
    bad = df.copy()
    bad.loc[bad.index[0], "split"] = "test" if bad.split.iloc[0] != "test" else "train"
    with pytest.raises(AssertionError):
        check_no_leakage(bad)


def test_cross_lot_split(tiny):
    cfg, df, _, _ = tiny
    cfg = {**cfg, "data": {**cfg["data"], "split": {**cfg["data"]["split"], "mode": "cross_lot"}}}
    d = assign_splits(df.copy(), cfg)
    held = cfg["data"]["split"]["cross_lot_test"]
    assert (d[d.lot == held].split == "test").all() and (d[d.lot != held].split != "test").all()


def test_patches_masks_yolo_timeseries(tiny):
    cfg, df, ann, root = tiny
    out, raw = root / "proc", root / "PKLot"
    st = P.build_patches(df, ann, raw, out, cfg)
    d = np.load(out / "patches_train.npz")
    assert d["X"].shape[1:] == (24, 24, 3) and len(d["X"]) == len(d["y"]) == st["train"]["n"]
    assert set(np.unique(d["y"])) <= {0, 1}
    P.build_seg(df, ann, raw, out, cfg)
    m = np.array(Image.open(next((out / "seg" / "train" / "masks").glob("*.png"))))
    assert m.shape == (90, 160) and set(np.unique(m)) <= {0, 1, 2}
    y = P.build_yolo(df, ann, raw, out, cfg)
    lab = next((y / "train" / "labels").glob("*.txt")).read_text().splitlines()
    vals = np.array([l.split() for l in lab], float)
    assert set(vals[:, 0]) <= {0, 1} and (vals[:, 1:] >= 0).all() and (vals[:, 1:] <= 1).all()
    ts = P.build_timeseries(df, out)
    assert ts.groupby("lot").timestamp.is_monotonic_increasing.all()


def test_crop_space_orientation():
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    for x in range(20, 40):
        for y in range(30, 70):
            img.putpixel((x, y), (255, 0, 0) if y < 50 else (0, 0, 255))
    patch = np.asarray(P.crop_space(img, [[20, 30], [40, 30], [40, 70], [20, 70]], 16))
    assert patch[2, 8, 0] > 200 and patch[13, 8, 2] > 200  # top stays top
