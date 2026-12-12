"""Local integration tests for geometry guard, de-identification, and 3D reconstruction."""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geometry_guard import require_same_grid
from liver3d.deidentify import deidentify_to_nifti
from liver3d.reconstruct import reconstruct_3d_from_nifti


def test_geometry_guard_rejects_mismatch():
    a = np.eye(4)
    b = np.eye(4)
    b[0, 3] = 5.0
    with pytest.raises(ValueError, match="Different grids"):
        require_same_grid((16, 16, 16), a, (16, 16, 16), b)


def test_deidentify_2d_stack_strips_margins_and_metadata(tmp_path: Path):
    src = tmp_path / "slices"
    src.mkdir()
    for z in range(6):
        arr = np.zeros((128, 128), dtype=np.uint8)
        arr[30:98, 30:98] = 180
        # Simulated burned-in corner text at top-left
        arr[2:10, 2:20] = 255
        Image.fromarray(arr, mode="L").save(src / f"{z + 1:02d}.jpg")

    out = tmp_path / "out"
    audit = deidentify_to_nifti(src, out, xy_spacing_mm=1.0, z_spacing_mm=2.0)
    assert audit["input_type"] == "2d_image_stack_8bit"
    assert audit["exif_or_text_metadata_remaining"] == 0
    assert audit["peripheral_margin_nonzero_pixels"] == 0
    nii = nib.load(audit["volume_path"])
    assert nii.shape == (128, 128, 6)


def test_reconstruct_3d_from_synthetic_nifti(tmp_path: Path):
    shape = (32, 32, 16)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    ct = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)

    zz, yy, xx = np.mgrid[0:32, 0:32, 0:16]
    liver = ((zz - 16) ** 2 / 100.0 + (yy - 16) ** 2 / 100.0 + (xx - 8) ** 2 / 25.0) <= 1.0
    tumor = ((zz - 14) ** 2 + (yy - 15) ** 2 + (xx - 8) ** 2) <= 9.0
    mask[liver] = 1
    mask[tumor] = 2

    ct_path = tmp_path / "ct.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))
    nib.save(nib.Nifti1Image(mask, affine), str(mask_path))

    summary = reconstruct_3d_from_nifti(ct_path, mask_path, tmp_path / "recon")
    assert Path(summary["viewer_html"]).exists()
    assert "label_1" in summary["structures"]
    assert "label_2" in summary["structures"]
    assert summary["structures"]["label_2"]["mesh_vertices"] > 50


def test_map_totalseg_labels_priority_and_segments():
    from liver3d.models import map_totalseg_labels

    shape = (8, 8, 8)
    total = np.zeros(shape, dtype=np.int32)
    vessels = np.zeros(shape, dtype=np.int32)
    total[1:7, 1:7, 1:7] = 5   # liver -> 1
    total[2:4, 2:4, 2:4] = 4   # gallbladder -> 4
    total[1:3, 5:7, 1:3] = 63  # ivc -> 6
    total[5:7, 5:7, 1:3] = 52  # aorta -> 7
    total[3:5, 3:5, 3:5] = 64  # portal_vein -> 5
    vessels[2:4, 2:4, 2:4] = 1 # intrahepatic vessels overlap gb -> must preserve gb(4)
    vessels[4:6, 4:6, 4:6] = 1 # intrahepatic vessels inside liver -> 9
    vessels[5:7, 2:4, 5:7] = 2 # liver_tumor -> highest priority 2

    merged = map_totalseg_labels("liver_combo", total_arr=total, vessels_arr=vessels)
    assert merged[1, 1, 1] == 1
    assert merged[2, 2, 2] == 4
    assert merged[1, 5, 1] == 6
    assert merged[5, 5, 1] == 7
    assert merged[3, 3, 3] == 5
    assert merged[5, 5, 5] == 9
    assert merged[5, 2, 5] == 2

    seg_raw = np.zeros(shape, dtype=np.int32)
    seg_raw[2, 2, 2] = 8
    seg_out = map_totalseg_labels("liver_segments", segments_arr=seg_raw)
    assert seg_out[2, 2, 2] == 8


def test_totalseg_env_isolation_and_pipeline_routing(tmp_path: Path, monkeypatch):
    import json
    import os
    from liver3d import models as m
    from liver3d import pipeline as pl

    orig_results = str(tmp_path / "orig_results")
    monkeypatch.setenv("nnUNet_results", orig_results)
    custom_ts_home = tmp_path / "ts_home"
    with m._totalseg_env_scope(custom_ts_home) as resolved_home:
        assert resolved_home == custom_ts_home
        cfg = json.loads((custom_ts_home / "config.json").read_text(encoding="utf-8"))
        assert cfg["send_usage_stats"] is False
        os.environ["nnUNet_results"] = str(tmp_path / "mutated")
    assert os.environ["nnUNet_results"] == orig_results

    # End-to-end pipeline test for NIfTI -> auto -> totalsegmentator (mocked predictor)
    shape = (24, 24, 12)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    ct_path = tmp_path / "ct_input.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(ct_path))

    def _fake_ts(nifti_path, out_mask_path, task_preset="liver_combo", device="auto", totalseg_home=None, liver_layer_path=None):
        mask = np.zeros(shape, dtype=np.uint8)
        zz, yy, xx = np.mgrid[0:24, 0:24, 0:12]
        mask[((zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 6) ** 2) <= 25] = 1
        nib.save(nib.Nifti1Image(mask, affine), str(out_mask_path))
        return Path(out_mask_path)

    monkeypatch.setattr(pl, "predict_with_totalsegmentator", _fake_ts)
    res = pl.run_local_pipeline(ct_path, tmp_path / "out_ts", engine="auto", totalseg_task="liver_segments")
    assert res["engine_used"] == "totalsegmentator"
    assert res["totalseg_task"] == "liver_segments"
    assert "Couinaud S1" in res["reconstruction"]["structures"]["label_1"]["name"]
    assert Path(res["reconstruction"]["viewer_html"]).exists()


def test_flask_web_endpoints_include_totalsegmentator():
    import app as web_app

    client = web_app.app.test_client()
    r1 = client.get("/")
    assert r1.status_code == 200
    assert b"TotalSegmentator" in r1.data

    r2 = client.get("/api/models")
    assert r2.status_code == 200
    payload = r2.get_json()
    assert "totalseg_models" in payload
    assert "liver_combo" in payload["totalseg_models"]
    assert "total_fast" in payload["totalseg_models"]
