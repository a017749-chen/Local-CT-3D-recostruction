"""Tests for reviewed liverplan/anatomy-rle-1 export from liver-3d-nnunet."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liver3d.lus_export import ANATOMY_RLE_SCHEMA, encode_rle_binary, export_lus_anatomy_rle


def _decode_rle(runs: list[int], shape: tuple[int, int, int]) -> np.ndarray:
    flat = np.zeros(shape[0] * shape[1] * shape[2], dtype=bool)
    for idx in range(0, len(runs), 2):
        start, length = runs[idx], runs[idx + 1]
        flat[start : start + length] = True
    return flat.reshape(shape, order="C")


def test_encode_rle_binary_roundtrip():
    mask = np.zeros((4, 5, 3), dtype=bool)
    mask[0, 1:4, 1] = True
    mask[2, 0, 2] = True
    mask[3, 4, 2] = True
    encoded = encode_rle_binary(mask)
    assert encoded["encoding"] == "binary-flat-c-order-runs-v1"
    assert encoded["voxels"] == int(mask.sum())
    decoded = _decode_rle(encoded["runs"], mask.shape)
    assert np.array_equal(decoded, mask)


def test_export_requires_manual_review(tmp_path: Path):
    shape = (20, 20, 12)
    affine = np.eye(4)
    ct_path = tmp_path / "ct.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(ct_path))
    nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.uint8), affine), str(mask_path))

    with pytest.raises(ValueError, match="reviewed=True"):
        export_lus_anatomy_rle(ct_path, mask_path, tmp_path / "out.json", reviewed=False)


def test_export_ras_nifti_reorients_to_lps_and_extracts_ribs(tmp_path: Path):
    shape = (36, 36, 20)
    # Standard RAS+ affine (1.5mm x 1.5mm x 2.0mm)
    affine = np.diag([1.5, 1.5, 2.0, 1.0])
    ct = np.full(shape, -1000.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)

    ii, jj, kk = np.mgrid[0:36, 0:36, 0:20]
    body = ((ii - 18) ** 2 / 14.0**2 + (jj - 18) ** 2 / 12.0**2) <= 1.0
    ct[body] = 40.0
    # Anterior peripheral rib arc on Patient Right (high X=Right, high Y=Anterior in RAS)
    rib = body & (jj >= 27) & (jj <= 29) & (ii >= 20) & (ii <= 28) & (kk >= 6) & (kk <= 13)
    ct[rib] = 550.0

    # Liver centered at patient-right (high X in RAS -> flipped to low X / negative L in LPS)
    liver = ((ii - 24) ** 2 / 7.0**2 + (jj - 18) ** 2 / 6.0**2 + (kk - 10) ** 2 / 5.0**2) <= 1.0
    tumor = ((ii - 26) ** 2 + (jj - 18) ** 2 + (kk - 10) ** 2) <= 2.2**2
    pv = ((ii - 23) ** 2 + (jj - 16) ** 2 <= 1.5**2) & (kk >= 7) & (kk <= 13)
    hv_ivc = ((ii - 21) ** 2 + (jj - 15) ** 2 <= 1.5**2) & (kk >= 5) & (kk <= 15)

    seg[liver] = 1
    seg[pv] = 5
    seg[hv_ivc] = 6
    seg[tumor] = 2

    ct_path = tmp_path / "ct_ras.nii.gz"
    mask_path = tmp_path / "mask_ras.nii.gz"
    out_json = tmp_path / "patient.lpanatomy.json"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))
    nib.save(nib.Nifti1Image(seg, affine), str(mask_path))

    payload = export_lus_anatomy_rle(
        ct_path,
        mask_path,
        out_json,
        input_type="nifti",
        reviewed=True,
        label_schema="liver3d-organs",
        target_spacing_mm=2.0,
    )
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema"] == ANATOMY_RLE_SCHEMA
    assert loaded["coordinate_system"] == "DICOM-LPS-mm"
    assert loaded["reviewed"] is True
    assert loaded["ct_pixels_included"] is False
    assert loaded["clinical_validated"] is False
    assert loaded["planning_grid"]["spacing_mm"] == 2.0

    g_shape = tuple(loaded["planning_grid"]["shape"])
    for req in ("body", "liver", "tumor", "portal_vein"):
        assert req in loaded["structures"]
        decoded = _decode_rle(loaded["structures"][req]["runs"], g_shape)
        assert int(decoded.sum()) == loaded["structures"][req]["voxels"] > 0

    assert "ribs" in loaded["structures"]
    ribs_mask = _decode_rle(loaded["structures"]["ribs"]["runs"], g_shape)
    # In LPS, +Y is Posterior; anterior ribs must sit on the anterior half (low j).
    assert float(np.argwhere(ribs_mask)[:, 1].mean()) < g_shape[1] * 0.5

    assert len(loaded["lesions"]) >= 1
    assert loaded["lesions"][0]["id"] == "lesion-001"
    # Tumor was on patient right (low X in RAS -> low X in LPS -> negative LPS.x)
    assert loaded["lesions"][0]["centroid_lps_mm"][0] < 0


def test_export_8bit_stack_flips_z_to_superior(tmp_path: Path):
    # deidentify.py stores (X=+L, Y=+P, Z=Superior->Inferior=-S).
    shape = (30, 30, 12)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    ct = np.zeros(shape, dtype=np.uint8)
    seg = np.zeros(shape, dtype=np.uint8)

    ii, jj, kk = np.mgrid[0:30, 0:30, 0:12]
    body = ((ii - 15) ** 2 + (jj - 15) ** 2) <= 10**2
    ct[body] = 140
    liver = ((ii - 12) ** 2 / 5.0**2 + (jj - 14) ** 2 / 4.0**2 + (kk - 4) ** 2 / 3.0**2) <= 1.0
    # Place tumor near k=2 (Superior in 8-bit stack)
    tumor = ((ii - 12) ** 2 + (jj - 14) ** 2 + (kk - 2) ** 2) <= 1.5**2
    pv = (ii == 13) & (jj == 15) & (kk >= 2) & (kk <= 6)
    seg[liver] = 1
    seg[pv] = 5
    seg[tumor] = 2

    ct_path = tmp_path / "vol_8bit.nii.gz"
    mask_path = tmp_path / "seg_8bit.nii.gz"
    out_json = tmp_path / "out_8bit.lpanatomy.json"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))
    nib.save(nib.Nifti1Image(seg, affine), str(mask_path))

    with pytest.raises(ValueError, match="target_spacing_mm"):
        export_lus_anatomy_rle(ct_path, mask_path, out_json, input_type="2d_image_stack_8bit",
                               reviewed=True, label_schema="liver3d-organs", target_spacing_mm=2.0)
    assert not out_json.exists()
    payload = export_lus_anatomy_rle(
        ct_path,
        mask_path,
        out_json,
        input_type="2d_image_stack_8bit",
        reviewed=True,
        label_schema="liver3d-organs",
        target_spacing_mm=1.0,
    )
    assert payload["structures"]["portal_vein"]["voxels"] > 0
    # After flipping Z to +S, k=2 (superior end) becomes positive LPS.z (+S)
    assert payload["lesions"][0]["centroid_lps_mm"][2] > 0


def test_flask_export_lus_endpoint_gate(tmp_path: Path, monkeypatch):
    import app as flask_app

    monkeypatch.setattr(flask_app, "RUNS_DIR", tmp_path)
    job_dir = tmp_path / "job123"
    job_dir.mkdir()
    shape = (20, 20, 10)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    ct = np.full(shape, 50.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[4:16, 4:16, 2:8] = 1
    seg[8:11, 8:11, 4:6] = 2
    seg[6:8, 10:12, 4:6] = 5
    nib.save(nib.Nifti1Image(ct, affine), str(job_dir / "volume_deidentified.nii.gz"))
    nib.save(nib.Nifti1Image(seg, affine), str(job_dir / "segmentation_labels.nii.gz"))

    (job_dir / "pipeline_result.json").write_text(json.dumps({"engine_used": "heuristic_8bit"}))
    client = flask_app.app.test_client()
    r_bad = client.post("/api/jobs/job123/export-lus", json={"reviewed": False})
    assert r_bad.status_code == 400

    r_ok = client.post("/api/jobs/job123/export-lus", json={"reviewed": True})
    assert r_ok.status_code == 200
    data = r_ok.get_json()
    assert data["ok"] is True
    assert (job_dir / "lus_patient_anatomy.lpanatomy.json").exists()

    r_dl = client.get(data["download_url"])
    assert r_dl.status_code == 200
