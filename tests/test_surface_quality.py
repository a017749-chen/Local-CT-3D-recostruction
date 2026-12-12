"""Small synthetic fixtures only. No patient data or model downloads."""
import json

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from liver3d.deidentify import deidentify_to_nifti, list_dicom_series
from liver3d.labels import ANATOMY_LABELS, COUINAUD_LABELS
from liver3d.lus_export import export_lus_anatomy_rle
from liver3d.models import _restore_thin_margin
from liver3d.reconstruct import _mesh_in_voxels, reconstruct_3d_from_nifti


def save(path, data, affine, schema=""):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.header["intent_name"] = schema
    nib.save(image, path)
    return path


@pytest.mark.parametrize("kind", ["thin", "curved", "liver"])
def test_surface_quality(kind):
    branch = np.zeros((42, 32, 20), bool)
    branch[4:38, 10, 10] = True
    branch[20, 10:28, 10] = True
    branch[20, 10, 2:18] = True
    x, y, z = np.indices(branch.shape)
    if kind == "curved":
        branch = ((y - 14 - 5 * np.sin(x / 6))**2 + (z - 10)**2 <= 2.5**2) & (x > 3) & (x < 38)
    if kind == "liver":
        branch = ((x - 21) / 18)**2 + ((y - 16) / 13)**2 + ((z - 10) / 7)**2 <= 1
    original = branch.copy()
    affine = np.diag([0.8, 1.2, 4.0, 1.0])
    v, f = _mesh_in_voxels(branch, 3, 1, affine, False)
    smooth, faces = _mesh_in_voxels(branch, 3, 1, affine)
    assert np.array_equal(faces, f)
    assert np.array_equal(branch, original)
    assert np.linalg.norm(v - smooth, axis=1).max() <= 0.400001
    assert np.linalg.norm((v - smooth) @ affine[:3, :3].T, axis=1).max() <= 0.320001
    if kind == "thin":
        assert smooth[:, 0].min() < 4 and smooth[:, 0].max() > 37
        assert smooth[:, 1].max() > 27 and smooth[:, 2].max() > 17

    def roughness(vertices):
        vertices = vertices @ affine[:3, :3].T
        a, b, c = vertices[f].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        edges = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2]))
        edges.sort(axis=1)
        order = np.lexsort(edges.T)
        adjacent = np.tile(normals, (3, 1))[order]
        jump = np.linalg.norm(adjacent[::2] - adjacent[1::2], axis=1)
        return jump.mean(), np.sqrt(np.mean(jump**2)), np.quantile(jump, .95)

    before, after = roughness(v), roughness(smooth)
    # Rounding sharp junctions also introduces small bends on initially flat faces.
    # Check RMS and the sharpest 5% on all meshes, mean also on curved surfaces.
    assert after[1] < before[1] and after[2] < before[2]
    if kind != "thin":
        assert after[0] < before[0]


def test_margin_stops_at_gaps_and_ineligible_pixels():
    candidate = np.zeros((2, 40, 40), bool)
    candidate[0, 10:30, 5:20] = True
    candidate[0, 18, 20:28] = True
    candidate[0, 18, 29] = True
    candidate[1, 18, 20] = True
    core = ndimage.binary_opening(candidate, structure=np.ones((1, 7, 7)))
    restored = _restore_thin_margin(core, candidate)
    assert restored[0, 18, 27] and not restored[0, 18, 29]
    assert not restored[1].any() and not (restored & ~candidate).any()


def test_viewer_geometry_and_source_review(tmp_path, monkeypatch):
    import plotly.graph_objects as go

    affine = np.array([[0, -2, 0.3, 40], [1, 0, 0, -8], [0, 0, 3, 100], [0, 0, 0, 1]])
    layer = np.zeros((28, 30, 14), np.uint8)
    layer[2:24, 4:27, 1:12] = 1
    seg = layer.copy()
    seg[5:10, 8:13, 4:7] = 2
    seg[12, 12, 5] = 5
    ct = save(tmp_path / "ct.nii", layer * 80, affine)
    mask = save(tmp_path / "seg.nii", seg, affine)
    shell = save(tmp_path / "layer.nii", layer, affine)
    figures = []
    monkeypatch.setattr(go.Figure, "write_html", lambda self, *a, **kw: figures.append(self))
    summary = reconstruct_3d_from_nifti(ct, mask, tmp_path, expected_labels=(1, 2, 4, 5),
                                        liver_layer_path=shell)
    assert summary["status"] == "review_required"
    assert summary["structures"]["label_1"]["voxels"] == layer.sum()
    lesion = summary["structures"]["label_2"]
    assert lesion["voxels"] == 75
    center = nib.affines.apply_affine(affine, [7, 10, 5])
    assert np.allclose(lesion["centroid_mm_xyz"], center)
    mesh = figures[0].data[0]
    assert np.allclose(np.mean([mesh.x, mesh.y, mesh.z], axis=1), center, atol=0.08)
    assert {v["label_id"] for v in summary["missing_labels"]} == {4, 5}
    assert summary["unrendered_labels"][0]["label_id"] == 5
    pixels = np.asarray(Image.open(summary["slice_review_png"]))
    assert np.any(np.all(pixels == [255, 42, 42], axis=-1))
    assert "LAO" in figures[0].layout.updatemenus[-1].buttons[3].label
    empty = save(tmp_path / "empty.nii", seg * 0, affine)
    assert reconstruct_3d_from_nifti(ct, empty, tmp_path)["status"] == "no_surface"


def test_lps_invariant_to_cyclic_permutation_and_reflection(tmp_path):
    seg = np.zeros((24, 20, 14), np.uint8)
    seg[2:21, 2:18, 1:12] = 1
    seg[6:10, 9:13, 7:10] = 2
    seg[14:17, 6:9, 2:10] = 5
    affine = np.array([[1, 0, 0, 36], [0, 2, 0, -40], [0, 0, 3, -6], [0, 0, 0, 1]])
    orient = np.array([[1, -1], [2, 1], [0, -1]])
    def export(data, matrix):
        ct = save(tmp_path / "ct.nii", data * 0, matrix)
        mask = save(tmp_path / "mask.nii", data, matrix, ANATOMY_LABELS)
        return export_lus_anatomy_rle(ct, mask, tmp_path / "grid.json", reviewed=True, target_spacing_mm=1)
    a = export(seg, affine)
    b = export(nib.orientations.apply_orientation(seg, orient),
               affine @ nib.orientations.inv_ornt_aff(orient, seg.shape))
    assert a["planning_grid"]["shape"] == [24, 40, 42]
    assert a["structures"] == b["structures"]
    assert a["lesions"] == b["lesions"]


def test_couinaud_and_unknown_masks_blocked(tmp_path):
    import app
    job = tmp_path / "case"
    job.mkdir()
    seg = np.zeros((12, 12, 12), np.uint8)
    seg[1:11] = 1
    seg[2:4] = 2
    seg[4:6] = 5
    ct = save(job / "volume_deidentified.nii.gz", seg * 0, np.eye(4))
    mask = save(job / "segmentation_labels.nii.gz", seg, np.eye(4))
    out = job / "output.json"
    with pytest.raises(ValueError, match="無法確認"):
        export_lus_anatomy_rle(ct, mask, out, reviewed=True)
    save(mask, seg, np.eye(4), COUINAUD_LABELS)
    with pytest.raises(ValueError, match="不一致"):
        export_lus_anatomy_rle(ct, mask, out, reviewed=True, label_schema=ANATOMY_LABELS)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(app, "RUNS_DIR", tmp_path)
        result = app.app.test_client().post("/api/jobs/case/export-lus", json={"reviewed": True})
        assert result.status_code == 400 and "肝段" in result.json["error"]
    assert not out.exists()


def test_jpeg_order_profile_and_layer(tmp_path, monkeypatch):
    from liver3d import models, pipeline
    source = tmp_path / "source"
    source.mkdir()
    for index, level in [(1, 80), (10, 180), (2, 120)]:
        Image.new("L", (96, 96), level).save(source / f"{index}.jpg")
    audit = deidentify_to_nifti(source, tmp_path / "reverse", jpeg_slice_order="feet-first")
    image = nib.load(audit["volume_path"])
    assert nib.aff2axcodes(image.affine) == ("L", "P", "I")
    assert list(image.dataobj[48, 48, :]) == [180, 120, 80]
    def fake(body, *args):
        vessel = np.zeros_like(body)
        vessel[:, 36:48, 46] = True
        return {1: body, 5: vessel}
    monkeypatch.setattr(models, "_segment_calibrated_ct_profile", fake)
    monkeypatch.setattr(models, "_segment_legacy_venous_profile", lambda *a: pytest.fail("legacy"))
    out = tmp_path / "job"
    result = pipeline.run_local_pipeline(source, out)
    rec = result["reconstruction"]
    assert list(nib.load(result["deidentification"]["volume_path"]).dataobj[48, 48, :]) == [80, 120, 180]
    assert rec["structures"]["label_5"]["volume_ml"] is None
    assert rec["structures"]["label_1"]["voxels"] == np.asarray(nib.load(rec["liver_layer"]).dataobj).sum()
    assert rec["status"] == "review_required"
    assert nib.load(out / "segmentation_labels.nii.gz").header["intent_name"].item() == ANATOMY_LABELS.encode()


def test_multi_dicom_series_explicit_selection(tmp_path):
    import app
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    src = tmp_path / "dicom"
    src.mkdir()
    study = generate_uid()
    uids = [generate_uid(), generate_uid()]
    for i, uid in enumerate(uids):
        for z in range(3):
            path = src / f"scan{i}-{z}.ima"
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
            ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
            ds.Modality, ds.SeriesInstanceUID, ds.StudyInstanceUID = "CT", uid, study
            ds.SeriesDescription = f"test-{i}"
            ds.ImagePositionPatient = [0, 0, z * 2]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.PixelSpacing = [1, 1]
            ds.Rows = ds.Columns = 16
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.SamplesPerPixel, ds.PixelRepresentation = 1, 1
            ds.BitsStored, ds.BitsAllocated, ds.HighBit = 16, 16, 15
            ds.PixelData = np.full((16, 16), 100 + i, dtype="<i2").tobytes()
            ds.save_as(path, enforce_file_format=True)
    assert len(list_dicom_series(src)) == 2
    response = app.app.test_client().post("/api/reconstruct", json={"input_path": str(src)})
    assert response.status_code == 400 and len(response.json["series"]) == 2
    out = tmp_path / "job"
    with pytest.raises(ValueError, match="多個"):
        deidentify_to_nifti(src, out)
    with pytest.raises(ValueError, match="找不到"):
        deidentify_to_nifti(src, out, dicom_series_uid="invalid")
    audit = deidentify_to_nifti(src, out, dicom_series_uid=uids[1])
    assert np.asarray(nib.load(audit["volume_path"]).dataobj).mean() == 101
    assert uids[1] not in json.dumps(audit)
