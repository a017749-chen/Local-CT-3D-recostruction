"""FLR arithmetic, physician review log, and removal of the HVM weights. Synthetic data only."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import app as web
from liver3d import models, pipeline
from liver3d.flr import compute_flr, parse_resected
from liver3d.labels import ANATOMY_LABELS, COUINAUD_LABELS, COUINAUD_TUMOR
from liver3d.review import LOG_NAME

ROOT = Path(__file__).resolve().parent.parent
AFFINE = np.diag([1.0, 2.0, 5.0, 1.0])  # 10 mm3 per voxel


def segment_labels(tumor=True):
    """S1..S8 hold 1000 voxels each (10 mL). The tumour replaces 200 voxels of S8."""
    labels = np.zeros((10, 20, 40), np.uint8)
    for s in range(1, 9):
        labels[:, :, (s - 1) * 5:s * 5] = s
    if tumor:
        labels[:, :4, 35:40] = COUINAUD_TUMOR
    return labels


def save_mask(path, labels, schema=COUINAUD_LABELS, unit="mm", affine=AFFINE):
    image = nib.Nifti1Image(labels, affine)
    image.header.set_xyzt_units(unit)
    image.header["intent_name"] = schema
    nib.save(image, path)
    return path


def make_job(root, name="job1", task="liver_flr", labels=None, geometry="image_header", status="complete"):
    job = root / name
    job.mkdir()
    save_mask(job / "segmentation_labels.nii.gz", segment_labels() if labels is None else labels)
    (job / "pipeline_result.json").write_text(json.dumps({
        "engine_used": "totalsegmentator", "totalseg_task": task, "label_schema": COUINAUD_LABELS,
        "reconstruction": {"geometry_source": geometry, "status": status},
    }), encoding="utf-8")
    return job


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(web, "JOBS", {})
    return web.app.test_client()


def review(**changes):
    return {"case_code": "HBP-001", "reviewer": "Dr A", "outcome": "acceptable",
            "correction_minutes": 0, "issues": [], **changes}


def test_flr_excludes_tumour_from_both_sides(tmp_path):
    mask = save_mask(tmp_path / "m.nii.gz", segment_labels())
    right = compute_flr(mask, [5, 6, 7, 8], tumor_segmented=True, measured=True)
    assert (right["flr_ml"], right["nontumor_liver_ml"], right["tumor_ml"]) == (40.0, 78.0, 2.0)
    assert right["flr_percent"] == 51.3 and right["resected_nontumor_ml"] == 38.0
    assert right["remaining_segments"] == [1, 2, 3, 4] and right["warnings"] == []
    assert right["standardized_flr"] is False and right["clinical_validated"] is False
    # Tumour voxels in a kept segment are not counted as functional remnant either.
    assert compute_flr(mask, [1], tumor_segmented=True, measured=True)["flr_ml"] == 68.0


def test_flr_uses_header_units_and_hides_ml_without_scale(tmp_path):
    metres = AFFINE.copy()
    metres[:3] /= 1000
    mask = save_mask(tmp_path / "m.nii.gz", segment_labels(), unit="meter", affine=metres)
    assert compute_flr(mask, [8], tumor_segmented=True, measured=True)["flr_ml"] == 70.0
    unscaled = compute_flr(mask, [8], tumor_segmented=True, measured=False)
    assert unscaled["flr_ml"] is None and unscaled["flr_percent"] == 89.7
    assert any("尺度" in w for w in unscaled["warnings"])


def test_flr_warns_about_missing_segment_and_tumour(tmp_path):
    labels = segment_labels(tumor=False)
    labels[labels == 1] = 0
    mask = save_mask(tmp_path / "m.nii.gz", labels)
    found = compute_flr(mask, [5], tumor_segmented=True, measured=True)
    assert found["missing_segments"] == [1] and len(found["warnings"]) == 2
    assert found["tumor_excluded"] is False
    skipped = compute_flr(mask, [5], tumor_segmented=False, measured=True)
    assert skipped["tumor_ml"] is None and any("這次沒有分割腫瘤" in w for w in skipped["warnings"])


@pytest.mark.parametrize("bad", [None, [], "5678", 5, [0], [9], [5.0], [True], ["5"], list(range(1, 9))])
def test_resected_segments_are_validated(bad):
    with pytest.raises(ValueError):
        parse_resected(bad)


def test_flr_refuses_other_label_schemas(tmp_path):
    for schema in (ANATOMY_LABELS, ""):
        mask = save_mask(tmp_path / "m.nii.gz", segment_labels(), schema=schema)
        with pytest.raises(ValueError, match="肝段遮罩"):
            compute_flr(mask, [5], tumor_segmented=True, measured=True)


def test_liver_flr_preset_maps_and_runs(tmp_path, monkeypatch, client):
    segments = segment_labels(tumor=False).astype(np.int32)
    vessels = np.zeros_like(segments)
    vessels[:, 5:7, 2:30] = 1       # vessels stay part of their segment
    vessels[:, :4, 35:40] = 2
    merged = models.map_totalseg_labels("liver_flr", segments_arr=segments, vessels_arr=vessels)
    assert np.array_equal(merged, segment_labels())
    with pytest.raises(ValueError, match="vessels_arr"):
        models.map_totalseg_labels("liver_flr", segments_arr=segments)

    def fake(volume, out, **kwargs):
        assert kwargs["task_preset"] == "liver_flr"
        nib.save(nib.Nifti1Image(merged, nib.load(str(volume)).affine), str(out))

    ct = nib.Nifti1Image(np.zeros(merged.shape, np.float32), AFFINE)
    ct.header.set_xyzt_units("mm")
    ct.set_sform(AFFINE, 1)
    nib.save(ct, tmp_path / "ct.nii.gz")
    monkeypatch.setattr(pipeline, "predict_with_totalsegmentator", fake)
    result = pipeline.run_local_pipeline(tmp_path / "ct.nii.gz", tmp_path / "case", totalseg_task="liver_flr")
    structures = result["reconstruction"]["structures"]
    assert "腫瘤" in structures["label_10"]["name"] and "S8" in structures["label_8"]["name"]
    reply = client.post("/api/jobs/case/flr", json={"resected_segments": [5, 6, 7, 8]})
    assert reply.status_code == 200 and reply.json["flr"]["flr_percent"] == 51.3
    stored = json.loads((tmp_path / "case" / "flr_report.json").read_text(encoding="utf-8"))
    assert stored == reply.json["flr"]


def test_flr_endpoint_errors(tmp_path, client):
    make_job(tmp_path)
    (tmp_path / "broken").mkdir()
    assert client.post("/api/jobs/job1/flr", json={"resected_segments": []}).status_code == 400
    assert client.post("/api/jobs/job1/flr").status_code == 400
    assert client.post("/api/jobs/broken/flr", json={"resected_segments": [5]}).status_code == 400
    assert client.post("/api/jobs/absent/flr", json={"resected_segments": [5]}).status_code == 404
    assert client.post("/api/jobs/../flr", json={"resected_segments": [5]}).status_code == 404


@pytest.mark.parametrize("change", [
    {"case_code": "12345678"}, {"case_code": "A123456789"}, {"case_code": "王小明"}, {"case_code": "HBP-19700101"},
    {"case_code": ""}, {"reviewer": " "}, {"reviewer": "x" * 21}, {"outcome": "ok"}, {"correction_minutes": None},
    {"correction_minutes": -1}, {"correction_minutes": True}, {"correction_minutes": "5"},
    {"issues": ["note: free text"]}, {"outcome": "unacceptable"}, {"outcome": "failed"},
])
def test_invalid_reviews_are_not_written(tmp_path, client, change):
    make_job(tmp_path)
    reply = client.post("/api/jobs/job1/review", json=review(**change))
    assert reply.status_code == 400 and reply.json["error"]
    assert not (tmp_path / LOG_NAME).exists()


def test_review_log_and_yearly_summary(tmp_path, client):
    from liver3d.flr import file_sha256
    job = make_job(tmp_path)
    make_job(tmp_path, "empty", status="no_surface")
    (tmp_path / "crashed").mkdir()
    assert client.get("/api/reviews/summary").json["cases"] == 0

    first = client.post("/api/jobs/job1/review", json=review(outcome="unacceptable", issues=["tumor"])).json["review"]
    assert first["segmentation_sha256"] == file_sha256(job / "segmentation_labels.nii.gz")
    # The same case again after correction: the latest entry counts, the first one is kept.
    assert client.post("/api/jobs/job1/review", json=review(case_code="hbp-001", correction_minutes=12)).status_code == 200
    assert client.post("/api/jobs/empty/review", json=review(case_code="HBP-002")).status_code == 400
    failed = review(case_code="HBP-003", outcome="failed")
    assert client.post("/api/jobs/crashed/review", json=failed).json["review"]["segmentation_sha256"] is None
    assert client.post("/api/jobs/crashed/review", json=review(case_code="HBP-004")).status_code == 400

    lines = (tmp_path / LOG_NAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0]) == first
    summary = client.get("/api/reviews/summary").json
    assert summary["cases"] == 2 and summary["acceptable_percent"] == 50.0
    assert summary["outcomes"] == {"acceptable": 1, "unacceptable": 0, "failed": 1}
    assert summary["acceptable_without_correction"] == 0 and summary["median_correction_minutes"] == 12
    assert client.get("/api/reviews/summary?year=1999").json["cases"] == 0
    assert client.get("/api/reviews/summary?year=abc").status_code == 400

    with open(tmp_path / LOG_NAME, "a", encoding="utf-8") as handle:
        handle.write('{"cut off\n')
    damaged = client.get("/api/reviews/summary")
    assert damaged.status_code == 400 and "第 4 行" in damaged.json["error"]


def test_running_job_cannot_be_reviewed(tmp_path, client):
    (tmp_path / "busy").mkdir()
    web.JOBS["busy"] = {"status": "running"}
    assert client.post("/api/jobs/busy/review", json=review(outcome="failed")).status_code == 409


def test_lus_export_reads_the_deidentification_audit(tmp_path, client):
    """A normal run always leaves an audit file; reading it used to raise NameError."""
    labels = np.zeros((20, 20, 10), np.uint8)
    labels[4:16, 4:16, 2:8] = 1
    labels[8:11, 8:11, 4:6] = 2
    labels[6:8, 10:12, 4:6] = 5
    job = tmp_path / "lus"
    job.mkdir()
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    save_mask(job / "segmentation_labels.nii.gz", labels, schema=ANATOMY_LABELS, affine=affine)
    save_mask(job / "volume_deidentified.nii.gz", np.full(labels.shape, 50, np.int16), schema="", affine=affine)
    (job / "deidentification_audit.json").write_text(
        json.dumps({"input_type": "nifti", "geometry_source": "image_header"}), encoding="utf-8")
    reply = client.post("/api/jobs/lus/export-lus", json={"reviewed": True})
    assert reply.status_code == 200, reply.json


def test_removed_weights_cannot_be_selected(tmp_path, client):
    page = client.get("/").get_data(as_text=True)
    assert "HuggingFace" not in page and 'value="nnunet"' not in page
    assert client.post("/api/models/download", json={"task": "liver_segment"}).status_code == 404
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), np.eye(4)), tmp_path / "ct.nii.gz")
    with pytest.raises(ValueError, match="分割引擎"):
        pipeline.run_local_pipeline(tmp_path / "ct.nii.gz", tmp_path / "out", engine="nnunet")
    shipped = [ROOT / "app.py", ROOT / "run_cli.py", ROOT / "templates" / "index.html",
               ROOT / "requirements-local-3d.txt", *(ROOT / "liver3d").glob("*.py")]
    for path in shipped:
        text = path.read_text(encoding="utf-8").lower()
        assert "xunqi" not in text and "huggingface" not in text, path.name
