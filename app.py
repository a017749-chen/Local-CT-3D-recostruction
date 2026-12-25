"""Local Flask Web UI for de-identification, segmentation, 3D viewing, FLR, and physician review."""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request, send_file

from liver3d.flr import write_flr_report
from liver3d.lus_export import export_lus_anatomy_rle
from liver3d.models import (
    TOTALSEG_TASKS,
    ensure_totalseg_weights,
    list_totalseg_models,
)
from liver3d.deidentify import list_dicom_series
from liver3d.pipeline import run_local_pipeline
from liver3d.review import ISSUES, OUTCOMES, append_review, summarize_reviews

APP_ROOT = Path(__file__).resolve().parent
RUNS_DIR = APP_ROOT / "local_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


@app.route("/")
def index():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU 模式 (未偵測到 CUDA GPU)"
    return render_template(
        "index.html",
        gpu_name=gpu_name,
        cuda_available=torch.cuda.is_available(),
        totalseg_models=list_totalseg_models(),
        totalseg_tasks=TOTALSEG_TASKS,
        review_outcomes=OUTCOMES,
        review_issues=ISSUES,
    )


@app.route("/api/models", methods=["GET"])
def api_models():
    return jsonify(
        {
            "totalseg_models": list_totalseg_models(),
            "cuda_available": torch.cuda.is_available(),
        }
    )


@app.route("/api/totalseg/download", methods=["POST"])
def api_download_totalseg():
    payload = request.get_json(silent=True) or {}
    preset = str(payload.get("task_preset", "liver_combo"))
    try:
        status = ensure_totalseg_weights(preset)
        return jsonify({"ok": True, "task_preset": preset, "status": status, "totalseg_models": list_totalseg_models()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


def _run_job(
    job_id: str,
    input_path: str,
    engine: str,
    totalseg_task: str,
    device: str,
    xy_mm: float,
    z_mm: float,
    options: dict,
):
    out_dir = RUNS_DIR / job_id
    try:
        res = run_local_pipeline(
            input_path=input_path,
            output_dir=out_dir,
            engine=engine,
            totalseg_task=totalseg_task,
            device=device,
            xy_spacing_mm=xy_mm,
            z_spacing_mm=z_mm,
            **options,
        )
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "done", "result": res, "viewer_url": f"/runs/{job_id}/viewer"}
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "error", "error": str(exc)}


@app.route("/api/reconstruct", methods=["POST"])
def api_reconstruct():
    payload = request.get_json(silent=True) or {}
    input_path = str(payload.get("input_path", "")).strip()
    if not input_path or not Path(input_path).exists():
        return jsonify({"ok": False, "error": f"找不到輸入路徑：{input_path}"}), 400

    engine = payload.get("engine", "auto")
    totalseg_task = str(payload.get("totalseg_task", "liver_combo"))
    device = payload.get("device", "auto")
    try:
        xy_mm = float(payload.get("xy_spacing_mm", 0.703))
        z_mm = float(payload.get("z_spacing_mm", 5.0))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="請確認像素間距及層距。"), 400
    options = {
        "dicom_series_uid": payload.get("dicom_series_uid") or None,
        "jpeg_slice_order": payload.get("jpeg_slice_order", "head-first"),
        "jpeg_profile": payload.get("jpeg_profile", "standard"),
        "smooth": payload.get("smooth", True) is True,
    }
    if not options["dicom_series_uid"] and Path(input_path).is_dir():
        try:
            series = list_dicom_series(input_path)
        except RuntimeError:
            return jsonify(ok=False, error="無法讀取 DICOM 序列。"), 400
        if len(series) > 1:
            return jsonify(ok=False, series=series, error="請選擇 DICOM 序列後再次開始。"), 400

    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running"}

    t = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, engine, totalseg_task, device, xy_mm, z_mm, options),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True, "job_id": job_id})


@app.route("/api/jobs/<job_id>", methods=["GET"])
def api_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"status": "not_found"}), 404
    return jsonify(job)


@app.route("/runs/<job_id>/source-slices")
def serve_source_slices(job_id: str):
    path = RUNS_DIR / job_id / "source_slice_review.png"
    return send_file(path) if path.is_file() else ("No slice review", 404)


@app.route("/runs/<job_id>/viewer")
def serve_viewer(job_id: str):
    html_file = RUNS_DIR / job_id / "3d_liver_tumor_viewer.html"
    if not html_file.exists():
        return "Viewer not found", 404
    return send_file(html_file)


@app.route("/api/jobs/<job_id>/export-lus", methods=["POST"])
def api_export_lus(job_id: str):
    payload = request.get_json(silent=True) or {}
    reviewed = payload.get("reviewed") is True
    if not reviewed:
        return jsonify({"ok": False, "error": "請先勾選人工覆核確認（reviewed=True）再匯出 LUS 規劃解剖檔。"}), 400

    job_dir = RUNS_DIR / job_id
    ct_path = job_dir / "volume_deidentified.nii.gz"
    mask_path = job_dir / "segmentation_labels.nii.gz"
    audit_path = job_dir / "deidentification_audit.json"
    if not ct_path.exists() or not mask_path.exists():
        return jsonify({"ok": False, "error": "找不到重建後的 volume 或 segmentation 檔案。"}), 404

    out_json = job_dir / "lus_patient_anatomy.lpanatomy.json"
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
        input_type = audit.get("input_type", "nifti")
        target_spacing = float(payload.get("target_spacing_mm", 2.0))
        exported = export_lus_anatomy_rle(
            ct_path,
            mask_path,
            out_json,
            input_type=input_type,
            reviewed=True,
            geometry_source=audit.get("geometry_source"),
            target_spacing_mm=target_spacing,
        )
        return jsonify(
            {
                "ok": True,
                "download_url": f"/runs/{job_id}/lus-anatomy.json",
                "volume_fingerprint": exported["volume_fingerprint"],
                "lesions": exported["lesions"],
                "has_ribs": "ribs" in exported["structures"],
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/runs/<job_id>/lus-anatomy.json")
def serve_lus_anatomy(job_id: str):
    json_file = RUNS_DIR / job_id / "lus_patient_anatomy.lpanatomy.json"
    if not json_file.exists():
        return "LUS anatomy JSON not found", 404
    return send_file(
        json_file,
        mimetype="application/json",
        as_attachment=True,
        download_name=f"lus_patient_{job_id}.lpanatomy.json",
    )


def _job_dir(job_id: str) -> Path | None:
    path = RUNS_DIR / job_id
    return path if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id) and path.is_dir() else None


@app.route("/api/jobs/<job_id>/flr", methods=["POST"])
def api_flr(job_id: str):
    job_dir = _job_dir(job_id)
    if job_dir is None:
        return jsonify(ok=False, error="找不到這次重建。"), 404
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(ok=True, flr=write_flr_report(job_dir, payload.get("resected_segments")))
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 400


@app.route("/api/jobs/<job_id>/review", methods=["POST"])
def api_review(job_id: str):
    job_dir = _job_dir(job_id)
    if job_dir is None:
        return jsonify(ok=False, error="找不到這次重建。"), 404
    with JOBS_LOCK:
        running = JOBS.get(job_id, {}).get("status") == "running"
    if running:
        return jsonify(ok=False, error="重建還在執行，完成後再覆核。"), 409
    payload = request.get_json(silent=True)
    try:
        record = append_review(RUNS_DIR, job_dir, payload if isinstance(payload, dict) else {})
        return jsonify(ok=True, review=record)
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 400


@app.route("/api/reviews/summary", methods=["GET"])
def api_review_summary():
    try:
        year = int(request.args.get("year") or datetime.now().year)
        return jsonify(ok=True, **summarize_reviews(RUNS_DIR, year))
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5055"))
    app.run(host="127.0.0.1", port=port, debug=False)
