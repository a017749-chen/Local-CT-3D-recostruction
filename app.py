"""Local Flask Web UI for de-identification, nnU-Net v2 segmentation, and interactive 3D liver/tumor viewing."""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request, send_file

from liver3d.lus_export import export_lus_anatomy_rle
from liver3d.models import (
    AVAILABLE_HF_TASKS,
    TOTALSEG_TASKS,
    ensure_hf_model,
    ensure_totalseg_weights,
    list_local_models,
    list_totalseg_models,
)
from liver3d.deidentify import list_dicom_series
from liver3d.pipeline import run_local_pipeline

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
        models=list_local_models(),
        available_tasks=AVAILABLE_HF_TASKS,
        totalseg_models=list_totalseg_models(),
        totalseg_tasks=TOTALSEG_TASKS,
    )


@app.route("/api/models", methods=["GET"])
def api_models():
    return jsonify(
        {
            "models": list_local_models(),
            "totalseg_models": list_totalseg_models(),
            "cuda_available": torch.cuda.is_available(),
        }
    )


@app.route("/api/models/download", methods=["POST"])
def api_download_model():
    payload = request.get_json(silent=True) or {}
    task = payload.get("task", "liver_segment")
    try:
        model_dir = ensure_hf_model(task)
        return jsonify({"ok": True, "task": task, "path": str(model_dir), "models": list_local_models()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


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
    tasks: tuple[str, ...],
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
            nnunet_tasks=tasks,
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
    tasks = tuple(payload.get("tasks", ["liver_segment", "livertumor_segment"]))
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
        args=(job_id, input_path, engine, tasks, totalseg_task, device, xy_mm, z_mm, options),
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5055"))
    app.run(host="127.0.0.1", port=port, debug=False)
