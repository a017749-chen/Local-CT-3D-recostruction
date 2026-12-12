"""End-to-end local pipeline: De-identify -> Segment (nnU-Net v2 or 8-bit fallback) -> 3D Reconstruct."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from geometry_guard import require_same_grid
from liver3d.deidentify import deidentify_to_nifti
from liver3d.models import (
    ensure_hf_model,
    predict_with_nnunet,
    predict_with_totalsegmentator,
    segment_8bit_ct_heuristic,
)
from liver3d.labels import COUINAUD_LABELS, NNUNET_ANATOMY_TASKS, OTHER_LABELS, run_label_schema
from liver3d.reconstruct import COUINAUD_LABEL_STYLES, DEFAULT_LABEL_STYLES, reconstruct_3d_from_nifti

TOTAL_LABELS = (1, 4, 5, 6, 7)
EXPECTED = {
    "total": TOTAL_LABELS, "total_fast": TOTAL_LABELS,
    "liver_combo": TOTAL_LABELS + (2, 9), "liver_vessels": (2, 9),
    "liver_lesions": TOTAL_LABELS + (2,), "liver_segments": tuple(range(1, 9)),
}


def run_local_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    engine: str = "auto",
    nnunet_tasks: tuple[str, ...] = ("liver_segment", "livertumor_segment"),
    totalseg_task: str = "liver_combo",
    device: str = "auto",
    xy_spacing_mm: float = 0.703,
    z_spacing_mm: float = 5.0,
    *,
    dicom_series_uid: str | None = None,
    jpeg_slice_order: str = "head-first",
    jpeg_profile: str = "standard",
    smooth: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete local workflow:
      1. Local de-identification -> `volume_deidentified.nii.gz`
      2. Segmentation via `totalsegmentator` (CT default), `nnunet` (HF MRI/custom), or `heuristic_8bit` (8-bit JPG/PNG)
      3. Grid verification via `geometry_guard.require_same_grid`
      4. 3D Marching Cubes reconstruction + Plotly WebGL HTML viewer
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    deid_audit = deidentify_to_nifti(
        input_path=input_path,
        output_dir=out,
        xy_spacing_mm=xy_spacing_mm,
        z_spacing_mm=z_spacing_mm,
        dicom_series_uid=dicom_series_uid,
        jpeg_slice_order=jpeg_slice_order,
    )
    vol_nii = Path(deid_audit["volume_path"])

    chosen_engine = engine
    if chosen_engine == "auto":
        chosen_engine = "heuristic_8bit" if deid_audit["input_type"] == "2d_image_stack_8bit" else "totalsegmentator"

    layer = out / "liver_layer.nii.gz"
    liver_layer = None
    seg_out = out / "segmentation_labels.nii.gz"
    schema = run_label_schema(chosen_engine, totalseg_task, nnunet_tasks)
    if not schema:
        raise ValueError("請選擇有效的分割引擎與任務。")
    label_styles = DEFAULT_LABEL_STYLES.copy()
    if schema == COUINAUD_LABELS:
        label_styles = COUINAUD_LABEL_STYLES
    expected = (1, 2, 4, 5, 6, 7)

    if chosen_engine == "heuristic_8bit":
        liver_layer = layer
        segment_8bit_ct_heuristic(vol_nii, seg_out, profile=jpeg_profile, liver_layer_path=layer)
        label_styles[2] = ("疑似病灶 (Tumor candidate)", *label_styles[2][1:])
        label_styles[3] = ("次要候選病灶", *label_styles[3][1:])
        label_styles[4] = ("膽囊候選區 (Gallbladder)", *label_styles[4][1:])
        recon_title = "8-bit 影像重建 · 候選輪廓與方向待核對"
    elif chosen_engine == "totalsegmentator":
        if totalseg_task in ("liver_combo", "liver_lesions"):
            liver_layer = layer
        predict_with_totalsegmentator(vol_nii, seg_out, task_preset=totalseg_task, device=device,
                                      liver_layer_path=liver_layer)
        recon_title = f"本機 TotalSegmentator CT 3D 重建模型（{totalseg_task}）"
        expected = EXPECTED[totalseg_task]
        if schema != COUINAUD_LABELS:
            label_styles[5] = ("門靜脈與脾靜脈", *label_styles[5][1:])
            label_styles[6] = ("下腔靜脈 (IVC)", *label_styles[6][1:])
    elif chosen_engine == "nnunet":
        ct_img = nib.load(str(vol_nii))
        merged = np.zeros(ct_img.shape, dtype=np.uint8)
        if schema == OTHER_LABELS and len(nnunet_tasks) != 1:
            raise ValueError("請分開執行不同標籤定義的分割任務。")
        expected = tuple(NNUNET_ANATOMY_TASKS[t] for t in nnunet_tasks if t in NNUNET_ANATOMY_TASKS)
        if schema == COUINAUD_LABELS:
            expected = EXPECTED["liver_segments"]
        if schema == OTHER_LABELS:
            label_styles = {1: (nnunet_tasks[0], "#38bdf8", 0.85, 1)}
        for task in sorted(nnunet_tasks, key=lambda t: NNUNET_ANATOMY_TASKS.get(t, 0)):
            model_dir = ensure_hf_model(task)
            task_mask = out / f"_pred_{task}.nii.gz"
            predict_with_nnunet(vol_nii, model_dir, task_mask, device=device)
            pred_img = nib.load(str(task_mask))
            require_same_grid(ct_img.shape, ct_img.affine, pred_img.shape, pred_img.affine)
            pred_arr = np.asarray(pred_img.dataobj, dtype=np.int32)
            if task == "liver_segment":
                liver_layer = task_mask
                merged[pred_arr > 0] = 1
            elif task == "livertumor_segment":
                merged[pred_arr > 0] = 2
            else:
                merged[pred_arr > 0] = np.clip(pred_arr[pred_arr > 0], 1, 8).astype(np.uint8)
        nib.save(nib.Nifti1Image(merged, ct_img.affine), str(seg_out))
        recon_title = "本機 nnU-Net v2 肝臟與腫瘤 3D 重建模型"
    else:
        raise ValueError(f"Unsupported engine: {chosen_engine}")

    volume = nib.load(vol_nii)
    prediction = nib.load(seg_out)
    require_same_grid(volume.shape, volume.affine, prediction.shape, prediction.affine)
    prediction.header["intent_name"] = schema.encode("ascii")
    prediction.header.set_xyzt_units("mm")
    stamped = out / "_typed_labels.nii.gz"
    nib.save(prediction, stamped)
    stamped.replace(seg_out)
    summary = reconstruct_3d_from_nifti(
        vol_nii, seg_out, out, label_styles=label_styles, title=recon_title,
        expected_labels=expected, input_type=deid_audit["input_type"],
        geometry_source=deid_audit["geometry_source"], smooth=smooth, liver_layer_path=liver_layer,
    )
    result = {
        "engine_used": chosen_engine,
        "label_schema": schema,
        "nnunet_tasks": nnunet_tasks if chosen_engine == "nnunet" else None,
        "jpeg_profile": jpeg_profile if chosen_engine == "heuristic_8bit" else None,
        "totalseg_task": totalseg_task if chosen_engine == "totalsegmentator" else None,
        "deidentification": deid_audit,
        "reconstruction": summary,
    }
    (out / "pipeline_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
