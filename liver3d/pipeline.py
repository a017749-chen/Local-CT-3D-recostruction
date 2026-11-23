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
from liver3d.reconstruct import COUINAUD_LABEL_STYLES, reconstruct_3d_from_nifti


def run_local_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    engine: str = "auto",
    nnunet_tasks: tuple[str, ...] = ("liver_segment", "livertumor_segment"),
    totalseg_task: str = "liver_combo",
    device: str = "auto",
    xy_spacing_mm: float = 0.703,
    z_spacing_mm: float = 5.0,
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
    )
    vol_nii = Path(deid_audit["volume_path"])

    chosen_engine = engine
    if chosen_engine == "auto":
        chosen_engine = "heuristic_8bit" if deid_audit["input_type"] == "2d_image_stack_8bit" else "totalsegmentator"

    seg_out = out / "segmentation_labels.nii.gz"
    label_styles = None

    if chosen_engine == "heuristic_8bit":
        segment_8bit_ct_heuristic(vol_nii, seg_out)
        recon_title = "本機去識別化 3D 重建模型（8-bit 影像模式 — 肝臟 · 腫瘤 · 膽囊 · 血管）"
    elif chosen_engine == "totalsegmentator":
        predict_with_totalsegmentator(vol_nii, seg_out, task_preset=totalseg_task, device=device)
        recon_title = f"本機 TotalSegmentator CT 3D 重建模型（{totalseg_task}）"
        if totalseg_task == "liver_segments":
            label_styles = COUINAUD_LABEL_STYLES
    elif chosen_engine == "nnunet":
        ct_img = nib.load(str(vol_nii))
        merged = np.zeros(ct_img.shape, dtype=np.uint8)
        for idx, task in enumerate(nnunet_tasks):
            model_dir = ensure_hf_model(task)
            task_mask = out / f"_pred_{task}.nii.gz"
            predict_with_nnunet(vol_nii, model_dir, task_mask, device=device)
            pred_img = nib.load(str(task_mask))
            require_same_grid(ct_img.shape, ct_img.affine, pred_img.shape, pred_img.affine)
            pred_arr = np.asarray(pred_img.dataobj, dtype=np.int32)
            if task == "liver_segment":
                merged[pred_arr > 0] = 1
            elif task == "livertumor_segment":
                merged[pred_arr > 0] = 2
            else:
                merged[pred_arr > 0] = np.clip(pred_arr[pred_arr > 0], 1, 8).astype(np.uint8)
        nib.save(nib.Nifti1Image(merged, ct_img.affine), str(seg_out))
        recon_title = "本機 nnU-Net v2 肝臟與腫瘤 3D 重建模型"
    else:
        raise ValueError(f"Unsupported engine: {chosen_engine}")

    summary = reconstruct_3d_from_nifti(vol_nii, seg_out, out, label_styles=label_styles, title=recon_title)
    result = {
        "engine_used": chosen_engine,
        "totalseg_task": totalseg_task if chosen_engine == "totalsegmentator" else None,
        "deidentification": deid_audit,
        "reconstruction": summary,
    }
    (out / "pipeline_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
