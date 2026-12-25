"""End-to-end local pipeline: De-identify -> Segment (TotalSegmentator or 8-bit fallback) -> 3D Reconstruct."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib

from geometry_guard import require_same_grid
from liver3d.deidentify import deidentify_to_nifti
from liver3d.models import predict_with_totalsegmentator, segment_8bit_ct_heuristic
from liver3d.labels import COUINAUD_LABELS, COUINAUD_TUMOR, run_label_schema
from liver3d.reconstruct import COUINAUD_LABEL_STYLES, DEFAULT_LABEL_STYLES, reconstruct_3d_from_nifti

TOTAL_LABELS = (1, 4, 5, 6, 7)
EXPECTED = {
    "total": TOTAL_LABELS, "total_fast": TOTAL_LABELS,
    "liver_combo": TOTAL_LABELS + (2, 9), "liver_vessels": (2, 9),
    "liver_lesions": TOTAL_LABELS + (2,), "liver_segments": tuple(range(1, 9)),
    "liver_flr": tuple(range(1, 9)) + (COUINAUD_TUMOR,),
}


def run_local_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    engine: str = "auto",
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
      2. Segmentation via `totalsegmentator` (CT default) or `heuristic_8bit` (8-bit JPG/PNG)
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
    schema = run_label_schema(chosen_engine, totalseg_task)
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
        "jpeg_profile": jpeg_profile if chosen_engine == "heuristic_8bit" else None,
        "totalseg_task": totalseg_task if chosen_engine == "totalsegmentator" else None,
        "deidentification": deid_audit,
        "reconstruction": summary,
    }
    (out / "pipeline_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
