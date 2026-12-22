"""Future liver remnant (FLR) from a reviewed Couinaud segmentation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np

from liver3d.labels import COUINAUD_LABELS, COUINAUD_TUMOR, embedded_schema
from liver3d.spatial import source_ras_affine

FLR_SCHEMA = "liver3d/flr-1"
SEGMENTS = tuple(range(1, 9))
FLR_TASKS = ("liver_flr", "liver_segments")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_resected(values: Iterable[Any]) -> tuple[int, ...]:
    """Accept whole Couinaud segments only. Wedge and split-segment resections are not modelled."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError("請以清單提供要切除的肝段。")
    values = list(values)
    if any(isinstance(v, bool) or not isinstance(v, int) or v not in SEGMENTS for v in values):
        raise ValueError("肝段編號只能是 1 到 8 的整數。")
    resected = tuple(sorted(set(values)))
    if not resected:
        raise ValueError("請至少選擇一個要切除的肝段。")
    if len(resected) == len(SEGMENTS):
        raise ValueError("八個肝段全部切除，沒有殘餘肝可計算。")
    return resected


def compute_flr(
    mask_path: str | Path,
    resected: Iterable[Any],
    *,
    tumor_segmented: bool,
    measured: bool,
) -> dict[str, Any]:
    """
    FLR% = non-tumour voxels in the remaining segments / non-tumour voxels in all segments.

    The denominator is the *measured* non-tumour liver. It is not a standardised FLR,
    which would use a liver volume estimated from body surface area.
    """
    selected = parse_resected(resected)
    image = nib.load(str(mask_path))
    if embedded_schema(image.header) != COUINAUD_LABELS:
        raise ValueError("FLR 需要肝段遮罩。請以 liver_flr 或 liver_segments 任務重新分割。")

    labels = np.asarray(image.dataobj).astype(np.int32)
    counts = np.bincount(labels.ravel(), minlength=COUINAUD_TUMOR + 1)
    segment_voxels = {s: int(counts[s]) for s in SEGMENTS}
    tumor_voxels = int(counts[COUINAUD_TUMOR])
    remaining = tuple(s for s in SEGMENTS if s not in selected)
    total = sum(segment_voxels.values())
    remnant = sum(segment_voxels[s] for s in remaining)
    if total == 0 or remnant == 0:
        raise ValueError("保留的肝段沒有任何體素，無法計算 FLR。請先核對肝段分割。")

    voxel_ml = abs(np.linalg.det(source_ras_affine(image, "nifti")[:3, :3])) / 1000.0

    def ml(voxels: int) -> float | None:
        return round(voxels * voxel_ml, 1) if measured else None

    missing = [s for s in SEGMENTS if segment_voxels[s] == 0]
    warnings = []
    if missing:
        warnings.append("沒有分割到 " + "、".join(f"S{s}" for s in missing) + "，比例可能失真。")
    if not tumor_segmented:
        warnings.append("這次沒有分割腫瘤，分母與殘餘肝都未扣除腫瘤體積。")
    elif tumor_voxels == 0:
        warnings.append("沒有分割到腫瘤，分母與殘餘肝都未扣除腫瘤體積。")
    if not measured:
        warnings.append("來源影像的尺度未確認，只提供比例，不提供毫升數。")

    return {
        "schema": FLR_SCHEMA,
        "status": "draft_requires_physician_review",
        "clinical_validated": False,
        "resected_segments": list(selected),
        "remaining_segments": list(remaining),
        "flr_percent": round(100.0 * remnant / total, 1),
        "flr_ml": ml(remnant),
        "resected_nontumor_ml": ml(total - remnant),
        "nontumor_liver_ml": ml(total),
        "tumor_ml": ml(tumor_voxels) if tumor_segmented else None,
        "tumor_excluded": tumor_segmented and tumor_voxels > 0,
        "denominator": "measured_nontumor_liver",
        "standardized_flr": False,
        "segment_nontumor_ml": {f"S{s}": ml(v) for s, v in segment_voxels.items()},
        "missing_segments": missing,
        "segmentation_sha256": file_sha256(mask_path),
        "warnings": warnings,
    }


def write_flr_report(job_dir: str | Path, resected: Iterable[Any]) -> dict[str, Any]:
    """Compute FLR for a finished run and store it next to the segmentation it came from."""
    job = Path(job_dir)
    result_path = job / "pipeline_result.json"
    mask_path = job / "segmentation_labels.nii.gz"
    if not result_path.is_file() or not mask_path.is_file():
        raise ValueError("這次重建沒有完成，無法計算 FLR。")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    report = compute_flr(
        mask_path, resected,
        tumor_segmented=result.get("totalseg_task") == "liver_flr",
        measured=result["reconstruction"]["geometry_source"] == "image_header",
    )
    (job / "flr_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
