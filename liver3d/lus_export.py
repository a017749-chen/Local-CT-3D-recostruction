"""Export reviewed 3D segmentations into the `liverplan/anatomy-rle-1` JSON contract for LUS-Ablation 3D Planner."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from geometry_guard import require_same_grid
from liver3d.deidentify import _compute_body_mask_2d

ANATOMY_RLE_SCHEMA = "liverplan/anatomy-rle-1"
ANATOMY_SCHEMA = "liverplan/anatomy-1"
RLE_ENCODING = "binary-flat-c-order-runs-v1"


def encode_rle_binary(mask_bool: np.ndarray) -> dict[str, Any]:
    """Encode a 3D boolean mask as sorted flat C-order `[start, length, ...]` runs."""
    arr = np.asarray(mask_bool, dtype=bool)
    flat = np.ascontiguousarray(arr).ravel(order="C")
    voxels = int(flat.sum())
    digest = hashlib.sha256(np.packbits(flat).tobytes()).hexdigest()

    if voxels == 0:
        return {
            "encoding": RLE_ENCODING,
            "runs": [],
            "voxels": 0,
            "mask_sha256": digest,
        }

    padded = np.empty(flat.size + 2, dtype=np.uint8)
    padded[0] = 0
    padded[1:-1] = flat.astype(np.uint8)
    padded[-1] = 0
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    lengths = ends - starts

    runs: list[int] = []
    for s, length in zip(starts.tolist(), lengths.tolist()):
        runs.append(int(s))
        runs.append(int(length))

    return {
        "encoding": RLE_ENCODING,
        "runs": runs,
        "voxels": voxels,
        "mask_sha256": digest,
    }


def _largest_cc_3d(mask: np.ndarray) -> np.ndarray:
    lbl, count = ndimage.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(sizes.argmax())


def _keep_cc_min_voxels(mask: np.ndarray, min_voxels: int = 15) -> np.ndarray:
    lbl, count = ndimage.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return (sizes >= min_voxels)[lbl]


def _extract_body_mask(ct: np.ndarray, seg: np.ndarray, input_type: str) -> np.ndarray:
    if input_type == "2d_image_stack_8bit":
        # (X, Y, Z) -> (Z, Y, X) for slice-wise trunk extraction without table pad
        ct_zyx = np.transpose(ct, (2, 1, 0))
        body_zyx = np.array([_compute_body_mask_2d(ct_zyx[z]) for z in range(ct_zyx.shape[0])], dtype=bool)
        body = np.transpose(body_zyx, (2, 1, 0))
    else:
        if float(np.min(ct)) < -500.0:
            raw_fg = ct > -300.0
        else:
            raw_fg = ct > float(np.percentile(ct, 15.0))
        filled = ndimage.binary_fill_holes(raw_fg)
        body = _largest_cc_3d(filled)

    if not np.any(body):
        body = np.ones_like(seg, dtype=bool)
    body |= ndimage.binary_dilation(seg > 0, iterations=2)
    return body


def _extract_optional_ribs(
    ct: np.ndarray,
    seg: np.ndarray,
    body: np.ndarray,
    spacings_mm: tuple[float, float, float],
    input_type: str,
) -> np.ndarray | None:
    if input_type == "2d_image_stack_8bit":
        return None
    if float(np.min(ct)) >= -500.0 or float(np.max(ct)) < 250.0:
        return None

    min_xy_mm = max(0.3, min(spacings_mm[0], spacings_mm[1]))
    erode_iters = max(2, int(round(28.0 / min_xy_mm)))
    inner_body = np.array([ndimage.binary_erosion(body[:, :, k], iterations=erode_iters) for k in range(body.shape[2])])
    inner_body = np.moveaxis(inner_body, 0, 2)
    body_ring = body & (~inner_body)

    # Exclude posterior-medial spine corridor (in LPS: +Y posterior, centered X)
    nx, ny, _ = ct.shape
    ii, jj = np.mgrid[0:nx, 0:ny]
    spine_corridor = (jj > int(ny * 0.62)) & (np.abs(ii - nx * 0.5) < max(6.0, 28.0 / spacings_mm[0]))
    ribs_cand = (ct >= 220.0) & body_ring & (~(seg > 0)) & (~spine_corridor[:, :, None])
    ribs = _keep_cc_min_voxels(ribs_cand, min_voxels=15)
    return ribs if np.any(ribs) else None


def _reorient_to_lps(
    arr: np.ndarray,
    affine: np.ndarray,
    spacings_mm: tuple[float, float, float],
    input_type: str,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Reorient 3D volume axes to canonical DICOM LPS (+i=+L, +j=+P, +k=+S)."""
    if input_type == "2d_image_stack_8bit":
        # deidentify.py stores (col=+L, row=+P, slice_idx=Superior->Inferior=-S).
        return np.ascontiguousarray(arr[:, :, ::-1]), spacings_mm

    io_ornt = nib.orientations.io_orientation(affine)
    lps_ornt = nib.orientations.axcodes2ornt(("L", "P", "S"))
    xform = nib.orientations.ornt_transform(io_ornt, lps_ornt)
    reoriented = nib.orientations.apply_orientation(arr, xform)
    perm = xform[:, 0].astype(int)
    new_spacings = (
        float(spacings_mm[int(perm[0])]),
        float(spacings_mm[int(perm[1])]),
        float(spacings_mm[int(perm[2])]),
    )
    return np.ascontiguousarray(reoriented), new_spacings


def _resample_mask_isotropic(
    mask_bool: np.ndarray,
    zoom_factors: tuple[float, float, float],
    target_shape: tuple[int, int, int] | None = None,
) -> np.ndarray:
    zoomed = ndimage.zoom(mask_bool.astype(np.uint8), zoom_factors, order=0) > 0
    if target_shape is not None and zoomed.shape != target_shape:
        out = np.zeros(target_shape, dtype=bool)
        sx = min(zoomed.shape[0], target_shape[0])
        sy = min(zoomed.shape[1], target_shape[1])
        sz = min(zoomed.shape[2], target_shape[2])
        out[:sx, :sy, :sz] = zoomed[:sx, :sy, :sz]
        return out
    return zoomed


def export_lus_anatomy_rle(
    ct_nifti_path: str | Path,
    mask_nifti_path: str | Path,
    output_json_path: str | Path,
    *,
    input_type: str = "nifti",
    reviewed: bool = False,
    target_spacing_mm: float = 2.0,
) -> dict[str, Any]:
    """
    Export reviewed segmentation masks (no CT pixels) into `liverplan/anatomy-rle-1`
    JSON compatible with `lus-ablation-planner`'s `PatientAnatomyContext`.
    """
    if reviewed is not True:
        raise ValueError(
            "必須先於 3D 檢視器人工覆核分割結果並確認（reviewed=True），才可匯出 LUS 規劃解剖檔。"
        )
    if not (0.0 < float(target_spacing_mm) <= 10.0):
        raise ValueError("target_spacing_mm 必須介於 (0, 10] mm 之間。")

    ct_img = nib.load(str(ct_nifti_path))
    seg_img = nib.load(str(mask_nifti_path))
    require_same_grid(ct_img.shape, ct_img.affine, seg_img.shape, seg_img.affine)

    ct = np.asarray(ct_img.dataobj, dtype=np.float32)
    seg = np.asarray(seg_img.dataobj, dtype=np.int32)
    dx, dy, dz = [float(v) for v in ct_img.header.get_zooms()[:3]]

    liver_raw = np.isin(seg, (1, 2, 3))
    tumor_raw = np.isin(seg, (2, 3))
    pv_raw = seg == 5
    hv_ivc_raw = seg == 6

    if not np.any(liver_raw):
        raise ValueError("分割結果缺少肝臟（label 1），無法匯出。")
    if not np.any(tumor_raw):
        raise ValueError("分割結果缺少腫瘤病灶（label 2/3），無法匯出。")
    if not (np.any(pv_raw) or np.any(hv_ivc_raw)):
        raise ValueError("分割結果缺少門靜脈或肝靜脈／IVC 血管通道（label 5/6），無法匯出。")

    body_raw = _extract_body_mask(ct, seg, input_type)

    # Reorient CT + masks into canonical DICOM LPS (+i=+L, +j=+P, +k=+S)
    ct_lps, lps_spacings = _reorient_to_lps(ct, ct_img.affine, (dx, dy, dz), input_type)
    seg_lps, _ = _reorient_to_lps(seg, ct_img.affine, (dx, dy, dz), input_type)
    body_lps, _ = _reorient_to_lps(body_raw.astype(np.uint8), ct_img.affine, (dx, dy, dz), input_type)
    liver_lps, _ = _reorient_to_lps(liver_raw.astype(np.uint8), ct_img.affine, (dx, dy, dz), input_type)
    tumor_lps, _ = _reorient_to_lps(tumor_raw.astype(np.uint8), ct_img.affine, (dx, dy, dz), input_type)
    pv_lps, _ = _reorient_to_lps(pv_raw.astype(np.uint8), ct_img.affine, (dx, dy, dz), input_type)
    hv_ivc_lps, _ = _reorient_to_lps(hv_ivc_raw.astype(np.uint8), ct_img.affine, (dx, dy, dz), input_type)

    body_lps_b = body_lps > 0
    ribs_lps = _extract_optional_ribs(ct_lps, seg_lps, body_lps_b, lps_spacings, input_type)

    # Crop to body tight bounding box (+2 voxels padding)
    coords = np.argwhere(body_lps_b)
    pad = 2
    lo = np.maximum(0, coords.min(axis=0) - pad)
    hi = np.minimum(np.array(body_lps_b.shape), coords.max(axis=0) + pad + 1)
    slc = (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))

    s = float(target_spacing_mm)
    zoom = (lps_spacings[0] / s, lps_spacings[1] / s, lps_spacings[2] / s)

    body_iso = _resample_mask_isotropic(body_lps_b[slc], zoom)
    target_shape = body_iso.shape
    liver_iso = _resample_mask_isotropic(liver_lps[slc] > 0, zoom, target_shape)
    tumor_iso = _resample_mask_isotropic(tumor_lps[slc] > 0, zoom, target_shape)
    pv_iso = _resample_mask_isotropic(pv_lps[slc] > 0, zoom, target_shape)
    hv_ivc_iso = _resample_mask_isotropic(hv_ivc_lps[slc] > 0, zoom, target_shape)
    ribs_iso = (
        _resample_mask_isotropic(ribs_lps[slc], zoom, target_shape) if ribs_lps is not None else None
    )

    if not np.any(tumor_iso):
        # Preserve sub-voxel tumor at nearest resampled centroid index
        t_pts = np.argwhere(tumor_lps[slc] > 0).mean(axis=0)
        ti = min(target_shape[0] - 1, max(0, int(round(t_pts[0] * zoom[0]))))
        tj = min(target_shape[1] - 1, max(0, int(round(t_pts[1] * zoom[1]))))
        tk = min(target_shape[2] - 1, max(0, int(round(t_pts[2] * zoom[2]))))
        tumor_iso[ti, tj, tk] = True

    # Post-zoom topological invariants
    liver_iso |= tumor_iso
    liver_inner = ndimage.binary_erosion(liver_iso, iterations=1)
    if not np.any(liver_inner):
        liver_inner = liver_iso
    hv_iso = hv_ivc_iso & liver_inner
    ivc_iso = hv_ivc_iso & (~hv_iso)
    if np.any(hv_ivc_iso) and not np.any(ivc_iso) and not np.any(hv_iso):
        ivc_iso = hv_ivc_iso

    body_iso |= ndimage.binary_dilation(liver_iso | pv_iso | hv_iso | ivc_iso, iterations=1)

    nx, ny, nz = target_shape
    origin_lps_mm = [
        round(-0.5 * (nx - 1) * s, 3),
        round(-0.5 * (ny - 1) * s, 3),
        round(-0.5 * (nz - 1) * s, 3),
    ]
    affine_lps_mm = [
        [s, 0.0, 0.0, origin_lps_mm[0]],
        [0.0, s, 0.0, origin_lps_mm[1]],
        [0.0, 0.0, s, origin_lps_mm[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]

    structures: dict[str, dict[str, Any]] = {
        "body": encode_rle_binary(body_iso),
        "liver": encode_rle_binary(liver_iso),
        "tumor": encode_rle_binary(tumor_iso),
    }
    if np.any(pv_iso):
        structures["portal_vein"] = encode_rle_binary(pv_iso)
    if np.any(hv_iso):
        structures["hepatic_vein"] = encode_rle_binary(hv_iso)
    if np.any(ivc_iso):
        structures["ivc"] = encode_rle_binary(ivc_iso)
    if ribs_iso is not None and np.any(ribs_iso):
        structures["ribs"] = encode_rle_binary(ribs_iso)

    # Lesion metadata sorted largest first
    lbl_t, cnt_t = ndimage.label(tumor_iso)
    sizes_t = np.bincount(lbl_t.ravel())
    lesions: list[dict[str, Any]] = []
    voxel_ml = (s**3) / 1000.0
    comp_ids = sorted(range(1, cnt_t + 1), key=lambda cid: int(sizes_t[cid]), reverse=True)
    for idx, cid in enumerate(comp_ids, start=1):
        pts = np.argwhere(lbl_t == cid)
        ci, cj, ck = pts.mean(axis=0)
        lesions.append(
            {
                "id": f"lesion-{idx:03d}",
                "ml": round(float(sizes_t[cid]) * voxel_ml, 3),
                "centroid_lps_mm": [
                    round(float(origin_lps_mm[0] + ci * s), 2),
                    round(float(origin_lps_mm[1] + cj * s), 2),
                    round(float(origin_lps_mm[2] + ck * s), 2),
                ],
            }
        )

    fp_hasher = hashlib.sha256()
    fp_hasher.update(f"{nx},{ny},{nz},{s}".encode("utf-8"))
    for key in sorted(structures.keys()):
        fp_hasher.update(f"{key}:{structures[key]['mask_sha256']}".encode("utf-8"))
    volume_fingerprint = fp_hasher.hexdigest()[:24]

    payload: dict[str, Any] = {
        "schema": ANATOMY_RLE_SCHEMA,
        "anatomy_schema": ANATOMY_SCHEMA,
        "coordinate_system": "DICOM-LPS-mm",
        "volume_fingerprint": volume_fingerprint,
        "reviewed": True,
        "ct_pixels_included": False,
        "authoritative_geometry": "binary masks on planning_grid reconstructed from RLE",
        "planning_grid": {
            "shape": [int(nx), int(ny), int(nz)],
            "spacing_mm": s,
            "origin_lps_mm": origin_lps_mm,
            "affine_lps_mm": affine_lps_mm,
        },
        "structures": structures,
        "lesions": lesions,
        "provenance": {
            "provider": "liver-3d-nnunet",
            "input_type": input_type,
            "purpose": "de-identified reviewed binary segmentation bridge to LUS-Ablation planner",
        },
        "clinical_validated": False,
    }

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload
