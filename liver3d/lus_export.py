"""Export reviewed 3D segmentations into the `liverplan/anatomy-rle-1` JSON contract for LUS-Ablation 3D Planner."""
from __future__ import annotations

from itertools import product
import hashlib
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from liver3d.labels import require_anatomy_labels
from liver3d.spatial import SLICE_STACK, source_ras_affine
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


def export_lus_anatomy_rle(
    ct_nifti_path: str | Path,
    mask_nifti_path: str | Path,
    output_json_path: str | Path,
    *,
    input_type: str = "nifti",
    reviewed: bool = False,
    label_schema: str | None = None,
    geometry_source: str | None = None,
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
    require_anatomy_labels(mask_nifti_path, seg_img.header, label_schema)
    require_same_grid(ct_img.shape, ct_img.affine, seg_img.shape, seg_img.affine)

    ct = np.asarray(ct_img.dataobj, dtype=np.float32)
    seg = np.asarray(seg_img.dataobj, dtype=np.int32)


    liver_raw = np.isin(seg, (1, 2, 3))
    tumor_raw = np.isin(seg, (2, 3))
    pv_raw = seg == 5
    hv_ivc_raw = seg == 6

    if not np.any(seg == 1):
        raise ValueError("分割結果缺少肝臟（label 1），無法匯出。")
    if not np.any(tumor_raw):
        raise ValueError("分割結果缺少腫瘤病灶（label 2/3），無法匯出。")
    if not (np.any(pv_raw) or np.any(hv_ivc_raw)):
        raise ValueError("分割結果缺少門靜脈或肝靜脈／IVC 血管通道（label 5/6），無法匯出。")

    body_raw = _extract_body_mask(ct, seg, input_type)

    ras = source_ras_affine(ct_img, input_type)
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(ras), nib.orientations.axcodes2ornt(("L", "P", "S"))
    )
    lps = np.diag([-1, -1, 1, 1]) @ ras @ nib.orientations.inv_ornt_aff(orientation, ct.shape)

    def orient(data):
        return nib.orientations.apply_orientation(data, orientation)

    body_lps_b = orient(body_raw)
    ribs_lps = _extract_optional_ribs(
        orient(ct), orient(seg), body_lps_b, nib.affines.voxel_sizes(lps), input_type,
    )
    bounds = ndimage.find_objects(body_lps_b.view(np.uint8), max_label=1)[0]
    lo = np.maximum(0, np.array([axis.start for axis in bounds]) - 2)
    hi = np.minimum(body_lps_b.shape, np.array([axis.stop for axis in bounds]) + 2)
    slc = tuple(slice(a, b) for a, b in zip(lo, hi))
    # Bound the entire voxel box, including oblique corners, in physical LPS.
    s = float(target_spacing_mm)
    corners = np.array(list(product(*zip(lo - 0.5, hi - 0.5))))
    world = nib.affines.apply_affine(lps, corners)
    shape = np.maximum(1, np.ceil(np.round(np.ptp(world, axis=0) / s, 8)).astype(int))
    if np.prod(shape.astype(float)) > 128_000_000:
        raise ValueError("輸出網格過大，請增加 target_spacing_mm。")
    target_shape = tuple(map(int, shape))
    target = np.diag([s, s, s, 1.0])
    target[:3, 3] = world.mean(axis=0) - (shape - 1) * s / 2
    mapping = np.linalg.solve(lps, target)
    mapping[:3, 3] -= lo

    def sample(mask_lps):
        return ndimage.affine_transform(mask_lps[slc], mapping, output_shape=target_shape,
                                        order=0, mode="grid-constant")

    body_iso = sample(body_lps_b)
    liver_iso, tumor_iso, pv_iso, hv_ivc_iso = (
        sample(orient(mask)) for mask in (liver_raw, tumor_raw, pv_raw, hv_ivc_raw)
    )
    ribs_iso = sample(ribs_lps) if ribs_lps is not None else None
    if not tumor_iso.any() or not (pv_iso.any() or hv_ivc_iso.any()):
        raise ValueError("重採樣後病灶或血管消失，請降低 target_spacing_mm 以保留細節。")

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
            "geometry_source": "assumed" if input_type == SLICE_STACK else (geometry_source or "unknown"),
            "planning_origin": "centered_volume",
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
