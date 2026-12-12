"""Local PHI/metadata de-identification for NIfTI, DICOM, and 2D JPEG/PNG CT slice stacks."""
from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from geometry_guard import _validated_affine
from liver3d.spatial import SLICE_STACK, source_ras_affine

SLICE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _dicom_series_ids(src: Path) -> tuple[str, ...]:
    if not src.is_dir() or all(path.suffix.lower() in SLICE_EXTENSIONS for path in src.iterdir() if path.is_file()):
        return ()
    import SimpleITK as sitk

    return tuple(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(src)) or ())


def list_dicom_series(input_path: str | Path) -> list[dict[str, Any]]:
    """List candidate series for a local selector, without sending or exporting metadata."""
    import SimpleITK as sitk

    src = Path(input_path)
    series = []
    for uid in _dicom_series_ids(src):
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(src), uid)
        header = sitk.ImageFileReader()
        header.SetFileName(files[0])
        header.ReadImageInformation()
        description = header.GetMetaData("0008|103e").strip() if header.HasMetaDataKey("0008|103e") else ""
        series.append({"uid": uid, "description": description, "slice_count": len(files)})
    return series


def _slice_key(path: Path) -> tuple:
    return tuple(int(part) if i % 2 else part for i, part in enumerate(re.split(r"([0-9]+)", path.stem.casefold())))


def _strip_nifti_header(img: nib.Nifti1Image) -> nib.Nifti1Image:
    data = np.asarray(img.dataobj)
    _validated_affine(img.affine)
    affine = source_ras_affine(img, "nifti")
    clean = nib.Nifti1Image(data, affine)
    clean.header["descrip"] = b"De-identified local volume"
    clean.header["db_name"] = b""
    clean.header["aux_file"] = b""
    clean.header["intent_name"] = b""
    clean.header.set_xyzt_units("mm")
    try:
        clean.set_qform(affine, code=1, strip_shears=False)
    except nib.spatialimages.HeaderDataError:
        clean.set_qform(None, code=0)
    clean.set_sform(affine, code=1)
    return clean


def _compute_body_mask_2d(slice_2d: np.ndarray) -> np.ndarray:
    """Extract only the patient trunk, disconnecting outer margin overlays and any CT bed below posterior air gap."""
    h, w = slice_2d.shape
    fg = slice_2d > 18

    # Detect horizontal air-gap below posterior body (between 70% height and bottom) to remove CT table pad
    mid_fg = fg[:, int(w * 0.25) : int(w * 0.75)]
    row_cov = mid_fg.mean(axis=1)
    cut_y = h
    for y in range(int(h * 0.70), h - 3):
        if row_cov[y] < 0.08 and row_cov[max(0, y - 4) : y].mean() > 0.20:
            cut_y = y
            break

    fg_nobed = fg.copy()
    fg_nobed[cut_y:, :] = False
    pad = max(8, int(min(h, w) * 0.03))
    fg_nobed[:pad, :] = False
    fg_nobed[:, :pad] = False
    fg_nobed[:, -pad:] = False

    closed = ndimage.binary_closing(fg_nobed, structure=np.ones((7, 7)))
    filled = ndimage.binary_fill_holes(closed)
    lbl, count = ndimage.label(filled)
    if count == 0:
        return np.zeros((h, w), dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(sizes.argmax())


def deidentify_to_nifti(
    input_path: str | Path,
    output_dir: str | Path,
    xy_spacing_mm: float = 0.703,
    z_spacing_mm: float = 5.0,
    *,
    dicom_series_uid: str | None = None,
    jpeg_slice_order: str = "head-first",
) -> dict[str, Any]:
    """
    De-identify a local NIfTI file, DICOM directory, or 2D JPG/PNG slice folder.
    Returns paths to `volume_deidentified.nii.gz`, `deidentification_audit.json`, and input type.
    """
    src = Path(input_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    nifti_out = out / "volume_deidentified.nii.gz"
    audit_out = out / "deidentification_audit.json"

    if src.is_file() and (src.name.endswith(".nii") or src.name.endswith(".nii.gz")):
        img = nib.load(str(src))
        if len(img.shape) != 3:
            raise ValueError(f"Expected 3D NIfTI volume, got shape {img.shape}")
        clean = _strip_nifti_header(img)
        nib.save(clean, str(nifti_out))
        audit = {
            "input_type": "nifti",
            "shape_xyz": list(clean.shape),
            "spacing_mm": [float(z) for z in clean.header.get_zooms()[:3]],
            "geometry_source": "image_header" if (
                (img.header["sform_code"] or img.header["qform_code"]) and img.header.get_xyzt_units()[0] != "unknown"
            ) else "assumed",
            "header_metadata_stripped": True,
            "volume_path": str(nifti_out),
        }
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit

    if src.is_dir():
        series_ids = _dicom_series_ids(src)
        if dicom_series_uid is not None and dicom_series_uid not in series_ids:
            raise ValueError("找不到指定的 DICOM 序列。請重新列出可用序列。")
        if series_ids:
            import SimpleITK as sitk

            if len(series_ids) > 1 and dicom_series_uid is None:
                raise ValueError("資料夾含多個 DICOM 序列。請選擇序列，或用 --list-dicom-series 查詢。")
            reader = sitk.ImageSeriesReader()
            names = reader.GetGDCMSeriesFileNames(str(src), dicom_series_uid or series_ids[0])
            reader.SetFileNames(names)
            sitk_img = reader.Execute()
            # Clear all metadata keys before writing NIfTI
            for k in sitk_img.GetMetaDataKeys():
                sitk_img.EraseMetaData(k)
            with TemporaryDirectory(dir=out) as temp:
                tmp_nii = Path(temp) / "image.nii.gz"
                sitk.WriteImage(sitk_img, str(tmp_nii))
                clean = _strip_nifti_header(nib.load(str(tmp_nii)))
                nib.save(clean, str(nifti_out))
            audit = {
                "input_type": "dicom_series",
                "source_slice_count": len(names),
                "shape_xyz": list(clean.shape),
                "spacing_mm": [float(z) for z in clean.header.get_zooms()[:3]],
                "geometry_source": "image_header",
                "dicom_tags_stripped": True,
                "volume_path": str(nifti_out),
            }
            audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
            return audit

        img_files = sorted(
            (path for path in src.iterdir() if path.is_file() and path.suffix.lower() in SLICE_EXTENSIONS),
            key=_slice_key,
        )
        if not img_files:
            raise FileNotFoundError(f"No .dcm, .jpg, or .png slices found in {src}")
        if len({_slice_key(path) for path in img_files}) != len(img_files):
            raise ValueError("有重複的切片檔名或序號。請確認每個切面的排序。")
        if jpeg_slice_order not in {"head-first", "feet-first"}:
            raise ValueError("jpeg_slice_order 必須為 head-first 或 feet-first。")
        if not all(np.isfinite(s) and s > 0 for s in (xy_spacing_mm, z_spacing_mm)):
            raise ValueError("2D 切片的估計像素間距及層距須為有限正數。")
        if jpeg_slice_order == "feet-first":
            img_files.reverse()
        slices = []
        for path in img_files:
            with Image.open(path) as image:
                slices.append(np.asarray(image.convert("L"), dtype=np.uint8))
        stack = np.stack(slices, axis=0)
        deid_dir = out / "deidentified_slices"
        deid_dir.mkdir(parents=True, exist_ok=True)

        clean_slices = []
        meta_remaining = 0
        margin_nonzero = 0
        h, w = stack.shape[1], stack.shape[2]
        pad = max(8, int(min(h, w) * 0.03))
        margin_mask = np.ones((h, w), dtype=bool)
        margin_mask[pad : h - 3, pad : w - pad] = False

        for idx, sl in enumerate(stack):
            body = _compute_body_mask_2d(sl)
            cleaned = np.where(body, sl, 0).astype(np.uint8)
            clean_slices.append(cleaned)
            out_png = deid_dir / f"slice_{idx + 1:02d}.png"
            Image.fromarray(cleaned, mode="L").save(out_png, format="PNG")
            with Image.open(out_png) as check_im:
                if len(check_im.getexif()) > 0:
                    meta_remaining += len(check_im.getexif())
                for k in check_im.info:
                    if k not in ("dpi",):
                        meta_remaining += 1
                margin_nonzero += int((np.asarray(check_im)[margin_mask] > 0).sum())

        clean_stack = np.stack(clean_slices, axis=0)
        # Store as (X, Y, Z) with explicit affine
        vol_xyz = np.transpose(clean_stack, (2, 1, 0)).astype(np.uint8)
        # Conventional axial screenshot layout: columns +L, rows +P, stack order −S.
        affine = np.diag([-float(xy_spacing_mm), -float(xy_spacing_mm), -float(z_spacing_mm), 1.0])
        clean_nii = _strip_nifti_header(nib.Nifti1Image(vol_xyz, affine))
        nib.save(clean_nii, str(nifti_out))
        audit = {
            "input_type": SLICE_STACK,
            "geometry_source": "assumed",
            "jpeg_slice_order": jpeg_slice_order,
            "source_slice_count": len(img_files),
            "shape_xyz": list(clean_nii.shape),
            "spacing_mm": [float(xy_spacing_mm), float(xy_spacing_mm), float(z_spacing_mm)],
            "exif_or_text_metadata_remaining": meta_remaining,
            "peripheral_margin_nonzero_pixels": margin_nonzero,
            "deidentified_slices_dir": str(deid_dir),
            "volume_path": str(nifti_out),
        }
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit

    raise ValueError(f"Unsupported input path: {src}")
