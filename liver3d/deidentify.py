"""Local PHI/metadata de-identification for NIfTI, DICOM, and 2D JPEG/PNG CT slice stacks."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from geometry_guard import _validated_affine


def _strip_nifti_header(img: nib.Nifti1Image) -> nib.Nifti1Image:
    data = np.asarray(img.dataobj)
    affine = np.array(_validated_affine(img.affine), dtype=np.float64)
    clean = nib.Nifti1Image(data, affine)
    clean.header["descrip"] = b"De-identified local volume"
    clean.header["db_name"] = b""
    clean.header["aux_file"] = b""
    clean.header["intent_name"] = b""
    clean.set_qform(affine, code=1)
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
            "header_metadata_stripped": True,
            "volume_path": str(nifti_out),
        }
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit

    if src.is_dir():
        dcm_files = sorted(src.glob("*.dcm")) + sorted(src.glob("*.DCM"))
        if dcm_files:
            import SimpleITK as sitk

            reader = sitk.ImageSeriesReader()
            series_ids = reader.GetGDCMSeriesIDs(str(src))
            if not series_ids:
                raise RuntimeError(f"No DICOM series found in {src}")
            names = reader.GetGDCMSeriesFileNames(str(src), series_ids[0])
            reader.SetFileNames(names)
            sitk_img = reader.Execute()
            # Clear all metadata keys before writing NIfTI
            for k in sitk_img.GetMetaDataKeys():
                sitk_img.EraseMetaData(k)
            tmp_nii = out / "_tmp_dcm.nii.gz"
            sitk.WriteImage(sitk_img, str(tmp_nii))
            img = nib.load(str(tmp_nii))
            clean = _strip_nifti_header(img)
            nib.save(clean, str(nifti_out))
            tmp_nii.unlink(missing_ok=True)
            audit = {
                "input_type": "dicom_series",
                "source_slice_count": len(names),
                "shape_xyz": list(clean.shape),
                "spacing_mm": [float(z) for z in clean.header.get_zooms()[:3]],
                "dicom_tags_stripped": True,
                "volume_path": str(nifti_out),
            }
            audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
            return audit

        img_files = sorted(
            [Path(p) for ext in ("*.jpg", "*.jpeg", "*.png") for p in glob.glob(str(src / ext))],
            key=lambda p: p.name,
        )
        if not img_files:
            raise FileNotFoundError(f"No .dcm, .jpg, or .png slices found in {src}")

        slices = [np.asarray(Image.open(f).convert("L"), dtype=np.uint8) for f in img_files]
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
        affine = np.diag([float(xy_spacing_mm), float(xy_spacing_mm), float(z_spacing_mm), 1.0])
        clean_nii = _strip_nifti_header(nib.Nifti1Image(vol_xyz, affine))
        nib.save(clean_nii, str(nifti_out))
        audit = {
            "input_type": "2d_image_stack_8bit",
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
