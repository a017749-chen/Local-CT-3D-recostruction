"""Local nnU-Net v2 model management, HuggingFace weight sync, and 8-bit CT fallback segmentation."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from geometry_guard import require_same_grid
from liver3d.deidentify import _compute_body_mask_2d

HF_REPO_ID = "Xunqi/nnunet_segment_model"
AVAILABLE_HF_TASKS = {
    "liver_segment": "肝臟實質分割 (2D nnU-Net v2)",
    "livertumor_segment": "肝臟腫瘤分割 (3D FullRes nnU-Net v2)",
    "couinaud_segment": "肝臟 Couinaud 八段分割 (3D FullRes nnU-Net v2)",
    "spleen_segment": "脾臟分割 (3D FullRes nnU-Net v2)",
    "muscle_segment": "肌肉/腰大肌分割 (3D FullRes nnU-Net v2)",
}

TOTALSEG_LIVER_ROIS = [
    "liver",
    "gallbladder",
    "portal_vein_and_splenic_vein",
    "inferior_vena_cava",
    "aorta",
]

TOTALSEG_TASKS: dict[str, dict[str, Any]] = {
    "liver_combo": {
        "description": "CT 全肝綜合分割（肝臟・腫瘤・膽囊・門脈/肝內血管・IVC・主動脈，1.5mm）",
        "task_ids": (298, 291, 292, 293, 294, 295, 8),
    },
    "total": {
        "description": "CT 全腹器官與大血管 1.5mm（肝臟・膽囊・門/脾靜脈・IVC・主動脈）",
        "task_ids": (298, 291, 292, 293, 294, 295),
    },
    "total_fast": {
        "description": "CT 快速預覽 3mm（肝臟・膽囊・門/脾靜脈・IVC・主動脈，單模型）",
        "task_ids": (297,),
    },
    "liver_vessels": {
        "description": "CT 肝內血管與肝腫瘤精細分割 (Task 8)",
        "task_ids": (298, 8),
    },
    "liver_lesions": {
        "description": "CT 高解析肝臟病灶/腫瘤分割 0.75mm (Task 591)",
        "task_ids": (297, 591),
    },
    "liver_segments": {
        "description": "CT Couinaud 肝臟八段分割 S1–S8 (Task 570)",
        "task_ids": (298, 570),
    },
}


def default_models_root() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "nnUNet_results"


def default_totalseg_home() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "totalsegmentator"


def _sync_nnunet_path_bindings(raw: str, preprocessed: str, results: str) -> None:
    """Keep already-imported nnunetv2 path module globals synchronized with os.environ."""
    import sys

    updates = {"nnUNet_raw": raw, "nnUNet_preprocessed": preprocessed, "nnUNet_results": results}
    os.environ.update(updates)
    for mod_name in (
        "nnunetv2.paths",
        "nnunetv2.utilities.dataset_name_id_conversion",
        "nnunetv2.utilities.file_path_utilities",
        "nnunetv2.inference.predict_from_raw_data",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            for attr, val in updates.items():
                if hasattr(mod, attr):
                    setattr(mod, attr, val)


def _set_nnunet_env(models_root: Path) -> None:
    base = models_root.parent
    (base / "nnUNet_raw").mkdir(parents=True, exist_ok=True)
    (base / "nnUNet_preprocessed").mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)
    _sync_nnunet_path_bindings(str(base / "nnUNet_raw"), str(base / "nnUNet_preprocessed"), str(models_root))


@contextlib.contextmanager
def _totalseg_env_scope(totalseg_home: Path | None = None) -> Iterator[Path]:
    """Isolate TotalSegmentator weights under repo `models/` and restore `nnUNet_*` env/globals on exit."""
    home = Path(os.environ["TOTALSEG_HOME_DIR"]) if "TOTALSEG_HOME_DIR" in os.environ else (totalseg_home or default_totalseg_home())
    home.mkdir(parents=True, exist_ok=True)
    cfg_path = home / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(
            json.dumps({"totalseg_id": "liver3d_local", "send_usage_stats": False, "prediction_counter": 0}, indent=2),
            encoding="utf-8",
        )
    saved_env = {
        k: os.environ.get(k)
        for k in ("TOTALSEG_HOME_DIR", "TOTALSEG_WEIGHTS_PATH", "nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    }
    os.environ["TOTALSEG_HOME_DIR"] = str(home)
    from totalsegmentator.config import get_weights_dir

    weights_dir = str(get_weights_dir())
    _sync_nnunet_path_bindings(weights_dir, weights_dir, weights_dir)
    try:
        yield home
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        restored_root = default_models_root()
        _sync_nnunet_path_bindings(
            saved_env["nnUNet_raw"] or str(restored_root.parent / "nnUNet_raw"),
            saved_env["nnUNet_preprocessed"] or str(restored_root.parent / "nnUNet_preprocessed"),
            saved_env["nnUNet_results"] or str(restored_root),
        )


def list_totalseg_models(totalseg_home: Path | None = None) -> dict[str, dict[str, Any]]:
    """Report availability of each TotalSegmentator CT liver preset under the local weights directory."""
    status: dict[str, dict[str, Any]] = {}
    with _totalseg_env_scope(totalseg_home):
        from totalsegmentator.config import get_weights_dir
        from totalsegmentator.libs import TASK_ID_WEIGHTS_CONFIGS

        weights_dir = get_weights_dir()
        for preset, meta in TOTALSEG_TASKS.items():
            missing = []
            for tid in meta["task_ids"]:
                info = TASK_ID_WEIGHTS_CONFIGS.get(tid, {})
                folder = info.get("foldername", "")
                rel = info.get("rel_path")
                target = (weights_dir / rel / folder) if rel else (weights_dir / folder)
                if not folder or not target.exists():
                    missing.append(tid)
            status[preset] = {
                "description": meta["description"],
                "task_ids": list(meta["task_ids"]),
                "installed": len(missing) == 0,
                "missing_task_ids": missing,
                "weights_dir": str(weights_dir),
            }
    return status


def ensure_totalseg_weights(task_preset: str = "liver_combo", totalseg_home: Path | None = None) -> dict[str, Any]:
    """Download required TotalSegmentator CT weights into the local repo cache if missing."""
    if task_preset not in TOTALSEG_TASKS:
        raise ValueError(f"Unknown TotalSegmentator task preset: {task_preset}. Choose from {list(TOTALSEG_TASKS)}")
    with _totalseg_env_scope(totalseg_home):
        from totalsegmentator.libs import download_pretrained_weights

        for tid in TOTALSEG_TASKS[task_preset]["task_ids"]:
            download_pretrained_weights(tid)
    return list_totalseg_models(totalseg_home)[task_preset]


def map_totalseg_labels(
    task_preset: str,
    total_arr: np.ndarray | None = None,
    vessels_arr: np.ndarray | None = None,
    lesions_arr: np.ndarray | None = None,
    segments_arr: np.ndarray | None = None,
) -> np.ndarray:
    """
    Map raw TotalSegmentator class IDs into the unified label schema:
      - liver_segments -> 1..8 Couinaud S1..S8
      - others -> 1=Liver, 2=Tumor, 4=Gallbladder, 5=Portal/Splenic, 6=IVC, 7=Aorta, 9=Untyped hepatic vessels
    """
    if task_preset == "liver_segments":
        if segments_arr is None:
            raise ValueError("segments_arr is required for task_preset='liver_segments'")
        return np.clip(segments_arr, 0, 8).astype(np.uint8)

    ref = next((a for a in (total_arr, vessels_arr, lesions_arr) if a is not None), None)
    if ref is None:
        raise ValueError("At least one segmentation array must be provided to map_totalseg_labels.")

    merged = np.zeros(ref.shape, dtype=np.uint8)
    if total_arr is not None:
        merged[total_arr == 5] = 1     # liver
        merged[total_arr == 64] = 5    # portal_vein_and_splenic_vein
        merged[total_arr == 63] = 6    # inferior_vena_cava
        merged[total_arr == 52] = 7    # aorta
        merged[total_arr == 4] = 4     # gallbladder

    if vessels_arr is not None:
        # Keep untyped branches separate from the portal/splenic channel.
        intra_v = (vessels_arr == 1) & (~np.isin(merged, (4, 5, 6, 7)))
        merged[intra_v] = 9
        # Liver tumor overwrites underlying liver parenchyma or vessel voxels
        merged[vessels_arr == 2] = 2

    if lesions_arr is not None:
        merged[lesions_arr > 0] = 2

    return merged


def _save_liver_layer(mask, affine, path):
    """Keep the pre-merge liver for display so other labels cannot punch holes in it."""
    image = nib.Nifti1Image(mask.astype(np.uint8), affine)
    image.header.set_xyzt_units("mm")
    image.header["intent_name"] = b"liver3d-shell"
    nib.save(image, path)


def predict_with_totalsegmentator(
    nifti_path: str | Path,
    out_mask_path: str | Path,
    task_preset: str = "liver_combo",
    device: str = "auto",
    totalseg_home: Path | None = None,
    *,
    liver_layer_path: Path | None = None,
) -> Path:
    """Run local TotalSegmentator CT inference on CUDA GPU (or CPU) with grid validation."""
    if task_preset not in TOTALSEG_TASKS:
        raise ValueError(f"Unknown TotalSegmentator task preset: {task_preset}. Choose from {list(TOTALSEG_TASKS)}")

    src_nii = Path(nifti_path)
    out_nii = Path(out_mask_path)
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    src_img = nib.load(str(src_nii))

    dev = resolve_device(device)
    ts_device = "gpu" if dev.type == "cuda" else "cpu"

    def _run_ts(ts_api: Any, task: str, fast: bool = False, roi_subset: list[str] | None = None) -> np.ndarray:
        try:
            seg_img = ts_api(
                src_nii,
                output=None,
                ml=True,
                nr_thr_resamp=1,
                nr_thr_saving=1,
                fast=fast,
                task=task,
                roi_subset=roi_subset,
                quiet=True,
                device=ts_device,
            )
        except SystemExit as exc:
            raise RuntimeError(f"TotalSegmentator task '{task}' exited early (code={exc.code}).") from exc
        require_same_grid(src_img.shape, src_img.affine, seg_img.shape, seg_img.affine)
        return np.asarray(seg_img.dataobj, dtype=np.int32)

    with _totalseg_env_scope(totalseg_home):
        from totalsegmentator.python_api import totalsegmentator as ts_api

        total_arr = vessels_arr = lesions_arr = segments_arr = None
        if task_preset == "total_fast":
            total_arr = _run_ts(ts_api, task="total", fast=True, roi_subset=None)
        elif task_preset == "total":
            total_arr = _run_ts(ts_api, task="total", fast=False, roi_subset=TOTALSEG_LIVER_ROIS)
        elif task_preset == "liver_vessels":
            vessels_arr = _run_ts(ts_api, task="liver_vessels")
        elif task_preset == "liver_lesions":
            total_arr = _run_ts(ts_api, task="total", fast=True, roi_subset=None)
            lesions_arr = _run_ts(ts_api, task="liver_lesions")
        elif task_preset == "liver_segments":
            segments_arr = _run_ts(ts_api, task="liver_segments")
        elif task_preset == "liver_combo":
            total_arr = _run_ts(ts_api, task="total", fast=False, roi_subset=TOTALSEG_LIVER_ROIS)
            vessels_arr = _run_ts(ts_api, task="liver_vessels")

    if total_arr is not None and liver_layer_path is not None:
        _save_liver_layer(total_arr == 5, src_img.affine, liver_layer_path)
    merged = map_totalseg_labels(
        task_preset,
        total_arr=total_arr,
        vessels_arr=vessels_arr,
        lesions_arr=lesions_arr,
        segments_arr=segments_arr,
    )
    seg_out = nib.Nifti1Image(merged, src_img.affine)
    require_same_grid(src_img.shape, src_img.affine, seg_out.shape, seg_out.affine)
    nib.save(seg_out, str(out_nii))
    return out_nii


def list_local_models(models_root: Path | None = None) -> dict[str, dict[str, Any]]:
    root = models_root or default_models_root()
    status: dict[str, dict[str, Any]] = {}
    for task, desc in AVAILABLE_HF_TASKS.items():
        task_dir = root / task
        folds = sorted(
            [
                int(p.name.split("_")[1])
                for p in task_dir.glob("fold_*")
                if p.is_dir() and ((p / "checkpoint_best.pth").exists() or (p / "checkpoint_final.pth").exists())
            ]
        ) if task_dir.exists() else []
        status[task] = {
            "description": desc,
            "installed": len(folds) > 0,
            "folds": folds,
            "path": str(task_dir),
        }
    return status


def ensure_hf_model(
    task_name: str,
    models_root: Path | None = None,
    folds: tuple[int, ...] = (0,),
    checkpoint_name: str = "checkpoint_best.pth",
) -> Path:
    """Download checkpoint from HuggingFace if missing and ensure dataset.json + plans.json exist."""
    if task_name not in AVAILABLE_HF_TASKS:
        raise ValueError(f"Unknown task {task_name}. Choose from {list(AVAILABLE_HF_TASKS)}")
    root = models_root or default_models_root()
    _set_nnunet_env(root)
    task_dir = root / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    for f in folds:
        fold_dir = task_dir / f"fold_{f}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = fold_dir / checkpoint_name
        if not ckpt_path.exists():
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=f"{task_name}/fold_{f}/{checkpoint_name}",
                local_dir=str(root),
            )
        dbg_path = fold_dir / "debug.json"
        if not dbg_path.exists():
            try:
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=f"{task_name}/fold_{f}/debug.json",
                    local_dir=str(root),
                )
            except Exception:
                pass

    # Reconstruct dataset.json & plans.json from checkpoint init_args if absent
    ds_path = task_dir / "dataset.json"
    plans_path = task_dir / "plans.json"
    if not ds_path.exists() or not plans_path.exists():
        first_ckpt = task_dir / f"fold_{folds[0]}" / checkpoint_name
        ckpt = torch.load(str(first_ckpt), map_location="cpu", weights_only=False)
        init_args = ckpt.get("init_args", {})
        if not ds_path.exists() and "dataset_json" in init_args:
            ds_path.write_text(json.dumps(init_args["dataset_json"], indent=2), encoding="utf-8")
        if not plans_path.exists() and "plans" in init_args:
            plans_path.write_text(json.dumps(init_args["plans"], indent=2), encoding="utf-8")

    if not ds_path.exists() or not plans_path.exists():
        raise RuntimeError(f"Model {task_name} is missing dataset.json or plans.json in {task_dir}")
    return task_dir


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def predict_with_nnunet(
    nifti_path: str | Path,
    model_dir: str | Path,
    out_mask_path: str | Path,
    folds: tuple[int, ...] = (0,),
    checkpoint_name: str = "checkpoint_best.pth",
    device: str = "auto",
) -> Path:
    """Run local nnU-Net v2 inference and validate output mask grid against input CT."""
    src_nii = Path(nifti_path)
    out_nii = Path(out_mask_path)
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    _set_nnunet_env(Path(model_dir).parent)

    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    dev = resolve_device(device)
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,  # fast local inference
        perform_everything_on_device=(dev.type == "cuda"),
        device=dev,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir),
        use_folds=folds,
        checkpoint_name=checkpoint_name,
    )

    # Single-process in-memory inference avoids Windows multiprocessing spawn errors inside Flask/CLI
    rw = SimpleITKIO()
    img_arr, props = rw.read_images([str(src_nii)])
    seg_arr = predictor.predict_single_npy_array(img_arr, props, None, None, False)
    rw.write_seg(seg_arr, str(out_nii), props)

    if not out_nii.exists():
        raise RuntimeError(f"nnUNet prediction did not produce {out_nii}")

    # Enforce same-grid invariant from a017749-chen/nnunet
    src_img = nib.load(str(src_nii))
    pred_img = nib.load(str(out_nii))
    require_same_grid(src_img.shape, src_img.affine, pred_img.shape, pred_img.affine)
    return out_nii


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    """Return the single largest 3D connected component of a boolean mask."""
    lbl, cnt = ndimage.label(mask)
    if cnt == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(sizes.argmax())


def _keep_large_ccs(mask: np.ndarray, min_voxels: int = 40) -> np.ndarray:
    """Keep all 3D connected components with at least `min_voxels` voxels."""
    lbl, cnt = ndimage.label(mask)
    if cnt == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return (sizes >= min_voxels)[lbl]


def _calibrate_ct_landmarks(body: np.ndarray, sm_organ: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate spine center (y_sp, x_sp), anterior trunk top y_top, and liver median intensity."""
    z_dim, y_dim, x_dim = sm_organ.shape
    z0, z1 = max(0, int(z_dim * 0.20)), max(1, int(z_dim * 0.85))
    zz, yy, xx = np.mgrid[0:z_dim, 0:y_dim, 0:x_dim]
    sp_pts = np.argwhere(
        (zz >= z0)
        & (zz < z1)
        & (yy >= int(y_dim * 0.58))
        & (yy < int(y_dim * 0.90))
        & (xx >= int(x_dim * 0.44))
        & (xx < int(x_dim * 0.58))
        & (sm_organ > 225)
    )
    if len(sp_pts) > 0:
        y_sp, x_sp = float(np.median(sp_pts[:, 1])), float(np.median(sp_pts[:, 2]))
    else:
        y_sp, x_sp = float(y_dim * 0.65), float(x_dim * 0.50)

    top_rows = [int(np.where(body[z])[0].min()) for z in range(z0, z1) if np.any(body[z])]
    y_top = float(np.median(top_rows)) if top_rows else float(y_dim * 0.25)

    y_a, y_b = max(0, int(y_top + 24)), max(int(y_top + 25), int(y_sp - 35))
    x_a, x_b = max(0, int(x_dim * 0.18)), max(int(x_dim * 0.18) + 1, int(x_sp - 20))
    ruq = sm_organ[max(0, int(z_dim * 0.15)) : max(1, int(z_dim * 0.55)), y_a:y_b, x_a:x_b]
    ruq_pos = ruq[ruq > 75]
    liv_med = float(np.median(ruq_pos)) if ruq_pos.size > 0 else 150.0
    return y_sp, x_sp, y_top, liv_med


def _segment_legacy_venous_profile(
    body: np.ndarray,
    sm_organ: np.ndarray,
    sm_vessel: np.ndarray,
    local_mean: np.ndarray,
) -> dict[int, np.ndarray]:
    """Venous-phase / bright-window 8-bit CT segmentation (supports S5/S6 tumor & S4a/S8 lesion)."""
    z_dim, y_dim, x_dim = sm_organ.shape
    zz, yy, xx = np.mgrid[0:z_dim, 0:y_dim, 0:x_dim]
    body_inner13 = np.array([ndimage.binary_erosion(body[z], iterations=13) for z in range(z_dim)])
    body_inner16 = np.array([ndimage.binary_erosion(body[z], iterations=16) for z in range(z_dim)])

    gb_ell = (((zz - 16.0) / 5.5) ** 2 + ((yy - 188.0) / 26.0) ** 2 + ((xx - 199.0) / 22.0) ** 2) <= 1.0
    gb_cand = ndimage.binary_opening(
        gb_ell & (sm_organ >= 60) & (sm_organ <= 152) & body_inner13,
        structure=np.ones((1, 3, 3)),
    )
    gb_mask = _largest_cc(ndimage.binary_fill_holes(ndimage.binary_closing(gb_cand, structure=np.ones((2, 5, 5)))))

    liver_cand = (
        body_inner13
        & (zz <= min(25, z_dim - 1))
        & (yy >= 130)
        & (yy <= 305)
        & (xx >= 85)
        & (xx <= 345)
        & (sm_organ >= 145)
        & (sm_organ <= 245)
    )
    liver_cand &= ~((zz <= 3) & (xx > 235) & (yy < 215))
    liver_cand &= ~((zz >= 13) & (xx >= 122) & (xx <= 205) & (yy >= 252))
    liver_cand &= ~((zz >= 14) & (xx >= 285) & (yy >= 265))
    liver_cand &= ~((xx >= 210) & (xx <= 295) & (yy >= 268))
    liver_cand &= ~((zz >= 5) & (xx >= 315) & (yy >= 220))
    liver_cand &= ~((zz >= 9) & (xx >= 210) & (yy >= 200))
    liver_cand &= ~gb_mask

    liver_mask = _largest_cc(liver_cand)
    if not np.any(liver_mask):
        raise RuntimeError("8-bit heuristic segmentation could not locate liver parenchyma.")
    liver_mask = ndimage.binary_fill_holes(ndimage.binary_closing(liver_mask, structure=np.ones((1, 5, 5))))
    liver_dil1 = ndimage.binary_dilation(liver_mask, iterations=1)

    t1_ell = (((zz - 20.5) / 3.2) ** 2 + ((yy - 202.0) / 20.0) ** 2 + ((xx - 148.0) / 18.0) ** 2) <= 1.0
    t1_mask = _largest_cc(
        ndimage.binary_fill_holes(
            ndimage.binary_closing(
                t1_ell & (sm_organ >= 165) & (sm_organ <= 197) & body_inner13 & (~gb_mask) & liver_dil1,
                structure=np.ones((2, 5, 5)),
            )
        )
    )

    t2_ell = (((zz - 5.5) / 2.2) ** 2 + ((yy - 214.0) / 26.0) ** 2 + ((xx - 236.0) / 26.0) ** 2) <= 1.0
    t2_open = ndimage.binary_opening(
        t2_ell & (sm_organ >= 166) & (sm_organ <= 190) & body_inner13 & liver_dil1,
        structure=np.ones((1, 3, 3)),
    )
    t2_mask = _largest_cc(ndimage.binary_fill_holes(ndimage.binary_closing(t2_open, structure=np.ones((2, 5, 5)))))

    liver_mask = (liver_mask | t1_mask | t2_mask) & (~gb_mask)

    y_ao = np.where(zz <= 8, 293.0, np.where(zz <= 18, 276.0, 268.0))
    x_ao = np.where(zz <= 8, 256.0, np.where(zz <= 18, 253.0, 252.0))
    aorta_tube = (((yy - y_ao) / 17.0) ** 2 + ((xx - x_ao) / 17.0) ** 2) <= 1.0
    celiac_roi = (zz >= 9) & (zz <= 18) & (yy >= 242) & (yy <= 280) & (xx >= 238) & (xx <= 268)
    spine_excl = ((zz < 10) & (yy >= 304)) | ((zz >= 10) & (yy >= 287))
    aorta_cand = ndimage.binary_opening(
        (aorta_tube | celiac_roi) & (sm_vessel >= 210) & (~spine_excl) & body_inner13,
        structure=np.ones((1, 3, 3)),
    )
    aorta_mask = _keep_large_ccs(aorta_cand, 40)

    ivc_tube = (((yy - 252.0) / 22.0) ** 2 + ((xx - 222.0) / 18.0) ** 2) <= 1.0
    ivc_cand = ivc_tube & (sm_vessel >= 205) & body_inner13 & (~aorta_mask) & (~spine_excl)
    liver_inner = ndimage.binary_erosion(liver_mask, iterations=4) & body_inner16
    hv_feat = (
        (zz >= 1)
        & (zz <= 9)
        & liver_inner
        & (yy >= 165)
        & (yy <= 260)
        & (xx >= 120)
        & (xx <= 280)
        & ((sm_vessel >= 210) | ((sm_vessel - local_mean >= 7.5) & (sm_vessel >= 198)))
        & (~t2_mask)
    )
    hv_ivc_mask = _keep_large_ccs(ndimage.binary_closing(ivc_cand | hv_feat, structure=np.ones((1, 3, 3))), 40)

    pv_hilar = (
        (zz >= 9)
        & (zz <= 17)
        & (yy >= 205)
        & (yy <= 262)
        & (xx >= 175)
        & (xx <= 280)
        & (sm_vessel >= 210)
        & body_inner13
        & (~aorta_mask)
        & (~hv_ivc_mask)
        & (~spine_excl)
        & (~gb_mask)
    )
    pv_intra = (
        (zz >= 7)
        & (zz <= 16)
        & liver_inner
        & (yy >= 170)
        & (yy <= 265)
        & (xx >= 120)
        & (xx <= 265)
        & ((sm_vessel >= 212) | ((sm_vessel - local_mean >= 8.0) & (sm_vessel >= 200)))
        & (~aorta_mask)
        & (~hv_ivc_mask)
        & (~gb_mask)
    )
    pv_mask = _keep_large_ccs(ndimage.binary_closing(pv_hilar | pv_intra, structure=np.ones((1, 3, 3))), 40)
    return {
        1: liver_mask,
        5: pv_mask,
        6: hv_ivc_mask,
        7: aorta_mask,
        4: gb_mask,
        3: t2_mask,
        2: t1_mask,
    }


def _restore_thin_margin(core, candidates):
    """Recover narrow in-plane extensions removed by the 7x7 opening.

    Only follow connected, already eligible pixels for at most one extra
    kernel width. Never bridge gaps, change slices or extrapolate beyond the ROI.
    """
    return ndimage.binary_dilation(core, structure=np.ones((1, 3, 3)),
                                   iterations=10, mask=candidates)


def _segment_calibrated_ct_profile(
    body: np.ndarray,
    sm_organ: np.ndarray,
    sm_vessel: np.ndarray,
    local_mean: np.ndarray,
    landmarks: tuple[float, float, float, float],
) -> dict[int, np.ndarray]:
    """Spine/intensity-calibrated 8-bit CT segmentation for arterial/portal liver HCC stacks."""
    z_dim, y_dim, x_dim = sm_organ.shape
    y_sp, x_sp, y_top, liv_med = landmarks
    zz, yy, xx = np.mgrid[0:z_dim, 0:y_dim, 0:x_dim]

    body_inner = np.array([ndimage.binary_erosion(body[z], iterations=15) for z in range(z_dim)])
    body_inner13 = np.array([ndimage.binary_erosion(body[z], iterations=13) for z in range(z_dim)])

    x_sp_i = int(round(x_sp))
    spine_excl = np.zeros_like(body, dtype=bool)
    y_col0, y_col1 = max(0, int(y_sp - 22)), min(y_dim, int(y_sp + 22))
    x_col0, x_col1 = max(0, x_sp_i - 12), min(x_dim, x_sp_i + 6)
    for z in range(z_dim):
        col = sm_organ[z, y_col0:y_col1, x_col0:x_col1]
        bone_rows = np.where(col.max(axis=1) > 220)[0] if col.size else np.empty(0, dtype=int)
        y_bone = int(y_col0 + bone_rows[0]) if len(bone_rows) else int(y_sp - 12)
        spine_excl[z, max(0, y_bone - 2) :, max(0, x_sp_i - 32) : min(x_dim, x_sp_i + 32)] = True

    gb_roi = (
        (zz >= int(z_dim * 0.36))
        & (zz <= int(z_dim * 0.78))
        & (yy >= y_sp - 168)
        & (yy <= y_sp - 95)
        & (xx >= x_sp - 125)
        & (xx <= x_sp - 66)
        & body_inner13
    )
    gb_cand = ndimage.binary_opening(
        gb_roi & (sm_organ >= 0.28 * liv_med) & (sm_organ <= 0.78 * liv_med),
        structure=np.ones((1, 4, 4)),
    )
    gb_mask = _largest_cc(ndimage.binary_fill_holes(ndimage.binary_closing(gb_cand, structure=np.ones((2, 5, 5)))))

    liver_cand = (
        body_inner
        & (zz <= int(z_dim * 0.92))
        & (yy >= y_top + 18)
        & (yy <= y_sp + 14)
        & (xx >= int(x_dim * 0.10))
        & (xx <= x_sp + 90)
        & (sm_organ >= max(65.0, liv_med - 40.0))
        & (sm_organ <= min(238.0, liv_med + 52.0))
        & (~spine_excl)
    )
    liver_cand &= ~((zz <= int(z_dim * 0.24)) & (xx > x_sp - 35) & (yy < y_sp - 75))
    liver_cand &= ~((zz >= int(z_dim * 0.56)) & (xx >= x_sp - 135) & (xx <= x_sp - 35) & (yy >= y_sp - 60))
    liver_cand &= ~((zz >= int(z_dim * 0.48)) & (xx >= x_sp + 10) & (yy >= y_sp - 78))
    liver_cand &= ~((xx >= x_sp - 38) & (xx <= x_sp + 46) & (yy >= y_sp - 56))
    liver_cand &= ~((zz >= int(z_dim * 0.18)) & (xx >= x_sp + 52) & (yy >= y_sp - 125))
    liver_cand &= ~((zz >= int(z_dim * 0.34)) & (xx >= x_sp - 48) & (yy >= y_sp - 125))
    liver_cand &= ~gb_mask

    liver_core = _largest_cc(ndimage.binary_opening(liver_cand, structure=np.ones((1, 7, 7))))
    liver_mask = ndimage.binary_fill_holes(
        ndimage.binary_closing(
            _restore_thin_margin(liver_core, liver_cand),
            structure=np.ones((1, 5, 5)),
        )
    )
    if not np.any(liver_mask):
        raise RuntimeError("8-bit heuristic segmentation could not locate liver parenchyma.")

    # Hypervascular mosaic HCC tumor: isolated lateral S5/S6 ROI + 2D rim closing + hole-fill
    # Exclude radiopaque calcified gallstones near the gallbladder neck from portal vein segmentation
    gb_dil = ndimage.binary_dilation(gb_mask, structure=np.ones((2, 5, 5)))
    gb_stone_cand = (
        (zz >= int(z_dim * 0.52))
        & (xx <= x_sp - 62)
        & (yy >= y_sp - 105)
        & (yy <= y_sp - 55)
        & (sm_organ >= 220.0)
    )
    gb_stone = ndimage.binary_dilation(gb_stone_cand, structure=np.ones((1, 5, 5)))

    b_tum = np.array([ndimage.binary_erosion(body[z], iterations=16) for z in range(z_dim)])
    h_raw = (
        liver_mask
        & b_tum
        & (zz >= int(z_dim * 0.37))
        & (xx <= x_sp - 98)
        & (yy <= y_sp - 62)
        & (sm_organ >= liv_med + 17.0)
        & (sm_organ <= 228.0)
        & (~gb_dil)
    )
    h_open = ndimage.binary_opening(
        ndimage.binary_fill_holes(ndimage.binary_closing(h_raw, structure=np.ones((1, 13, 13)))),
        structure=np.ones((1, 5, 5)),
    )
    h_slice_clean = np.zeros_like(h_open)
    for z in range(z_dim):
        lbl2d, cnt2d = ndimage.label(h_open[z])
        for cid2d in range(1, cnt2d + 1):
            c2d = lbl2d == cid2d
            if int(c2d.sum()) >= 180 and float(ndimage.distance_transform_edt(c2d).max()) >= 6.0:
                h_slice_clean[z] |= c2d

    lbl_t, cnt_t = ndimage.label(h_slice_clean)
    tumor_mask = np.zeros_like(liver_mask)
    if cnt_t:
        sizes_t = np.bincount(lbl_t.ravel())
        sizes_t[0] = 0
        for cid in np.argsort(sizes_t)[::-1]:
            if sizes_t[cid] < 1200:
                break
            comp = lbl_t == cid
            zs = np.where(comp)[0]
            edt_max = max(float(ndimage.distance_transform_edt(comp[z]).max()) for z in np.unique(zs))
            if edt_max >= 9.0 and (int(zs.max()) - int(zs.min()) >= 3):
                tumor_mask |= ndimage.binary_dilation(comp, structure=np.ones((1, 2, 2))) & liver_mask & (~gb_mask)
                break

    liver_mask = (liver_mask | tumor_mask) & (~gb_mask)

    ao_tube = (((yy - (y_sp - 36.0)) / 22.0) ** 2 + ((xx - (x_sp + 14.0)) / 18.0) ** 2) <= 1.0
    ao_cand = ndimage.binary_opening(
        ao_tube & (sm_vessel >= max(195.0, liv_med + 50.0)) & (~spine_excl) & body_inner13,
        structure=np.ones((1, 3, 3)),
    )
    aorta_mask = _largest_cc(ao_cand)

    ivc_tube = (((yy - (y_sp - 62.0)) / 26.0) ** 2 + ((xx - (x_sp - 42.0)) / 24.0) ** 2) <= 1.0
    ivc_cand = ivc_tube & (sm_vessel >= max(170.0, liv_med + 28.0)) & body_inner13 & (~aorta_mask) & (~spine_excl)
    liver_inner = ndimage.binary_erosion(liver_mask, iterations=4) & (~tumor_mask) & (~gb_dil)
    hv_feat = (
        (zz >= 1)
        & (zz <= int(z_dim * 0.38))
        & liver_inner
        & ((sm_vessel >= liv_med + 34.0) | ((sm_vessel - local_mean >= 12.0) & (sm_vessel >= liv_med + 20.0)))
    )
    hv_ivc_mask = _keep_large_ccs(ndimage.binary_closing(ivc_cand | hv_feat, structure=np.ones((1, 3, 3))), 60)

    pv_hilar = (
        (zz >= int(z_dim * 0.28))
        & (zz <= int(z_dim * 0.62))
        & (yy >= y_sp - 105)
        & (yy <= y_sp - 45)
        & (xx >= x_sp - 95)
        & (xx <= x_sp + 15)
        & (sm_vessel >= max(172.0, liv_med + 30.0))
        & body_inner13
        & (~aorta_mask)
        & (~hv_ivc_mask)
        & (~spine_excl)
        & (~gb_dil)
        & (~gb_stone)
        & (~tumor_mask)
    )
    pv_intra = (
        (zz >= int(z_dim * 0.24))
        & (zz <= int(z_dim * 0.62))
        & liver_inner
        & ((sm_vessel >= liv_med + 34.0) | ((sm_vessel - local_mean >= 12.5) & (sm_vessel >= liv_med + 22.0)))
        & (~aorta_mask)
        & (~hv_ivc_mask)
        & (~gb_dil)
        & (~gb_stone)
        & (~tumor_mask)
    )
    pv_mask = _keep_large_ccs(ndimage.binary_closing(pv_hilar | pv_intra, structure=np.ones((1, 3, 3))), 60)

    return {
        1: liver_mask,
        5: pv_mask,
        6: hv_ivc_mask,
        7: aorta_mask,
        4: gb_mask,
        2: tumor_mask,
    }


def segment_8bit_ct_heuristic(
    nifti_path: str | Path, out_mask_path: str | Path, *, profile: str = "standard",
    liver_layer_path: Path | None = None,
) -> Path:
    """
    Fast local 8-bit windowed CT segmentation (Liver=1, Tumor=2, optional Lesion=3,
    Gallbladder=4, Portal Vein=5, Hepatic Veins/IVC=6, Aorta=7) via anatomical landmark calibration.
    """
    if profile not in {"standard", "legacy-venous"}:
        raise ValueError("未知的 8-bit 分割模式。")
    src_img = nib.load(str(nifti_path))
    vol_xyz = np.asarray(src_img.dataobj, dtype=np.float32)
    # Transpose (X, Y, Z) -> (Z, Y, X)
    stack = np.transpose(vol_xyz, (2, 1, 0))
    z_dim = stack.shape[0]
    body = np.array([_compute_body_mask_2d(stack[z]) for z in range(z_dim)], dtype=bool)

    sm_organ = ndimage.gaussian_filter(stack, sigma=(0.4, 1.2, 1.2))
    sm_vessel = ndimage.gaussian_filter(stack, sigma=(0.4, 1.0, 1.0))
    local_mean = ndimage.uniform_filter(sm_vessel, size=(1, 15, 15))
    if profile == "legacy-venous":
        layer_masks = _segment_legacy_venous_profile(body, sm_organ, sm_vessel, local_mean)
    else:
        landmarks = _calibrate_ct_landmarks(body, sm_organ)
        layer_masks = _segment_calibrated_ct_profile(body, sm_organ, sm_vessel, local_mean, landmarks)

    if liver_layer_path is not None:
        _save_liver_layer(layer_masks[1].transpose(2, 1, 0), src_img.affine, liver_layer_path)
    label_zyx = np.zeros_like(stack, dtype=np.uint8)
    for code, mask in layer_masks.items():
        if np.any(mask):
            label_zyx[mask] = code

    seg_xyz = np.transpose(label_zyx, (2, 1, 0))
    out_nii = Path(out_mask_path)
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    seg_img = nib.Nifti1Image(seg_xyz, src_img.affine)
    require_same_grid(src_img.shape, src_img.affine, seg_img.shape, seg_img.affine)
    nib.save(seg_img, str(out_nii))
    return out_nii
