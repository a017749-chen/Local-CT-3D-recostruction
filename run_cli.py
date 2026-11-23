"""CLI entrypoint for local de-identification, nnU-Net v2 segmentation, and 3D reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from liver3d.models import TOTALSEG_TASKS
from liver3d.pipeline import run_local_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Local De-identification, TotalSegmentator/nnU-Net v2 & 3D Reconstruction")
    parser.add_argument("--input", "-i", required=True, help="Path to .nii/.nii.gz file, DICOM folder, or JPG/PNG slice folder")
    parser.add_argument("--output", "-o", required=True, help="Output directory for de-identified volume, masks, and 3D HTML")
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "totalsegmentator", "nnunet", "heuristic_8bit"],
        help="Segmentation engine",
    )
    parser.add_argument(
        "--totalseg-task",
        default="liver_combo",
        choices=list(TOTALSEG_TASKS.keys()),
        help="TotalSegmentator CT task preset when engine=totalsegmentator",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["liver_segment", "livertumor_segment"],
        help="HuggingFace nnU-Net v2 tasks to run when engine=nnunet",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Inference device")
    parser.add_argument("--xy-spacing", type=float, default=0.703, help="In-plane spacing (mm) for 2D JPG/PNG stacks")
    parser.add_argument("--z-spacing", type=float, default=5.0, help="Slice thickness (mm) for 2D JPG/PNG stacks")
    args = parser.parse_args()

    res = run_local_pipeline(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        engine=args.engine,
        nnunet_tasks=tuple(args.tasks),
        totalseg_task=args.totalseg_task,
        device=args.device,
        xy_spacing_mm=args.xy_spacing,
        z_spacing_mm=args.z_spacing,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
