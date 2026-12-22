"""CLI entrypoint for local de-identification, segmentation, 3D reconstruction, and FLR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from liver3d.deidentify import list_dicom_series
from liver3d.flr import FLR_TASKS, parse_resected, write_flr_report
from liver3d.lus_export import export_lus_anatomy_rle
from liver3d.models import TOTALSEG_TASKS
from liver3d.pipeline import run_local_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Local De-identification, TotalSegmentator & 3D Reconstruction")
    parser.add_argument("--input", "-i", required=True, help="Path to .nii/.nii.gz file, DICOM folder, or JPG/PNG slice folder")
    parser.add_argument("--output", "-o", help="Output directory for de-identified volume, masks, and 3D HTML")
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "totalsegmentator", "heuristic_8bit"],
        help="Segmentation engine",
    )
    parser.add_argument(
        "--totalseg-task",
        default="liver_combo",
        choices=list(TOTALSEG_TASKS.keys()),
        help="TotalSegmentator CT task preset when engine=totalsegmentator",
    )
    parser.add_argument(
        "--flr-resect", nargs="+", type=int, metavar="SEGMENT",
        help="Couinaud segments to resect, e.g. 5 6 7 8. Requires --totalseg-task liver_flr or liver_segments",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Inference device")
    parser.add_argument("--xy-spacing", type=float, default=0.703, help="In-plane spacing (mm) for 2D JPG/PNG stacks")
    parser.add_argument("--z-spacing", type=float, default=5.0, help="Slice center spacing (mm) for 2D JPG/PNG stacks")
    parser.add_argument("--export-lus-rle", default=None, help="Optional output path for liverplan/anatomy-rle-1 JSON")
    parser.add_argument("--lus-spacing", type=float, default=2.0)
    parser.add_argument("--reviewed", action="store_true", help="Confirm manual review of 3D segmentation before exporting LUS RLE")
    parser.add_argument("--list-dicom-series", action="store_true")
    parser.add_argument("--dicom-series-uid")
    parser.add_argument("--jpeg-slice-order", choices=["head-first", "feet-first"], default="head-first")
    parser.add_argument("--jpeg-profile", choices=["standard", "legacy-venous"], default="standard")
    parser.add_argument("--no-smooth", action="store_true", help="Show the unsmoothed surface")
    args = parser.parse_args()
    if args.list_dicom_series:
        print(json.dumps(list_dicom_series(args.input), indent=2))
        return
    if not args.output:
        parser.error("--output is required for reconstruction")
    if args.flr_resect:
        if args.totalseg_task not in FLR_TASKS or args.engine == "heuristic_8bit":
            parser.error("--flr-resect requires TotalSegmentator with --totalseg-task liver_flr or liver_segments")
        try:
            parse_resected(args.flr_resect)
        except ValueError as exc:
            parser.error(str(exc))

    res = run_local_pipeline(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        engine=args.engine,
        totalseg_task=args.totalseg_task,
        device=args.device,
        xy_spacing_mm=args.xy_spacing,
        z_spacing_mm=args.z_spacing,
        jpeg_slice_order=args.jpeg_slice_order,
        jpeg_profile=args.jpeg_profile,
        dicom_series_uid=args.dicom_series_uid,
        smooth=not args.no_smooth,
    )
    if args.flr_resect:
        res["flr"] = write_flr_report(Path(args.output), args.flr_resect)
    if args.export_lus_rle:
        out_dir = Path(args.output)
        lus_payload = export_lus_anatomy_rle(
            res["deidentification"]["volume_path"],
            out_dir / "segmentation_labels.nii.gz",
            Path(args.export_lus_rle),
            input_type=res["deidentification"]["input_type"],
            reviewed=bool(args.reviewed),
            target_spacing_mm=args.lus_spacing,
            geometry_source=res["deidentification"]["geometry_source"],
        )
        res["lus_export"] = {
            "path": str(args.export_lus_rle),
            "volume_fingerprint": lus_payload["volume_fingerprint"],
            "lesions": lus_payload["lesions"],
        }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
