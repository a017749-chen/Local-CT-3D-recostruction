"""Identify the label namespace carried by a segmentation."""
from __future__ import annotations

import json
from pathlib import Path

ANATOMY_LABELS = "liver3d-organs"
COUINAUD_LABELS = "liver3d-couinaud"
OTHER_LABELS = "liver3d-other"
LABEL_SCHEMAS = {ANATOMY_LABELS, COUINAUD_LABELS, OTHER_LABELS}
NNUNET_ANATOMY_TASKS = {"liver_segment": 1, "livertumor_segment": 2}


def run_label_schema(engine: str, preset: str | None, tasks: tuple[str, ...] = ()) -> str | None:
    if engine == "totalsegmentator":
        if preset == "liver_segments":
            return COUINAUD_LABELS
        if preset in {"total", "total_fast", "liver_combo", "liver_lesions", "liver_vessels"}:
            return ANATOMY_LABELS
        return None
    if engine == "heuristic_8bit":
        return ANATOMY_LABELS
    if engine == "nnunet" and tasks:
        if tasks == ("couinaud_segment",):
            return COUINAUD_LABELS
        return ANATOMY_LABELS if set(tasks) <= NNUNET_ANATOMY_TASKS.keys() else OTHER_LABELS
    return None


def require_anatomy_labels(mask_path: str | Path, header, declared: str | None) -> None:
    # The marker travels with a new mask even if it is copied away from the job directory.
    marker = header["intent_name"].tobytes().rstrip(b"\0").decode("ascii", errors="replace")
    embedded = marker if marker in LABEL_SCHEMAS else None
    if embedded is not None and declared is not None and embedded != declared:
        raise ValueError("分割檔內的標籤定義與指定定義不一致。")
    schema = embedded or declared
    if schema is None:
        # Older app jobs recorded the engine and TotalSegmentator preset in this file.
        result_path = Path(mask_path).with_name("pipeline_result.json")
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if not result.get("label_schema") and result.get("totalseg_task") in {"liver_combo", "liver_vessels"}:
                raise ValueError("舊版肝內血管未區分種類，請以新版重新分割再匯出。")
            schema = result.get("label_schema") or run_label_schema(
                result.get("engine_used"), result.get("totalseg_task"), tuple(result.get("nnunet_tasks") or ())
            )
    if schema is None:
        raise ValueError("無法確認遮罩的標籤定義。請用新版流程重建，或由呼叫端提供已核對的定義。")
    if schema != ANATOMY_LABELS:
        raise ValueError("LUS 匯出需要器官、病灶與血管標籤。肝段與其他標籤定義不適用。")
