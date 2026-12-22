"""Append-only physician review log for reconstructions. Local file, no image data."""
from __future__ import annotations

import json
import re
import statistics
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from liver3d.flr import file_sha256

REVIEW_SCHEMA = "liver3d/physician-review-1"
LOG_NAME = "physician_reviews.jsonl"
OUTCOMES = {"acceptable": "可接受", "unacceptable": "不可接受", "failed": "重建失敗"}
ISSUES = {
    "liver_boundary": "肝臟邊界",
    "tumor": "腫瘤",
    "vessels": "血管",
    "segments": "肝段",
    "orientation": "方向或比例",
    "other": "其他",
}
# A hyphen and at most four digits: a record number, national ID or birthday cannot match.
CASE_CODE = re.compile(r"[A-Z][A-Z0-9]{0,9}-\d{1,4}")
_LOG_LOCK = threading.Lock()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def build_review(job_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    case_code = str(payload.get("case_code") or "").strip().upper()
    if not CASE_CODE.fullmatch(case_code):
        raise ValueError("研究編號格式為英文代碼、連字號加 1 到 4 位數字，例如 HBP-001。請勿使用病歷號、姓名或生日。")
    reviewer = str(payload.get("reviewer") or "").strip()
    if not 1 <= len(reviewer) <= 20 or not reviewer.isprintable():
        raise ValueError("請填覆核醫師（20 字以內）。")
    outcome = payload.get("outcome")
    if outcome not in OUTCOMES:
        raise ValueError("請選擇覆核結果。")
    minutes = payload.get("correction_minutes")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not 0 <= minutes <= 600:
        raise ValueError("修正時間請填 0 到 600 分鐘，沒有修正請填 0。")
    issues = payload.get("issues") or []
    if not isinstance(issues, list) or any(i not in ISSUES for i in issues):
        raise ValueError("問題類別不正確。")
    if outcome == "unacceptable" and not issues:
        raise ValueError("不可接受時，請至少勾選一個問題類別。")

    result = _read_json(job_dir / "pipeline_result.json")
    mask = job_dir / "segmentation_labels.nii.gz"
    finished = bool(result) and mask.is_file()
    if outcome == "failed" and finished:
        raise ValueError("這次重建已完成，請選擇可接受或不可接受。")
    if outcome != "failed" and not finished:
        raise ValueError("這次重建沒有完成，請選擇重建失敗。")
    if outcome == "acceptable" and result["reconstruction"]["status"] == "no_surface":
        raise ValueError("沒有可檢視的構造表面，不能記為可接受。")

    return {
        "schema": REVIEW_SCHEMA,
        "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "case_code": case_code,
        "reviewer": reviewer,
        "outcome": outcome,
        "correction_minutes": minutes,
        "issues": sorted(set(issues)),
        "job_id": job_dir.name,
        "engine": result.get("engine_used"),
        "task": result.get("totalseg_task"),
        "segmentation_sha256": file_sha256(mask) if finished else None,
    }


def append_review(runs_dir: Path, job_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Earlier entries are never rewritten. A re-review of the same case is a new line."""
    record = build_review(job_dir, payload)
    with _LOG_LOCK, open(runs_dir / LOG_NAME, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def summarize_reviews(runs_dir: Path, year: int) -> dict[str, Any]:
    """Count each case once, using its latest review in the year. Failures stay in the denominator."""
    latest: dict[str, dict[str, Any]] = {}
    log = runs_dir / LOG_NAME
    with _LOG_LOCK:
        lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
            reviewed_year = datetime.fromisoformat(record["reviewed_at"]).year
            if record["outcome"] not in OUTCOMES:
                raise ValueError(record["outcome"])
            code = record["case_code"]
        except (ValueError, KeyError, TypeError) as exc:
            # Skipping a damaged line would silently change the acceptance rate.
            raise ValueError(f"覆核紀錄第 {number} 行無法讀取，請先修復 {LOG_NAME}。") from exc
        if reviewed_year == year:
            latest[code] = record
    records = list(latest.values())
    accepted = [r for r in records if r["outcome"] == "acceptable"]
    return {
        "year": year,
        "cases": len(records),
        "outcomes": {key: sum(r["outcome"] == key for r in records) for key in OUTCOMES},
        "acceptable_percent": round(100.0 * len(accepted) / len(records), 1) if records else None,
        "acceptable_without_correction": sum(r["correction_minutes"] == 0 for r in accepted),
        "median_correction_minutes": statistics.median(r["correction_minutes"] for r in accepted) if accepted else None,
    }
