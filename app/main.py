from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.report_markdown import build_markdown_report
from src.retriever import CharacterRetriever
from src.runtime_bootstrap import ensure_runtime_artifacts

_config = load_config()
_retriever: CharacterRetriever | None = None
_warmup_status = {"ready": False, "loading": False, "error": None}
_warmup_lock = threading.Lock()


def _warm_retriever() -> None:
    global _retriever
    with _warmup_lock:
        if _warmup_status["ready"] and _retriever is not None:
            return
        if _warmup_status["loading"]:
            return
        _warmup_status["loading"] = True
        _warmup_status["error"] = None
    try:
        ensure_runtime_artifacts(PROJECT_ROOT)
        _retriever = CharacterRetriever(config=_config)
        with _warmup_lock:
            _warmup_status["ready"] = True
            _warmup_status["loading"] = False
    except Exception as exc:  # pragma: no cover
        with _warmup_lock:
            _warmup_status["loading"] = False
            _warmup_status["error"] = str(exc)


def _wait_retriever(timeout_s: float = 300.0) -> CharacterRetriever:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _retriever is not None and _warmup_status["ready"]:
            return _retriever
        if _warmup_status.get("error") and not _warmup_status["loading"]:
            break
        if not _warmup_status["loading"] and not _warmup_status["ready"]:
            _warm_retriever()
        time.sleep(0.4)
    if _retriever is None:
        raise RuntimeError(_warmup_status.get("error") or "Retriever failed to initialize")
    return _retriever


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_retriever, daemon=True, name="retriever-warmup").start()
    yield


app = FastAPI(
    title="Anime Compliance API",
    description="11-character visual similarity screening (non-legal advice).",
    version="0.3.0",
    lifespan=lifespan,
)

# Pages (GitHub) → API (Render) cross-origin. Override with CORS_ORIGINS=comma-separated.
_cors = (os.environ.get("CORS_ORIGINS") or "*").strip()
_origins = [o.strip() for o in _cors.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = PROJECT_ROOT / "app" / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/")
def index():
    page = _static_dir / "index.html"
    if page.exists():
        return FileResponse(page)
    return {"message": "Upload UI not found. Use POST /detect"}


def get_retriever() -> CharacterRetriever:
    return _wait_retriever()


@app.get("/health")
def health():
    ff = (_config.get("feature_first") or {}).get("enabled", False)
    return {
        "status": "ok",
        "scheme": _config.get("inference", {}).get("scheme", "H_finetuned"),
        "screening_mode": "feature_first" if ff else "character_first",
        "model_ready": bool(_warmup_status["ready"]),
        "model_loading": bool(_warmup_status["loading"]),
        "warmup_error": _warmup_status.get("error"),
        "latency_hint_zh": (
            "Model warmed up; ~20–30 seconds per image (including segmentation)."
            if _warmup_status["ready"]
            else "Model loading; first detection may take 30–60 seconds, please wait."
        ),
    }


@app.post("/warmup")
def warmup():
    """阻塞直到模型就绪（演示前可点一次）。"""
    try:
        _wait_retriever(timeout_s=360.0)
        return {"ready": True, "loading": False, "error": None}
    except Exception as exc:
        return {"ready": False, "loading": False, "error": str(exc)}


def _read_cases() -> list[dict[str, Any]]:
    labels_path = PROJECT_ROOT / "eval" / "test_labels.csv"
    if not labels_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with labels_path.open("r", encoding=encoding, newline="") as f:
                for row in csv.DictReader(f):
                    enabled = str(row.get("enabled", "true")).strip().lower() in {
                        "1",
                        "true",
                        "yes",
                    }
                    if not enabled:
                        continue
                    rows.append(
                        {
                            "image_path": row.get("image_path", ""),
                            "expected_character": row.get("expected_character", ""),
                            "case_type": row.get("case_type", "single"),
                            "notes": row.get("notes", ""),
                        }
                    )
            return rows
        except UnicodeDecodeError:
            continue
    return rows


@app.get("/api/cases")
def api_cases(case_type: str | None = None):
    cases = _read_cases()
    if case_type:
        cases = [c for c in cases if c.get("case_type") == case_type]
    return {"total": len(cases), "cases": cases}


async def _detect_file(file: UploadFile, upload_mode: str = "original") -> dict[str, Any]:
    mode = (upload_mode or "original").strip().lower()
    if mode not in {"original", "doujin", "fanart"}:
        mode = "original"
    if mode == "fanart":
        mode = "doujin"
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        retriever = get_retriever()
        result = retriever.detect(tmp_path)
        payload = retriever.to_dict(result, image_path=tmp_path)
        payload["source_filename"] = file.filename
        payload["upload_mode"] = mode
        # 同人模式：仅影响展示文案，不改底层特征分数
        if mode == "doujin" and payload.get("artist_report"):
            ar = payload["artist_report"]
            ar["upload_mode"] = "doujin"
            ar["summary_zh"] = (
                "[Doujin reference mode] This tool does not judge whether the character is "
                "in-library or the legality of fan works; the following are only visual "
                "references against monitored-library distinctive regions for your own use."
                + ((" " + (ar.get("summary_zh") or "")) if ar.get("summary_zh") else "")
            )
        elif payload.get("artist_report"):
            payload["artist_report"]["upload_mode"] = "original"
        return payload
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    upload_mode: str = "original",
):
    return JSONResponse(await _detect_file(file, upload_mode=upload_mode))


@app.post("/detect/batch")
async def detect_batch(
    files: list[UploadFile] = File(...),
    upload_mode: str = "original",
):
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file in files:
        try:
            results.append(await _detect_file(file, upload_mode=upload_mode))
        except Exception as exc:
            errors.append({"filename": file.filename or "unknown", "error": str(exc)})
    return JSONResponse({"count": len(results), "results": results, "errors": errors})


@app.post("/report")
async def report(
    file: UploadFile = File(...),
    upload_mode: str = "original",
):
    payload = await _detect_file(file, upload_mode=upload_mode)
    markdown = build_markdown_report(payload)
    return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")


@app.post("/report/json")
async def report_from_json(payload: dict[str, Any]):
    markdown = build_markdown_report(payload)
    return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")


# ----- 创作监控：告警缓存 + 报告页 -----

import json
import re
import uuid
from datetime import datetime, timezone

_ARTIFACT_ALERTS = PROJECT_ROOT / "artifacts" / "monitor_alerts"


def _alerts_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if local:
        preferred = Path(local) / "AnimeCompliance" / "alerts"
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    _ARTIFACT_ALERTS.mkdir(parents=True, exist_ok=True)
    return _ARTIFACT_ALERTS


@app.post("/monitor/alerts")
async def monitor_save_alert(payload: dict[str, Any]):
    alert_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    path = _alerts_dir() / f"{alert_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # 开发备份：同步一份到仓库 artifacts（便于调试）
    try:
        _ARTIFACT_ALERTS.mkdir(parents=True, exist_ok=True)
        ( _ARTIFACT_ALERTS / f"{alert_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass
    return {
        "id": alert_id,
        "path": str(path),
        "report_url": f"/monitor/report?id={alert_id}",
    }


@app.get("/monitor/alerts/{alert_id}")
def monitor_get_alert(alert_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_\-]{6,64}", alert_id):
        return JSONResponse({"error": "invalid id"}, status_code=400)
    path = _alerts_dir() / f"{alert_id}.json"
    if not path.exists():
        alt = _ARTIFACT_ALERTS / f"{alert_id}.json"
        if alt.exists():
            path = alt
        else:
            return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/monitor/report")
def monitor_report_page():
    page = _static_dir / "monitor" / "report.html"
    if page.exists():
        return FileResponse(page)
    return JSONResponse({"error": "monitor report page missing"}, status_code=404)
