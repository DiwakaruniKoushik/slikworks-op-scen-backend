"""
SLIKWORKS — Video Pipeline API Routes

Two endpoints (pure polling, no webhook):

1. POST /api/v1/projects/{project_id}/video/upload
   Upload video → R2 → create scenario_batches doc → trigger RunPod → return batch_id.
   Returns immediately. Frontend transitions to "generating" state and polls.

2. GET /api/v1/projects/{project_id}/video/jobs/{batch_id}
   Frontend polls this every 3–5s. While the batch is "processing", this
   endpoint asks RunPod /status for current job state. When RunPod reports
   COMPLETED, the result is ingested into test_scenarios and the batch flips
   to "reviewing". When reviewing, presigned URLs for chunk videos are
   attached for the split-layout review UI.

Video scenarios share the same review UI edit endpoints as Excel scenarios
(PATCH /batches/{batch_id}/scenarios/{scenario_id} in batch.py). No XML
generation for video in v1 — batch reaches its final state at "reviewing".
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.auth import require_project_access, verify_supabase_token
from app.db import get_database
from app.services import video_service

logger = logging.getLogger(__name__)
router = APIRouter()


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
MAX_VIDEO_BYTES = 500 * 1024 * 1024  # 500MB


def _generate_batch_id() -> str:
    """Match the existing BATCH-YYYYMMDD-NNNNNN convention from batch.py."""
    return f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"


# ─────────────────────────────────────────────────────────────
# POST /projects/{project_id}/video/upload
# ─────────────────────────────────────────────────────────────

@router.post("/projects/{project_id}/video/upload")
async def upload_video(
    project_id: str,
    name: str = Form(..., description="Batch name shown in UI"),
    file: UploadFile = File(..., description="Video file (mp4, mov, avi, mkv)"),
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_project_access),
):
    """
    Receive a video upload, push to R2, create a scenario_batches doc with
    status='processing', trigger RunPod, return batch_id. The frontend uses
    the returned batch_id to start polling /jobs/{batch_id}.
    """
    # ── Validate ──
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    fname_lower = file.filename.lower()
    if not fname_lower.endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="File is empty")
    if len(file_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Video too large (max {MAX_VIDEO_BYTES // (1024 * 1024)}MB)",
        )

    # ── Build identifiers ──
    batch_id = _generate_batch_id()
    safe_filename = file.filename.replace("/", "_").replace("\\", "_")
    video_key = f"uploads/{batch_id}/{safe_filename}"

    print(
        f"[Video] upload: project={project_id} batch={batch_id} "
        f"file='{file.filename}' size={len(file_bytes)}",
        flush=True,
    )

    # ── Upload to R2 ──
    try:
        await video_service.upload_video_to_r2(
            file_bytes=file_bytes,
            key=video_key,
            content_type=file.content_type or "video/mp4",
        )
    except Exception as e:
        logger.error(f"[Video] R2 upload failed for batch {batch_id}: {e}")
        raise HTTPException(status_code=502, detail=f"Failed to upload video: {e}")

    # ── Create batch document ──
    db = await get_database()
    now = datetime.now(timezone.utc)
    batch_doc = {
        "batch_id": batch_id,
        "project_id": project_id,
        "name": name,
        "source_file": file.filename,
        "source": "video",
        "column_mappings": [],
        "total": 0,
        "ready": 0,
        "needs_review": 0,
        "errors": 0,
        "complete": 0,
        "failed": 0,
        "skipped": 0,
        "status": "processing",
        "created_at": now,
        "updated_at": now,
        # Video-specific
        "video_key": video_key,
        "video_filename": file.filename,
        "video_size_bytes": len(file_bytes),
        "runpod_job_id": None,
        "duration_s": None,
        "processing_time_s": None,
        "error": None,
    }
    await db.scenario_batches.insert_one(batch_doc)

    # ── Trigger RunPod (no webhook — polling handles completion) ──
    try:
        runpod_job_id = await video_service.trigger_runpod_job(
            video_key=video_key,
            job_id=batch_id,
        )
    except Exception as e:
        logger.error(f"[Video] RunPod trigger failed for batch {batch_id}: {e}")
        await db.scenario_batches.update_one(
            {"batch_id": batch_id},
            {"$set": {
                "status": "failed",
                "error": f"RunPod trigger failed: {e}",
                "updated_at": datetime.now(timezone.utc),
            }},
        )
        raise HTTPException(status_code=502, detail=f"Failed to trigger video pipeline: {e}")

    await db.scenario_batches.update_one(
        {"batch_id": batch_id},
        {"$set": {
            "runpod_job_id": runpod_job_id,
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    print(
        f"[Video] upload complete: batch={batch_id} runpod_job={runpod_job_id} — polling will pick up completion",
        flush=True,
    )

    return {"batch_id": batch_id, "status": "processing"}


# ─────────────────────────────────────────────────────────────
# GET /projects/{project_id}/video/jobs/{batch_id}
# ─────────────────────────────────────────────────────────────

@router.get("/projects/{project_id}/video/jobs/{batch_id}")
async def get_video_job_status(
    project_id: str,
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_project_access),
):
    """
    Frontend polls this every 3–5s. Returns:
      - status: "processing" | "reviewing" | "failed"
      - scenarios + presigned URLs when reviewing
      - error when failed

    While processing, this endpoint also calls RunPod /status. When RunPod
    reports COMPLETED, the result is ingested into test_scenarios in this
    same request before returning.
    """
    db = await get_database()
    batch = await db.scenario_batches.find_one(
        {"batch_id": batch_id, "project_id": project_id},
        {"_id": 0},
    )
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    response: Dict[str, Any] = {
        "batch_id": batch_id,
        "status": batch["status"],
        "name": batch.get("name"),
        "source": batch.get("source"),
        "created_at": batch.get("created_at"),
        "updated_at": batch.get("updated_at"),
    }

    # ── While processing: check RunPod for completion ──
    if batch["status"] == "processing":
        runpod_job_id = batch.get("runpod_job_id")
        if runpod_job_id:
            try:
                runpod_status = await video_service.fetch_runpod_result(runpod_job_id)
                rp_state = runpod_status.get("status")

                if rp_state == "COMPLETED":
                    await _ingest_runpod_result(db, batch_id, runpod_status.get("output") or {})
                    batch = await db.scenario_batches.find_one(
                        {"batch_id": batch_id}, {"_id": 0}
                    )
                    response["status"] = batch["status"]
                    response["updated_at"] = batch.get("updated_at")
                elif rp_state in ("FAILED", "CANCELLED", "TIMED_OUT"):
                    err = runpod_status.get("error") or f"RunPod {rp_state}"
                    await db.scenario_batches.update_one(
                        {"batch_id": batch_id, "status": "processing"},
                        {"$set": {
                            "status": "failed",
                            "error": err,
                            "updated_at": datetime.now(timezone.utc),
                        }},
                    )
                    response["status"] = "failed"
                    response["error"] = err
                # IN_QUEUE / IN_PROGRESS: leave status as "processing", frontend keeps polling
            except Exception as e:
                # RunPod API hiccup — don't fail the poll, frontend will retry
                logger.warning(f"[Video] RunPod status check failed for {batch_id}: {e}")

    # ── When reviewing: load scenarios + attach presigned URLs ──
    if batch["status"] == "reviewing":
        scenarios = await db.test_scenarios.find(
            {"batch_id": batch_id, "project_id": project_id},
            {"_id": 0},
        ).sort("source_row", 1).to_list(length=1000)

        enriched = video_service.attach_presigned_urls(
            scenarios=scenarios,
            video_key=batch.get("video_key"),
        )
        response["scenarios"] = enriched["scenarios"]
        response["original_video_url"] = enriched["original_video_url"]
        response["duration_s"] = batch.get("duration_s")
        response["total_scenarios"] = batch.get("total")
        response["processing_time_s"] = batch.get("processing_time_s")
        response["video_filename"] = batch.get("video_filename")

    if batch["status"] == "failed":
        response["error"] = batch.get("error")

    return response


# ─────────────────────────────────────────────────────────────
# Helper: ingest a completed RunPod result into Mongo
# ─────────────────────────────────────────────────────────────

async def _ingest_runpod_result(db, batch_id: str, runpod_output: dict):
    """
    Take a RunPod 'completed' output, map to scenarios, insert into
    test_scenarios, update batch totals, flip batch to 'reviewing'.

    Idempotent: a conditional update on status='processing' prevents
    double-ingestion if two near-simultaneous polls both see COMPLETED.
    """
    batch = await db.scenario_batches.find_one({"batch_id": batch_id})
    if not batch:
        return

    if batch.get("status") != "processing":
        # Already ingested by a concurrent poll
        return

    # Worker emits {"status": "completed"} on success or {"status": "failed", "error": ...} on failure
    if runpod_output.get("status") != "completed":
        err = runpod_output.get("error", "Worker did not report completion")
        await db.scenario_batches.update_one(
            {"batch_id": batch_id, "status": "processing"},
            {"$set": {
                "status": "failed",
                "error": err,
                "updated_at": datetime.now(timezone.utc),
            }},
        )
        return

    project_id = batch["project_id"]

    scenarios = video_service.map_runpod_to_scenarios(
        runpod_output=runpod_output,
        batch_id=batch_id,
        project_id=project_id,
    )

    # Conditional flip: only this poll commits the result
    result = await db.scenario_batches.update_one(
        {"batch_id": batch_id, "status": "processing"},
        {"$set": {
            "status": "reviewing",
            "total": len(scenarios),
            "needs_review": len(scenarios),
            "ready": 0,
            "errors": 0,
            "duration_s": runpod_output.get("duration_s"),
            "processing_time_s": runpod_output.get("processing_time_s"),
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    # If matched_count is 0, another poll beat us to it — don't insert duplicate scenarios
    if result.matched_count == 0:
        return

    if scenarios:
        await db.test_scenarios.insert_many(scenarios)

    print(
        f"[Video] ingested {len(scenarios)} scenarios for batch={batch_id} — flipped to 'reviewing'",
        flush=True,
    )