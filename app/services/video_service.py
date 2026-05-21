"""
SLIKWORKS — Video Service

R2 storage, RunPod client, and worker→TestScenario mapping for the video pipeline.
Video scenarios converge with Excel scenarios at the test_scenarios collection;
review UI is shared (edits go through existing PATCH endpoint), XML generation
is NOT used for video in v1.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import boto3
import httpx
from botocore.config import Config
from fastapi.concurrency import run_in_threadpool

from app.config import settings


# ──────────────────────────────────────────────
# R2 CLIENT
# ──────────────────────────────────────────────

def _r2_client():
    """boto3 S3 client configured for Cloudflare R2."""
    return boto3.client(
        "s3",
        endpoint_url=settings.R2_ENDPOINT_URL,
        aws_access_key_id=settings.R2_ACCESS_KEY_ID,
        aws_secret_access_key=settings.R2_SECRET_ACCESS_KEY,
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "adaptive"},
        ),
        region_name="auto",
    )


async def upload_video_to_r2(file_bytes: bytes, key: str, content_type: str = "video/mp4") -> str:
    """
    Upload video bytes to R2. Runs in a thread pool because boto3 is sync —
    keeps the event loop free while a large upload is in flight.
    """
    def _put():
        client = _r2_client()
        client.put_object(
            Bucket=settings.R2_BUCKET_NAME,
            Key=key,
            Body=file_bytes,
            ContentType=content_type,
        )
        return key

    return await run_in_threadpool(_put)


def get_presigned_url(key: str, expires_in: int = 86400) -> str:
    """
    Generate a presigned GET URL for an R2 object. Default 24h TTL — long
    enough for engineers to keep a review tab open all day. The underlying
    R2 object is permanent; only the link expires.
    """
    client = _r2_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": settings.R2_BUCKET_NAME, "Key": key},
        ExpiresIn=expires_in,
    )


# ──────────────────────────────────────────────
# RUNPOD CLIENT
# ──────────────────────────────────────────────

RUNPOD_BASE_URL = "https://api.runpod.ai/v2"


async def trigger_runpod_job(video_key: str, job_id: str) -> str:
    """
    Trigger the RunPod serverless worker. Returns RunPod's internal job ID,
    which we store on the batch doc for /status polling.
    """
    url = f"{RUNPOD_BASE_URL}/{settings.RUNPOD_ENDPOINT_ID}/run"
    payload = {"input": {"video_key": video_key, "job_id": job_id}}
    headers = {
        "Authorization": f"Bearer {settings.RUNPOD_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    return data["id"]


async def fetch_runpod_result(runpod_job_id: str) -> dict:
    """
    Fetch a RunPod job's full status/result. Returns the raw RunPod response:
        {
            "id": "...",
            "status": "IN_QUEUE" | "IN_PROGRESS" | "COMPLETED" | "FAILED" | "CANCELLED" | "TIMED_OUT",
            "output": {...},   # present when COMPLETED
            "error": "...",    # present when FAILED
        }
    """
    url = f"{RUNPOD_BASE_URL}/{settings.RUNPOD_ENDPOINT_ID}/status/{runpod_job_id}"
    headers = {"Authorization": f"Bearer {settings.RUNPOD_API_KEY}"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()


# ──────────────────────────────────────────────
# WORKER → TestScenario MAPPER
# ──────────────────────────────────────────────

# Worker vehicle types → Entity category enum (car|truck|motorcycle|bicycle|pedestrian|obstacle)
_CATEGORY_MAP = {
    "car": "car",
    "truck": "truck",
    "van": "truck",
    "bus": "truck",
    "motorcycle": "motorcycle",
    "bike": "motorcycle",
    "cyclist": "bicycle",
    "bicycle": "bicycle",
    "pedestrian": "pedestrian",
}


def _map_category(worker_type: Optional[str]) -> str:
    """Worker vehicle type → Entity.category. Defaults to 'car'."""
    return _CATEGORY_MAP.get((worker_type or "").lower().strip(), "car")


def _map_position(position_text: Optional[str]) -> Tuple[int, float, float]:
    """
    Worker free-text position → (lane_offset, init_pos_m, heading_deg).

    Heuristic — engineer corrects in review. Convention:
      lane_offset: +1 = left of ego, -1 = right of ego, 0 = same lane
      init_pos_m: positive = ahead of ego, negative = behind
      heading_deg: 0 = same direction, 180 = oncoming
    """
    if not position_text:
        return (0, 40.0, 0.0)

    p = position_text.lower()

    # Heading: oncoming flips direction
    heading_deg = 180.0 if "oncoming" in p else 0.0

    # Lateral position
    if "left" in p:
        lane_offset = 1
    elif "right" in p:
        lane_offset = -1
    else:
        lane_offset = 0

    # Longitudinal position
    if "behind" in p:
        init_pos_m = -20.0
    elif "alongside" in p or "adjacent" in p or "beside" in p or "side" in p:
        init_pos_m = 0.0
    else:
        # "ahead", "in front", or unspecified → assume ahead
        init_pos_m = 40.0

    # Oncoming heuristics: typically further out, on the other side of the road
    if heading_deg == 180.0:
        init_pos_m = max(init_pos_m, 60.0)
        if lane_offset == 0:
            lane_offset = 1  # oncoming in same lane is unusual; assume other side

    return (lane_offset, init_pos_m, heading_deg)


def _map_behaviour(behaviour_text: Optional[str]) -> str:
    """
    Worker free-text behaviour → Entity.action enum.
    Allowed: static|follow|cut_in_left|cut_in_right|brake|accelerate|
             overtake_left|overtake_right|cross_road|oncoming
    """
    if not behaviour_text:
        return "static"

    b = behaviour_text.lower()

    if "brak" in b:
        return "brake"
    if "accel" in b:
        return "accelerate"
    if "merg" in b or "cut" in b:
        return "cut_in_right" if "right" in b else "cut_in_left"
    if "overtak" in b or "passing" in b:
        return "overtake_right" if "right" in b else "overtake_left"
    if "cross" in b:
        return "cross_road"
    if "oncoming" in b:
        return "oncoming"
    if (
        "similar" in b
        or "follow" in b
        or "traveling" in b
        or "with traffic" in b
        or "lane following" in b
    ):
        return "follow"

    return "static"


def _build_entities(worker_l4: dict) -> List[dict]:
    """
    Build the Entity list expected by L4MovingObjects from the worker's
    flat L4 dict (ego scalars + npc_vehicles list).
    """
    worker_l4 = worker_l4 or {}
    entities: List[dict] = []

    # Ego
    ego_speed = worker_l4.get("ego_speed_ms")
    ego_pos = worker_l4.get("ego_start_position_m", 0)
    entities.append({
        "id": "Ego",
        "type": "car",
        "category": "car",
        "init_pos_m": float(ego_pos) if ego_pos is not None else 0.0,
        "speed_ms": float(ego_speed) if ego_speed is not None else None,
        "lane_offset": 0,
        "heading_deg": 0.0,
    })

    # NPCs
    npcs = worker_l4.get("npc_vehicles", []) or []
    for i, npc in enumerate(npcs, start=1):
        category = _map_category(npc.get("type"))
        lane_offset, init_pos_m, heading_deg = _map_position(npc.get("position"))
        action = _map_behaviour(npc.get("behaviour"))

        entities.append({
            "id": f"NPC{i}",
            "type": category,
            "category": category,
            "init_pos_m": init_pos_m,
            "speed_ms": None,   # worker doesn't observe NPC speeds — engineer fills in review
            "lane_offset": lane_offset,
            "heading_deg": heading_deg,
            "action": action,
        })

    return entities


def _build_validation_checks(worker_scenario: dict) -> dict:
    """
    Map the worker's `corrections` list (e.g. NPC count fixes) into the
    existing ValidationResult shape so the review UI shows them as warnings.
    """
    corrections = worker_scenario.get("corrections") or []
    if not corrections:
        return {"status": "pending", "checks": []}

    checks = [
        {
            "id": f"video_correction_{i}",
            "result": "warning",
            "message": str(c),
            "auto_fixable": False,
        }
        for i, c in enumerate(corrections)
    ]
    return {"status": "warning", "checks": checks}


def _generate_scenario_id(batch_id: str, idx: int) -> str:
    """Match the existing SC-<batch-suffix>-NNNN convention from batch.py."""
    return f"SC-{batch_id.split('-')[-1]}-{idx:04d}"


def map_runpod_to_scenarios(
    runpod_output: dict,
    batch_id: str,
    project_id: str,
) -> List[dict]:
    """
    Convert RunPod worker output → list of test_scenarios documents ready for Mongo insertion.

    Each document follows TestScenarioBase shape (see app/models/scenario.py).
    All scenarios start at status="needs_review"; engineer's first PATCH
    will recompute missing_fields and possibly flip status to "ready".
    """
    now = datetime.now(timezone.utc)
    out: List[dict] = []

    for s in runpod_output.get("scenarios", []):
        worker_id = s.get("id", len(out) + 1)
        scenario_id = _generate_scenario_id(batch_id, worker_id)

        # Use the worker's short structured name as the display label.
        # The long narrative description is dropped — engineer doesn't need it.
        name = (s.get("name") or "").strip()
        desc = (s.get("description") or "").strip()
        display_label = name or desc

        # Build PEGASUS layers in your schema shape
        layers = {
            "L1": s.get("L1") or {},
            "L2": s.get("L2") or {"signs": [], "markings": [], "roadside_features": []},
            "L3": s.get("L3") or {},
            "L4": {"entities": _build_entities(s.get("L4") or {})},
            "L5": s.get("L5") or {},
            "L6": s.get("L6") or {"status": "not_available"},
        }

        # Pre-compute basic metrics for the review UI
        entities = layers["L4"]["entities"]
        metrics = {
            "entity_count": len(entities),
            "odd": (layers.get("L1") or {}).get("road_type", "unknown"),
        }

        doc = {
            "scenario_id": scenario_id,
            "batch_id": batch_id,
            "project_id": project_id,
            "name": name,                  # short structured label from the worker
            "description": display_label,  # mirror of name for shared display code
            "source": "video",
            "source_row": worker_id,
            "layers": layers,
            "template_id": "custom",
            "template_confidence": "low",
            "missing_fields": [],
            "ai_inferred_fields": [],   # all fields AI-inferred for video; left empty for v1
            "xml_content": None,
            "xml_hash": None,
            "render_path": None,
            "validation": _build_validation_checks(s),
            "metrics": metrics,
            "status": "needs_review",   # engineer must review before "ready"
            "error_message": None,
            "created_at": now,
            "updated_at": now,
            # Video-specific
            "chunk_index": s.get("chunk"),
            "start_time_sec": s.get("start_time_sec"),
            "end_time_sec": s.get("end_time_sec"),
            "evidence_chunk_key": s.get("evidence_chunk_key"),
            "evidence_frame_keys": s.get("evidence_frame_keys", []),
            "scenario_group": s.get("scenario_group"),
        }
        out.append(doc)

    return out


# ──────────────────────────────────────────────
# REVIEW PAYLOAD HELPER
# ──────────────────────────────────────────────

def attach_presigned_urls(
    scenarios: List[dict],
    video_key: Optional[str],
) -> dict:
    enriched = []
    for s in scenarios:
        s = {k: v for k, v in s.items() if k != "_id"}
        chunk_key = s.get("evidence_chunk_key")
        s["evidence_chunk_url"] = get_presigned_url(chunk_key) if chunk_key else None

        # Evidence frame URLs
        s["evidence_frame_urls"] = [
            get_presigned_url(k) for k in (s.get("evidence_frame_keys") or []) if k
        ]

        # Sign crop URLs
        signs = (s.get("layers") or {}).get("L2", {}).get("signs", [])
        for sign in signs:
            if isinstance(sign, dict) and sign.get("snapshot_key"):
                sign["snapshot_url"] = get_presigned_url(sign["snapshot_key"])

        enriched.append(s)

    return {
        "scenarios": enriched,
        "original_video_url": get_presigned_url(video_key) if video_key else None,
    }