"""Celery tasks for the async XML → Validate → Render pipeline."""

import logging
from datetime import datetime, timezone

from celery import Celery
from pymongo import MongoClient

from app.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "scenario_tasks",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    worker_concurrency=4,
)


def _get_sync_db():
    """Synchronous MongoDB connection for Celery worker context."""
    client = MongoClient(settings.MONGODB_URI)
    return client[settings.MONGODB_DATABASE]


def _update_scenario(db, batch_id: str, scenario_id: str, updates: dict):
    updates["updated_at"] = datetime.now(timezone.utc)
    db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": updates},
    )


def _update_batch_counts(db, batch_id: str):
    """Recompute batch aggregate counts from scenario statuses."""
    pipeline = [
        {"$match": {"batch_id": batch_id}},
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
    ]
    counts = {}
    for doc in db.test_scenarios.aggregate(pipeline):
        counts[doc["_id"]] = doc["count"]

    total = sum(counts.values())
    complete = counts.get("complete", 0)
    failed = counts.get("failed", 0)
    generating = counts.get("generating", 0)

    batch_status = "generating"
    if generating == 0 and (complete + failed) >= total:
        batch_status = "complete"

    db.scenario_batches.update_one(
        {"batch_id": batch_id},
        {
            "$set": {
                "total": total,
                "complete": complete,
                "failed": failed,
                "status": batch_status,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30)
def run_scenario_pipeline(self, batch_id: str, scenario_id: str):
    """
    Full pipeline for one scenario: XML generation → Validation → esmini render.
    Runs in Celery worker process (synchronous).
    """
    db = _get_sync_db()
    scenario = db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    if not scenario:
        logger.error(f"Scenario {scenario_id} in batch {batch_id} not found")
        return

    try:
        # --- Stage 1: XML Generation ---
        logger.info(f"[{scenario_id}] Stage 1: XML generation")
        _update_scenario(db, batch_id, scenario_id, {"status": "generating"})

        from app.services.xml_generator import generate_xosc

        xml_result = generate_xosc(
            scenario_id=scenario_id,
            description=scenario.get("description", ""),
            layers=scenario.get("layers", {}),
        )

        _update_scenario(db, batch_id, scenario_id, {
            "xml_content": xml_result["xml_content"],
            "xml_hash": xml_result["xml_hash"],
        })

        # --- Stage 2: Validation ---
        logger.info(f"[{scenario_id}] Stage 2: Validation")

        from app.services.validator import compute_overall_status, validate_scenario

        checks = validate_scenario(scenario.get("layers", {}))
        overall = compute_overall_status(checks)

        validation_doc = {
            "status": overall,
            "checks": checks,
        }
        _update_scenario(db, batch_id, scenario_id, {"validation": validation_doc})

        if overall == "error":
            _update_scenario(db, batch_id, scenario_id, {
                "status": "failed",
                "error_message": "Validation failed with errors",
            })
            _update_batch_counts(db, batch_id)
            return

        # --- Stage 3: esmini Render ---
        logger.info(f"[{scenario_id}] Stage 3: esmini render")

        from app.services.esmini_runner import render_scenario

        render_path = render_scenario(
            xosc_path=xml_result["xml_path"],
            scenario_id=scenario_id,
        )

        # Compute metrics
        entities = scenario.get("layers", {}).get("L4", {}).get("entities", [])
        ego = next((e for e in entities if e.get("id") == "Ego"), None)
        npc = next((e for e in entities if e.get("id") != "Ego"), None)
        ego_speed_kmh = float(ego.get("speed_ms", 0)) * 3.6 if ego else 0
        ttc = None
        if ego and npc:
            gap = abs(float(npc.get("init_pos_m", 0)) - float(ego.get("init_pos_m", 0)))
            rel_speed = abs(float(ego.get("speed_ms", 0)) - float(npc.get("speed_ms", 0)))
            ttc = gap / rel_speed if rel_speed > 0.01 else None

        metrics = {
            "ttc_s": round(ttc, 1) if ttc else None,
            "ego_speed_kmh": round(ego_speed_kmh, 1),
            "entity_count": len(entities),
            "odd": scenario.get("layers", {}).get("L1", {}).get("road_type", "unknown"),
        }

        _update_scenario(db, batch_id, scenario_id, {
            "render_path": render_path,
            "metrics": metrics,
            "status": "complete",
            "error_message": None,
        })

        logger.info(f"[{scenario_id}] Pipeline complete")

    except Exception as e:
        logger.error(f"[{scenario_id}] Pipeline failed: {e}")
        _update_scenario(db, batch_id, scenario_id, {
            "status": "failed",
            "error_message": str(e),
        })

    finally:
        _update_batch_counts(db, batch_id)
