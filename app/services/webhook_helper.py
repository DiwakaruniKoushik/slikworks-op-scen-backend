"""Fire-and-forget webhook helper — broadcasts scenario updates via the
projectlevel-backend so connected WebSocket clients in the same project room
see changes in near-real-time.

Never raises: collaboration backend outages must not break scenario operations.
"""

import asyncio
import logging
from typing import Any, Coroutine, Literal, Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Keep strong references to in-flight tasks so the event loop's GC doesn't
# cancel them mid-request (Python 3.11+ behavior).
_background_tasks: set[asyncio.Task] = set()


def fire_and_forget(coro: Coroutine[Any, Any, Any]) -> None:
    """Schedule a coroutine to run in the background without awaiting it."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

ScenarioUpdateType = Literal[
    "field",
    "template",
    "bulk_fill",
    "fill_from_description",
    "backfill",
    "generation_started",
    "generation_complete",
    "regenerate",
    "comment_added",
    "comment_edited",
    "comment_deleted",
    "status_changed", 
]


async def trigger_scenario_update_webhook(
    project_id: str,
    user_email: str,
    update_type: ScenarioUpdateType,
    batch_id: Optional[str] = None,
    scenario_id: Optional[str] = None,
    comment_id: Optional[str] = None,
) -> None:
    """POST to {COLLABORATION_BACKEND_URL}/api/v1/webhooks/scenario-updated.

    All arguments are optional except `project_id`, `user_email`, and
    `update_type`. On any failure the call swallows the exception and logs —
    it must never break the parent request.
    """
    if not settings.COLLABORATION_BACKEND_URL:
        logger.debug("COLLABORATION_BACKEND_URL not configured; skipping webhook")
        return

    if not project_id:
        logger.debug("No project_id — skipping scenario webhook")
        return

    url = f"{settings.COLLABORATION_BACKEND_URL}/api/v1/webhooks/scenario-updated"
    payload = {
        "projectId":  project_id,
        "updatedBy":  user_email or "unknown",
        "updateType": update_type,
        "batchId":    batch_id,
        "scenarioId": scenario_id,
        "commentId":  comment_id,
    }
    # Strip None values — webhook's Pydantic model has Optional[...] defaults
    payload = {k: v for k, v in payload.items() if v is not None}

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                logger.info(
                    f"📡 scenario webhook OK: project={project_id} "
                    f"type={update_type} batch={batch_id} scenario={scenario_id}"
                )
            else:
                logger.warning(
                    f"⚠️ scenario webhook failed {resp.status_code}: {resp.text}"
                )
    except httpx.ConnectError as e:
        logger.warning(f"⚠️ Cannot reach collaboration backend: {e}")
    except httpx.TimeoutException:
        logger.warning(f"⚠️ Scenario webhook timed out for project {project_id}")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"⚠️ Scenario webhook error: {type(e).__name__}: {e}")


async def _resolve_project_id(db, *, batch_id: Optional[str], scenario_id: Optional[str]) -> Optional[str]:
    """Look up project_id for a given batch or scenario when only one is known."""
    if batch_id:
        batch = await db.scenario_batches.find_one({"batch_id": batch_id}, {"project_id": 1})
        return batch.get("project_id") if batch else None
    if scenario_id:
        sc = await db.test_scenarios.find_one({"scenario_id": scenario_id}, {"batch_id": 1})
        if not sc:
            return None
        batch = await db.scenario_batches.find_one(
            {"batch_id": sc.get("batch_id")}, {"project_id": 1}
        )
        return batch.get("project_id") if batch else None
    return None
