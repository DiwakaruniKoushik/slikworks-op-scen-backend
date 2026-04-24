"""Supabase JWT authentication + project-level authorization dependencies.

Layers:
  verify_supabase_token       — validates the Bearer token; returns {id, email}
  get_mongo_user_id           — maps Supabase user → MongoDB users._id (auto-provisions)
  require_project_access      — asserts the user owns or is an accepted member of a project
  require_batch_access        — same check, keyed by scenario batch_id
  require_scenario_access     — same check, keyed by scenario_id
"""

from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, Header, HTTPException

from app.config import settings
from app.db import get_database


async def verify_supabase_token(authorization: str = Header(None)) -> dict:
    """
    Verify Supabase JWT token from Authorization header.

    Returns:
        dict with keys "id" (supabase user id) and "email"
    """
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing")

    try:
        scheme, token = authorization.split()
        if scheme.lower() != "bearer":
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication scheme. Use 'Bearer <token>'",
            )
    except ValueError:
        raise HTTPException(
            status_code=401, detail="Invalid authorization header format"
        )

    try:
        from supabase import create_client

        supabase = create_client(settings.SUPABASE_URL, settings.SUPABASE_ANON_KEY)
        response = supabase.auth.get_user(token)

        if not response or not response.user:
            raise HTTPException(status_code=401, detail="Invalid or expired token")

        return {
            "id": response.user.id,
            "email": response.user.email,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=401, detail=f"Token verification failed: {str(e)}"
        )


# ---------------------------------------------------------------------------
# MongoDB user lookup
# ---------------------------------------------------------------------------


async def get_mongo_user_id(
    user: dict = Depends(verify_supabase_token),
) -> str:
    """Return the MongoDB users._id for the authenticated Supabase user.

    Auto-provisions a `users` document on first login so new users can
    immediately access projects they've been invited to.
    """
    supabase_user_id = user["id"]
    email = user.get("email") or ""
    db = await get_database()

    existing = await db.users.find_one({"supabaseId": supabase_user_id})
    if existing:
        return str(existing["_id"])

    now = datetime.now(timezone.utc)
    new_user = {
        "supabaseId": supabase_user_id,
        "email": email,
        "name": (email.split("@")[0] if email else "User"),
        "createdAt": now,
        "lastLoginAt": now,
    }
    result = await db.users.insert_one(new_user)
    return str(result.inserted_id)


# ---------------------------------------------------------------------------
# Project-membership authorization
# ---------------------------------------------------------------------------


def _user_has_project_access(project: dict, mongo_user_id: str) -> bool:
    """Owner or accepted member of the project."""
    is_owner = str(project.get("userId")) == mongo_user_id
    if is_owner:
        return True
    for m in project.get("members", []) or []:
        if m.get("userId") == mongo_user_id and m.get("status") == "accepted":
            return True
    return False


async def require_project_access(
    project_id: str,
    mongo_user_id: str = Depends(get_mongo_user_id),
) -> str:
    """Validate that the user can access `project_id`. Returns the id on success."""
    try:
        oid = ObjectId(project_id)
    except (InvalidId, TypeError):
        raise HTTPException(status_code=400, detail="Invalid project id")

    db = await get_database()
    project = await db.projects.find_one({"_id": oid})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if not _user_has_project_access(project, mongo_user_id):
        raise HTTPException(
            status_code=403,
            detail="Access denied — you are not a member of this project",
        )
    return project_id


async def require_batch_access(
    batch_id: str,
    mongo_user_id: str = Depends(get_mongo_user_id),
) -> str:
    """Validate access via the batch's project. Returns batch_id on success."""
    db = await get_database()
    batch = await db.scenario_batches.find_one(
        {"batch_id": batch_id}, {"project_id": 1}
    )
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    project_id = batch.get("project_id")
    if not project_id:
        raise HTTPException(
            status_code=500,
            detail="Batch has no project_id — cannot authorize",
        )

    try:
        oid = ObjectId(project_id)
    except (InvalidId, TypeError):
        raise HTTPException(status_code=500, detail="Batch has invalid project_id")

    project = await db.projects.find_one({"_id": oid})
    if not project:
        raise HTTPException(status_code=404, detail="Parent project not found")

    if not _user_has_project_access(project, mongo_user_id):
        raise HTTPException(
            status_code=403,
            detail="Access denied — you are not a member of this batch's project",
        )
    return batch_id


async def require_scenario_access(
    batch_id: str,
    scenario_id: str,
    mongo_user_id: str = Depends(get_mongo_user_id),
) -> str:
    """Validate access via the scenario → batch → project chain.

    Scenarios are identified by the compound key (batch_id, scenario_id).
    `scenario_id` alone is NOT unique — Excel uploads can supply custom IDs
    (e.g. "FU010") that collide across batches and projects.
    """
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"batch_id": 1}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    batch = await db.scenario_batches.find_one(
        {"batch_id": batch_id}, {"project_id": 1}
    )
    if not batch:
        raise HTTPException(status_code=404, detail="Parent batch not found")

    project_id = batch.get("project_id")
    if not project_id:
        raise HTTPException(
            status_code=500,
            detail="Batch has no project_id — cannot authorize",
        )
    try:
        oid = ObjectId(project_id)
    except (InvalidId, TypeError):
        raise HTTPException(status_code=500, detail="Batch has invalid project_id")

    project = await db.projects.find_one({"_id": oid})
    if not project:
        raise HTTPException(status_code=404, detail="Parent project not found")

    if not _user_has_project_access(project, mongo_user_id):
        raise HTTPException(
            status_code=403,
            detail="Access denied — you are not a member of this scenario's project",
        )
    return scenario_id
