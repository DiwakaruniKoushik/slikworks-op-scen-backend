"""Scenario-batch API endpoints — 3-stage flow."""

import asyncio
import hashlib
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.auth import (
    require_batch_access,
    require_project_access,
    require_scenario_access,
    verify_supabase_token,
)
from app.db import get_database
from app.models.scenario import (
    BatchStatusResponse,
    BulkFillRequest,
    GapUpdateRequest,
    RegenerateRequest,
)
from app.services.claude_mapper import (
    canonicalize_field_value,
    infer_scenario_fields_batch,
    map_columns,
)
from app.services.enums import (
    canonicalize_entity_category,
    default_road_file_for,
)
from app.services.excel_parser import parse_csv_bytes, parse_excel_bytes
from app.services.scenario_defaults import get_smart_defaults
from app.services.scene_renderer import render_scenario_svg
from app.services.template_catalog import get_all_templates, get_template
from app.services.webhook_helper import (
    _resolve_project_id,
    fire_and_forget,
    trigger_scenario_update_webhook,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _generate_batch_id() -> str:
    return f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"


def _generate_scenario_id(batch_id: str, row_index: int) -> str:
    return f"SC-{batch_id.split('-')[-1]}-{row_index:04d}"


def _extract_field(row: Dict[str, Any], mapping: Dict[str, str], pegasus_field: str) -> Any:
    for src_col, target_field in mapping.items():
        if target_field == pegasus_field:
            return row.get(src_col)
    return None


def _row_to_layers(row: Dict[str, Any], mapping: Dict[str, str]) -> Dict[str, Any]:
    """Convert a mapped Excel row into PEGASUS layers dict."""
    layers: Dict[str, Any] = {
        "L1": {}, "L2": {}, "L3": {}, "L4": {"entities": []}, "L5": {}, "L6": {},
    }

    field_map = {
        "L1.road_type": ("L1", "road_type"),
        "L1.road_file": ("L1", "road_file"),
        "L1.tunnel_length_m": ("L1", "tunnel_length_m"),
        "L1.lane_count": ("L1", "lane_count"),
        "L1.speed_limit_kmh": ("L1", "speed_limit_kmh"),
        "L3.structure_type": ("L3", "structure_type"),
        "L3.entry_position_m": ("L3", "entry_position_m"),
        "L5.lighting": ("L5", "lighting"),
        "L5.sun_intensity": ("L5", "sun_intensity"),
        "L5.precipitation": ("L5", "precipitation"),
    }

    for pegasus_field, (layer_key, field_name) in field_map.items():
        value = _extract_field(row, mapping, pegasus_field)
        if value is not None and str(value).strip() != "":
            # Canonicalize enum fields so downstream code sees one vocabulary
            layers[layer_key][field_name] = canonicalize_field_value(pegasus_field, value)

    ego_speed = _extract_field(row, mapping, "L4.ego_speed_ms")
    ego_pos = _extract_field(row, mapping, "L4.ego_init_pos_m")
    ego = {
        "id": "Ego",
        "type": "car",
        "category": "car",
        "init_pos_m": float(ego_pos) if ego_pos is not None and str(ego_pos).strip() else 0,
        "speed_ms": float(ego_speed) if ego_speed is not None and str(ego_speed).strip() else None,
        "lane_offset": 0,
        "heading_deg": 0,
    }
    layers["L4"]["entities"].append(ego)

    npc_speed = _extract_field(row, mapping, "L4.npc1_speed_ms")
    npc_pos = _extract_field(row, mapping, "L4.npc1_init_pos_m")
    npc_cat_raw = _extract_field(row, mapping, "L4.npc1_category")
    npc_lane_raw = _extract_field(row, mapping, "L4.npc1_lane_offset")
    npc_count_raw = _extract_field(row, mapping, "L4.npc_count")
    npc_count = int(npc_count_raw) if npc_count_raw is not None and str(npc_count_raw).strip() else 0

    if npc_count >= 1:
        npc_category = canonicalize_entity_category(npc_cat_raw) if npc_cat_raw else "car"
        try:
            npc_lane = int(float(npc_lane_raw)) if npc_lane_raw is not None and str(npc_lane_raw).strip() else 0
        except (TypeError, ValueError):
            npc_lane = 0
        npc = {
            "id": "NPC1",
            "type": npc_category,
            "category": npc_category,
            "init_pos_m": float(npc_pos) if npc_pos is not None and str(npc_pos).strip() else 40,
            "speed_ms": float(npc_speed) if npc_speed is not None and str(npc_speed).strip() else None,
            "lane_offset": npc_lane,
            "heading_deg": 0,
        }
        layers["L4"]["entities"].append(npc)

    return layers


def _compute_missing_fields(layers: Dict[str, Any], template_id: str) -> List[str]:
    """Compute which required fields are missing based on the template."""
    tmpl = get_template(template_id)
    required = tmpl.get("required", {})
    missing = []

    for layer_key, fields in required.items():
        layer_data = layers.get(layer_key, {})
        for field in fields:
            if layer_key == "L4" and field in ("ego_speed_ms", "ego_init_pos_m"):
                entities = layer_data.get("entities", [])
                ego = next((e for e in entities if e.get("id") == "Ego"), None)
                val = ego.get("speed_ms" if field == "ego_speed_ms" else "init_pos_m") if ego else None
                if val is None:
                    missing.append(f"L4.{field}")
            elif layer_key == "L4" and field.startswith("npc"):
                entities = layer_data.get("entities", [])
                if field == "npc_count":
                    npc_count = len([e for e in entities if e.get("id") != "Ego"])
                    if npc_count == 0:
                        missing.append("L4.npc_count")
                elif field == "npc1_speed_ms":
                    npc = next((e for e in entities if e.get("id") != "Ego"), None)
                    if not npc or npc.get("speed_ms") is None:
                        missing.append("L4.npc1_speed_ms")
                elif field == "npc1_init_pos_m":
                    npc = next((e for e in entities if e.get("id") != "Ego"), None)
                    if not npc or npc.get("init_pos_m") is None:
                        missing.append("L4.npc1_init_pos_m")
                elif field == "npc1_category":
                    npc = next((e for e in entities if e.get("id") != "Ego"), None)
                    if not npc or not npc.get("category"):
                        missing.append("L4.npc1_category")
                elif field == "npc1_lane_offset":
                    # lane_offset defaults to 0; only "missing" if explicitly None
                    npc = next((e for e in entities if e.get("id") != "Ego"), None)
                    if not npc or npc.get("lane_offset") is None:
                        missing.append("L4.npc1_lane_offset")
            else:
                val = layer_data.get(field)
                if val is None or (isinstance(val, str) and val.strip() == ""):
                    missing.append(f"{layer_key}.{field}")

    return missing


# ============================================================================
# ENDPOINTS
# ============================================================================


@router.get("/templates")
async def list_templates():
    """Return the full scenario template catalog."""
    return {"templates": get_all_templates()}


@router.post("/projects/{project_id}/batches/upload")
async def upload_excel(
    project_id: str,
    file: UploadFile = File(...),
    sheet_name: Optional[str] = Query(None),
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_project_access),
):
    """
    Stage 1: Upload Excel, parse rows, map columns, classify templates.
    No AI prefilling — only column mapping and template classification.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    is_csv = file.filename.lower().endswith(".csv")
    is_xlsx = file.filename.lower().endswith(".xlsx")
    if not is_csv and not is_xlsx:
        raise HTTPException(status_code=400, detail="Only .xlsx and .csv files are supported")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="File is empty")

    print(f"[Stage 1] upload: parsing file '{file.filename}' ({len(file_bytes)} bytes)", flush=True)
    if is_csv:
        headers, rows = parse_csv_bytes(file_bytes, file.filename)
        sheet_names = None
    else:
        headers, rows, sheet_names = parse_excel_bytes(file_bytes, file.filename, sheet_name)

    print(f"[Stage 1] upload: parsed {len(rows)} rows, headers={headers}", flush=True)
    if not rows:
        raise HTTPException(status_code=400, detail="No data rows found in file")

    if len(rows) > 500:
        raise HTTPException(
            status_code=400,
            detail=f"File has {len(rows)} rows. Maximum is 500.",
        )

    print(f"[Stage 1] upload: calling map_columns...", flush=True)
    column_mapping_raw = await map_columns(headers)
    print(f"[Stage 1] upload: map_columns done -> {column_mapping_raw}", flush=True)

    column_mapping: Dict[str, str] = {}
    for src_col, mapping_info in column_mapping_raw.items():
        if isinstance(mapping_info, dict):
            field = mapping_info.get("field")
            if field:
                column_mapping[src_col] = field
        elif isinstance(mapping_info, str):
            column_mapping[src_col] = mapping_info

    batch_id = _generate_batch_id()
    now = datetime.now(timezone.utc)

    scenarios_to_insert = []

    for idx, row in enumerate(rows):
        scenario_id = _generate_scenario_id(batch_id, idx + 1)
        description = _extract_field(row, column_mapping, "meta.description") or ""
        custom_id = _extract_field(row, column_mapping, "meta.scenario_id")
        if custom_id:
            scenario_id = str(custom_id)

        layers = _row_to_layers(row, column_mapping)

        # Deterministic road_file fallback
        l1 = layers.get("L1") or {}
        if l1.get("road_type") and not l1.get("road_file"):
            rf = default_road_file_for(l1["road_type"])
            if rf:
                layers.setdefault("L1", {})["road_file"] = rf

        missing_fields = _compute_missing_fields(layers, "custom")

        if not str(description).strip():
            status = "error"
            error_message = "Description is required"
        elif missing_fields:
            status = "needs_review"
            error_message = None
        else:
            status = "ready"
            error_message = None

        scenario_doc = {
            "scenario_id": scenario_id,
            "batch_id": batch_id,
            "project_id": project_id,
            "description": str(description),
            "source": "excel",
            "source_row": row.get("__row_index", idx + 1),
            "layers": layers,
            "template_id": "custom",
            "template_confidence": "low",
            "missing_fields": missing_fields,
            "ai_inferred_fields": [],
            "xml_content": None,
            "xml_hash": None,
            "render_path": None,
            "validation": {"status": "pending", "checks": []},
            "metrics": {},
            "status": status,
            "error_message": error_message,
            "created_at": now,
            "updated_at": now,
        }
        

        # Extract exposure if present in the Excel
        exposure_val = _extract_field(row, column_mapping, "meta.exposure")
        exposure_rat = _extract_field(row, column_mapping, "meta.exposure_rationale")
        if exposure_val and str(exposure_val).strip():
            scenario_doc["exposure"] = str(exposure_val).strip().upper()
        if exposure_rat and str(exposure_rat).strip():
            scenario_doc["exposure_rationale"] = str(exposure_rat).strip()
        scenarios_to_insert.append(scenario_doc)
    ready_count = sum(1 for s in scenarios_to_insert if s["status"] == "ready")
    review_count = sum(1 for s in scenarios_to_insert if s["status"] == "needs_review")
    error_count = sum(1 for s in scenarios_to_insert if s["status"] == "error")

    print(f"[Stage 1] upload: inserting batch into DB — ready={ready_count}, needs_review={review_count}, errors={error_count}", flush=True)
    db = await get_database()

    batch_doc = {
        "batch_id": batch_id,
        "project_id": project_id,
        "name": file.filename.rsplit(".", 1)[0] if file.filename else "Untitled Batch",
        "source_file": file.filename,
        "column_mappings": [
            {"source_column": k, "pegasus_field": v}
            for k, v in column_mapping.items()
        ],
        "total": len(scenarios_to_insert),
        "ready": ready_count,
        "needs_review": review_count,
        "errors": error_count,
        "complete": 0,
        "failed": 0,
        "skipped": 0,
        "status": "reviewing",
        "created_at": now,
        "updated_at": now,
    }
    await db.scenario_batches.insert_one(batch_doc)

    if scenarios_to_insert:
        await db.test_scenarios.insert_many(scenarios_to_insert)

    print(f"[Stage 1 -> Stage 2] upload complete: batch_id={batch_id}, {len(scenarios_to_insert)} scenarios inserted. Returning to frontend.", flush=True)
    scenarios_response = []
    for sc in scenarios_to_insert:
        scenarios_response.append({
            "scenario_id": sc["scenario_id"],
            "description": sc["description"],
            "source_row": sc["source_row"],
            "layers": sc["layers"],
            "template_id": sc["template_id"],
            "template_confidence": sc["template_confidence"],
            "missing_fields": sc["missing_fields"],
            "ai_inferred_fields": sc.get("ai_inferred_fields", []),
            "status": sc["status"],
            "error_message": sc["error_message"],
        })

    return {
        "batch_id": batch_id,
        "column_mapping": column_mapping,
        "scenarios": scenarios_response,
        "status_summary": {
            "total": len(scenarios_to_insert),
            "ready": ready_count,
            "needs_review": review_count,
            "errors": error_count,
        },
        "sheet_names": sheet_names,
    }


@router.get("/projects/{project_id}/batches")
async def list_batches(
    project_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_project_access),
):
    """List all batches for a project."""
    db = await get_database()
    cursor = db.scenario_batches.find(
        {"project_id": project_id},
        {"_id": 0},
    ).sort("created_at", -1)
    batches = await cursor.to_list(length=100)
    return {"batches": batches, "total": len(batches)}


@router.patch("/batches/{batch_id}/scenarios/{scenario_id}")
async def update_scenario(
    batch_id: str,
    scenario_id: str,
    body: GapUpdateRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Stage 2: User updates fields for one scenario."""
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    update_ops: Dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}

    # L4 entity fields are nested; route them into the entities array
    import re
    entities = list((scenario.get("layers", {}).get("L4") or {}).get("entities", []))
    entities_dirty = False

    def _get_ego():
        for e in entities:
            if e.get("id") == "Ego":
                return e
        e = {"id": "Ego", "type": "car", "category": "car",
             "init_pos_m": 0, "speed_ms": None, "lane_offset": 0, "heading_deg": 0}
        entities.append(e)
        return e

    def _get_npc(n: int):
        npc_id = f"NPC{n}"
        for e in entities:
            if e.get("id") == npc_id:
                return e
        e = {
            "id": npc_id, "type": "car", "category": "car",
            "init_pos_m": 40 + (n - 1) * 10, "speed_ms": None,
            "lane_offset": 0, "heading_deg": 0,
        }
        entities.append(e)
        return e

    # attr → coercion fn
    ENTITY_ATTR_COERCE = {
        "speed_ms": float,
        "init_pos_m": float,
        "category": str,
        "lane_offset": int,
        "heading_deg": float,
        "action": str,
        "action_trigger_s": float,
    }

    NPC_FIELD_RE = re.compile(r"^npc(\d+)_(.+)$")

    if "exposure" in body.gaps:
        update_ops["exposure"] = body.gaps.pop("exposure")
    if "exposure_rationale" in body.gaps:
        update_ops["exposure_rationale"] = body.gaps.pop("exposure_rationale")
    for field_key, value in body.gaps.items():
        value = canonicalize_field_value(field_key, value)
        parts = field_key.split(".")
        if len(parts) != 2:
            continue
        layer_key, field_name = parts

        if layer_key == "L4" and field_name.startswith("ego_"):
            attr = field_name[4:]  # strip "ego_"
            if attr not in ENTITY_ATTR_COERCE:
                continue
            coerce = ENTITY_ATTR_COERCE[attr]
            ent = _get_ego()
            try:
                ent[attr] = coerce(value) if value is not None and str(value).strip() != "" else None
            except (TypeError, ValueError):
                ent[attr] = value
            if attr == "category":
                ent["type"] = ent[attr] or "car"
            entities_dirty = True
        elif layer_key == "L4" and field_name == "npc_count":
            target = int(value or 0)
            current_npcs = [e for e in entities if e.get("id") != "Ego"]
            if target > len(current_npcs):
                for i in range(len(current_npcs), target):
                    entities.append({
                        "id": f"NPC{i+1}", "type": "car", "category": "car",
                        "init_pos_m": 40 + i * 10, "speed_ms": None,
                        "lane_offset": 0, "heading_deg": 0,
                    })
            elif target < len(current_npcs):
                ego = [e for e in entities if e.get("id") == "Ego"]
                kept = current_npcs[:target]
                entities = ego + kept
            entities_dirty = True
        elif layer_key == "L4" and (m := NPC_FIELD_RE.match(field_name)):
            n = int(m.group(1))
            attr = m.group(2)
            if attr not in ENTITY_ATTR_COERCE:
                continue
            coerce = ENTITY_ATTR_COERCE[attr]
            ent = _get_npc(n)
            try:
                ent[attr] = coerce(value) if value is not None and str(value).strip() != "" else None
            except (TypeError, ValueError):
                ent[attr] = value
            if attr == "category":
                ent["type"] = ent[attr] or "car"
            entities_dirty = True
        elif layer_key == "meta" and field_name == "description":
            update_ops["description"] = value
        else:
            update_ops[f"layers.{layer_key}.{field_name}"] = value

    if entities_dirty:
        update_ops["layers.L4.entities"] = entities

    if body.template_id:
        update_ops["template_id"] = body.template_id

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": update_ops},
    )

    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    template_id = updated.get("template_id", "custom")
    missing = _compute_missing_fields(updated.get("layers", {}), template_id)

    new_status = "ready" if not missing and updated.get("description", "").strip() else "needs_review"
    if not updated.get("description", "").strip():
        new_status = "error"

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": {
            "missing_fields": missing,
            "status": new_status,
            "error_message": None if new_status != "error" else "Description is required",
        }},
    )

    project_id = updated.get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="field",
            batch_id=batch_id,
            scenario_id=scenario_id,
        ))

    return {
        "scenario_id": scenario_id,
        "status": new_status,
        "missing_fields": missing,
    }


class UpdateScenarioTemplateRequest(BaseModel):
    template_id: str


class UpdateScenarioStatusRequest(BaseModel):
    status: str  # "ready" | "needs_review"


@router.patch("/batches/{batch_id}/scenarios/{scenario_id}/status")
async def update_scenario_status(
    batch_id: str,
    scenario_id: str,
    body: UpdateScenarioStatusRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    """Engineer-driven scenario status toggle. Only 'ready' and 'needs_review'
    are user-settable here — other statuses (generating/complete/failed/error)
    are system-driven."""
    allowed = {"ready", "needs_review"}
    if body.status not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Status must be one of {sorted(allowed)}",
        )

    db = await get_database()
    result = await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": {
            "status": body.status,
            "updated_at": datetime.now(timezone.utc),
        }},
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Scenario not found")

    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"_id": 0}
    )
    project_id = (updated or {}).get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="field",
            batch_id=batch_id,
            scenario_id=scenario_id,
        ))

    return {"scenario_id": scenario_id, "status": body.status, "scenario": updated}

@router.patch("/batches/{batch_id}/scenarios/{scenario_id}/template")
async def update_scenario_template(
    batch_id: str,
    scenario_id: str,
    body: UpdateScenarioTemplateRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Change the template for a scenario and recompute missing fields."""
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    missing = _compute_missing_fields(scenario.get("layers", {}), body.template_id)
    new_status = "ready" if not missing and scenario.get("description", "").strip() else "needs_review"
    if not scenario.get("description", "").strip():
        new_status = "error"

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": {
            "template_id": body.template_id,
            "missing_fields": missing,
            "status": new_status,
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    project_id = scenario.get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="template",
            batch_id=batch_id,
            scenario_id=scenario_id,
        ))

    return {
        "scenario_id": scenario_id,
        "template_id": body.template_id,
        "status": new_status,
        "missing_fields": missing,
    }


@router.post("/batches/{batch_id}/apply-bulk-fill")
async def apply_bulk_fill(
    batch_id: str,
    body: BulkFillRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Bulk fill a field across multiple scenarios."""
    db = await get_database()
    parts = body.field.split(".")
    if len(parts) != 2:
        raise HTTPException(status_code=400, detail="Field must be in format 'L1.field_name'")

    layer_key, field_name = parts
    result = await db.test_scenarios.update_many(
        {
            "batch_id": batch_id,
            "scenario_id": {"$in": body.scenario_ids},
        },
        {
            "$set": {
                f"layers.{layer_key}.{field_name}": body.value,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    if result.modified_count > 0:
        project_id = await _resolve_project_id(db, batch_id=batch_id, scenario_id=None)
        if project_id:
            fire_and_forget(trigger_scenario_update_webhook(
                project_id=project_id,
                user_email=user.get("email", "unknown"),
                update_type="bulk_fill",
                batch_id=batch_id,
            ))

    return {"updated_count": result.modified_count}


def _run_pipeline_sync(db_sync, scenario_id: str, batch_id: str, scenario: dict):
    """Run XML generation + validation for one scenario (synchronous)."""
    from app.services.xml_generator import generate_xosc
    from app.services.validator import compute_overall_status, validate_scenario

    now = datetime.now(timezone.utc)
    query = {"batch_id": batch_id, "scenario_id": scenario_id}

    try:
        print(f"  [{scenario_id}] Generating XML...")
        xml_result = generate_xosc(
            scenario_id=scenario_id,
            description=scenario.get("description", ""),
            layers=scenario.get("layers", {}),
        )

        print(f"  [{scenario_id}] XML OK ({len(xml_result['xml_content'])} chars)")

        print(f"  [{scenario_id}] Running validation...")
        checks = validate_scenario(scenario.get("layers", {}), xml_content=xml_result["xml_content"])
        overall = compute_overall_status(checks)
        print(f"  [{scenario_id}] Validation: {overall}")

        entities = scenario.get("layers", {}).get("L4", {}).get("entities", [])
        ego = next((e for e in entities if e.get("id") == "Ego"), None)
        npc = next((e for e in entities if e.get("id") != "Ego"), None)
        ego_speed_kmh = float(ego.get("speed_ms", 0) or 0) * 3.6 if ego else 0
        ttc = None
        if ego and npc:
            ego_spd = float(ego.get("speed_ms", 0) or 0)
            npc_spd = float(npc.get("speed_ms", 0) or 0)
            gap = abs(float(npc.get("init_pos_m", 0)) - float(ego.get("init_pos_m", 0)))
            rel_speed = abs(ego_spd - npc_spd)
            ttc = gap / rel_speed if rel_speed > 0.01 else None

        metrics = {
            "ttc_s": round(ttc, 1) if ttc else None,
            "ego_speed_kmh": round(ego_speed_kmh, 1),
            "entity_count": len(entities),
            "odd": scenario.get("layers", {}).get("L1", {}).get("road_type", "unknown"),
        }

        final_status = "failed" if overall == "error" else "complete"
        error_msg = "Validation failed with errors" if overall == "error" else None

        update_result = db_sync.test_scenarios.update_one(
            query,
            {"$set": {
                "xml_content": xml_result["xml_content"],
                "xml_hash": xml_result["xml_hash"],
                "validation": {"status": overall, "checks": checks},
                "metrics": metrics,
                "status": final_status,
                "error_message": error_msg,
                "updated_at": now,
            }},
        )
        print(f"  [{scenario_id}] Done -> {final_status} (matched={update_result.matched_count})")
        return final_status

    except Exception as e:
        print(f"  [{scenario_id}] FAILED: {e}")
        db_sync.test_scenarios.update_one(
            query,
            {"$set": {
                "status": "failed",
                "error_message": str(e),
                "updated_at": now,
            }},
        )
        return "failed"


@router.post("/batches/{batch_id}/backfill-inference")
async def backfill_inference(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Re-run Claude gap inference on scenarios that are missing the newer
    fields (category, lane_offset) added after this batch was created.

    Only updates scenarios where:
      * the description is non-empty, AND
      * at least one NPC entity is missing `category` or `lane_offset`, OR
      * road_file is missing but road_type is set.

    Canonicalizes all returned values. Does NOT overwrite fields that are
    already filled.
    """
    db = await get_database()
    batch = await db.scenario_batches.find_one({"batch_id": batch_id})
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    scenarios = await db.test_scenarios.find({"batch_id": batch_id}).to_list(length=1000)
    targets: List[Dict[str, Any]] = []

    for sc in scenarios:
        if not (sc.get("description") or "").strip():
            continue
        layers = sc.get("layers") or {}
        l1 = layers.get("L1") or {}
        entities = (layers.get("L4") or {}).get("entities", []) or []
        npc = next((e for e in entities if e.get("id") != "Ego"), None)

        needs = False
        if npc and (npc.get("category") is None or npc.get("lane_offset") is None):
            needs = True
        if l1.get("road_type") and not l1.get("road_file"):
            needs = True
        if not needs:
            continue

        # Build `known` set to prevent AI from overwriting user values
        known: Dict[str, Any] = {}
        for k, v in l1.items():
            if v is not None and str(v).strip() != "":
                known[f"L1.{k}"] = v
        for k, v in (layers.get("L3") or {}).items():
            if v is not None and str(v).strip() != "":
                known[f"L3.{k}"] = v
        for k, v in (layers.get("L5") or {}).items():
            if v is not None and str(v).strip() != "":
                known[f"L5.{k}"] = v

        missing: List[str] = []
        if npc:
            if not npc.get("category"):
                missing.append("L4.npc1_category")
            if npc.get("lane_offset") is None:
                missing.append("L4.npc1_lane_offset")
        if l1.get("road_type") and not l1.get("road_file"):
            missing.append("L1.road_file")

        targets.append({
            "scenario_id": sc["scenario_id"],
            "description": sc["description"],
            "known": known,
            "missing": missing,
        })

    if not targets:
        return {"updated_count": 0, "message": "Nothing to backfill"}

    print(f"[backfill] {len(targets)} scenarios need inference", flush=True)
    inferred = await infer_scenario_fields_batch(targets)

    # Apply updates
    updated = 0
    now = datetime.now(timezone.utc)
    for sc in scenarios:
        entry = inferred.get(sc["scenario_id"])
        if not entry:
            continue
        fields = entry.get("fields") or {}
        layers = sc.get("layers") or {}
        entities = list((layers.get("L4") or {}).get("entities", []) or [])
        npc = next((e for e in entities if e.get("id") != "Ego"), None)

        ai_fields: List[str] = list(sc.get("ai_inferred_fields") or [])
        l4_changed = False

        for field_key, value in fields.items():
            parts = field_key.split(".")
            if len(parts) != 2 or value in (None, ""):
                continue
            layer_key, field_name = parts

            if layer_key == "L4" and field_name.startswith("npc1_") and npc:
                attr_map = {
                    "npc1_category": "category",
                    "npc1_lane_offset": "lane_offset",
                    "npc1_speed_ms": "speed_ms",
                    "npc1_init_pos_m": "init_pos_m",
                    "npc1_heading_deg": "heading_deg",
                }
                attr = attr_map.get(field_name)
                if not attr:
                    continue
                if npc.get(attr) not in (None, ""):
                    continue  # don't overwrite
                npc[attr] = value
                if attr == "category":
                    npc["type"] = value
                ai_fields.append(field_key)
                l4_changed = True
            else:
                current = (layers.get(layer_key) or {}).get(field_name)
                if current not in (None, ""):
                    continue
                layers.setdefault(layer_key, {})[field_name] = value
                ai_fields.append(field_key)

        update_ops: Dict[str, Any] = {
            "ai_inferred_fields": ai_fields,
            "updated_at": now,
            "layers": layers,
        }
        if l4_changed:
            update_ops["layers.L4.entities"] = entities
            # motor can't mix overlapping paths — set via layers dict
            layers["L4"] = layers.get("L4") or {}
            layers["L4"]["entities"] = entities

        await db.test_scenarios.update_one(
            {"batch_id": batch_id, "scenario_id": sc["scenario_id"]},
            {"$set": {
                "ai_inferred_fields": ai_fields,
                "layers": layers,
                "updated_at": now,
            }},
        )
        updated += 1

    if updated > 0:
        project_id = await _resolve_project_id(db, batch_id=batch_id, scenario_id=None)
        if project_id:
            fire_and_forget(trigger_scenario_update_webhook(
                project_id=project_id,
                user_email=user.get("email", "unknown"),
                update_type="backfill",
                batch_id=batch_id,
            ))

    return {"updated_count": updated, "inferred_for": list(inferred.keys())}


@router.post("/batches/{batch_id}/reset-stuck")
async def reset_stuck_scenarios(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Reset scenarios stuck in 'generating' status back to 'ready'."""
    db = await get_database()
    result = await db.test_scenarios.update_many(
        {"batch_id": batch_id, "status": "generating"},
        {"$set": {"status": "ready", "updated_at": datetime.now(timezone.utc)}},
    )
    return {"reset_count": result.modified_count}


@router.post("/batches/{batch_id}/generate")
async def trigger_batch_generation(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Stage 3: Generate all ready scenarios synchronously and return results."""
    db = await get_database()
    batch = await db.scenario_batches.find_one({"batch_id": batch_id})
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    # Recover any scenarios stuck in 'generating' from a previous crashed run
    stuck = await db.test_scenarios.update_many(
        {"batch_id": batch_id, "status": "generating"},
        {"$set": {"status": "ready", "updated_at": datetime.now(timezone.utc)}},
    )
    if stuck.modified_count > 0:
        logger.info(f"Recovered {stuck.modified_count} stuck 'generating' scenarios in {batch_id}")

    ready_scenarios = await db.test_scenarios.find(
        {"batch_id": batch_id, "status": "ready"}
    ).to_list(length=1000)

    if not ready_scenarios:
        raise HTTPException(status_code=400, detail="No ready scenarios to generate")

    scenario_ids = [s["scenario_id"] for s in ready_scenarios]
    print(f"\n=== GENERATE {batch_id}: {len(scenario_ids)} scenarios ===")

    await db.test_scenarios.update_many(
        {"batch_id": batch_id, "scenario_id": {"$in": scenario_ids}},
        {"$set": {"status": "generating", "updated_at": datetime.now(timezone.utc)}},
    )

    await db.scenario_batches.update_one(
        {"batch_id": batch_id},
        {"$set": {"status": "generating", "updated_at": datetime.now(timezone.utc)}},
    )

    batch_project_id = batch.get("project_id")
    if batch_project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=batch_project_id,
            user_email=user.get("email", "unknown"),
            update_type="generation_started",
            batch_id=batch_id,
        ))

    # Run pipeline synchronously using PyMongo (not Motor) to avoid event loop issues
    from pymongo import MongoClient
    from app.config import settings

    sync_client = MongoClient(settings.MONGODB_URI)
    sync_db = sync_client[settings.MONGODB_DATABASE]

    complete_count = 0
    failed_count = 0

    for sc in ready_scenarios:
        result = _run_pipeline_sync(sync_db, sc["scenario_id"], batch_id, sc)
        if result == "complete":
            complete_count += 1
        else:
            failed_count += 1

    # Update batch
    sync_db.scenario_batches.update_one(
        {"batch_id": batch_id},
        {"$set": {
            "complete": complete_count,
            "failed": failed_count,
            "status": "complete",
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    if batch_project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=batch_project_id,
            user_email=user.get("email", "unknown"),
            update_type="generation_complete",
            batch_id=batch_id,
        ))

    # Read back ALL scenarios from the sync client (avoids replica lag with Motor)
    all_scenarios = list(
        sync_db.test_scenarios.find({"batch_id": batch_id}, {"_id": 0}).sort("source_row", 1)
    )

    sync_client.close()
    print(f"=== DONE {batch_id}: {complete_count} complete, {failed_count} failed ===\n", flush=True)

    return {
        "batch_id": batch_id,
        "job_count": len(scenario_ids),
        "complete": complete_count,
        "failed": failed_count,
        "skipped": batch.get("total", 0) - len(scenario_ids),
        "scenarios": all_scenarios,
    }


@router.get("/batches/{batch_id}/status")
async def get_batch_status(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Poll batch generation status."""
    db = await get_database()
    batch = await db.scenario_batches.find_one({"batch_id": batch_id})
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    pipeline = [
        {"$match": {"batch_id": batch_id}},
        {"$group": {"_id": "$status", "count": {"$sum": 1}}},
    ]
    status_counts = {}
    async for doc in db.test_scenarios.aggregate(pipeline):
        status_counts[doc["_id"]] = doc["count"]

    return BatchStatusResponse(
        batch_id=batch_id,
        total=batch.get("total", 0),
        complete=status_counts.get("complete", 0),
        in_progress=status_counts.get("generating", 0),
        queued=status_counts.get("ready", 0),
        failed=status_counts.get("failed", 0),
    )


@router.get("/batches/{batch_id}/scenarios")
async def get_batch_scenarios(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Get all scenarios for a batch."""
    db = await get_database()
    scenarios = await db.test_scenarios.find(
        {"batch_id": batch_id}, {"_id": 0}
    ).sort("source_row", 1).to_list(length=1000)
    return {"scenarios": scenarios}


@router.get("/batches/{batch_id}/results")
async def get_batch_results(
    batch_id: str,
    status: Optional[str] = Query(None),
    sort: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Get paginated results table data."""
    db = await get_database()

    query: Dict[str, Any] = {"batch_id": batch_id}
    if status:
        valid_statuses = {"complete", "failed", "warning"}
        if status in valid_statuses:
            if status == "warning":
                query["validation.status"] = "warning"
            else:
                query["status"] = status

    sort_field = "source_row"
    sort_dir = 1
    if sort == "ttc":
        sort_field = "metrics.ttc_s"
    elif sort == "speed":
        sort_field = "metrics.ego_speed_kmh"
    elif sort == "status":
        sort_field = "status"

    skip = (page - 1) * limit
    cursor = (
        db.test_scenarios.find(query, {"_id": 0})
        .sort(sort_field, sort_dir)
        .skip(skip)
        .limit(limit)
    )
    scenarios = await cursor.to_list(length=limit)
    total = await db.test_scenarios.count_documents(query)

    return {
        "scenarios": scenarios,
        "total": total,
        "page": page,
        "limit": limit,
    }


@router.get("/batches/{batch_id}/scenarios/{scenario_id}")
async def get_scenario_detail(
    batch_id: str,
    scenario_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    """Get full scenario detail."""
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"_id": 0}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return scenario

# ============================================================================
# EXPORT FOR HARA — returns scenarios in a HARA-ready shape
# ============================================================================

class ExportForHaraResponse(BaseModel):
    batch_id: str
    source: str  # "excel" | "video"
    scenarios: List[Dict[str, Any]]
    total: int


@router.get("/batches/{batch_id}/export-for-hara")
async def export_for_hara(
    batch_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_batch_access),
):
    """Export scenarios in a HARA-ready format.

    For Excel batches: one export item per scenario with SVG image URL.
    For Video batches: groups scenarios by scenario_group (parent),
    collects all children's chunk keys into chunk_video_keys array.
    """
    db = await get_database()
    batch = await db.scenario_batches.find_one({"batch_id": batch_id})
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    scenarios = await db.test_scenarios.find(
        {"batch_id": batch_id},
        {"_id": 0},
    ).sort("source_row", 1).to_list(length=1000)

    source = batch.get("source", "excel")
    exported = []

    if source == "video":
        # ── Group by scenario_group (parent) ──
        from collections import defaultdict
        groups: dict[str, list] = defaultdict(list)
        for sc in scenarios:
            group_key = sc.get("scenario_group") or sc.get("description") or sc.get("scenario_id")
            groups[group_key].append(sc)

        for group_name, children in groups.items():
            first = children[0]
            # Collect all chunk keys from children
            chunk_keys = [
                c.get("evidence_chunk_key")
                for c in children
                if c.get("evidence_chunk_key")
            ]
            # Use first child's exposure if set, otherwise None
            exposure = first.get("exposure")
            exposure_rationale = first.get("exposure_rationale", "")

            item = {
                "scenario_id": first["scenario_id"],
                "description": group_name,
                "type": (first.get("layers", {}).get("L1", {}).get("road_type") or "unknown"),
                "exposure": exposure,
                "exposure_rationale": exposure_rationale,
                "source_batch_id": batch_id,
                "source_type": "video",
                "chunk_video_key": chunk_keys[0] if len(chunk_keys) == 1 else None,
                "chunk_video_keys": chunk_keys if chunk_keys else None,
                "child_count": len(children),
                "image": None,
            }
            exported.append(item)
    else:
        # ── Excel: one item per scenario ──
        for sc in scenarios:
            if sc.get("status") != "complete":
                continue
            item = {
                "scenario_id": sc["scenario_id"],
                "description": sc.get("description", ""),
                "type": (sc.get("layers", {}).get("L1", {}).get("road_type") or "unknown"),
                "exposure": sc.get("exposure"),
                "exposure_rationale": sc.get("exposure_rationale", ""),
                "source_batch_id": batch_id,
                "source_type": "excel",
                "image": f"/batches/{batch_id}/scenarios/{sc['scenario_id']}/image.svg",
                "chunk_video_key": None,
                "chunk_video_keys": None,
                "child_count": 1,
            }
            exported.append(item)

    return {
        "batch_id": batch_id,
        "source": source,
        "scenarios": exported,
        "total": len(exported),
    }
# ============================================================================
# PRESIGN — on-the-fly presigned URL for R2 objects (used by HARA to play
# video chunks that were imported from an OS video batch)
# ============================================================================

@router.get("/media/presign")
async def presign_media(
    key: str = Query(..., description="R2 object key"),
    user: dict = Depends(verify_supabase_token),
):
    """Return a fresh presigned URL for an R2 object.
    
    HARA stores the permanent R2 key; when it needs to render the video,
    the frontend calls this endpoint to get a short-lived playback URL.
    """
    from app.services.video_service import get_presigned_url
    try:
        url = get_presigned_url(key, expires_in=3600)  # 1 hour
        return {"url": url, "expires_in": 3600}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate presigned URL: {e}")


class FillFromDescriptionRequest(BaseModel):
    """Optionally override the stored description for this single call.
    Useful when the user edits the description and clicks the button before
    the onBlur save round-trip finishes."""
    description: Optional[str] = None


@router.post("/batches/{batch_id}/scenarios/{scenario_id}/fill-from-description")
async def fill_from_description(
    batch_id: str,
    scenario_id: str,
    body: FillFromDescriptionRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    """Interactive per-scenario form filler.

    Calls Haiku with the scenario description and asks it to populate
    any fields that are currently empty. Follows the same contract as
    the upload-time gap inference:
      - AI only fills FORM fields (never feeds the renderer directly)
      - All values are canonicalized to the project enums
      - Known values are never overwritten (fill-missing policy)
      - Filled fields are tagged in `ai_inferred_fields` so the UI
        shows violet AI badges next to them
    """
    from app.config import settings

    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    # Prefer the description the client just typed (unsaved) over the stored one
    description = (body.description or scenario.get("description") or "").strip()
    if not description:
        raise HTTPException(
            status_code=400,
            detail="Description is required. Type a description, then click Fill fields.",
        )

    layers = scenario.get("layers") or {}
    entities = list((layers.get("L4") or {}).get("entities", []) or [])

    # --- Build the `known` dict so Haiku never overwrites user values ----
    known: Dict[str, Any] = {}
    for layer_key in ("L1", "L3", "L5"):
        for k, v in (layers.get(layer_key) or {}).items():
            if v not in (None, "") and str(v).strip() != "":
                known[f"{layer_key}.{k}"] = v

    # Per-entity known values (skip schema defaults that almost always mean
    # "not set yet": lane_offset=0, action=static, heading_deg=0)
    for e in entities:
        eid = e.get("id", "")
        if eid == "Ego":
            for attr in ("speed_ms", "init_pos_m"):
                val = e.get(attr)
                if val not in (None, ""):
                    known[f"L4.ego_{attr}"] = val
            continue
        m = re.match(r"^NPC(\d+)$", eid)
        if not m:
            continue
        n = int(m.group(1))
        # Explicit speed / position / heading / category count as "known"
        if e.get("speed_ms") not in (None, ""):
            known[f"L4.npc{n}_speed_ms"] = e["speed_ms"]
        if e.get("init_pos_m") not in (None, "") and e.get("init_pos_m") != 0:
            # init_pos_m=0 for a non-Ego is suspicious; treat as default
            known[f"L4.npc{n}_init_pos_m"] = e["init_pos_m"]
        if e.get("category") not in (None, "", "car"):
            # "car" is the default — let Haiku override if the desc says pedestrian/etc
            known[f"L4.npc{n}_category"] = e["category"]
        if e.get("heading_deg") not in (None, 0):
            known[f"L4.npc{n}_heading_deg"] = e["heading_deg"]

    # Tell Sonnet which fields ARE allowed to be filled (every canonical form field)
    candidates = [
        "L1.road_type", "L1.lane_count", "L1.speed_limit_kmh",
        "L1.tunnel_length_m",
        "L3.structure_type", "L3.entry_position_m",
        "L5.lighting", "L5.sun_intensity", "L5.precipitation",
        "L4.ego_speed_ms", "L4.ego_init_pos_m",
        "L4.npc_count",
    ]
    # Let Haiku populate up to 3 NPCs per fill
    for n in (1, 2, 3):
        candidates += [
            f"L4.npc{n}_category",
            f"L4.npc{n}_lane_offset",
            f"L4.npc{n}_speed_ms",
            f"L4.npc{n}_init_pos_m",
            f"L4.npc{n}_heading_deg",
            f"L4.npc{n}_action",
        ]
    missing = [f for f in candidates if f not in known]

    if not missing:
        return {
            "scenario_id": scenario_id,
            "scenario": {**scenario, "_id": None},
            "added_fields": [],
            "message": "All candidate fields already set — nothing to fill.",
        }

    # --- Call Sonnet ---
    inferred = await infer_scenario_fields_batch(
        [{
            "scenario_id": scenario_id,
            "description": description,
            "known": known,
            "missing": missing,
        }],
        batch_size=1,
        model=settings.ANTHROPIC_MODEL_DEFAULT,
    )
    entry = inferred.get(scenario_id) or {}
    haiku_fields: Dict[str, Any] = entry.get("fields") or {}

    # --- Smart defaults: fill whatever Haiku left blank ---
    # Merge known + haiku so defaults never overwrite either.
    all_known_now = {**known, **haiku_fields}
    current_npc_count = len([e for e in entities if e.get("id") != "Ego"])
    raw_defaults = get_smart_defaults(all_known_now, current_npc_count)

    # Only apply a default when the field is still in `missing`
    # (= not set by user AND not set by Haiku)
    still_missing_set = set(missing) - set(haiku_fields.keys())
    smart_defaults: Dict[str, Any] = {
        k: v for k, v in raw_defaults.items() if k in still_missing_set
    }

    # Combine: AI fields first, then defaults for everything remaining
    fields = {**haiku_fields, **smart_defaults}

    # --- Apply fields (fill-missing policy, canonicalized) ---
    ai_fields_before = set(scenario.get("ai_inferred_fields") or [])
    ai_fields = list(ai_fields_before)
    defaulted_fields_before = set(scenario.get("defaulted_fields") or [])
    defaulted_fields_list = list(defaulted_fields_before)
    added: List[str] = []         # Haiku-filled
    defaulted: List[str] = []     # smart-default-filled
    l4_changed = False

    # "Soft defaults" that we treat as missing even if present in the doc:
    #   lane_offset == 0   (rarely set intentionally)
    #   action == "static" (default)
    #   heading_deg == 0   (default)
    def _is_soft_default(attr: str, current: Any) -> bool:
        if current in (None, ""):
            return True
        if attr == "lane_offset" and current == 0:
            return True
        if attr == "action" and current == "static":
            return True
        if attr == "heading_deg" and current == 0:
            return True
        return False

    # Helper: decide which tracking list to append to
    def _track(field_key: str) -> None:
        """Tag a field as AI-inferred or smart-default depending on its source."""
        if field_key in smart_defaults:
            defaulted.append(field_key)
            defaulted_fields_list.append(field_key)
        else:
            added.append(field_key)
            ai_fields.append(field_key)

    for field_key, value in fields.items():
        if value in (None, ""):
            continue
        parts = field_key.split(".")
        if len(parts) != 2:
            continue
        layer_key, field_name = parts

        if layer_key == "L4":
            # ego_*
            ego_match = re.match(r"^ego_(.+)$", field_name)
            if ego_match:
                ego = next((e for e in entities if e.get("id") == "Ego"), None)
                if not ego:
                    continue
                attr = ego_match.group(1)
                if ego.get(attr) in (None, ""):
                    try:
                        ego[attr] = float(value)
                    except (TypeError, ValueError):
                        ego[attr] = value
                    _track(field_key)
                    l4_changed = True
                continue

            # npc_count
            if field_name == "npc_count":
                try:
                    target = int(value)
                except (TypeError, ValueError):
                    continue
                current_npcs = [e for e in entities if e.get("id") != "Ego"]
                if target > len(current_npcs):
                    for i in range(len(current_npcs), target):
                        entities.append({
                            "id": f"NPC{i+1}", "type": "car", "category": "car",
                            "init_pos_m": 40 + i * 15, "speed_ms": None,
                            "lane_offset": 0, "heading_deg": 0,
                            "action": "static", "action_trigger_s": 2.0,
                        })
                    _track(field_key)
                    l4_changed = True
                continue

            # npc<N>_<attr>
            npc_match = re.match(r"^npc(\d+)_(.+)$", field_name)
            if not npc_match:
                continue
            n = int(npc_match.group(1))
            attr_tail = npc_match.group(2)
            npc_id = f"NPC{n}"
            npc = next((e for e in entities if e.get("id") == npc_id), None)
            if not npc:
                npc = {
                    "id": npc_id, "type": "car", "category": "car",
                    "init_pos_m": 40 + (n - 1) * 15, "speed_ms": None,
                    "lane_offset": 0, "heading_deg": 0,
                    "action": "static", "action_trigger_s": 2.0,
                }
                entities.append(npc)
                l4_changed = True

            attr_map = {
                "speed_ms": ("speed_ms", float),
                "init_pos_m": ("init_pos_m", float),
                "category": ("category", str),
                "lane_offset": ("lane_offset", int),
                "heading_deg": ("heading_deg", float),
                "action": ("action", str),
                "action_trigger_s": ("action_trigger_s", float),
            }
            if attr_tail not in attr_map:
                continue
            real_attr, coerce = attr_map[attr_tail]
            if _is_soft_default(real_attr, npc.get(real_attr)):
                try:
                    npc[real_attr] = coerce(value)
                except (TypeError, ValueError):
                    npc[real_attr] = value
                if real_attr == "category":
                    npc["type"] = npc[real_attr]
                _track(field_key)
                l4_changed = True
        else:
            # scalar L1/L3/L5 field — fill only if empty
            current = (layers.get(layer_key) or {}).get(field_name)
            if current in (None, ""):
                layers.setdefault(layer_key, {})[field_name] = value
                _track(field_key)

    if l4_changed:
        layers.setdefault("L4", {"entities": []})["entities"] = entities

    # Update description on the doc too, in case client sent a fresh one
    doc_updates: Dict[str, Any] = {
        "layers": layers,
        "ai_inferred_fields": list(dict.fromkeys(ai_fields)),    # de-dup, preserve order
        "defaulted_fields": list(dict.fromkeys(defaulted_fields_list)),
        "updated_at": datetime.now(timezone.utc),
    }
    if body.description is not None and body.description.strip() != (scenario.get("description") or ""):
        doc_updates["description"] = body.description.strip()

    # Recompute missing fields + status
    template_id = scenario.get("template_id") or "custom"
    missing_after = _compute_missing_fields(layers, template_id)
    doc_updates["missing_fields"] = missing_after
    if missing_after:
        doc_updates["status"] = "needs_review"
    elif (doc_updates.get("description") or scenario.get("description") or "").strip():
        doc_updates["status"] = "ready"

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"$set": doc_updates},
    )

    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"_id": 0}
    )
    total_filled = len(added) + len(defaulted)
    if added and defaulted:
        msg = f"Haiku filled {len(added)} field(s), defaults applied to {len(defaulted)} more."
    elif added:
        msg = f"Haiku filled {len(added)} field(s) from description."
    elif defaulted:
        msg = f"Applied smart defaults to {len(defaulted)} field(s) — description gave no additional context."
    else:
        msg = "Nothing new to fill — all fields already set."
    project_id = (updated or {}).get("project_id")
    if project_id and (added or defaulted):
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="fill_from_description",
            batch_id=(updated or {}).get("batch_id"),
            scenario_id=scenario_id,
        ))

    return {
        "scenario_id": scenario_id,
        "scenario": updated,
        "added_fields": added,
        "defaulted_fields": defaulted,
        "confidence": entry.get("confidence"),
        "message": msg,
    }


@router.post("/batches/{batch_id}/scenarios/{scenario_id}/regenerate")
async def regenerate_scenario(
    batch_id: str,
    scenario_id: str,
    body: RegenerateRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    """Re-run the pipeline for a single scenario, optionally applying
    layer overrides first. Used by the UI's per-card Regenerate button."""
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    update_ops: Dict[str, Any] = {
        "status": "generating",
        "updated_at": datetime.now(timezone.utc),
    }

    if body.updated_layers:
        for layer_key, layer_data in body.updated_layers.items():
            if isinstance(layer_data, dict):
                for field_name, value in layer_data.items():
                    update_ops[f"layers.{layer_key}.{field_name}"] = value

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"$set": update_ops}
    )

    # Re-read the scenario so the pipeline sees the latest values (not the
    # pre-update snapshot we captured above).
    fresh = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}
    )

    from pymongo import MongoClient
    from app.config import settings

    sync_client = MongoClient(settings.MONGODB_URI)
    sync_db = sync_client[settings.MONGODB_DATABASE]

    result = _run_pipeline_sync(sync_db, scenario_id, batch_id, fresh)
    sync_client.close()

    # Return the latest document so the UI can refresh the card in place
    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"_id": 0}
    )

    project_id = (updated or {}).get("project_id") or (fresh or {}).get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="regenerate",
            batch_id=(updated or {}).get("batch_id"),
            scenario_id=scenario_id,
        ))

    return {"scenario_id": scenario_id, "status": result, "scenario": updated}


# ============================================================================
# COMMENTS — threaded comments embedded on each test_scenario document
# ============================================================================


class AddCommentRequest(BaseModel):
    text: str
    parent_id: Optional[str] = None


class EditCommentRequest(BaseModel):
    text: str


def _user_display(user: dict) -> tuple[str, str]:
    """Extract (authorId, authorName) from the Supabase user dict."""
    uid = user.get("id") or user.get("sub") or user.get("email") or "unknown"
    meta = user.get("user_metadata") or {}
    name = (
        meta.get("full_name")
        or meta.get("name")
        or user.get("email")
        or "Unknown"
    )
    return str(uid), str(name)


@router.get("/batches/{batch_id}/scenarios/{scenario_id}/comments")
async def list_comments(
    batch_id: str,
    scenario_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    db = await get_database()
    sc = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"comments": 1, "_id": 0}
    )
    if sc is None:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return {"scenario_id": scenario_id, "comments": sc.get("comments") or []}


@router.post("/batches/{batch_id}/scenarios/{scenario_id}/comments")
async def add_comment(
    batch_id: str,
    scenario_id: str,
    body: AddCommentRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Comment text is required")

    db = await get_database()
    sc = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"comments": 1, "_id": 0}
    )
    if sc is None:
        raise HTTPException(status_code=404, detail="Scenario not found")

    # If this is a reply, verify parent exists on the same scenario
    existing = sc.get("comments") or []
    if body.parent_id:
        if not any(c.get("id") == body.parent_id for c in existing):
            raise HTTPException(status_code=400, detail="Parent comment not found")

    author_id, author_name = _user_display(user)
    comment = {
        "id": f"comment_{int(datetime.now(timezone.utc).timestamp() * 1000)}_{uuid.uuid4().hex[:6]}",
        "text": text,
        "authorId": author_id,
        "authorName": author_name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "parentId": body.parent_id or None,
    }

    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {
            "$push": {"comments": comment},
            "$set": {"updated_at": datetime.now(timezone.utc)},
        },
    )
    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"comments": 1, "project_id": 1, "batch_id": 1, "_id": 0},
    )
    project_id = (updated or {}).get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="comment_added",
            batch_id=batch_id,
            scenario_id=scenario_id,
            comment_id=comment["id"],
        ))

    return {"scenario_id": scenario_id, "comment": comment, "comments": updated.get("comments") or []}


@router.patch("/batches/{batch_id}/scenarios/{scenario_id}/comments/{comment_id}")
async def edit_comment(
    batch_id: str,
    scenario_id: str,
    comment_id: str,
    body: EditCommentRequest,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Comment text is required")

    author_id, _ = _user_display(user)
    db = await get_database()
    sc = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"comments": 1, "_id": 0}
    )
    if sc is None:
        raise HTTPException(status_code=404, detail="Scenario not found")

    comments = sc.get("comments") or []
    target = next((c for c in comments if c.get("id") == comment_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Comment not found")
    if target.get("authorId") != author_id:
        raise HTTPException(status_code=403, detail="You can only edit your own comments")

    now_iso = datetime.now(timezone.utc).isoformat()
    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id, "comments.id": comment_id},
        {
            "$set": {
                "comments.$.text": text,
                "comments.$.editedAt": now_iso,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )
    updated = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"comments": 1, "project_id": 1, "batch_id": 1, "_id": 0},
    )
    project_id = (updated or {}).get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="comment_edited",
            batch_id=batch_id,
            scenario_id=scenario_id,
            comment_id=comment_id,
        ))

    return {"scenario_id": scenario_id, "comments": updated.get("comments") or []}


@router.delete("/batches/{batch_id}/scenarios/{scenario_id}/comments/{comment_id}")
async def delete_comment(
    batch_id: str,
    scenario_id: str,
    comment_id: str,
    user: dict = Depends(verify_supabase_token),
    _access: str = Depends(require_scenario_access),
):
    """Delete a comment and all its replies (cascading by parentId)."""
    author_id, _ = _user_display(user)
    db = await get_database()
    sc = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id}, {"comments": 1, "_id": 0}
    )
    if sc is None:
        raise HTTPException(status_code=404, detail="Scenario not found")

    comments: List[Dict[str, Any]] = sc.get("comments") or []
    target = next((c for c in comments if c.get("id") == comment_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Comment not found")
    if target.get("authorId") != author_id:
        raise HTTPException(status_code=403, detail="You can only delete your own comments")

    # Collect id + all descendants
    to_delete = {comment_id}
    changed = True
    while changed:
        changed = False
        for c in comments:
            pid = c.get("parentId")
            cid = c.get("id")
            if pid in to_delete and cid not in to_delete:
                to_delete.add(cid)
                changed = True

    remaining = [c for c in comments if c.get("id") not in to_delete]
    await db.test_scenarios.update_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {
            "$set": {
                "comments": remaining,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    meta = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"project_id": 1, "batch_id": 1, "_id": 0},
    )
    project_id = (meta or {}).get("project_id")
    if project_id:
        fire_and_forget(trigger_scenario_update_webhook(
            project_id=project_id,
            user_email=user.get("email", "unknown"),
            update_type="comment_deleted",
            batch_id=batch_id,
            scenario_id=scenario_id,
            comment_id=comment_id,
        ))

    return {"scenario_id": scenario_id, "comments": remaining, "deleted_count": len(to_delete)}


# ============================================================================
# PUBLIC IMAGE ENDPOINT — serves the scenario's SVG visualization by URL.
# Intentionally unauthenticated so the URL can be embedded in <img> tags
# from other features (e.g. HARA operating scenarios).
# ============================================================================


# ============================================================================
# HARA LINK TRACKING — record where a scenario image is attached.
# The HARA-side write (setting os.image = URL) is what makes the link work;
# these endpoints just let the UI remember its own attachments so the
# "Attached ✓" state survives page reloads.
# ============================================================================


class AttachHaraRequest(BaseModel):
    hara_id: str
    hara_name: Optional[str] = None
    os_id: str
    os_name: Optional[str] = None


# @router.post("/batches/{batch_id}/scenarios/{scenario_id}/linked-hara")
# async def attach_to_hara(
#     batch_id: str,
#     scenario_id: str,
#     body: AttachHaraRequest,
#     user: dict = Depends(verify_supabase_token),
#     _access: str = Depends(require_scenario_access),
# ):
#     """Record that this scenario has been attached to a HARA operating
#     scenario. Does NOT perform the HARA-side write — the frontend PATCHes
#     hara_operating_scenarios.image directly. This endpoint only maintains
#     scenario-side bookkeeping (for the UI's attached-state badge)."""
#     db = await get_database()
#     now = datetime.now(timezone.utc)
#     entry = {
#         "hara_id": body.hara_id,
#         "hara_name": body.hara_name,
#         "os_id": body.os_id,
#         "os_name": body.os_name,
#         "linked_at": now.isoformat(),
#         "linked_by": user.get("email") or "unknown",
#     }
#     # Upsert: if an entry for this (hara_id, os_id) already exists, replace it
#     await db.test_scenarios.update_one(
#         {"batch_id": batch_id, "scenario_id": scenario_id},
#         {"$pull": {"linked_hara": {"hara_id": body.hara_id, "os_id": body.os_id}}},
#     )
#     await db.test_scenarios.update_one(
#         {"batch_id": batch_id, "scenario_id": scenario_id},
#         {
#             "$push": {"linked_hara": entry},
#             "$set": {"updated_at": now},
#         },
#     )
#     updated = await db.test_scenarios.find_one(
#         {"batch_id": batch_id, "scenario_id": scenario_id}, {"linked_hara": 1, "_id": 0}
#     )
#     return {"scenario_id": scenario_id, "linked_hara": updated.get("linked_hara") or [entry]}


# @router.delete("/batches/{batch_id}/scenarios/{scenario_id}/linked-hara")
# async def detach_from_hara(
#     batch_id: str,
#     scenario_id: str,
#     hara_id: str = Query(...),
#     os_id: str = Query(...),
#     user: dict = Depends(verify_supabase_token),
#     _access: str = Depends(require_scenario_access),
# ):
#     """Remove a single (hara_id, os_id) attachment record from the scenario."""
#     db = await get_database()
#     await db.test_scenarios.update_one(
#         {"batch_id": batch_id, "scenario_id": scenario_id},
#         {
#             "$pull": {"linked_hara": {"hara_id": hara_id, "os_id": os_id}},
#             "$set": {"updated_at": datetime.now(timezone.utc)},
#         },
#     )
#     updated = await db.test_scenarios.find_one(
#         {"batch_id": batch_id, "scenario_id": scenario_id}, {"linked_hara": 1, "_id": 0}
#     )
#     return {"scenario_id": scenario_id, "linked_hara": updated.get("linked_hara") or []}


@router.get("/batches/{batch_id}/scenarios/{scenario_id}/image.svg")
async def scenario_image_svg(batch_id: str, scenario_id: str):
    """Render the scenario as SVG. Public — no Bearer token required so
    that HARA's <img src="..."> can load it cross-feature."""
    db = await get_database()
    scenario = await db.test_scenarios.find_one(
        {"batch_id": batch_id, "scenario_id": scenario_id},
        {"_id": 0, "layers": 1, "template_id": 1},
    )
    if not scenario:
        placeholder = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" '
            'viewBox="0 0 480 320" style="background:#0f172a;border-radius:8px">'
            '<text x="240" y="160" fill="#94a3b8" font-size="14" text-anchor="middle" '
            'dominant-baseline="middle">Scenario not found</text></svg>'
        )
        return Response(
            content=placeholder,
            media_type="image/svg+xml",
            status_code=404,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "no-cache, no-store, must-revalidate",
            },
        )

    svg = render_scenario_svg(
        layers=scenario.get("layers") or {},
        template_id=scenario.get("template_id"),
    )
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={
            # CORS: HARA frontend may run on a different origin than scenario-backend
            "Access-Control-Allow-Origin": "*",
            # Never cache — we want "fresh on every load" semantics (option B)
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )
