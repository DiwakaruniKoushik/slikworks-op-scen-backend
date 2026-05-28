"""Pydantic v2 models for Scenario Generation batch flow."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# PEGASUS 6-Layer sub-models
# ---------------------------------------------------------------------------

class L1RoadLevel(BaseModel):
    road_type: Optional[str] = None
    road_file: Optional[str] = None
    road_geometry: Optional[Dict[str, Any]] = None  # {type, subtype, side, visual_cues}
    tunnel_length_m: Optional[float] = None
    lane_count: Optional[int] = None
    speed_limit_kmh: Optional[float] = None


class L3TemporaryModifications(BaseModel):
    structure_type: Optional[str] = None
    entry_position_m: Optional[float] = None


class Entity(BaseModel):
    id: str
    type: str = "car"  # legacy alias — prefer `category`
    category: str = "car"  # car|truck|motorcycle|bicycle|pedestrian|obstacle
    init_pos_m: float = 0
    speed_ms: float = 0
    lane_offset: int = 0  # -n..+n relative to ego lane (-1 = right, +1 = left)
    heading_deg: float = 0  # 0 = same direction as ego, 180 = oncoming
    action: str = "static"  # static|follow|cut_in_left|cut_in_right|brake|accelerate|overtake_left|overtake_right|cross_road|oncoming
    action_trigger_s: float = 2.0  # when the action starts (seconds from t=0)


class L4MovingObjects(BaseModel):
    entities: List[Entity] = []


class L5Environment(BaseModel):
    lighting: Optional[str] = None
    sun_intensity: Optional[float] = 0.9
    precipitation: Optional[str] = "dry"


class L2RoadsideInfrastructure(BaseModel):
    signs: List[Dict[str, Any]] = []
    markings: List[Dict[str, Any]] = []
    roadside_features: List[str] = []


class L6DigitalInformation(BaseModel):
    status: str = "not_available"

class PegasusLayers(BaseModel):
    L1: Optional[L1RoadLevel] = None
    L2: Optional[L2RoadsideInfrastructure] = None  # NEW
    L3: Optional[L3TemporaryModifications] = None
    L4: Optional[L4MovingObjects] = None
    L5: Optional[L5Environment] = None
    L6: Optional[L6DigitalInformation] = None  # NEW
    scenario_duration_s: Optional[float] = 30.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class ValidationCheck(BaseModel):
    id: str
    result: str  # "pass", "warning", "error"
    message: str
    auto_fixable: bool = False
    auto_fix: Optional[Dict[str, Any]] = None


class ValidationResult(BaseModel):
    status: str = "pending"  # "pass", "warning", "error", "pending"
    checks: List[ValidationCheck] = []


# ---------------------------------------------------------------------------
# Scenario metrics
# ---------------------------------------------------------------------------

class ScenarioMetrics(BaseModel):
    ttc_s: Optional[float] = None
    ego_speed_kmh: Optional[float] = None
    entity_count: Optional[int] = None
    odd: Optional[str] = None


# ---------------------------------------------------------------------------
# Column mapping (Step 2)
# ---------------------------------------------------------------------------

class ColumnMapping(BaseModel):
    source_column: str
    pegasus_field: Optional[str] = None
    transform: Optional[str] = None
    confidence: Optional[str] = None  # "high", "medium", "low"


class GapSuggestion(BaseModel):
    field: str
    value: Any
    ai_inferred: bool = True
    confidence: Optional[str] = None


# ---------------------------------------------------------------------------
# Test Scenario document
# ---------------------------------------------------------------------------

class TestScenarioBase(BaseModel):
    scenario_id: str
    batch_id: str
    project_id: str
    description: str = ""
    name: Optional[str] = None
    source: str = "excel"
    source_row: Optional[int] = None
    layers: PegasusLayers = PegasusLayers()
    ai_inferred_fields: List[str] = []
    xml_content: Optional[str] = None
    xml_hash: Optional[str] = None
    render_path: Optional[str] = None
    validation: ValidationResult = ValidationResult()
    metrics: ScenarioMetrics = ScenarioMetrics()
    status: str = "pending"  # "pending", "ready", "needs_review", "error", "generating", "complete", "failed"
    gaps: Dict[str, GapSuggestion] = {}
    error_message: Optional[str] = None
    exposure: Optional[str] = None
    exposure_rationale: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    chunk_index: Optional[int] = None
    start_time_sec: Optional[float] = None
    end_time_sec: Optional[float] = None
    evidence_chunk_key: Optional[str] = None
    evidence_frame_keys: Optional[List[str]] = None
    scenario_group: Optional[str] = None


class TestScenarioCreate(BaseModel):
    description: str
    layers: Optional[Dict[str, Any]] = None


class TestScenarioUpdate(BaseModel):
    layers: Optional[Dict[str, Any]] = None
    gaps: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Batch document
# ---------------------------------------------------------------------------

class ScenarioBatchBase(BaseModel):
    batch_id: str
    project_id: str
    name: Optional[str] = None
    source_file: Optional[str] = None
    column_mappings: List[ColumnMapping] = []
    total: int = 0
    ready: int = 0
    needs_review: int = 0
    errors: int = 0
    complete: int = 0
    failed: int = 0
    skipped: int = 0
    status: str = "uploading"  # "uploading", "mapping", "reviewing", "generating", "complete"
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    status: str = "uploading"  # "uploading", "processing", "mapping", "reviewing", "generating", "complete", "failed"
    # Video-pipeline fields (None for source="excel")
    video_key: Optional[str] = None
    video_filename: Optional[str] = None
    video_size_bytes: Optional[int] = None
    runpod_job_id: Optional[str] = None
    duration_s: Optional[float] = None
    processing_time_s: Optional[float] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# API request / response models
# ---------------------------------------------------------------------------

class ConfirmMappingRequest(BaseModel):
    column_mapping: Dict[str, str]


class GapUpdateRequest(BaseModel):
    gaps: Dict[str, Any]
    template_id: Optional[str] = None


class BulkFillRequest(BaseModel):
    field: str
    value: Any
    scenario_ids: List[str]


class RegenerateRequest(BaseModel):
    updated_layers: Optional[Dict[str, Any]] = None


class BatchStatusResponse(BaseModel):
    batch_id: str
    total: int = 0
    complete: int = 0
    in_progress: int = 0
    queued: int = 0
    failed: int = 0


class ScenarioStatusUpdate(BaseModel):
    """WebSocket message shape."""
    type: str = "scenario_update"
    scenario_id: str
    stage: str  # "xml", "validate", "render"
    status: str  # "started", "complete", "failed"
    data: Optional[Dict[str, Any]] = None
    
    