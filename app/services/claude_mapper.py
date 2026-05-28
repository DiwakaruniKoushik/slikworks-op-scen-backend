"""Claude AI service for column mapping, template classification, and gap inference.

Contract: Claude only fills FORM fields. It never feeds the renderer directly.
Values are constrained to the canonical enums defined in enums.py.
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import anthropic
from app.config import settings

# Module-level singleton — reuses the HTTP connection pool across all requests
_anthropic_client: Optional[anthropic.AsyncAnthropic] = None

def _get_client() -> anthropic.AsyncAnthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    return _anthropic_client
from app.services.enums import (
    ENTITY_ACTIONS,
    ENTITY_CATEGORIES,
    LIGHTING_VALUES,
    PRECIPITATION_VALUES,
    ROAD_TYPES,
    STRUCTURE_TYPES,
    canonicalize_entity_action,
    canonicalize_entity_category,
    canonicalize_lighting,
    canonicalize_precipitation,
    canonicalize_road_type,
    canonicalize_structure_type,
    default_road_file_for,
)
from app.services.template_catalog import get_template_ids_and_keywords

logger = logging.getLogger(__name__)

MAX_RETRIES = 3

COLUMN_MAPPING_SYSTEM = """You are a PEGASUS 6-layer schema expert for AV/ADAS scenario generation.
Given a list of Excel column headers, map each one to the closest PEGASUS field.
Respond ONLY with valid JSON. No markdown, no code blocks. Unknown columns map to null.

Valid PEGASUS fields:
- L1.road_type, L1.road_file, L1.tunnel_length_m, L1.lane_count, L1.speed_limit_kmh
- L3.structure_type, L3.entry_position_m
- L4.ego_speed_ms, L4.ego_init_pos_m, L4.npc_count
- L4.npc1_speed_ms, L4.npc1_init_pos_m, L4.npc1_category, L4.npc1_lane_offset
- L5.lighting, L5.sun_intensity, L5.precipitation
- meta.scenario_id, meta.description, meta.odd_level
- meta.exposure, meta.exposure_rationale"""

TEMPLATE_CLASSIFICATION_SYSTEM = """You are an AV/ADAS scenario classification expert.
Given a scenario description, classify it to the most appropriate template from the catalog.
Respond ONLY with valid JSON: {"template_id": "<id>", "confidence": "high"|"medium"|"low"}
If no template matches well, use "custom".

Available templates:
"""


def _gap_inference_system() -> str:
    return f"""You are a PEGASUS 6-layer schema expert for AV/ADAS scenario generation.
Given one or more scenario descriptions + any known field values, infer the most
likely values for the MISSING fields listed per scenario.

FIELD REFERENCE — valid values and ranges for every field:

L1 — Road & Infrastructure:
  road_type        (enum)   {" | ".join(ROAD_TYPES)}
  lane_count       (int)    1–6. Typical: highway=3, urban=2, rural=2, tunnel=2, parking=1
  speed_limit_kmh  (float)  km/h. Typical: highway=110–130, urban=30–80, rural=70–100, tunnel=60–80, parking=5–20
  tunnel_length_m  (float)  metres. Only set for tunnel road_type. Typical: 100–2000

L3 — Road Structure:
  structure_type   (enum)   {" | ".join(STRUCTURE_TYPES)}
  entry_position_m (float)  metres from road start. Only set when structure_type != "none". Typical: 50–300

L4 — Entities:
  ego_speed_ms     (float)  m/s. Typical: highway=25–33, urban=8–17, rural=15–28, tunnel=15–25, parking=1–5
  npc_count        (int)    1–3
  npc<N>_category  (enum)   {" | ".join(ENTITY_CATEGORIES)}
  npc<N>_speed_ms  (float)  m/s. Match ego for lead vehicles; 0 for stationary obstacles; 1–2 for pedestrians; 3–6 for bicycles
  npc<N>_init_pos_m (float) metres ahead of ego along the road. Typical: 20–100. Must be > 0 for vehicles ahead.
  npc<N>_lane_offset (int)  Lanes relative to ego lane: 0=same lane, +1=one lane left, -1=one lane right.
                            CONSTRAINT: abs(lane_offset) < lane_count. Use L1.lane_count from `known` to
                            determine the valid range. E.g. 2-lane road → only -1, 0, or +1 are valid.
  npc<N>_heading_deg (float) 0=same direction as ego, 180=oncoming traffic. Default: 0
  npc<N>_action    (enum)   {" | ".join(ENTITY_ACTIONS)}

L5 — Environment:
  lighting         (enum)   {" | ".join(LIGHTING_VALUES)}
  precipitation    (enum)   {" | ".join(PRECIPITATION_VALUES)}
  sun_intensity    (float)  0.0–1.0. daylight=0.9, dusk=0.3, dawn=0.2, night=0.0

ACTION + LANE OFFSET guide:
  "NPC merging from left"        → action=cut_in_left,  lane_offset=+1
  "NPC merging from right"       → action=cut_in_right, lane_offset=-1
  "truck brakes suddenly ahead"  → action=brake,        lane_offset=0
  "pedestrian crosses the road"  → action=cross_road,   category=pedestrian, lane_offset=+1 or -1
  "oncoming vehicle"             → action=oncoming,     heading_deg=180, lane_offset=0 or ±1
  "ego follows lead car"         → action=follow,       lane_offset=0
  "ego overtakes slower NPC"     → action=static,       lane_offset=0 (NPC is the slower target)
  "vehicle accelerates away"     → action=accelerate
  "NPC overtakes ego"            → action=overtake_left or overtake_right

MULTI-NPC: If the description names more than one actor emit npc1, npc2, npc3 fields.
  Consistent order: lead/blocking vehicle=NPC1, secondary actors=NPC2+.

Rules:
  - Return ONLY the fields listed in each scenario's "missing" array.
  - NEVER overwrite fields already in "known".
  - Omit any field you cannot confidently infer from the description.
  - Respond ONLY with valid JSON — no markdown, no code blocks.

Response schema:
{{
  "scenarios": [
    {{
      "scenario_id": "<id>",
      "fields": {{
        "L1.road_type":          "<enum>",
        "L1.lane_count":         <int>,
        "L1.speed_limit_kmh":    <float>,
        "L1.tunnel_length_m":    <float>,
        "L3.structure_type":     "<enum>",
        "L3.entry_position_m":   <float>,
        "L4.ego_speed_ms":       <float>,
        "L4.npc_count":          <int>,
        "L4.npc1_category":      "<enum>",
        "L4.npc1_speed_ms":      <float>,
        "L4.npc1_init_pos_m":    <float>,
        "L4.npc1_lane_offset":   <int>,
        "L4.npc1_heading_deg":   <float>,
        "L4.npc1_action":        "<enum>",
        "L4.npc2_category":      "<enum>",
        "L4.npc2_speed_ms":      <float>,
        "L4.npc2_init_pos_m":    <float>,
        "L4.npc2_lane_offset":   <int>,
        "L4.npc2_heading_deg":   <float>,
        "L4.npc2_action":        "<enum>",
        "L5.lighting":           "<enum>",
        "L5.sun_intensity":      <float>,
        "L5.precipitation":      "<enum>"
      }},
      "confidence": "high"|"medium"|"low"
    }}
  ]
}}\""""


async def _call_claude(
    client: anthropic.AsyncAnthropic,
    system: str,
    user_prompt: str,
    model: Optional[str] = None,
    max_tokens: int = 8000,
) -> Optional[Dict[str, Any]]:
    """Call Claude with retry and exponential backoff. Returns parsed JSON or None.

    If `model` is None, uses settings.ANTHROPIC_MODEL_DEFAULT (Sonnet).
    Pass settings.ANTHROPIC_MODEL_HAIKU for faster/cheaper interactive calls.
    Pass max_tokens=800 for interactive single-scenario calls to cut latency.
    """
    model = model or settings.ANTHROPIC_MODEL_DEFAULT
    raw = ""
    for attempt in range(MAX_RETRIES):
        try:
            print(f"[Claude] _call_claude attempt {attempt + 1}/{MAX_RETRIES} (model={model}, max_tokens={max_tokens}, prompt_len={len(user_prompt)})", flush=True)
            message = await client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=0.1,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = message.content[0].text.strip()
            print(f"[Claude] _call_claude response received ({len(raw)} chars)", flush=True)
            if raw.startswith("```"):
                lines = raw.split("\n")
                lines = [ln for ln in lines if not ln.strip().startswith("```")]
                raw = "\n".join(lines)
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"Claude JSON parse failed (attempt {attempt + 1})")
            print(f"[Claude] JSON parse failed on attempt {attempt + 1}, raw: {raw[:200]}", flush=True)
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(10 * (2 ** attempt))
                continue
            return None
        except Exception as e:
            logger.error(f"Claude request failed (attempt {attempt + 1}): {e}")
            print(f"[Claude] ERROR on attempt {attempt + 1}: {type(e).__name__}: {e}", flush=True)
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(10 * (2 ** attempt))
                continue
            return None
    return None


async def map_columns(headers: List[str]) -> Dict[str, Any]:
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    print(f"[Stage 1] map_columns: {len(headers)} headers: {headers}", flush=True)
    prompt = f"Map these Excel column headers to PEGASUS fields:\n{json.dumps(headers)}"
    result = await _call_claude(_get_client(), COLUMN_MAPPING_SYSTEM, prompt)
    return result or {}


async def classify_template(description: str) -> Dict[str, Any]:
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    system = TEMPLATE_CLASSIFICATION_SYSTEM + get_template_ids_and_keywords()
    prompt = f'Classify this scenario:\n"{description}"'
    result = await _call_claude(_get_client(), system, prompt)
    return result or {"template_id": "custom", "confidence": "low"}


async def classify_templates_batch(
    scenarios: List[Dict[str, str]],
    batch_size: int = 10,
) -> List[Dict[str, Any]]:
    """Classify multiple scenarios in parallel batches."""
    print(f"[Stage 1] classify_templates_batch: {len(scenarios)} scenarios, batch_size={batch_size}", flush=True)
    results = []
    for i in range(0, len(scenarios), batch_size):
        batch = scenarios[i : i + batch_size]
        tasks = [classify_template(s["description"]) for s in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        for s, r in zip(batch, batch_results):
            if isinstance(r, Exception):
                logger.error(f"Template classification failed for {s['scenario_id']}: {r}")
                results.append({
                    "scenario_id": s["scenario_id"],
                    "template_id": "custom",
                    "confidence": "low",
                })
            else:
                results.append({
                    "scenario_id": s["scenario_id"],
                    "template_id": r.get("template_id", "custom"),
                    "confidence": r.get("confidence", "low"),
                })
    return results


# ---------------------------------------------------------------------------
# Field canonicalization helper — used before storage and after Claude
# ---------------------------------------------------------------------------

def canonicalize_field_value(field: str, value: Any) -> Any:
    """Map a raw (Excel/Claude-produced) value to the canonical enum. Non-enum
    fields pass through unchanged."""
    if value is None:
        return None
    if field == "L1.road_type":
        return canonicalize_road_type(value)
    if field == "L3.structure_type":
        return canonicalize_structure_type(value)
    if field == "L5.lighting":
        return canonicalize_lighting(value)
    if field == "L5.precipitation":
        return canonicalize_precipitation(value)
    # Per-entity enum fields — match any npcN_category / npcN_action
    if field.endswith("_category"):
        return canonicalize_entity_category(value)
    if field.endswith("_action"):
        return canonicalize_entity_action(value)
    return value


# ---------------------------------------------------------------------------
# Gap inference — Phase 7
#
# Given several scenarios (each with a description + which fields are already
# set + which are missing), ask Claude to fill the missing fields in canonical
# form. One Claude call per batch of 10 scenarios.
# ---------------------------------------------------------------------------

async def infer_scenario_fields_batch(
    scenarios: List[Dict[str, Any]],
    batch_size: int = 10,
    model: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    scenarios: [{ "scenario_id", "description", "known": {field: value},
                  "missing": [field, ...] }]
    Returns: { scenario_id: { "fields": {field: value}, "confidence": "..." } }

    `model` defaults to the Sonnet default. Pass settings.ANTHROPIC_MODEL_HAIKU
    for interactive, latency-sensitive calls (e.g. per-scenario Fill-fields
    button).
    """
    if not settings.ANTHROPIC_API_KEY:
        return {}

    print(f"[Stage 2] infer_scenario_fields_batch: {len(scenarios)} scenarios (model={model or 'default'})", flush=True)
    system = _gap_inference_system()
    # Interactive single-scenario fills cap tokens to reduce latency.
    # Batch uploads (many scenarios) keep the higher limit for safety.
    max_tokens = 1024 if len(scenarios) == 1 else 8000

    results: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(scenarios), batch_size):
        batch = scenarios[i : i + batch_size]
        user_prompt = json.dumps({"scenarios": batch}, default=str)
        parsed = await _call_claude(_get_client(), system, user_prompt, model=model, max_tokens=max_tokens)
        if not parsed or "scenarios" not in parsed:
            continue
        for entry in parsed["scenarios"]:
            sid = entry.get("scenario_id")
            fields = entry.get("fields") or {}
            # Canonicalize every enum value coming back
            clean: Dict[str, Any] = {}
            for k, v in fields.items():
                clean[k] = canonicalize_field_value(k, v)
                if clean[k] is None:
                    clean.pop(k, None)
            # Deterministic road_file fallback if road_type known & road_file missing
            if ("L1.road_type" in clean or "L1.road_type" in (
                {f: True for f in batch[0].get("known", {})}
            )) and "L1.road_file" not in clean:
                rt = clean.get("L1.road_type") or {
                    s["scenario_id"]: s.get("known", {}).get("L1.road_type")
                    for s in batch
                }.get(sid)
                rf = default_road_file_for(rt)
                if rf:
                    clean["L1.road_file"] = rf
            if sid:
                results[sid] = {
                    "fields": clean,
                    "confidence": entry.get("confidence", "medium"),
                }
    return results