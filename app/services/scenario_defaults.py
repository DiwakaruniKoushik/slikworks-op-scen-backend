"""
Context-aware default values for PEGASUS scenario fields.

Called AFTER Haiku gap-inference so that every form field has a value,
even if the description gave us very little to work with.

Priority order:
  1. User-set values (never touched)
  2. Haiku-inferred values (from the description)
  3. Smart defaults from this module

Defaults are context-aware:
  - road_type drives lane_count, speed_limit_kmh, ego_speed_ms, road_file
  - lighting drives sun_intensity
  - npc_count drives how many NPC default blocks are emitted

Fields intentionally NOT defaulted:
  - L1.tunnel_length_m  (only relevant for tunnel structure; leave blank otherwise)
  - L3.entry_position_m (only meaningful when structure_type != "none")
  - L4.ego_init_pos_m   (always 0 from schema; already in 'known' before this runs)
"""

from typing import Any, Dict

from app.services.enums import default_road_file_for

# ---------------------------------------------------------------------------
# Context tables
# ---------------------------------------------------------------------------

# Typical lane count by road type
_LANE_COUNT: Dict[str, int] = {
    "highway":  3,
    "urban":    2,
    "rural":    2,
    "tunnel":   2,
    "parking":  1,
}

# Typical speed limit (km/h) by road type
_SPEED_LIMIT_KMH: Dict[str, float] = {
    "highway":  130.0,
    "urban":    50.0,
    "rural":    80.0,
    "tunnel":   80.0,
    "parking":  10.0,
}

# Typical ego speed (m/s) by road type
#   highway ~108 km/h → 30 m/s
#   urban   ~50 km/h  → 13.9 m/s
#   rural   ~80 km/h  → 22.2 m/s
#   tunnel  ~70 km/h  → 19.4 m/s
#   parking ~10 km/h  → 2.8 m/s
_EGO_SPEED_MS: Dict[str, float] = {
    "highway":  30.0,
    "urban":    13.9,
    "rural":    22.2,
    "tunnel":   19.4,
    "parking":  2.8,
}

# Typical structure type by road type (only when L3 is still empty)
_STRUCTURE_TYPE: Dict[str, str] = {
    "highway":  "none",
    "urban":    "none",
    "rural":    "none",
    "tunnel":   "tunnel",
    "parking":  "none",
}

# Sun intensity by lighting condition
_SUN_INTENSITY: Dict[str, float] = {
    "daylight": 0.9,
    "dusk":     0.3,
    "dawn":     0.2,
    "night":    0.0,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_smart_defaults(
    all_known: Dict[str, Any],
    current_npc_count: int = 0,
) -> Dict[str, Any]:
    """Return a flat {field: value} dict of smart defaults.

    `all_known` must be the merged dict of user-set + Haiku-inferred values
    so that defaults never overwrite anything that's already set.

    `current_npc_count` is the number of NPC entities already in the
    entities array (before this fill run). Used together with any
    `L4.npc_count` already in all_known to decide how many NPC blocks
    to default.
    """
    defaults: Dict[str, Any] = {}

    # ------------------------------------------------------------------ L1
    road_type: str = str(all_known.get("L1.road_type") or "highway")

    if "L1.road_type" not in all_known:
        defaults["L1.road_type"] = "highway"
        road_type = "highway"

    if "L1.road_file" not in all_known:
        rf = default_road_file_for(road_type)
        if rf:
            defaults["L1.road_file"] = rf

    if "L1.lane_count" not in all_known:
        defaults["L1.lane_count"] = _LANE_COUNT.get(road_type, 2)

    if "L1.speed_limit_kmh" not in all_known:
        defaults["L1.speed_limit_kmh"] = _SPEED_LIMIT_KMH.get(road_type, 80.0)

    # tunnel_length_m: skip — only meaningful for tunnel scenarios and never
    # a safe default when missing.

    # ------------------------------------------------------------------ L3
    if "L3.structure_type" not in all_known:
        defaults["L3.structure_type"] = _STRUCTURE_TYPE.get(road_type, "none")

    # entry_position_m: skip — only relevant when structure_type != "none"

    # ------------------------------------------------------------------ L4 ego
    ego_speed: float = float(all_known.get("L4.ego_speed_ms") or 0) or _EGO_SPEED_MS.get(road_type, 20.0)

    if "L4.ego_speed_ms" not in all_known:
        defaults["L4.ego_speed_ms"] = round(ego_speed, 1)

    # ego_init_pos_m is always 0 from the Pydantic schema, so it will already
    # be in `known` as 0 and we never reach here for it.

    # ------------------------------------------------------------------ L4 NPCs
    # Determine effective NPC count:
    #   - already in all_known (from user or Haiku's npc_count field)
    #   - or inferred from which npc<N>_ keys exist in all_known
    #   - or from current_npc_count in the entities array
    #   - default: 1 (most scenarios involve at least one other actor)
    effective_npc_count = current_npc_count

    raw_count = all_known.get("L4.npc_count")
    if raw_count is not None:
        try:
            effective_npc_count = max(effective_npc_count, int(raw_count))
        except (TypeError, ValueError):
            pass

    # Infer from npcN_ keys in all_known (Haiku may have emitted npc1_action
    # without setting npc_count explicitly)
    for n in (1, 2, 3):
        if any(k.startswith(f"L4.npc{n}_") for k in all_known):
            effective_npc_count = max(effective_npc_count, n)

    if effective_npc_count == 0:
        # Default to 1 NPC — virtually every ADAS test scenario has another actor
        defaults["L4.npc_count"] = 1
        effective_npc_count = 1

    # Per-NPC defaults
    for n in range(1, effective_npc_count + 1):
        if f"L4.npc{n}_category" not in all_known:
            defaults[f"L4.npc{n}_category"] = "car"

        if f"L4.npc{n}_speed_ms" not in all_known:
            # Match ego speed by default (e.g. lead vehicle at same speed)
            defaults[f"L4.npc{n}_speed_ms"] = round(ego_speed, 1)

        if f"L4.npc{n}_init_pos_m" not in all_known:
            # 40 m ahead, then 15 m spacing for each additional NPC
            defaults[f"L4.npc{n}_init_pos_m"] = 40.0 + (n - 1) * 15.0

        if f"L4.npc{n}_lane_offset" not in all_known:
            defaults[f"L4.npc{n}_lane_offset"] = 0  # same lane as ego

        if f"L4.npc{n}_action" not in all_known:
            defaults[f"L4.npc{n}_action"] = "static"  # cruising ahead

    # ------------------------------------------------------------------ L5
    lighting: str = str(all_known.get("L5.lighting") or "daylight")

    if "L5.lighting" not in all_known:
        defaults["L5.lighting"] = "daylight"
        lighting = "daylight"

    if "L5.precipitation" not in all_known:
        defaults["L5.precipitation"] = "dry"

    if "L5.sun_intensity" not in all_known:
        defaults["L5.sun_intensity"] = _SUN_INTENSITY.get(lighting, 0.9)

    return defaults
