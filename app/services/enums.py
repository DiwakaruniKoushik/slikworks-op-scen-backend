"""
Canonical vocabulary for scenario fields.

THIS IS THE SINGLE SOURCE OF TRUTH. The frontend enum lists in
`slikworks-frontend/types/scenarioGeneration.ts` MUST match these exactly.

Everything that stores, displays, renders, validates, or infers a
scenario reads from here (via canonicalize_*) so there is one vocabulary
across Claude output, form dropdowns, XML generation, and SVG rendering.
"""

from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Canonical enum values
# ---------------------------------------------------------------------------

ROAD_TYPES: List[str] = ["highway", "urban", "rural", "tunnel", "parking"]

STRUCTURE_TYPES: List[str] = [
    "none",
    "tunnel",
    "intersection",
    "roundabout",
    "construction_zone",
    "parking_zone",
]

LIGHTING_VALUES: List[str] = ["daylight", "dusk", "dawn", "night"]

PRECIPITATION_VALUES: List[str] = ["dry", "light_rain", "heavy_rain", "snow", "fog"]

ENTITY_CATEGORIES: List[str] = [
    "car",
    "truck",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "obstacle",
]

# Action an entity takes during the scenario (Phase 3 Tier 2).
# `static`   — default, no behavior
# `follow`   — same direction, same lane, no lateral movement
# `cut_in_left` / `cut_in_right` — lane change into ego's lane from adjacent
# `brake`    — deceleration to stop
# `accelerate` — speed-up from current
# `overtake_left` / `overtake_right` — lane-change out, pass, lane-change back
# `cross_road` — pedestrian/bicycle crossing the road laterally
# `oncoming`  — approaching ego from the opposite direction (heading 180°)
ENTITY_ACTIONS: List[str] = [
    "static",
    "follow",
    "cut_in_left",
    "cut_in_right",
    "brake",
    "accelerate",
    "overtake_left",
    "overtake_right",
    "cross_road",
    "oncoming",
]


# ---------------------------------------------------------------------------
# Variant → canonical normalizers
#
# Claude may emit "rain", "day", "light", "rainy", "pedestrian"; users may
# paste anything in Excel. We squash all of that to one of the canonical
# strings above. Unknowns fall back to a documented default.
# ---------------------------------------------------------------------------

_ROAD_TYPE_ALIASES: Dict[str, str] = {
    "motorway": "highway", "freeway": "highway", "interstate": "highway",
    "city": "urban", "residential": "urban", "suburban": "urban",
    "country": "rural", "countryside": "rural",
    "tunnel_road": "tunnel", "underground": "tunnel",
    "car_park": "parking", "lot": "parking", "garage": "parking",
}

_STRUCTURE_ALIASES: Dict[str, str] = {
    "": "none", "n/a": "none", "null": "none",
    "junction": "intersection", "crossroads": "intersection",
    "traffic_light": "intersection", "traffic_lights": "intersection",
    "rotary": "roundabout", "circle": "roundabout",
    "construction": "construction_zone", "work_zone": "construction_zone",
    "cones": "construction_zone",
    "parking": "parking_zone", "parking_area": "parking_zone",
}

_LIGHTING_ALIASES: Dict[str, str] = {
    "day": "daylight", "daytime": "daylight", "bright": "daylight",
    "sunny": "daylight", "noon": "daylight",
    "twilight": "dusk", "evening": "dusk", "sunset": "dusk",
    "low_light": "dusk",
    "sunrise": "dawn", "morning": "dawn", "early_morning": "dawn",
    "dark": "night", "nighttime": "night", "midnight": "night",
}

_PRECIPITATION_ALIASES: Dict[str, str] = {
    "clear": "dry", "none": "dry", "sunny": "dry", "no_rain": "dry",
    "rain": "light_rain", "rainy": "light_rain", "drizzle": "light_rain",
    "light": "light_rain",
    "heavy": "heavy_rain", "storm": "heavy_rain", "downpour": "heavy_rain",
    "thunderstorm": "heavy_rain",
    "snowing": "snow", "snowfall": "snow", "blizzard": "snow",
    "foggy": "fog", "mist": "fog", "misty": "fog",
}

_CATEGORY_ALIASES: Dict[str, str] = {
    "vehicle": "car", "sedan": "car", "suv": "car", "ego": "car",
    "npc": "car", "passenger_car": "car",
    "hgv": "truck", "lorry": "truck", "bus": "truck", "van": "truck",
    "semi": "truck", "trailer": "truck",
    "bike": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle",
    "cyclist": "bicycle", "bicyclist": "bicycle", "cycle": "bicycle",
    "walker": "pedestrian", "person": "pedestrian", "ped": "pedestrian",
    "child": "pedestrian",
    "barrier": "obstacle", "cone": "obstacle",
    "stationary": "obstacle", "debris": "obstacle",
}

_ACTION_ALIASES: Dict[str, str] = {
    "": "static", "none": "static", "stopped": "static", "idle": "static",
    "following": "follow", "car_following": "follow", "lead": "follow",
    "merge_left": "cut_in_left", "merging_left": "cut_in_left",
    "lane_change_left": "cut_in_left", "cutin_left": "cut_in_left",
    "merge_right": "cut_in_right", "merging_right": "cut_in_right",
    "lane_change_right": "cut_in_right", "cutin_right": "cut_in_right",
    "cut_in": "cut_in_left",  # ambiguous default — left is the more common AV test
    "decelerate": "brake", "decelerating": "brake", "stopping": "brake",
    "hard_brake": "brake", "emergency_brake": "brake",
    "accel": "accelerate", "accelerating": "accelerate", "speed_up": "accelerate",
    "overtake": "overtake_left", "overtaking": "overtake_left",
    "pass": "overtake_left", "passing": "overtake_left",
    "crossing": "cross_road", "crosswalk": "cross_road",
    "walking_across": "cross_road", "jaywalking": "cross_road",
    "approaching": "oncoming", "head_on": "oncoming",
    "opposite_direction": "oncoming", "opposing": "oncoming",
}


def _normalize(
    raw: Any,
    canonical: List[str],
    aliases: Dict[str, str],
    default: Optional[str] = None,
) -> Optional[str]:
    """Lower-case, strip, map alias → canonical. Return None if raw is empty/None."""
    if raw is None:
        return default
    s = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if s == "":
        return default
    if s in canonical:
        return s
    if s in aliases:
        return aliases[s]
    # unknown; return default so downstream code never sees a stray string
    return default


def canonicalize_road_type(raw: Any) -> Optional[str]:
    return _normalize(raw, ROAD_TYPES, _ROAD_TYPE_ALIASES, default=None)


def canonicalize_structure_type(raw: Any) -> Optional[str]:
    return _normalize(raw, STRUCTURE_TYPES, _STRUCTURE_ALIASES, default=None)


def canonicalize_lighting(raw: Any) -> Optional[str]:
    return _normalize(raw, LIGHTING_VALUES, _LIGHTING_ALIASES, default=None)


def canonicalize_precipitation(raw: Any) -> Optional[str]:
    return _normalize(raw, PRECIPITATION_VALUES, _PRECIPITATION_ALIASES, default=None)


def canonicalize_entity_category(raw: Any) -> str:
    # Special case: "static" is an action alias AND appears historically as a
    # category alias for obstacle. Only fold to obstacle for category context.
    if raw is not None and str(raw).strip().lower() == "static":
        return "obstacle"
    return _normalize(raw, ENTITY_CATEGORIES, _CATEGORY_ALIASES, default="car") or "car"


def canonicalize_entity_action(raw: Any) -> str:
    return _normalize(raw, ENTITY_ACTIONS, _ACTION_ALIASES, default="static") or "static"


# ---------------------------------------------------------------------------
# Road file → shape + direction catalog
#
# Used by the SVG renderer hint and by validators. All road files come from
# the esmini resources allowlist.
# ---------------------------------------------------------------------------

ROAD_SHAPE = {
    # file                              shape        lht
    "tunnels.xodr":                     ("tunnel",   False),
    "fabriksgatan.xodr":                ("junction", False),
    "fabriksgatan_traffic_lights.xodr": ("junction", False),
    "jolengatan.xodr":                  ("straight", False),
    "soderleden.xodr":                  ("curved",   False),
    "e6mini.xodr":                      ("straight", False),
    "e6mini-lht.xodr":                  ("straight", True),
    "two_plus_one.xodr":                ("straight", False),
    "straight_500m.xodr":               ("straight", False),
    "straight_500m_roadmarks.xodr":     ("straight", False),
    "straight_500m_signs.xodr":         ("straight", False),
    "curve_r100.xodr":                  ("curved",   False),
    "curves.xodr":                      ("curved",   False),
    "curves_elevation.xodr":            ("curved",   False),
    "crest-curve.xodr":                 ("curved",   False),
    "striaghtAndCurves.xodr":           ("curved",   False),
    "multi_intersections.xodr":         ("junction", False),
    "velodrome.xodr":                   ("curved",   False),
}


def road_shape_of(road_file: Optional[str]) -> str:
    """Return 'straight' | 'curved' | 'junction' | 'tunnel'. Unknown → 'straight'."""
    if not road_file:
        return "straight"
    shape, _ = ROAD_SHAPE.get(road_file, ("straight", False))
    return shape


def road_is_lht(road_file: Optional[str]) -> bool:
    """Left-hand traffic from filename convention."""
    if not road_file:
        return False
    _, lht = ROAD_SHAPE.get(road_file, ("straight", False))
    return lht


# ---------------------------------------------------------------------------
# road_type → road_file default mapping
# Used when user description has a road_type but no road_file.
# ---------------------------------------------------------------------------

ROAD_TYPE_TO_FILE: Dict[str, str] = {
    "tunnel":  "tunnels.xodr",
    "highway": "e6mini.xodr",
    "urban":   "fabriksgatan.xodr",
    "rural":   "two_plus_one.xodr",
    "parking": "straight_500m.xodr",  # no dedicated parking file in esmini
}


def default_road_file_for(road_type: Optional[str]) -> Optional[str]:
    if not road_type:
        return None
    return ROAD_TYPE_TO_FILE.get(road_type)


# road_type → set of acceptable road_file names. Used by the
# `road_file_matches_type` validator to catch mismatches like
# road_type=tunnel with road_file=e6mini.xodr.
ROAD_TYPE_COMPATIBLE_FILES: Dict[str, List[str]] = {
    "tunnel":  ["tunnels.xodr"],
    "highway": [
        "e6mini.xodr", "e6mini-lht.xodr", "two_plus_one.xodr",
        "straight_500m.xodr", "straight_500m_roadmarks.xodr",
        "straight_500m_signs.xodr",
    ],
    "urban": [
        "fabriksgatan.xodr", "fabriksgatan_traffic_lights.xodr",
        "jolengatan.xodr", "soderleden.xodr", "multi_intersections.xodr",
        "straight_500m.xodr", "straight_500m_roadmarks.xodr",
    ],
    "rural": [
        "two_plus_one.xodr", "curve_r100.xodr", "curves.xodr",
        "curves_elevation.xodr", "crest-curve.xodr", "striaghtAndCurves.xodr",
        "straight_500m.xodr",
    ],
    "parking": [
        "straight_500m.xodr", "fabriksgatan.xodr", "velodrome.xodr",
    ],
}


def road_file_compatible_with_type(road_file: Optional[str], road_type: Optional[str]) -> bool:
    if not road_file or not road_type:
        return True  # no basis to complain
    allowed = ROAD_TYPE_COMPATIBLE_FILES.get(road_type)
    if not allowed:
        return True
    return road_file in allowed
