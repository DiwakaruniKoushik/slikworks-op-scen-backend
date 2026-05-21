"""
Scenario template catalog.

Each template defines required/optional fields per PEGASUS layer.
AI classifies scenario descriptions to the nearest template.
"""

from typing import Any, Dict, List

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "highway_cutin": {
        "name": "Highway Cut-in",
        "description": "NPC merges into ego vehicle's lane on a highway",
        "keywords": ["cut-in", "merge", "lane change", "highway"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L3": ["structure_type"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "highway",
            "L1.lane_count": 3,
            "L1.speed_limit_kmh": 120,
        },
    },
    "highway_following": {
        "name": "Highway Following / Braking",
        "description": "Ego follows or reacts to a lead vehicle on a highway",
        "keywords": ["following", "braking", "decelerat", "lead vehicle", "highway"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "highway",
            "L1.lane_count": 3,
            "L1.speed_limit_kmh": 110,
        },
    },
    "tunnel_approach": {
        "name": "Tunnel Approach / Driving",
        "description": "Ego approaches or drives through a tunnel",
        "keywords": ["tunnel", "approach", "entrance", "underground"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh", "tunnel_length_m"],
            "L3": ["structure_type", "entry_position_m"],
            "L4": ["ego_speed_ms", "ego_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L4": ["npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "tunnel",
            "L1.lane_count": 2,
            "L1.speed_limit_kmh": 80,
            "L3.structure_type": "tunnel",
        },
    },
    "urban_intersection": {
        "name": "Urban Intersection",
        "description": "Ego navigates an urban intersection with cross traffic",
        "keywords": ["intersection", "crossing", "junction", "urban", "city"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L3": ["structure_type"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L3": ["entry_position_m"],
            "L4": ["npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "urban",
            "L1.lane_count": 2,
            "L1.speed_limit_kmh": 50,
            "L3.structure_type": "intersection",
        },
    },
    "urban_pedestrian": {
        "name": "Urban Pedestrian Crossing",
        "description": "Ego encounters a pedestrian crossing in urban area",
        "keywords": ["pedestrian", "crosswalk", "crossing", "walker"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L3": ["structure_type", "entry_position_m"],
            "L4": ["npc1_speed_ms", "npc1_init_pos_m", "npc1_category", "npc1_lane_offset"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "urban",
            "L1.lane_count": 2,
            "L1.speed_limit_kmh": 50,
            "L4.npc1_category": "pedestrian",
            "L4.npc1_speed_ms": 1.4,
        },
    },
    "rural_overtaking": {
        "name": "Rural Overtaking",
        "description": "Ego overtakes a slower vehicle on a rural two-lane road",
        "keywords": ["overtaking", "overtake", "pass", "rural", "country"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "rural",
            "L1.lane_count": 2,
            "L1.speed_limit_kmh": 90,
        },
    },
    "parking_lot": {
        "name": "Parking Lot",
        "description": "Low-speed parking scenario with obstacles or pedestrians",
        "keywords": ["parking", "lot", "garage", "slow speed", "park"],
        "required": {
            "L1": ["road_type", "speed_limit_kmh"],
            "L3": ["structure_type"],
            "L4": ["ego_speed_ms", "ego_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L1": ["lane_count"],
            "L4": ["npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "parking",
            "L1.speed_limit_kmh": 20,
            "L3.structure_type": "parking_zone",
        },
    },
    "roundabout": {
        "name": "Roundabout",
        "description": "Ego enters or traverses a roundabout",
        "keywords": ["roundabout", "rotary", "circle", "yield"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L3": ["structure_type", "entry_position_m"],
            "L4": ["ego_speed_ms", "ego_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L4": ["npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "urban",
            "L1.speed_limit_kmh": 30,
            "L3.structure_type": "roundabout",
        },
    },
    "construction_zone": {
        "name": "Construction Zone",
        "description": "Ego drives through a construction or work zone with lane changes",
        "keywords": ["construction", "work zone", "cones", "lane merge", "reduced"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L3": ["structure_type", "entry_position_m"],
            "L4": ["ego_speed_ms", "ego_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L4": ["npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.road_type": "urban",
            "L1.speed_limit_kmh": 50,
            "L3.structure_type": "construction_zone",
        },
    },
    "emergency_braking": {
        "name": "Emergency Braking",
        "description": "Ego must perform emergency braking for a stationary obstacle",
        "keywords": ["emergency", "braking", "stationary", "stopped", "obstacle"],
        "required": {
            "L1": ["road_type", "lane_count", "speed_limit_kmh"],
            "L4": ["ego_speed_ms", "ego_init_pos_m", "npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L5": ["sun_intensity"],
        },
        "defaults": {
            "L1.lane_count": 2,
        },
    },
    "custom": {
        "name": "Custom Scenario",
        "description": "User-defined scenario with fully editable parameters",
        "keywords": [],
        "required": {
            "L1": ["road_type"],
            "L4": ["ego_speed_ms", "ego_init_pos_m"],
            "L5": ["lighting", "precipitation"],
        },
        "optional": {
            "L1": ["lane_count", "speed_limit_kmh", "tunnel_length_m"],
            "L3": ["structure_type", "entry_position_m"],
            "L4": ["npc_count", "npc1_speed_ms", "npc1_init_pos_m"],
            "L5": ["sun_intensity"],
        },
        "defaults": {},
    },
}


def get_all_templates() -> List[Dict[str, Any]]:
    """Return the full template catalog for API responses."""
    result = []
    for tid, tdata in TEMPLATES.items():
        result.append({
            "template_id": tid,
            "name": tdata["name"],
            "description": tdata["description"],
            "required": tdata["required"],
            "optional": tdata["optional"],
            "defaults": tdata["defaults"],
        })
    return result


def get_template(template_id: str) -> Dict[str, Any]:
    """Return a single template by ID, fallback to custom."""
    t = TEMPLATES.get(template_id, TEMPLATES["custom"])
    return {
        "template_id": template_id if template_id in TEMPLATES else "custom",
        "name": t["name"],
        "description": t["description"],
        "required": t["required"],
        "optional": t["optional"],
        "defaults": t["defaults"],
    }


def get_template_ids_and_keywords() -> str:
    """Return a formatted string of template IDs + keywords for the AI prompt."""
    lines = []
    for tid, tdata in TEMPLATES.items():
        if tid == "custom":
            continue
        kw = ", ".join(tdata["keywords"])
        lines.append(f'- {tid}: "{tdata["name"]}" — keywords: {kw}')
    lines.append('- custom: "Custom Scenario" — use when no template matches')
    return "\n".join(lines)
