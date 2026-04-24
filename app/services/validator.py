"""Validation rules engine for test scenarios."""

import json
import logging
import os
from typing import Any, Dict, List

from app.services.enums import (
    ROAD_TYPE_COMPATIBLE_FILES,
    default_road_file_for,
    road_file_compatible_with_type,
)

logger = logging.getLogger(__name__)

_rules_config = None
_xsd_schema = None


def _load_xsd():
    """Load OpenSCENARIO 1.1 XSD if present in config/. Return etree schema or None."""
    global _xsd_schema
    if _xsd_schema is not None:
        return _xsd_schema if _xsd_schema != "missing" else None
    xsd_path = os.path.join(
        os.path.dirname(__file__), "..", "config", "OpenSCENARIO.xsd"
    )
    if not os.path.isfile(xsd_path):
        _xsd_schema = "missing"
        return None
    try:
        from lxml import etree
        with open(xsd_path, "rb") as f:
            schema_root = etree.XML(f.read())
        _xsd_schema = etree.XMLSchema(schema_root)
        return _xsd_schema
    except Exception as e:
        logger.warning(f"Failed to load OpenSCENARIO XSD: {e}")
        _xsd_schema = "missing"
        return None


def _load_rules() -> Dict[str, Any]:
    global _rules_config
    if _rules_config is None:
        rules_path = os.path.join(
            os.path.dirname(__file__), "..", "config", "validation_rules.json"
        )
        with open(rules_path, "r") as f:
            _rules_config = json.load(f)
    return _rules_config


def validate_scenario(layers: Dict[str, Any], xml_content: str = None) -> List[Dict[str, Any]]:
    """
    Run all enabled validation rules against a scenario's layers.

    Returns list of check results:
        [{ "id": "speed_odd", "result": "pass"|"warning"|"error", "message": str,
           "auto_fixable": bool, "auto_fix": {...} | None }]
    """
    config = _load_rules()
    rules = config.get("rules", {})
    allowlist = config.get("road_file_allowlist", [])
    checks: List[Dict[str, Any]] = []

    l1 = layers.get("L1", {})
    l4 = layers.get("L4", {})
    l5 = layers.get("L5", {})
    entities = l4.get("entities", [])

    # entity_count
    if rules.get("entity_count", {}).get("enabled"):
        min_ent = rules["entity_count"].get("min_entities", 1)
        if len(entities) >= min_ent:
            checks.append({
                "id": "entity_count",
                "result": "pass",
                "message": f"{len(entities)} entity(ies) present",
                "auto_fixable": False,
            })
        else:
            checks.append({
                "id": "entity_count",
                "result": "error",
                "message": f"At least {min_ent} entity required, found {len(entities)}",
                "auto_fixable": False,
            })

    # road_file_matches_type — catch e.g. road_type=tunnel with road_file=e6mini.xodr
    if rules.get("road_file_matches_type", {}).get("enabled"):
        rt = l1.get("road_type")
        rf = l1.get("road_file")
        if rt and rf:
            if road_file_compatible_with_type(rf, rt):
                checks.append({
                    "id": "road_file_matches_type",
                    "result": "pass",
                    "message": f"{rf} is compatible with road_type={rt}",
                    "auto_fixable": False,
                })
            else:
                allowed = ROAD_TYPE_COMPATIBLE_FILES.get(rt, [])
                suggested = default_road_file_for(rt)
                check = {
                    "id": "road_file_matches_type",
                    "result": "warning",
                    "message": (
                        f"{rf} does not fit road_type={rt}. "
                        f"Consider one of: {', '.join(allowed[:5])}"
                    ),
                    "auto_fixable": suggested is not None,
                }
                if suggested:
                    check["auto_fix"] = {
                        "field": "L1.road_file",
                        "current": rf,
                        "proposed": suggested,
                    }
                checks.append(check)

    # road_file_exists — only check if road_file is explicitly set
    if rules.get("road_file_exists", {}).get("enabled"):
        road_file = l1.get("road_file") or ""
        if road_file:
            if road_file in allowlist:
                checks.append({
                    "id": "road_file_exists",
                    "result": "pass",
                    "message": f"Road file {road_file} found in esmini bundle",
                    "auto_fixable": False,
                })
            else:
                checks.append({
                    "id": "road_file_exists",
                    "result": "error",
                    "message": f"Road file '{road_file}' not in esmini allowlist",
                    "auto_fixable": False,
                })

    # speed_odd
    if rules.get("speed_odd", {}).get("enabled"):
        road_type = l1.get("road_type", "urban")
        max_speeds = rules["speed_odd"].get("max_speeds_kmh", {})
        max_speed_ms = max_speeds.get(road_type, 80) / 3.6
        ego = next((e for e in entities if e.get("id") == "Ego"), None)
        if ego:
            ego_speed = float(ego.get("speed_ms", 0))
            if ego_speed <= max_speed_ms:
                checks.append({
                    "id": "speed_odd",
                    "result": "pass",
                    "message": f"Speed {ego_speed:.1f} m/s within ODD limit ({max_speed_ms:.1f} m/s for {road_type})",
                    "auto_fixable": False,
                })
            else:
                checks.append({
                    "id": "speed_odd",
                    "result": "warning",
                    "message": f"Speed {ego_speed:.1f} m/s exceeds ODD limit ({max_speed_ms:.1f} m/s for {road_type})",
                    "auto_fixable": False,
                })

    # spawn_no_collision
    if rules.get("spawn_no_collision", {}).get("enabled") and len(entities) > 1:
        min_gap = rules["spawn_no_collision"].get("min_gap_m", 5.0)
        positions = sorted(
            [(e.get("id", "?"), float(e.get("init_pos_m", 0))) for e in entities],
            key=lambda x: x[1],
        )
        collision = False
        for i in range(len(positions) - 1):
            gap = abs(positions[i + 1][1] - positions[i][1])
            if gap < min_gap:
                collision = True
                checks.append({
                    "id": "spawn_no_collision",
                    "result": "warning",
                    "message": f"{positions[i][0]} and {positions[i+1][0]} only {gap:.1f}m apart (min {min_gap}m)",
                    "auto_fixable": True,
                    "auto_fix": {
                        "field": f"L4.entities[{i+1}].init_pos_m",
                        "current": positions[i + 1][1],
                        "proposed": positions[i][1] + min_gap + 5,
                    },
                })
        if not collision:
            checks.append({
                "id": "spawn_no_collision",
                "result": "pass",
                "message": f"No entity overlap at t=0 ({len(entities)} entities)",
                "auto_fixable": False,
            })

    # weather_range
    if rules.get("weather_range", {}).get("enabled"):
        sun = float(l5.get("sun_intensity", 0.9))
        sun_min = rules["weather_range"].get("sun_intensity_min", 0)
        sun_max = rules["weather_range"].get("sun_intensity_max", 1)
        precip = l5.get("precipitation", "dry")
        valid_precip = rules["weather_range"].get("precipitation_values", [])

        if sun_min <= sun <= sun_max and (not valid_precip or precip in valid_precip):
            checks.append({
                "id": "weather_range",
                "result": "pass",
                "message": f"Weather values in range — sun {sun}, precipitation {precip}",
                "auto_fixable": False,
            })
        else:
            auto_fix = {}
            if sun < sun_min or sun > sun_max:
                auto_fix["sun_intensity"] = {"current": sun, "proposed": max(sun_min, min(sun_max, sun))}
            checks.append({
                "id": "weather_range",
                "result": "warning",
                "message": f"Weather out of range — sun={sun}, precip={precip}",
                "auto_fixable": True,
                "auto_fix": auto_fix if auto_fix else None,
            })

    # lane_valid — Phase 3
    # Convention: +1 = left of ego, -1 = right of ego. SVG has lane 0 = leftmost,
    # so absolute lane index = ego_lane - offset (matches the renderer).
    if rules.get("lane_valid", {}).get("enabled"):
        lane_count = int(l1.get("lane_count") or 2)
        ego_lane = lane_count // 2
        violations = []
        for e in entities:
            if e.get("id") == "Ego":
                continue
            offset = int(e.get("lane_offset", 0) or 0)
            abs_lane = ego_lane - offset
            if abs_lane < 0 or abs_lane >= lane_count:
                violations.append(
                    f"{e.get('id','?')} lane_offset {offset} lands outside {lane_count}-lane road"
                )
        if violations:
            checks.append({
                "id": "lane_valid",
                "result": "warning",
                "message": "; ".join(violations),
                "auto_fixable": False,
            })
        else:
            checks.append({
                "id": "lane_valid",
                "result": "pass",
                "message": f"All entity lanes within {lane_count} lanes",
                "auto_fixable": False,
            })

    # category_speed_consistency — Phase 3
    if rules.get("category_speed_consistency", {}).get("enabled"):
        cfg = rules["category_speed_consistency"]
        max_ped = float(cfg.get("max_pedestrian_speed_ms", 3.0))
        max_bike = float(cfg.get("max_bicycle_speed_ms", 12.0))
        issues = []
        for e in entities:
            cat = e.get("category", e.get("type", "car"))
            spd = float(e.get("speed_ms") or 0)
            if cat == "pedestrian" and spd > max_ped:
                issues.append(
                    f"{e.get('id','?')} is pedestrian but speed {spd:.1f} m/s > {max_ped} m/s"
                )
            elif cat == "bicycle" and spd > max_bike:
                issues.append(
                    f"{e.get('id','?')} is bicycle but speed {spd:.1f} m/s > {max_bike} m/s"
                )
        if issues:
            checks.append({
                "id": "category_speed_consistency",
                "result": "warning",
                "message": "; ".join(issues),
                "auto_fixable": False,
            })
        else:
            checks.append({
                "id": "category_speed_consistency",
                "result": "pass",
                "message": "Entity speeds consistent with their categories",
                "auto_fixable": False,
            })

    # schema_valid — OpenSCENARIO 1.1 XSD validation if the XSD is installed
    if rules.get("schema_valid", {}).get("enabled") and xml_content:
        schema = _load_xsd()
        if schema is None:
            checks.append({
                "id": "schema_valid",
                "result": "pass",
                "message": "XSD not installed; schema check skipped (drop OpenSCENARIO.xsd into app/config/ to enable)",
                "auto_fixable": False,
            })
        else:
            try:
                from lxml import etree
                doc = etree.fromstring(xml_content.encode("utf-8"))
                if schema.validate(doc):
                    checks.append({
                        "id": "schema_valid",
                        "result": "pass",
                        "message": "XML validates against OpenSCENARIO 1.1 schema",
                        "auto_fixable": False,
                    })
                else:
                    err = schema.error_log
                    first = err[0] if len(err) > 0 else None
                    msg = f"Schema validation failed: {first.message[:120] if first else 'unknown'}"
                    checks.append({
                        "id": "schema_valid",
                        "result": "error",
                        "message": msg,
                        "auto_fixable": False,
                    })
            except Exception as e:
                checks.append({
                    "id": "schema_valid",
                    "result": "warning",
                    "message": f"Schema check errored: {type(e).__name__}: {e}",
                    "auto_fixable": False,
                })

    # ttc_minimum
    if rules.get("ttc_minimum", {}).get("enabled") and len(entities) >= 2:
        min_ttc = rules["ttc_minimum"].get("min_ttc_s", 2.0)
        ego = next((e for e in entities if e.get("id") == "Ego"), None)
        npc = next((e for e in entities if e.get("id") != "Ego"), None)
        if ego and npc:
            ego_pos = float(ego.get("init_pos_m", 0))
            ego_spd = float(ego.get("speed_ms", 0))
            npc_pos = float(npc.get("init_pos_m", 0))
            npc_spd = float(npc.get("speed_ms", 0))
            gap = abs(npc_pos - ego_pos)
            relative_speed = abs(ego_spd - npc_spd)
            ttc = gap / relative_speed if relative_speed > 0.01 else float("inf")

            if ttc >= min_ttc:
                checks.append({
                    "id": "ttc_minimum",
                    "result": "pass",
                    "message": f"TTC at t=0 is {ttc:.1f}s (min {min_ttc}s)",
                    "auto_fixable": False,
                })
            else:
                new_gap = relative_speed * min_ttc + 5
                checks.append({
                    "id": "ttc_minimum",
                    "result": "warning",
                    "message": f"TTC at t=0 is {ttc:.1f}s, below minimum {min_ttc}s",
                    "auto_fixable": True,
                    "auto_fix": {
                        "field": "L4.npc_init_pos_m",
                        "current": npc_pos,
                        "proposed": ego_pos + new_gap,
                    },
                })

    return checks


def compute_overall_status(checks: List[Dict[str, Any]]) -> str:
    """Determine overall validation status from individual checks."""
    has_error = any(c["result"] == "error" for c in checks)
    has_warning = any(c["result"] == "warning" for c in checks)
    if has_error:
        return "error"
    if has_warning:
        return "warning"
    return "pass"
