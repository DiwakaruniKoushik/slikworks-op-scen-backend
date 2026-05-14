"""Generate OpenSCENARIO 1.1 .xosc XML from PEGASUS 6-layer parameters.

Faithful to the form: every value the user sees in Phase 2 flows into the
XML, either as a direct XOSC field or as a ParameterDeclaration so
downstream tooling (esmini, replay, HARA integrations) can read it.
"""

import hashlib
import logging
import os
import tempfile
from typing import Any, Dict, Optional

from scenariogeneration import xosc

from app.services.enums import (
    canonicalize_lighting,
    canonicalize_precipitation,
    canonicalize_road_type,
    canonicalize_structure_type,
    canonicalize_entity_category,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Entity builders
# ---------------------------------------------------------------------------

def _make_car(name: str) -> xosc.Vehicle:
    bb = xosc.BoundingBox(1.8, 4.5, 1.5, 1.4, 0, 0.9)
    fa = xosc.Axle(0.5, 0.6, 1.6, 2.98, 0.3)
    ra = xosc.Axle(0.0, 0.6, 1.6, 0.0, 0.3)
    return xosc.Vehicle(name, xosc.VehicleCategory.car, bb, fa, ra, 69.4, 10, 10)


def _make_truck(name: str) -> xosc.Vehicle:
    bb = xosc.BoundingBox(2.5, 12.0, 3.5, 5.0, 0, 1.8)
    fa = xosc.Axle(0.5, 1.0, 2.5, 7.5, 0.5)
    ra = xosc.Axle(0.0, 1.0, 2.5, 0.0, 0.5)
    return xosc.Vehicle(name, xosc.VehicleCategory.truck, bb, fa, ra, 30.0, 5, 5)


def _make_motorcycle(name: str) -> xosc.Vehicle:
    bb = xosc.BoundingBox(0.9, 2.2, 1.3, 1.0, 0, 0.7)
    fa = xosc.Axle(0.5, 0.3, 0.9, 1.5, 0.15)
    ra = xosc.Axle(0.0, 0.3, 0.9, 0.0, 0.15)
    return xosc.Vehicle(name, xosc.VehicleCategory.motorbike, bb, fa, ra, 60.0, 10, 10)


def _make_bicycle(name: str) -> xosc.Vehicle:
    bb = xosc.BoundingBox(0.5, 1.8, 1.7, 0.9, 0, 0.9)
    fa = xosc.Axle(0.5, 0.25, 0.6, 1.1, 0.1)
    ra = xosc.Axle(0.0, 0.25, 0.6, 0.0, 0.1)
    return xosc.Vehicle(name, xosc.VehicleCategory.bicycle, bb, fa, ra, 12.0, 2, 2)


def _make_pedestrian(name: str) -> xosc.Pedestrian:
    bb = xosc.BoundingBox(0.5, 0.6, 1.8, 0.0, 0, 0.9)
    return xosc.Pedestrian(
        name,
        80,  # mass (kg)
        xosc.PedestrianCategory.pedestrian,
        bb,
        model="walker",
    )


def _make_obstacle(name: str) -> xosc.MiscObject:
    bb = xosc.BoundingBox(1.0, 1.0, 1.0, 0, 0, 0.5)
    return xosc.MiscObject(
        name,
        100,
        xosc.MiscObjectCategory.obstacle,
        bb,
    )


def _make_entity(name: str, category: str):
    cat = canonicalize_entity_category(category)
    if cat == "truck":
        return _make_truck(name)
    if cat == "motorcycle":
        return _make_motorcycle(name)
    if cat == "bicycle":
        return _make_bicycle(name)
    if cat == "pedestrian":
        return _make_pedestrian(name)
    if cat == "obstacle":
        return _make_obstacle(name)
    return _make_car(name)


# ---------------------------------------------------------------------------
# Weather builder honoring the canonical precipitation enum
# ---------------------------------------------------------------------------

_PRECIP_MAP = {
    "dry":         (xosc.PrecipitationType.dry,  0.0,  1000.0),
    "light_rain":  (xosc.PrecipitationType.rain, 0.3,  600.0),
    "heavy_rain":  (xosc.PrecipitationType.rain, 0.9,  200.0),
    "snow":        (xosc.PrecipitationType.snow, 0.7,  300.0),
    "fog":         (xosc.PrecipitationType.dry,  0.0,  80.0),
}


def _build_weather(l5: Dict[str, Any]) -> xosc.Weather:
    sun_intensity = float(l5.get("sun_intensity", 0.9) or 0.9)
    precip = canonicalize_precipitation(l5.get("precipitation")) or "dry"
    precip_type, intensity, visual_range = _PRECIP_MAP[precip]

    # Lighting modulates sun elevation so day/dusk/dawn/night look right
    lighting = canonicalize_lighting(l5.get("lighting")) or "daylight"
    elevation = {
        "daylight": 1.31,   # ~75°
        "dusk":     0.17,   # ~10°
        "dawn":     0.17,
        "night":    -0.26,  # below horizon
    }[lighting]

    return xosc.Weather(
        cloudstate=xosc.CloudState.free,
        sun=xosc.Sun(intensity=sun_intensity, azimuth=0, elevation=elevation),
        fog=xosc.Fog(visual_range=visual_range),
        precipitation=xosc.Precipitation(precip_type, intensity),
    )


# ---------------------------------------------------------------------------
# Parameter declarations — every form field becomes readable XML metadata
# ---------------------------------------------------------------------------

def _build_parameters(layers: Dict[str, Any]) -> xosc.ParameterDeclarations:
    """Emit every form field as a ParameterDeclaration in the XOSC header.

    OpenSCENARIO 1.1 doesn't have native fields for `road_type`,
    `tunnel_length_m`, `lighting`, etc — but every parameter gets written
    to the XML so a downstream consumer (esmini, our validator, HARA) can
    read exactly what the user entered.
    """
    pd = xosc.ParameterDeclarations()
    l1 = layers.get("L1") or {}
    l3 = layers.get("L3") or {}
    l5 = layers.get("L5") or {}

    def _add(name: str, raw: Any, ptype: xosc.ParameterType):
        if raw is None or str(raw).strip() == "":
            return
        pd.add_parameter(xosc.Parameter(name, ptype, str(raw)))

    _add("road_type", canonicalize_road_type(l1.get("road_type")), xosc.ParameterType.string)
    _add("lane_count", l1.get("lane_count"), xosc.ParameterType.integer)
    _add("speed_limit_kmh", l1.get("speed_limit_kmh"), xosc.ParameterType.double)
    _add("tunnel_length_m", l1.get("tunnel_length_m"), xosc.ParameterType.double)
    _add("structure_type", canonicalize_structure_type(l3.get("structure_type")), xosc.ParameterType.string)
    _add("entry_position_m", l3.get("entry_position_m"), xosc.ParameterType.double)
    _add("lighting", canonicalize_lighting(l5.get("lighting")), xosc.ParameterType.string)
    _add("precipitation", canonicalize_precipitation(l5.get("precipitation")), xosc.ParameterType.string)
    _add("scenario_duration_s", layers.get("scenario_duration_s", 30.0), xosc.ParameterType.double)

    return pd


# ---------------------------------------------------------------------------
# Storyboard action builders — Tier 2
#
# Each non-static entity action (cut_in_*, brake, accelerate, overtake_*,
# cross_road) becomes a real OpenSCENARIO Event with a trigger and an action.
# When esmini is later wired up, it will *execute* these actions; downstream
# validators that read the .xosc (HARA export, schema check) will also see the
# actual behavior instead of just a ParameterDeclaration.
# ---------------------------------------------------------------------------

def _make_action(
    ent: Dict[str, Any],
    action: str,
    lane_width_m: float = 3.5,
    duration_s: float = 3.0,
):
    """Return an xosc action instance for `action`, or None if this action
    doesn't need an XML storyboard entry (static / follow / oncoming).
    """
    current_speed = float(ent.get("speed_ms") or 0)

    # Cut-in — NPC merges into Ego's lane. The left/right flavor only differs
    # in where the NPC started; the target (Ego's lane) is the same.
    if action in ("cut_in_left", "cut_in_right"):
        return xosc.RelativeLaneChangeAction(
            0,        # delta from the reference entity's current lane
            "Ego",    # reference = Ego ⇒ target = Ego's lane
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.sinusoidal,
                xosc.DynamicsDimension.time,
                duration_s,
            ),
        )

    if action == "brake":
        return xosc.AbsoluteSpeedAction(
            0,
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.linear,
                xosc.DynamicsDimension.time,
                duration_s,
            ),
        )

    if action == "accelerate":
        target = current_speed * 1.5 if current_speed > 0.1 else 15.0
        return xosc.AbsoluteSpeedAction(
            target,
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.linear,
                xosc.DynamicsDimension.time,
                duration_s,
            ),
        )

    # Overtake — simple lane-change away from own current lane. A full
    # out-pass-back maneuver is a future enhancement (multi-event story).
    if action in ("overtake_left", "overtake_right"):
        delta = +1 if action == "overtake_left" else -1
        return xosc.RelativeLaneChangeAction(
            delta,
            ent["id"],
            xosc.TransitionDynamics(
                xosc.DynamicsShapes.sinusoidal,
                xosc.DynamicsDimension.time,
                duration_s,
            ),
        )

    # Pedestrian / cyclist crosses the road laterally via a straight polyline.
    if action == "cross_road":
        x0 = float(ent.get("init_pos_m", 0) or 0)
        lane_off = int(ent.get("lane_offset", 0) or 0)
        start_y = lane_off * lane_width_m
        # Cross two lanes to the opposite side (direction flips if already on +y)
        travel_width = lane_width_m * 3
        end_y = start_y - travel_width if start_y > 0 else start_y + travel_width
        traj = xosc.Trajectory(f"{ent['id']}_cross_traj", False)
        polyline = xosc.Polyline(
            [0, duration_s],
            [
                xosc.WorldPosition(x=x0, y=start_y, z=0),
                xosc.WorldPosition(x=x0, y=end_y, z=0),
            ],
        )
        traj.add_shape(polyline)
        return xosc.FollowTrajectoryAction(
            traj,
            xosc.FollowingMode.position,
            xosc.ReferenceContext.absolute,
            1,   # scale
            0,   # offset
        )

    return None


def _build_story(
    entities_data: list,
    lane_width_m: float = 3.5,
):
    """Wrap every non-static entity's action into Story ⇒ Act ⇒ ManeuverGroup
    ⇒ Maneuver ⇒ Event(trigger=SimulationTime ≥ action_trigger_s).

    Returns the Story if anything was added, else None.
    """
    story = xosc.Story("MainStory")
    added = 0

    for ent in entities_data:
        action = (ent.get("action") or "static").strip()
        if action in ("static", "follow", "oncoming"):
            # static = nothing; follow = maintain init speed (no storyboard
            # needed); oncoming = encoded by initial heading_deg=180
            continue

        xosc_action = _make_action(ent, action, lane_width_m)
        if xosc_action is None:
            continue

        eid = ent["id"]
        trigger_s = float(ent.get("action_trigger_s", 2.0) or 2.0)

        # Event trigger: fires once when sim-time reaches trigger_s
        event_trigger = xosc.ValueTrigger(
            f"{eid}_{action}_trigger",
            0,
            xosc.ConditionEdge.rising,
            xosc.SimulationTimeCondition(trigger_s, xosc.Rule.greaterOrEqual),
        )
        event = xosc.Event(f"{eid}_{action}_event", xosc.Priority.overwrite)
        event.add_action(f"{eid}_{action}_action", xosc_action)
        event.add_trigger(event_trigger)

        maneuver = xosc.Maneuver(f"{eid}_{action}_maneuver")
        maneuver.add_event(event)

        mg = xosc.ManeuverGroup(f"{eid}_{action}_group")
        mg.add_actor(eid)
        mg.add_maneuver(maneuver)

        # Act starts at t=0; the real gate is the event trigger above.
        act_start = xosc.ValueTrigger(
            f"{eid}_{action}_act_start",
            0,
            xosc.ConditionEdge.none,
            xosc.SimulationTimeCondition(0, xosc.Rule.greaterOrEqual),
        )
        act = xosc.Act(f"{eid}_{action}_act", act_start)
        act.add_maneuver_group(mg)
        story.add_act(act)
        added += 1

    return story if added > 0 else None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_xosc(
    scenario_id: str,
    description: str,
    layers: Dict[str, Any],
    output_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Build an OpenSCENARIO 1.1 XML file from PEGASUS layer data."""
    l1 = layers.get("L1", {}) or {}
    l4 = layers.get("L4", {}) or {}
    l5 = layers.get("L5", {}) or {}

    # Road network
    road_file = l1.get("road_file") or "straight_500m.xodr"
    road = xosc.RoadNetwork(roadfile=road_file)

    # Entities
    entities_data = l4.get("entities", []) or []
    if not entities_data:
        entities_data = [{
            "id": "Ego",
            "category": "car",
            "init_pos_m": 0,
            "speed_ms": 14,
            "lane_offset": 0,
        }]

    entities = xosc.Entities()
    for ent in entities_data:
        obj = _make_entity(
            ent["id"],
            ent.get("category") or ent.get("type") or "car",
        )
        entities.add_scenario_object(ent["id"], obj)

    # Init block — TeleportAction + (for non-obstacle) AbsoluteSpeedAction
    init = xosc.Init()
    lane_count = int(l1.get("lane_count") or 2)
    ego_lane_idx = lane_count // 2
    lane_width_m = 3.5  # standard

    for ent in entities_data:
        cat = canonicalize_entity_category(ent.get("category") or ent.get("type") or "car")
        pos_x = float(ent.get("init_pos_m", 0) or 0)
        speed = float(ent.get("speed_ms") or 0)
        heading_deg = float(ent.get("heading_deg", 0) or 0)
        heading_rad = (heading_deg % 360) * 3.14159265358979 / 180.0

        # Lateral placement from lane_offset
        if ent.get("id") == "Ego":
            y = 0.0
        else:
            offset = int(ent.get("lane_offset", 0) or 0)
            # +1 = one lane to the left (positive Y in right-hand-drive convention)
            y = offset * lane_width_m

        init.add_init_action(
            ent["id"],
            xosc.TeleportAction(xosc.WorldPosition(x=pos_x, y=y, z=0, h=heading_rad)),
        )

        if cat != "obstacle":
            init.add_init_action(
                ent["id"],
                xosc.AbsoluteSpeedAction(
                    speed,
                    xosc.TransitionDynamics(
                        xosc.DynamicsShapes.step,
                        xosc.DynamicsDimension.time,
                        0,
                    ),
                ),
            )

    # Stop trigger — use scenario_duration_s if provided
    duration = float(layers.get("scenario_duration_s") or 30.0)
    stoptrigger = xosc.ValueTrigger(
        "End",
        0,
        xosc.ConditionEdge.none,
        xosc.SimulationTimeCondition(duration, xosc.Rule.greaterThan),
        triggeringpoint="stop",
    )
    sb = xosc.StoryBoard(init, stoptrigger=stoptrigger)

    # Weather (L5)
    weather = _build_weather(l5)
    env_action = xosc.EnvironmentAction(xosc.Environment(
        name="Env",
        weather=weather,
        roadcondition=xosc.RoadCondition(1.0),
    ))
    # Attach env action to storyboard init for all entities (global action)
    init.add_global_action(env_action)

    # Emit real storyboard events for every non-static entity action
    # (cut-in, brake, accelerate, overtake, cross_road). Without this the
    # .xosc only captures initial conditions and esmini would render the
    # scenario as straight-line motion forever.
    story = _build_story(entities_data, lane_width_m=lane_width_m)
    if story is not None:
        sb.add_story(story)

    # Assemble
    scenario = xosc.Scenario(
        name=scenario_id,
        author="SLIKWORKS",
        parameters=_build_parameters(layers),
        entities=entities,
        storyboard=sb,
        roadnetwork=road,
        catalog=xosc.Catalog(),
        osc_minor_version=1,
    )
    # Stash description on the scenario for traceability
    scenario.header.description = description or scenario_id

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix=f"scenario_{scenario_id}_")

    filename = f"{scenario_id}.xosc"
    filepath = os.path.join(output_dir, filename)
    scenario.write_xml(filepath)

    with open(filepath, "r", encoding="utf-8") as f:
        xml_content = f.read()

    xml_hash = hashlib.md5(xml_content.encode()).hexdigest()[:8]
    logger.info(f"Generated XML for {scenario_id}: {filepath} (hash: {xml_hash})")

    return {
        "xml_content": xml_content,
        "xml_hash": xml_hash,
        "xml_path": filepath,
    }
