"""Server-side SVG renderer for a test scenario.

Port of frontend `components/scenario-generation/ScenarioScene.tsx`. This
function takes the same PEGASUS layers dict the frontend uses and returns
a deterministic SVG string. Used by the public `/image.svg` endpoint so
other features (HARA) can embed the scenario visualization by URL.

Contract: pure function of the `layers` dict + optional template_id. No
randomness, no side effects. Output matches ScenarioScene.tsx as closely
as the two rendering runtimes allow (the emoji legend is approximated
as plain text since SVG text rendering varies).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape


# ---------------------------------------------------------------------------
# Palette (must match ScenarioScene.tsx)
# ---------------------------------------------------------------------------

EGO_COLOR = "#3b82f6"
NPC_COLOR = "#ef4444"
TEXT_COLOR = "#fff"
LABEL_BG = "rgba(0,0,0,0.7)"
LIGHT_COLOR = "#f59e0b"
GAP_CLOSING_COLOR = "#f97316"
GAP_OPENING_COLOR = "#22c55e"
VELOCITY_ARROW_COLOR = "#93c5fd"
HEADING_ARROW_COLOR = "#fde68a"

SKY_BY_LIGHTING: Dict[str, Tuple[str, str]] = {
    "daylight": ("#1e40af", "#1e293b"),
    "dusk":     ("#7c3aed", "#1e1b3b"),
    "dawn":     ("#f59e0b", "#3b0764"),
    "night":    ("#0a0a2e", "#020617"),
}

ROAD_COLOR_BY_TYPE: Dict[str, str] = {
    "highway": "#2a2a2a",
    "urban":   "#333333",
    "rural":   "#2d2a26",
    "tunnel":  "#1a1a1a",
    "parking": "#3a3a3a",
}

LANE_MARK_COLOR = "#555"
LANE_DASH_COLOR = "#bbb"
TUNNEL_COLOR = "#0f0f1a"
TUNNEL_WALL = "#383838"

TEMPLATE_LABEL: Dict[str, str] = {
    "highway_cutin":       "CUT-IN",
    "highway_following":   "FOLLOWING",
    "tunnel_approach":     "TUNNEL APPROACH",
    "urban_intersection":  "INTERSECTION",
    "urban_pedestrian":    "PEDESTRIAN CROSSING",
    "rural_overtaking":    "OVERTAKING",
    "parking_lot":         "PARKING",
    "roundabout":          "ROUNDABOUT",
    "construction_zone":   "CONSTRUCTION",
    "emergency_braking":   "EMERGENCY BRAKING",
    "custom":              "CUSTOM",
}

# Must mirror frontend `types/scenarioGeneration.ts::ROAD_SHAPE`
ROAD_SHAPE: Dict[str, Dict[str, Any]] = {
    "tunnels.xodr":                     {"shape": "tunnel",   "lht": False},
    "fabriksgatan.xodr":                {"shape": "junction", "lht": False},
    "fabriksgatan_traffic_lights.xodr": {"shape": "junction", "lht": False},
    "jolengatan.xodr":                  {"shape": "straight", "lht": False},
    "soderleden.xodr":                  {"shape": "curved",   "lht": False},
    "e6mini.xodr":                      {"shape": "straight", "lht": False},
    "e6mini-lht.xodr":                  {"shape": "straight", "lht": True},
    "two_plus_one.xodr":                {"shape": "straight", "lht": False},
    "straight_500m.xodr":               {"shape": "straight", "lht": False},
    "straight_500m_roadmarks.xodr":     {"shape": "straight", "lht": False},
    "straight_500m_signs.xodr":         {"shape": "straight", "lht": False},
    "curve_r100.xodr":                  {"shape": "curved",   "lht": False},
    "curves.xodr":                      {"shape": "curved",   "lht": False},
    "curves_elevation.xodr":            {"shape": "curved",   "lht": False},
    "crest-curve.xodr":                 {"shape": "curved",   "lht": False},
    "striaghtAndCurves.xodr":           {"shape": "curved",   "lht": False},
    "multi_intersections.xodr":         {"shape": "junction", "lht": False},
    "velodrome.xodr":                   {"shape": "curved",   "lht": False},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _seeded(i: int, salt: float) -> float:
    """Deterministic pseudo-random in [0, 1) matching ScenarioScene.seeded()."""
    x = math.sin(i * 12.9898 + salt * 78.233) * 43758.5453
    return x - math.floor(x)


def _dim_color(hex_color: str, k: float) -> str:
    """Mirror of the frontend's dimColor: multiply each channel by k."""
    if not hex_color.startswith("#") or len(hex_color) < 7:
        return hex_color
    try:
        r = round(int(hex_color[1:3], 16) * k)
        g = round(int(hex_color[3:5], 16) * k)
        b = round(int(hex_color[5:7], 16) * k)
    except ValueError:
        return hex_color
    return f"rgb({r},{g},{b})"


def _txt(s: Any) -> str:
    return xml_escape(str(s) if s is not None else "")


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------


def render_scenario_svg(
    layers: Dict[str, Any],
    template_id: Optional[str] = None,
    width: int = 480,
    height: int = 320,
) -> str:
    layers = layers or {}
    l1 = layers.get("L1") or {}
    l3 = layers.get("L3") or {}
    l4 = layers.get("L4") or {"entities": []}
    l5 = layers.get("L5") or {}
    entities: List[Dict[str, Any]] = l4.get("entities") or []

    lane_count = max(1, int(_f(l1.get("lane_count"), 2)))
    road_type = str(l1.get("road_type") or "urban")
    road_file = l1.get("road_file") or None

    structure_type = str(l3.get("structure_type") or "none")
    is_tunnel = road_type == "tunnel" or structure_type == "tunnel"
    entry_pos = _f(l3.get("entry_position_m"), 0)
    tunnel_len = _f(l1.get("tunnel_length_m"), 0)

    lighting = str(l5.get("lighting") or "daylight")
    precipitation = str(l5.get("precipitation") or "dry")
    sun_raw = l5.get("sun_intensity")
    default_sun = 0.1 if lighting == "night" else 0.9
    sun_intensity = max(0.0, min(1.0, _f(sun_raw, default_sun)))

    is_rain = precipitation in ("light_rain", "heavy_rain")
    rain_density = 80 if precipitation == "heavy_rain" else 30 if precipitation == "light_rain" else 0
    is_snow = precipitation == "snow"
    is_fog = precipitation == "fog"

    shape_info = ROAD_SHAPE.get(road_file) if road_file else None
    road_shape = (shape_info or {}).get("shape") or ("tunnel" if is_tunnel else "straight")
    lht = bool((shape_info or {}).get("lht", False))

    # Layout
    lane_width = min(48.0, (width * 0.55) / lane_count)
    road_width = lane_width * lane_count
    road_x = (width - road_width) / 2

    ego_lane_idx = lane_count // 2

    def clamp_lane(idx: int) -> int:
        return max(0, min(lane_count - 1, idx))

    def lane_center_x(lane_idx: int) -> float:
        return road_x + lane_width * (clamp_lane(lane_idx) + 0.5)

    ego = next((e for e in entities if e.get("id") == "Ego"), None)
    npcs = [e for e in entities if e.get("id") != "Ego"]

    all_pos = [_f((e or {}).get("init_pos_m")) for e in [ego, *npcs]]
    if tunnel_len > 0 and entry_pos > 0:
        all_pos.extend([entry_pos, entry_pos + tunnel_len])
    max_pos = max([*all_pos, 50.0])
    scale = (height - 80) / max(max_pos, 1.0)

    def pos_to_y(pos: float) -> float:
        return height - 40 - pos * scale

    vehicle_w = lane_width * 0.55
    vehicle_h = vehicle_w * 1.8

    sky_top, sky_bottom = SKY_BY_LIGHTING.get(lighting, SKY_BY_LIGHTING["daylight"])
    sky_dim = 0.3 + 0.7 * sun_intensity
    sky_top_d = _dim_color(sky_top, sky_dim)
    sky_bottom_d = _dim_color(sky_bottom, sky_dim)
    ground_color = TUNNEL_COLOR if is_tunnel else _dim_color("#0f172a", sky_dim)
    road_base_color = ROAD_COLOR_BY_TYPE.get(road_type, "#2a2a2a")

    parts: List[str] = []
    emit = parts.append

    emit(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" '
        f'style="border-radius:8px;display:block">'
    )

    # Background
    emit(f'<rect width="{width}" height="{height}" fill="{ground_color}"/>')

    # Sky / tunnel
    if not is_tunnel:
        emit('<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">')
        emit(f'<stop offset="0%" stop-color="{sky_top_d}"/>')
        emit(f'<stop offset="100%" stop-color="{sky_bottom_d}"/>')
        emit('</linearGradient></defs>')
        emit(f'<rect width="{width}" height="40" fill="url(#sky)"/>')
        if lighting == "daylight" and sun_intensity > 0.3:
            r = 8 * sun_intensity
            emit(
                f'<circle cx="{width - 40}" cy="20" r="{r}" '
                f'fill="#fde68a" opacity="{sun_intensity}"/>'
            )
        if lighting == "night":
            emit(f'<circle cx="{width - 40}" cy="20" r="6" fill="#e5e7eb"/>')
    else:
        # Tunnel walls + lights
        if tunnel_len > 0 and entry_pos > 0:
            t_start_y = pos_to_y(entry_pos + tunnel_len)
            t_end_y = pos_to_y(entry_pos)
        else:
            t_start_y = 0.0
            t_end_y = float(height)
        t_h = max(20.0, t_end_y - t_start_y)
        emit(f'<rect x="{road_x - 20}" y="{t_start_y}" width="20" height="{t_h}" fill="{TUNNEL_WALL}"/>')
        emit(f'<rect x="{road_x + road_width}" y="{t_start_y}" width="20" height="{t_h}" fill="{TUNNEL_WALL}"/>')
        if tunnel_len > 0:
            count = max(2, min(8, round(tunnel_len / 50)))
        else:
            count = 4
        for i in range(count):
            y = t_start_y + (t_h * (i + 0.5)) / count
            emit(
                f'<rect x="{road_x - 14}" y="{y - 3}" width="8" height="6" rx="1" '
                f'fill="{LIGHT_COLOR}" opacity="0.7"/>'
            )
            emit(
                f'<rect x="{road_x + road_width + 6}" y="{y - 3}" width="8" height="6" rx="1" '
                f'fill="{LIGHT_COLOR}" opacity="0.7"/>'
            )
        if entry_pos > 0:
            emit(
                f'<text x="{road_x + road_width + 30}" y="{pos_to_y(entry_pos)}" '
                f'fill="#aaa" font-size="10" dominant-baseline="middle">entry {int(entry_pos)}m</text>'
            )
        if tunnel_len > 0 and entry_pos > 0:
            emit(
                f'<text x="{road_x + road_width + 30}" y="{pos_to_y(entry_pos + tunnel_len)}" '
                f'fill="#aaa" font-size="10" dominant-baseline="middle">exit {int(entry_pos + tunnel_len)}m</text>'
            )

    # Road surface
    emit(f'<rect x="{road_x}" y="0" width="{road_width}" height="{height}" fill="{road_base_color}"/>')

    # Junction indicator
    if road_shape == "junction":
        emit(
            f'<rect x="0" y="{height * 0.45}" width="{width}" height="{lane_width}" '
            f'fill="{road_base_color}"/>'
        )
        emit(
            f'<line x1="0" y1="{height * 0.45 + lane_width / 2}" '
            f'x2="{width}" y2="{height * 0.45 + lane_width / 2}" '
            f'stroke="{LANE_DASH_COLOR}" stroke-width="1" stroke-dasharray="6 6"/>'
        )

    # Road edges
    emit(f'<line x1="{road_x}" y1="0" x2="{road_x}" y2="{height}" stroke="{LANE_MARK_COLOR}" stroke-width="2"/>')
    emit(
        f'<line x1="{road_x + road_width}" y1="0" x2="{road_x + road_width}" y2="{height}" '
        f'stroke="{LANE_MARK_COLOR}" stroke-width="2"/>'
    )

    # Lane dashes
    for i in range(lane_count - 1):
        x = road_x + lane_width * (i + 1)
        for j in range(math.ceil(height / 24)):
            emit(
                f'<line x1="{x}" y1="{j * 24}" x2="{x}" y2="{j * 24 + 14}" '
                f'stroke="{LANE_DASH_COLOR}" stroke-width="1.5"/>'
            )

    # Lane number labels (L1 ... Ln, mark ego lane)
    for i in range(lane_count):
        is_ego_lane = i == ego_lane_idx
        opacity = "1" if is_ego_lane else "0.7"
        fw = "bold" if is_ego_lane else "normal"
        suffix = "&#183;ego" if is_ego_lane else ""
        emit(
            f'<text x="{road_x + lane_width * (i + 0.5)}" y="{height - 6}" '
            f'fill="#9ca3af" font-size="8" text-anchor="middle" font-weight="{fw}" '
            f'opacity="{opacity}">L{i + 1}{suffix}</text>'
        )

    # Curved road hint
    if road_shape == "curved":
        cx_road = road_x + road_width / 2
        sweep = -30 if lht else 30
        emit(
            f'<path d="M {cx_road} {height} Q {cx_road + sweep} {height / 2} {cx_road} 0" '
            f'fill="none" stroke="{LANE_DASH_COLOR}" stroke-width="1" stroke-dasharray="3 4" opacity="0.4"/>'
        )

    # Weather overlays
    if is_rain:
        opacity = 0.7 if precipitation == "heavy_rain" else 0.4
        for i in range(rain_density):
            x0 = 20 + ((i * width) / rain_density) + _seeded(i, 1) * 10
            y0 = _seeded(i, 2) * height
            emit(
                f'<line x1="{x0}" y1="{y0}" x2="{x0 - 5}" y2="{y0 + 20}" '
                f'stroke="#6b9fff" stroke-width="0.6" opacity="{opacity}"/>'
            )
    if is_snow:
        for i in range(60):
            x0 = _seeded(i, 3) * width
            y0 = _seeded(i, 4) * height
            emit(f'<circle cx="{x0}" cy="{y0}" r="1.2" fill="#fff" opacity="0.8"/>')
    if is_fog:
        emit(f'<rect width="{width}" height="{height}" fill="white" opacity="0.22"/>')

    # --- helpers for per-entity rendering ---

    def entity_anchor(e: Dict[str, Any], is_ego: bool) -> Tuple[float, float, str]:
        category = str(e.get("category") or e.get("type") or "car")
        lane_offset = int(_f(e.get("lane_offset"), 0))
        lane_idx = ego_lane_idx if is_ego else ego_lane_idx - lane_offset
        return (lane_center_x(lane_idx), pos_to_y(_f(e.get("init_pos_m"))), category)

    def heading_arrow(cx: float, cy: float, heading_deg: float, color: str, length: float = 22) -> str:
        rad = (heading_deg % 360) * math.pi / 180
        dx = math.sin(rad) * length
        dy = -math.cos(rad) * length
        ex = cx + dx
        ey = cy + dy
        p1x = ex - dx * 0.25 + dy * 0.15
        p1y = ey - dy * 0.25 - dx * 0.15
        p2x = ex - dx * 0.25 - dy * 0.15
        p2y = ey - dy * 0.25 + dx * 0.15
        return (
            f'<g><line x1="{cx}" y1="{cy}" x2="{ex}" y2="{ey}" stroke="{color}" '
            f'stroke-width="1.5" opacity="0.85"/>'
            f'<polygon points="{ex},{ey} {p1x},{p1y} {p2x},{p2y}" fill="{color}" opacity="0.85"/></g>'
        )

    # --- Gap overlay (drawn behind entities) ---
    if ego and npcs:
        ego_pos = _f(ego.get("init_pos_m"))
        nearest = min(npcs, key=lambda n: abs(_f(n.get("init_pos_m")) - ego_pos))
        gap_m = abs(_f(nearest.get("init_pos_m")) - ego_pos)
        if gap_m >= 0.5:
            ego_x, ego_y, _ = entity_anchor(ego, True)
            npc_x, npc_y, _ = entity_anchor(nearest, False)
            ego_spd = _f(ego.get("speed_ms"))
            npc_spd = _f(nearest.get("speed_ms"))
            npc_heading = _f(nearest.get("heading_deg"))
            oncoming = abs(((npc_heading % 360) + 360) % 360 - 180) < 45
            rel_close = ego_spd + npc_spd if oncoming else ego_spd - npc_spd
            closing = rel_close > 0.1
            separating = rel_close < -0.1
            mid_x = (ego_x + npc_x) / 2
            mid_y = (ego_y + npc_y) / 2
            gap_color = (
                GAP_CLOSING_COLOR if closing else GAP_OPENING_COLOR if separating else "#9ca3af"
            )
            emit(
                f'<g><line x1="{ego_x}" y1="{ego_y}" x2="{npc_x}" y2="{npc_y}" '
                f'stroke="{gap_color}" stroke-width="1" stroke-dasharray="4 3" opacity="0.7"/>'
                f'<rect x="{mid_x + 8}" y="{mid_y - 18}" width="64" height="32" rx="4" '
                f'fill="{LABEL_BG}" stroke="{gap_color}" stroke-width="1"/>'
                f'<text x="{mid_x + 40}" y="{mid_y - 6}" fill="#fff" font-size="10" '
                f'font-weight="bold" text-anchor="middle">{gap_m:.0f} m</text>'
            )
            if closing:
                label = f"&#916;v +{rel_close:.1f} m/s"
            elif separating:
                label = f"&#916;v {rel_close:.1f} m/s"
            else:
                label = "parallel"
            emit(
                f'<text x="{mid_x + 40}" y="{mid_y + 8}" fill="{gap_color}" font-size="8" '
                f'text-anchor="middle">{label}</text></g>'
            )

    # --- Trajectory arrows for NPC actions ---
    for idx, e in enumerate(npcs):
        action = str(e.get("action") or "static")
        if action in ("static", "follow", "oncoming"):
            continue
        cx, cy, _ = entity_anchor(e, False)

        if action in ("cut_in_left", "cut_in_right"):
            if ego:
                ego_x, ego_y, _ = entity_anchor(ego, True)
            else:
                ego_x = lane_center_x(ego_lane_idx)
                ego_y = pos_to_y(0)
            end_x = ego_x
            end_y = cy - 40
            mid_x = (cx + end_x) / 2
            mid_y = (cy + end_y) / 2
            arrow_color = "#fde047"
            emit(
                f'<g><path d="M {cx} {cy} Q {mid_x} {mid_y - 20} {end_x} {end_y}" '
                f'fill="none" stroke="{arrow_color}" stroke-width="2" stroke-dasharray="5 3" opacity="0.9"/>'
                f'<polygon points="{end_x},{end_y} {end_x - 6},{end_y + 8} {end_x + 6},{end_y + 8}" '
                f'fill="{arrow_color}" opacity="0.9"/>'
                f'<rect x="{mid_x + 8}" y="{mid_y - 20}" width="58" height="14" rx="3" '
                f'fill="rgba(202,138,4,0.3)" stroke="{arrow_color}" stroke-width="0.5"/>'
                f'<text x="{mid_x + 37}" y="{mid_y - 10}" fill="#fef9c3" font-size="8" '
                f'font-weight="bold" text-anchor="middle">CUT-IN</text></g>'
            )
            continue

        if action == "brake":
            brake_color = "#ef4444"
            emit('<g>')
            for i in range(3):
                opacity = 0.9 - i * 0.25
                emit(
                    f'<rect x="{cx - 12}" y="{cy + 18 + i * 7}" width="24" height="3" rx="1" '
                    f'fill="{brake_color}" opacity="{opacity}"/>'
                )
            emit(
                f'<rect x="{cx + 14}" y="{cy - 6}" width="54" height="16" rx="3" '
                f'fill="rgba(239,68,68,0.3)" stroke="{brake_color}" stroke-width="0.7"/>'
                f'<text x="{cx + 41}" y="{cy + 5}" fill="#fee2e2" font-size="9" '
                f'font-weight="bold" text-anchor="middle">BRAKE</text></g>'
            )
            continue

        if action == "accelerate":
            accel_color = "#22c55e"
            emit('<g>')
            for i in range(3):
                opacity = 0.9 - i * 0.25
                emit(
                    f'<polygon points="{cx - 8},{cy - 22 - i * 7} {cx},{cy - 30 - i * 7} {cx + 8},{cy - 22 - i * 7}" '
                    f'fill="{accel_color}" opacity="{opacity}"/>'
                )
            emit(
                f'<rect x="{cx + 14}" y="{cy - 6}" width="54" height="16" rx="3" '
                f'fill="rgba(34,197,94,0.3)" stroke="{accel_color}" stroke-width="0.7"/>'
                f'<text x="{cx + 41}" y="{cy + 5}" fill="#d1fae5" font-size="9" '
                f'font-weight="bold" text-anchor="middle">ACCEL</text></g>'
            )
            continue

        if action == "cross_road":
            cross_color = "#fbbf24"
            goes_right = cx < road_x + road_width / 2
            start_x = road_x - 10 if goes_right else road_x + road_width + 10
            end_x = road_x + road_width + 10 if goes_right else road_x - 10
            head_offset = -8 if goes_right else 8
            emit(
                f'<g><line x1="{start_x}" y1="{cy}" x2="{end_x}" y2="{cy}" '
                f'stroke="{cross_color}" stroke-width="2" stroke-dasharray="4 3" opacity="0.8"/>'
                f'<polygon points="{end_x},{cy} {end_x + head_offset},{cy - 5} {end_x + head_offset},{cy + 5}" '
                f'fill="{cross_color}" opacity="0.9"/>'
                f'<rect x="{cx - 30}" y="{cy - 28}" width="60" height="14" rx="3" '
                f'fill="rgba(251,191,36,0.3)" stroke="{cross_color}" stroke-width="0.5"/>'
                f'<text x="{cx}" y="{cy - 18}" fill="#fef3c7" font-size="8" '
                f'font-weight="bold" text-anchor="middle">CROSSING</text></g>'
            )
            continue

        if action in ("overtake_left", "overtake_right"):
            go_left = action == "overtake_left"
            overtake_color = "#a78bfa"
            delta_x = -lane_width if go_left else lane_width
            mid_x = cx + delta_x
            p1 = (cx, cy)
            p2 = (mid_x, cy - 20)
            p3 = (mid_x, cy - 60)
            p4 = (cx, cy - 80)
            label_x = mid_x - 48 if go_left else mid_x + 2
            text_x = mid_x - 22 if go_left else mid_x + 24
            emit(
                f'<g><path d="M {p1[0]} {p1[1]} Q {(p1[0] + p2[0]) / 2} {p1[1] - 5} {p2[0]} {p2[1]} '
                f'L {p3[0]} {p3[1]} Q {(p3[0] + p4[0]) / 2} {p4[1] - 5} {p4[0]} {p4[1]}" '
                f'fill="none" stroke="{overtake_color}" stroke-width="2" stroke-dasharray="5 3" opacity="0.85"/>'
                f'<polygon points="{p4[0]},{p4[1]} {p4[0] - 6},{p4[1] + 8} {p4[0] + 6},{p4[1] + 8}" '
                f'fill="{overtake_color}" opacity="0.9"/>'
                f'<rect x="{label_x}" y="{cy - 50}" width="52" height="14" rx="3" '
                f'fill="rgba(167,139,250,0.3)" stroke="{overtake_color}" stroke-width="0.5"/>'
                f'<text x="{text_x}" y="{cy - 40}" fill="#ede9fe" font-size="8" '
                f'font-weight="bold" text-anchor="middle">OVERTAKE</text></g>'
            )

    # --- Render entities (per category) ---
    def render_entity_svg(e: Dict[str, Any], is_ego: bool) -> str:
        cx, cy, category = entity_anchor(e, is_ego)
        color = EGO_COLOR if is_ego else NPC_COLOR
        stroke = "#60a5fa" if is_ego else "#f87171"
        window_color = "#93c5fd" if is_ego else "#fca5a5"
        label = "EGO" if is_ego else str(e.get("id", ""))
        speed = _f(e.get("speed_ms"))
        heading_deg = _f(e.get("heading_deg"))
        speed_arrow_len = min(50.0, 8 + speed * 1.2)

        out: List[str] = []

        if category == "pedestrian":
            walk_rad = (heading_deg % 360) * math.pi / 180
            walk_dx = math.sin(walk_rad) * 28
            walk_dy = -math.cos(walk_rad) * 28
            out.append("<g>")
            out.append(f'<circle cx="{cx}" cy="{cy - 8}" r="4" fill="#fbbf24"/>')
            out.append(f'<line x1="{cx}" y1="{cy - 4}" x2="{cx}" y2="{cy + 8}" stroke="#fbbf24" stroke-width="2"/>')
            out.append(f'<line x1="{cx}" y1="{cy}" x2="{cx - 5}" y2="{cy + 5}" stroke="#fbbf24" stroke-width="1.5"/>')
            out.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + 5}" y2="{cy + 5}" stroke="#fbbf24" stroke-width="1.5"/>')
            out.append(f'<line x1="{cx}" y1="{cy + 8}" x2="{cx - 4}" y2="{cy + 14}" stroke="#fbbf24" stroke-width="1.5"/>')
            out.append(f'<line x1="{cx}" y1="{cy + 8}" x2="{cx + 4}" y2="{cy + 14}" stroke="#fbbf24" stroke-width="1.5"/>')
            if speed > 0:
                ex = cx + walk_dx
                ey = cy - 4 + walk_dy
                p1x = ex - walk_dx * 0.25 + walk_dy * 0.15
                p1y = ey - walk_dy * 0.25 - walk_dx * 0.15
                p2x = ex - walk_dx * 0.25 - walk_dy * 0.15
                p2y = ey - walk_dy * 0.25 + walk_dx * 0.15
                out.append(
                    f'<g><line x1="{cx}" y1="{cy - 4}" x2="{ex}" y2="{ey}" '
                    f'stroke="#fbbf24" stroke-width="1.5" opacity="0.6" stroke-dasharray="2 2"/>'
                    f'<polygon points="{ex},{ey} {p1x},{p1y} {p2x},{p2y}" fill="#fbbf24" opacity="0.75"/></g>'
                )
            out.append(
                f'<text x="{cx}" y="{cy + 28}" fill="{TEXT_COLOR}" font-size="8" '
                f'font-weight="bold" text-anchor="middle">{_txt(label)}</text>'
            )
            if speed > 0:
                out.append(
                    f'<text x="{cx}" y="{cy - 16}" fill="#fbbf24" font-size="8" text-anchor="middle">'
                    f'{speed * 3.6:.1f} km/h</text>'
                )
            out.append("</g>")
            return "".join(out)

        if category == "bicycle":
            w = vehicle_w * 0.5
            h = vehicle_h * 0.9
            out.append("<g>")
            out.append(
                f'<rect x="{cx - w/2}" y="{cy - h/2}" width="{w}" height="{h}" rx="3" fill="#10b981"/>'
                f'<circle cx="{cx}" cy="{cy - h/2 + 5}" r="3" fill="#fbbf24"/>'
                f'<text x="{cx}" y="{cy + 2}" fill="{TEXT_COLOR}" font-size="8" text-anchor="middle">{_txt(label)}</text>'
            )
            out.append(heading_arrow(cx, cy - h/2 - 4, heading_deg, HEADING_ARROW_COLOR, 14))
            if speed > 0:
                out.append(
                    f'<text x="{cx + w}" y="{cy}" fill="#10b981" font-size="8">'
                    f'{speed * 3.6:.0f} km/h</text>'
                )
            out.append("</g>")
            return "".join(out)

        if category == "motorcycle":
            w = vehicle_w * 0.6
            h = vehicle_h * 0.9
            out.append("<g>")
            out.append(
                f'<rect x="{cx - w/2}" y="{cy - h/2}" width="{w}" height="{h}" rx="3" '
                f'fill="{color}" stroke="{stroke}" stroke-width="1"/>'
                f'<text x="{cx}" y="{cy + 2}" fill="{TEXT_COLOR}" font-size="8" text-anchor="middle">{_txt(label)}</text>'
            )
            out.append(heading_arrow(cx, cy - h/2 - 4, heading_deg, HEADING_ARROW_COLOR, 14))
            if speed > 0:
                out.append(
                    f'<text x="{cx + w}" y="{cy}" fill="{stroke}" font-size="8">'
                    f'{speed * 3.6:.0f} km/h</text>'
                )
            out.append("</g>")
            return "".join(out)

        if category == "truck":
            w = vehicle_w * 1.1
            h = vehicle_h * 1.6
            fill = color if is_ego else "#9ca3af"
            out.append("<g>")
            out.append(
                f'<rect x="{cx - w/2}" y="{cy - h/2}" width="{w}" height="{h}" rx="3" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
                f'<rect x="{cx - w*0.3}" y="{cy - h*0.35}" width="{w*0.6}" height="{h*0.15}" '
                f'rx="2" fill="{window_color}" opacity="0.5"/>'
                f'<text x="{cx}" y="{cy + 2}" fill="{TEXT_COLOR}" font-size="9" '
                f'font-weight="bold" text-anchor="middle">{_txt(label)}</text>'
            )
            out.append(heading_arrow(cx, cy - h/2 - 4, heading_deg, HEADING_ARROW_COLOR, 18))
            if speed > 0:
                out.append(
                    f'<text x="{cx + w}" y="{cy}" fill="{stroke}" font-size="9">'
                    f'{speed * 3.6:.0f} km/h</text>'
                )
            out.append("</g>")
            return "".join(out)

        if category == "obstacle":
            out.append("<g>")
            out.append(
                f'<polygon points="{cx},{cy - 10} {cx - 8},{cy + 8} {cx + 8},{cy + 8}" '
                f'fill="#f97316" stroke="#c2410c" stroke-width="1"/>'
                f'<rect x="{cx - 6}" y="{cy - 2}" width="12" height="2" fill="#fff"/>'
                f'<text x="{cx}" y="{cy + 20}" fill="{TEXT_COLOR}" font-size="8" text-anchor="middle">{_txt(label)}</text>'
            )
            out.append("</g>")
            return "".join(out)

        # Default: car
        out.append("<g>")
        out.append(
            f'<rect x="{cx - vehicle_w/2}" y="{cy - vehicle_h/2}" '
            f'width="{vehicle_w}" height="{vehicle_h}" rx="4" '
            f'fill="{color}" stroke="{stroke}" stroke-width="1.5"/>'
            f'<rect x="{cx - vehicle_w*0.35/2}" y="{cy - vehicle_h*0.15}" '
            f'width="{vehicle_w*0.35}" height="{vehicle_h*0.2}" rx="2" '
            f'fill="{window_color}" opacity="0.5"/>'
            f'<text x="{cx}" y="{cy + vehicle_h*0.15}" fill="{TEXT_COLOR}" font-size="10" '
            f'font-weight="bold" text-anchor="middle" dominant-baseline="middle">{_txt(label)}</text>'
        )
        if speed > 0:
            out.append(heading_arrow(cx, cy - vehicle_h / 2 - 4, heading_deg, VELOCITY_ARROW_COLOR, speed_arrow_len))
        else:
            out.append(heading_arrow(cx, cy - vehicle_h / 2 - 4, heading_deg, HEADING_ARROW_COLOR, 14))

        if speed > 0:
            pill_x = road_x - 42 if is_ego else road_x + road_width + 4
            text_x = road_x - 23 if is_ego else road_x + road_width + 23
            out.append(
                f'<rect x="{pill_x}" y="{cy - 10}" width="38" height="18" rx="3" fill="{LABEL_BG}"/>'
                f'<text x="{text_x}" y="{cy + 1}" fill="{stroke}" font-size="9" '
                f'font-weight="bold" text-anchor="middle" dominant-baseline="middle">'
                f'{speed * 3.6:.0f} km/h</text>'
            )
        out.append("</g>")
        return "".join(out)

    if ego:
        emit(render_entity_svg(ego, True))
    for e in npcs:
        emit(render_entity_svg(e, False))

    # Travel direction compass
    cx_road = road_x + road_width / 2
    emit(
        f'<g opacity="0.7">'
        f'<circle cx="{cx_road}" cy="{height - 22}" r="10" fill="rgba(0,0,0,0.5)" '
        f'stroke="#6b7280" stroke-width="1"/>'
        f'<polygon points="{cx_road},{height - 30} {cx_road - 5},{height - 18} {cx_road + 5},{height - 18}" '
        f'fill="#9ca3af"/>'
        f'<text x="{cx_road + 14}" y="{height - 19}" fill="#9ca3af" font-size="8">travel</text>'
        f'</g>'
    )

    # Scenario-type banner
    scenario_badge = None
    if template_id:
        scenario_badge = TEMPLATE_LABEL.get(template_id, template_id.upper())
    if scenario_badge:
        emit(
            f'<g><rect x="{width / 2 - 72}" y="4" width="144" height="20" rx="10" '
            f'fill="rgba(59,130,246,0.2)" stroke="#60a5fa" stroke-width="1"/>'
            f'<text x="{width / 2}" y="18" fill="#93c5fd" font-size="10" font-weight="bold" '
            f'text-anchor="middle" dominant-baseline="middle" letter-spacing="1">'
            f'{_txt(scenario_badge)}</text></g>'
        )

    # HUD
    ttc_label = "N/A"
    if ego and npcs:
        gap = abs(_f(npcs[0].get("init_pos_m")) - _f(ego.get("init_pos_m")))
        rel_spd = abs(_f(ego.get("speed_ms")) - _f(npcs[0].get("speed_ms")))
        ttc_label = f"{gap / rel_spd:.1f}s" if rel_spd > 0.01 else "∞"
    ego_spd_label = f"{_f(ego.get('speed_ms')):.0f} m/s" if ego and ego.get("speed_ms") is not None else "—"
    l3_or_road = (
        f"L3: {structure_type}" if structure_type != "none" else f"Road: {road_type}"
    )
    emit(f'<rect x="8" y="30" width="160" height="76" rx="4" fill="{LABEL_BG}"/>')
    emit(f'<text x="14" y="44" fill="#aaa" font-size="9">{_txt(l3_or_road)}</text>')
    emit(
        f'<text x="14" y="58" fill="#60a5fa" font-size="10" font-weight="bold">'
        f'EGO_SPD: {_txt(ego_spd_label)}</text>'
    )
    emit(
        f'<text x="14" y="72" fill="#34d399" font-size="10" font-weight="bold">'
        f'TTC: {_txt(ttc_label)}</text>'
    )
    emit(
        f'<text x="14" y="84" fill="#fbbf24" font-size="9">'
        f'{_txt(lighting)} &#183; {_txt(precipitation)}</text>'
    )
    emit(
        f'<text x="14" y="96" fill="#888" font-size="8">'
        f'{_txt(l1.get("road_file") or "—")}{" · LHT" if lht else ""}</text>'
    )

    # Speed limit sign
    spl = l1.get("speed_limit_kmh")
    if spl is not None:
        emit(
            f'<g><circle cx="{width - 30}" cy="50" r="14" fill="#fff" '
            f'stroke="#dc2626" stroke-width="3"/>'
            f'<text x="{width - 30}" y="54" fill="#111" font-size="11" font-weight="bold" '
            f'text-anchor="middle" dominant-baseline="middle">{int(_f(spl))}</text></g>'
        )

    # Road file badge
    rf_label = (l1.get("road_file") or road_type).replace(".xodr", "")
    emit(f'<rect x="{width - 84}" y="72" width="76" height="18" rx="4" fill="{LABEL_BG}"/>')
    emit(
        f'<text x="{width - 46}" y="82" fill="#ddd" font-size="9" '
        f'text-anchor="middle" dominant-baseline="middle">{_txt(rf_label)}</text>'
    )

    # Legend — categories present (use simple text, emoji rendering is font-dependent in SVG)
    categories_present = []
    seen = set()
    for e in entities:
        c = str(e.get("category") or e.get("type") or "car")
        if c not in seen:
            seen.add(c)
            categories_present.append(c)
    if categories_present:
        emit(
            f'<rect x="{width - 180}" y="{height - 34}" width="172" height="20" rx="3" '
            f'fill="rgba(0,0,0,0.55)"/>'
        )
        for i, c in enumerate(categories_present[:4]):
            emit(
                f'<text x="{width - 170 + i * 42}" y="{height - 20}" '
                f'fill="#e5e7eb" font-size="9">• {_txt(c)}</text>'
            )

    emit("</svg>")
    return "".join(parts)
