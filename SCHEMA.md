# Scenario Schema — Contract

> **Form fields are the only source of truth. The Phase 3 image is a pure
> deterministic function of those fields. AI pre-fills the form; it never
> bypasses the form. The description is a display-only human label.**

This document is the single definition for every scenario field. If you
change anything here, update all four locations:

| Layer | File |
|---|---|
| Backend enum constants | `app/services/enums.py` |
| Backend model | `app/models/scenario.py` |
| Frontend type constants | `slikworks-frontend/types/scenarioGeneration.ts` |
| Frontend form dropdowns | `slikworks-frontend/components/scenario-generation/SixLayerForm.tsx` |

---

## Canonical enums

These strings are the ONLY accepted values. Anything else is normalized via
`canonicalize_*` in `enums.py` before storage.

| Enum | Values |
|---|---|
| `road_type` | `highway` \| `urban` \| `rural` \| `tunnel` \| `parking` |
| `structure_type` | `none` \| `tunnel` \| `intersection` \| `roundabout` \| `construction_zone` \| `parking_zone` |
| `lighting` | `daylight` \| `dusk` \| `dawn` \| `night` |
| `precipitation` | `dry` \| `light_rain` \| `heavy_rain` \| `snow` \| `fog` |
| `entity.category` | `car` \| `truck` \| `motorcycle` \| `bicycle` \| `pedestrian` \| `obstacle` |

---

## Field reference — every field has a rendering AND an XML consequence

| Field | Type | Form? | Rendered in SVG? | In XML? | Validator |
|---|---|---|---|---|---|
| `L1.road_type` | enum | ✅ dropdown | road color palette | `ParameterDeclaration` | `speed_odd` uses it |
| `L1.road_file` | string | ✅ dropdown (allowlist) | shape hint (straight/curved/junction/tunnel), LHT flag | `<RoadNetwork logics.filepath>` | `road_file_exists` |
| `L1.lane_count` | int ≥ 1 | ✅ 1..6 | road width + dashes + ego/NPC lane positions | `ParameterDeclaration` | `lane_valid` |
| `L1.speed_limit_kmh` | number | ✅ | speed-limit sign sprite top-right | `ParameterDeclaration` | — |
| `L1.tunnel_length_m` | number | ✅ (tunnels only) | scales tunnel-wall length, tunnel-light count | `ParameterDeclaration` | — |
| `L3.structure_type` | enum | ✅ dropdown | HUD label + tunnel trigger | `ParameterDeclaration` | — |
| `L3.entry_position_m` | number | ✅ (tunnels only) | tunnel mouth Y position | `ParameterDeclaration` | — |
| `L4.ego_speed_ms` | number ≥ 0 | ✅ | speed label (km/h) next to ego | `AbsoluteSpeedAction` | `speed_odd`, `ttc_minimum` |
| `L4.ego_init_pos_m` | number | ✅ | ego Y position | `TeleportAction.x` | `spawn_no_collision` |
| `L4.npc_count` | int | ✅ | number of NPC sprites | entities array | `entity_count` |
| `L4.npc1_speed_ms` | number | ✅ | speed label | `AbsoluteSpeedAction` | `ttc_minimum` |
| `L4.npc1_init_pos_m` | number | ✅ | NPC Y position | `TeleportAction.x` | `spawn_no_collision` |
| `L4.npc1_category` | enum | ✅ dropdown | sprite (car/truck/ped/bike/motor/obstacle) | `Vehicle` \| `Pedestrian` \| `MiscObject` | `category_speed_consistency` |
| `L4.npc1_lane_offset` | int (-n..+n) | ✅ dropdown | NPC X position relative to ego lane | `TeleportAction.y` | `lane_valid` |
| `L4.npc1_heading_deg` | number | optional | sprite rotation (future) | `TeleportAction.h` | — |
| `L5.lighting` | enum | ✅ dropdown | sky palette + sun/moon disc + sun elevation | `ParameterDeclaration` + `Sun.elevation` | — |
| `L5.sun_intensity` | 0..1 | ✅ slider | sky brightness multiplier | `Sun.intensity` | `weather_range` |
| `L5.precipitation` | enum | ✅ dropdown | rain/snow particles, fog overlay, visibility | `Precipitation` + `Fog.visual_range` | `weather_range` |
| `scenario_duration_s` | number | hidden (default 30) | — | `SimulationTimeCondition` stop trigger | — |

Every row either has a `Rendered in SVG?` entry or an `In XML?` entry. No
silent fields.

---

## Rendering rules (contract)

1. **Ego always occupies the middle lane** (`floor(lane_count / 2)`).
2. **NPCs land at `ego_lane + lane_offset`**, clamped to `[0, lane_count-1]`.
   Out-of-bounds values trigger a `lane_valid` warning.
3. **Lateral placement in XML uses `WorldPosition.y = lane_offset *
   3.5m`**. This is consistent with the SVG.
4. **`sun_intensity` modulates sky brightness** (0..1 linear). At 0 the
   sky is black regardless of `lighting`.
5. **Rain density**: `light_rain` = 30 particles, `heavy_rain` = 80
   particles. Snow = 60 particles. Fog = 22% white overlay.
6. **Tunnel light count = `clamp(round(tunnel_length_m / 50), 2, 8)`**.
7. **Particle placement is deterministic** (seeded by index, not
   `Math.random()`), so the same scenario renders the same image every
   time.

---

## AI role (contract)

1. **Claude only writes form field values.** The renderer and XML never
   read Claude output directly.
2. **Claude output is canonicalized** via `canonicalize_field_value()` in
   `claude_mapper.py` before being written to the scenario layers.
3. **Claude never overwrites a known (user-supplied or Excel-supplied)
   value.** Known fields are `known` in the prompt; only `missing` fields
   can be filled.
4. **AI-filled fields are tagged** in `ai_inferred_fields` on the
   scenario doc. The UI should show an `AI` badge next to these.
5. **Batched calls**: gap inference runs 10 scenarios per Claude request
   to stay under rate limits.

---

## Road catalog

The `.xodr` files esmini ships with are mapped to a shape hint + LHT flag
in `enums.py::ROAD_SHAPE`. This is the only place we encode road
appearance — the SVG reads it to pick straight/curved/junction/tunnel
geometry. Files named `*-lht.xodr` are treated as left-hand-traffic.
