"""
Enum parity check — ensures the frontend's canonical enum lists match the
backend's. Parse-level only (does not execute TypeScript).

Run:  python scripts/check_enum_parity.py

Exits 0 if parity holds, 1 otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve repo layout
# ---------------------------------------------------------------------------

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_TYPES = (
    BACKEND_ROOT.parent / "slikworks-frontend" / "types" / "scenarioGeneration.ts"
)

sys.path.insert(0, str(BACKEND_ROOT))
from app.services.enums import (
    ENTITY_ACTIONS,
    ENTITY_CATEGORIES,
    LIGHTING_VALUES,
    PRECIPITATION_VALUES,
    ROAD_TYPES,
    STRUCTURE_TYPES,
    ROAD_SHAPE as BACKEND_ROAD_SHAPE,
)


def _parse_array(content: str, name: str) -> list[str]:
    m = re.search(
        rf"export\s+const\s+{name}(?:\s*:\s*[^=]+)?\s*=\s*\[(.*?)\];",
        content,
        re.DOTALL,
    )
    if not m:
        return []
    body = m.group(1)
    # Lift out bare strings
    return re.findall(r'"([^"]+)"', body)


def main() -> int:
    if not FRONTEND_TYPES.exists():
        print(f"Frontend types not found at {FRONTEND_TYPES}")
        return 1

    content = FRONTEND_TYPES.read_text(encoding="utf-8")

    checks = [
        ("ROAD_TYPE_OPTIONS", ROAD_TYPES),
        ("STRUCTURE_TYPE_OPTIONS", STRUCTURE_TYPES),
        ("LIGHTING_OPTIONS", LIGHTING_VALUES),
        ("PRECIPITATION_OPTIONS", PRECIPITATION_VALUES),
        ("ENTITY_CATEGORY_OPTIONS", ENTITY_CATEGORIES),
    ]

    ok = True
    for ts_name, backend_values in checks:
        ts_values = _parse_array(content, ts_name)
        if set(ts_values) != set(backend_values):
            ok = False
            print(f"[MISMATCH] {ts_name}")
            print(f"  backend: {sorted(backend_values)}")
            print(f"  frontend: {sorted(ts_values)}")
        else:
            print(f"[OK] {ts_name} ({len(ts_values)} values)")

    # ACTION_OPTIONS is an array of {value, label} objects — extract value: "..." occurrences
    action_block = re.search(
        r"export\s+const\s+ACTION_OPTIONS(?:\s*:\s*[^=]+)?\s*=\s*\[(.*?)\];",
        content,
        re.DOTALL,
    )
    if action_block:
        ts_actions = re.findall(r'value:\s*"([^"]+)"', action_block.group(1))
        if set(ts_actions) != set(ENTITY_ACTIONS):
            ok = False
            print("[MISMATCH] ACTION_OPTIONS")
            print(f"  backend: {sorted(ENTITY_ACTIONS)}")
            print(f"  frontend: {sorted(ts_actions)}")
        else:
            print(f"[OK] ACTION_OPTIONS ({len(ts_actions)} values)")
    else:
        ok = False
        print("[MISMATCH] ACTION_OPTIONS not found in frontend")

    # Road file allowlist parity (strings only)
    ts_roadfiles = _parse_array(content, "ROAD_FILE_ALLOWLIST")
    backend_roadfiles = list(BACKEND_ROAD_SHAPE.keys())
    if set(ts_roadfiles) != set(backend_roadfiles):
        ok = False
        print("[MISMATCH] ROAD_FILE_ALLOWLIST")
        print(f"  backend: {sorted(backend_roadfiles)}")
        print(f"  frontend: {sorted(ts_roadfiles)}")
    else:
        print(f"[OK] ROAD_FILE_ALLOWLIST ({len(ts_roadfiles)} files)")

    if not ok:
        print("\nEnum parity broken. Fix the mismatch before shipping.")
        return 1
    print("\nEnum parity OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
