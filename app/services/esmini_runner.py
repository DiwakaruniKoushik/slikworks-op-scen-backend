"""Headless esmini render subprocess wrapper."""

import logging
import os
import shutil
import subprocess
import tempfile
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def render_scenario(
    xosc_path: str,
    scenario_id: str,
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Run esmini headlessly to capture a PNG at t=0.

    Requires:
    - Xvfb running on DISPLAY=:99 (handled by container entrypoint)
    - esmini binary at ESMINI_PATH/bin/esmini
    - .xodr files at ESMINI_PATH/resources/xodr/

    Returns path to captured PNG, or None on failure.
    """
    esmini_bin = os.path.join(settings.ESMINI_PATH, "bin", "esmini")
    if not os.path.isfile(esmini_bin):
        logger.error(f"esmini binary not found at {esmini_bin}")
        return None

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix=f"esmini_{scenario_id}_")

    work_dir = output_dir

    xosc_copy = os.path.join(work_dir, f"{scenario_id}.xosc")
    if xosc_path != xosc_copy:
        shutil.copy2(xosc_path, xosc_copy)

    cmd = [
        esmini_bin,
        "--headless",
        "--window", "60", "60", "800", "400",
        "--osc", xosc_copy,
        "--capture_screen",
        "--quit_at_end",
    ]

    env = os.environ.copy()
    env.setdefault("DISPLAY", ":99")
    resources_path = os.path.join(settings.ESMINI_PATH, "resources")
    env["ESMINI_RESOURCE_PATH"] = resources_path

    try:
        result = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=settings.ESMINI_TIMEOUT_SECONDS,
        )

        if result.returncode != 0:
            logger.error(f"esmini failed for {scenario_id}: {result.stderr}")
            return None

        logger.info(f"esmini completed for {scenario_id}")

        # esmini writes screen_shot_NNNNN.tga or .png in the working dir
        for fname in sorted(os.listdir(work_dir)):
            if fname.startswith("screen_shot") and (
                fname.endswith(".png") or fname.endswith(".tga")
            ):
                src = os.path.join(work_dir, fname)
                dest = os.path.join(work_dir, f"{scenario_id}_t0.png")
                if fname.endswith(".tga"):
                    _convert_tga_to_png(src, dest)
                else:
                    shutil.move(src, dest)
                logger.info(f"Captured render: {dest}")
                return dest

        logger.warning(f"No screenshot file found for {scenario_id}")
        return None

    except subprocess.TimeoutExpired:
        logger.error(f"esmini timed out for {scenario_id} after {settings.ESMINI_TIMEOUT_SECONDS}s")
        return None
    except Exception as e:
        logger.error(f"esmini render error for {scenario_id}: {e}")
        return None


def _convert_tga_to_png(tga_path: str, png_path: str) -> None:
    """Convert TGA screenshot to PNG using Pillow if available, else just rename."""
    try:
        from PIL import Image
        img = Image.open(tga_path)
        img.save(png_path, "PNG")
        os.remove(tga_path)
    except ImportError:
        shutil.move(tga_path, png_path)
