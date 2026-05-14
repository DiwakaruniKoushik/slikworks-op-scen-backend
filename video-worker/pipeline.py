"""
SLIKWORKS Stage 1 — Video → PEGASUS Scenario Extraction Pipeline

Refactored from Koushik's Colab notebook (Cell 03).
Pure function: takes a video path + model/processor, returns scenarios dict.
No external I/O (no R2, no RunPod). Easy to test in Colab or locally.
"""

import os
import subprocess
import json
import json5
import re
import math
import time
import torch
from qwen_vl_utils import process_vision_info


# ──────────────────────────────────────────────
# CONFIG — same values as notebook
# ──────────────────────────────────────────────
PROC_FPS       = 10
CHUNK_SECONDS  = 10.0
CHUNK_OVERLAP  = 2.0
NFRAMES        = 48       # 48 frames from 10s = 4.8fps
MAX_NEW_TOKENS = 4096


# ──────────────────────────────────────────────
# PEGASUS PROMPT (v4 — split visibility rules)
# ──────────────────────────────────────────────
PEGASUS_PROMPT = """You are analysing a SHORT segment of a dashcam video recorded from inside the ego vehicle.
This segment is {chunk_dur:.1f} seconds long, sampled into {nframes} frames.

TASK: Identify ALL distinct driving scenarios visible in THIS segment. Do NOT assign start/end timestamps — the time window is the full segment.

=== VISIBILITY RULES (CRITICAL) ===
Different object types have different relevance distances in dashcam video:

VEHICLES / NPCs — STRICT near-to-mid zone (bottom 2/3 of frame):
  Only count and report vehicles where you can clearly identify the vehicle TYPE (car vs truck vs van vs motorcycle).
  If a vehicle is a small shape near the horizon and you cannot tell what type it is, EXCLUDE it from npc_count and npc_vehicles.

SIGNS / SIGNALS — report if READABLE at any distance:
  If you can READ the text on a sign (e.g. "Speed limit 60", "SERPONG 1") or clearly IDENTIFY the symbol (yield triangle, no U-turn circle, height restriction), report it — even if it appears in the upper portion of the frame.
  Do NOT report signs you cannot read or identify (e.g. "distant green sign" or "blurry text" is not reportable).

LANE COUNT — STRICT near zone (bottom 1/3 of frame):
  Count lanes by looking at the road surface directly in front of the ego vehicle.
  Count the number of lane boundaries (markings or road edges) visible at this point.
  Do NOT count lanes visible only in perspective toward the horizon.

ROAD MARKINGS — near zone only (bottom 1/3 of frame):
  Report only markings clearly visible on the road surface close to the ego vehicle.
  You must be able to describe the marking type (dashed, solid) and color (white, yellow).

=== SCENARIO FORMAT ===

NAME (3-7 words): [Ego action] + [context/trigger]
Examples: "Lane following behind truck on highway", "Ego approaching toll plaza in traffic"

DESCRIPTION (50-100 words, ISO 26262 structured style):
Present tense, declarative statements. Order:
1. Ego vehicle state and action (lane, maneuver, behaviour)
2. Road geometry and infrastructure (road type, lanes, curvature, structures)
3. Nearby road users (identifiable vehicles only — type, position, behaviour)
4. Environmental conditions (lighting, weather, visibility)
5. Readable signage, identifiable signals, or near-zone markings

NO narrative or cinematic language. NO "the camera captures", "golden hues", "casting shadows".

=== COUNTING AND ACCURACY RULES ===
- lane_count: Count ONLY from road surface in bottom 1/3 of frame. Count lane boundaries you can see, not lanes inferred from distant perspective.
- npc_count: Count ONLY vehicles where you can identify the type. Unidentifiable distant shapes are NOT NPCs.
- signs: Report if you can read the text or identify the symbol. Yield sign, speed limit sign, directional sign — all reportable if identifiable. "Green sign in distance" is NOT reportable.
- markings: Bottom 1/3 of frame only. Must describe type (dashed/solid) and color (white/yellow).
- road_type: Must be one of "highway", "urban", "rural", "tunnel", "parking". Use "highway" for elevated roads and bridges with highway characteristics.

=== PEGASUS LAYERS ===

L1 — Road & Infrastructure:
  - road_type: "highway" | "urban" | "rural" | "tunnel" | "parking"
  - lane_count: integer 1-6 (NEAR zone only)
  - speed_limit_kmh: integer OR null (ONLY if sign text is readable)

L2 — Roadside Infrastructure:
  - signs: list of signs with readable text or identifiable symbols (any distance if legible)
  - markings: list of road markings visible in near zone only (bottom 1/3, must specify type and color)
  - roadside_features: list of nearby roadside features (guardrail, barrier, lights, etc.)

L3 — Temporary Modifications:
  - structure_type: "intersection" | "roundabout" | "construction_zone" | "parking_zone" | "toll_plaza" | "none"
  - entry_position_m: null (not measurable from dashcam — always null)

L4 — Dynamic Objects:
  - ego_speed_ms: null (always)
  - ego_start_position_m: 0
  - npc_count: integer (only vehicles where type is identifiable)
  - npc_vehicles: list of identifiable vehicles only:
      - type: "car" | "truck" | "motorcycle" | "bus" | "pedestrian" | "cyclist" | "van"
      - position: relative to ego (e.g. "ahead in same lane", "adjacent left lane")
      - behaviour: observable action (e.g. "traveling at similar speed", "braking", "merging right")

L5 — Environment:
  - lighting: "daylight" | "dusk" | "dawn" | "night"
  - precipitation: "light_rain" | "heavy_rain" | "snow" | "fog" | "dry"
  - sun_intensity: float 0.0-1.0

L6 — Digital Information:
  - status: "not_available"

=== RULES ===
- ONLY report what is clearly visible. Do NOT guess or hallucinate.
- speed_limit_kmh: null unless sign text is legible.
- ego_speed_ms: ALWAYS null.
- entry_position_m: ALWAYS null (cannot measure distance from dashcam).
- Vehicles at similar speed to ego are NOT stationary — say "traveling at similar speed".
- Each scenario = one distinct driving situation in this segment.

Output ONLY valid JSON, no prose, no markdown:
{{
  "scenarios": [
    {{
      "id": 1,
      "name": "<structured name>",
      "description": "<ISO 26262 description 50-100 words>",
      "L1": {{"road_type": "<>", "lane_count": "<int>", "speed_limit_kmh": "<int or null>"}},
      "L2": {{"signs": [], "markings": [], "roadside_features": []}},
      "L3": {{"structure_type": "<>", "entry_position_m": null}},
      "L4": {{"ego_speed_ms": null, "ego_start_position_m": 0, "npc_count": "<int>", "npc_vehicles": [{{"type":"<>","position":"<>","behaviour":"<>"}}]}},
      "L5": {{"lighting": "<>", "precipitation": "<>", "sun_intensity": "<float>"}},
      "L6": {{"status": "not_available"}}
    }}
  ]
}}"""


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def fmt_ts(t):
    """Convert seconds to HH:MM:SS.s timestamp string."""
    if t is None:
        return None
    if isinstance(t, str):
        return t
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:04.1f}"


def robust_parse_scenarios(raw_text):
    """Parse JSON scenarios from model output, handling truncation and markdown fences."""
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", txt, re.S)
    if m:
        txt = m.group(1).strip()

    # Try direct parse first
    for parser in (json.loads, json5.loads):
        try:
            return parser(txt)
        except Exception:
            pass

    # Fallback: walk and extract complete scenario objects
    scenarios = []
    i = txt.find("[")
    if i < 0:
        return {"scenarios": []}
    depth = 0
    start = None
    for j in range(i + 1, len(txt)):
        c = txt[j]
        if c == "{":
            if depth == 0:
                start = j
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and start is not None:
                obj_txt = txt[start:j + 1]
                for parser in (json.loads, json5.loads):
                    try:
                        scenarios.append(parser(obj_txt))
                        break
                    except Exception:
                        pass
                start = None
    return {"scenarios": scenarios}


def dedup_scenarios(scenarios, similarity_threshold=0.85):
    """Remove consecutive scenarios with >threshold word overlap (Jaccard)."""
    if len(scenarios) < 2:
        return scenarios
    kept = [scenarios[0]]
    for s in scenarios[1:]:
        prev_words = set(kept[-1]["description"].lower().split())
        curr_words = set(s["description"].lower().split())
        if not prev_words or not curr_words:
            kept.append(s)
            continue
        overlap = len(prev_words & curr_words) / max(len(prev_words | curr_words), 1)
        if overlap < similarity_threshold:
            kept.append(s)
    removed = len(scenarios) - len(kept)
    if removed > 0:
        print(f"   ⚠ dedup removed {removed} near-identical scenarios")
    return kept


def _check_duration(path):
    """Probe video duration using ffprobe."""
    p = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
        capture_output=True, text=True,
    )
    return float(json.loads(p.stdout)["format"]["duration"])


# ──────────────────────────────────────────────
# VIDEO PREPROCESSING
# ──────────────────────────────────────────────

def preprocess_video(original_path, work_dir):
    """
    Pre-downsample video to 720p CFR at PROC_FPS.
    Multi-strategy VFR fix for dashcam files.
    Returns (processed_video_path, original_duration).
    """
    proc_video = os.path.join(work_dir, "proc_720p.mp4")

    # Probe original duration — ground truth
    probe_orig = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", original_path],
        capture_output=True, text=True,
    )
    orig_meta = json.loads(probe_orig.stdout)
    orig_duration = float(orig_meta["format"]["duration"])
    print(f"Original video: {original_path}  duration={orig_duration:.1f}s ({orig_duration / 60:.1f} min)")

    # Common output flags shared by all strategies
    out_flags = [
        "-vsync", "cfr",
        "-vf", f"scale=-2:720,fps={PROC_FPS}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-an",
    ]

    strategies = [
        ("basic -vsync cfr", [
            "ffmpeg", "-y",
            "-i", original_path,
            "-t", f"{orig_duration:.2f}",
            *out_flags, proc_video
        ]),
        ("err_detect ignore_err", [
            "ffmpeg", "-y",
            "-err_detect", "ignore_err",
            "-i", original_path,
            "-t", f"{orig_duration:.2f}",
            *out_flags, proc_video
        ]),
        ("fflags +genpts", [
            "ffmpeg", "-y",
            "-fflags", "+genpts",
            "-i", original_path,
            "-t", f"{orig_duration:.2f}",
            *out_flags, proc_video
        ]),
    ]

    success = False
    for name, cmd in strategies:
        if os.path.exists(proc_video):
            os.remove(proc_video)
        print(f"  Trying: {name} ...")
        ff = subprocess.run(cmd, capture_output=True, text=True)
        if ff.returncode != 0:
            print(f"    ✗ ffmpeg failed")
            continue
        dur = _check_duration(proc_video)
        if dur >= orig_duration - 2.0:
            print(f"    ✓ {dur:.1f}s — matches original")
            success = True
            break
        else:
            print(f"    ✗ truncated to {dur:.1f}s")

    # Strategy 4 (fallback): two-pass remux then re-encode
    if not success:
        print("  Trying: two-pass remux ...")
        if os.path.exists(proc_video):
            os.remove(proc_video)
        remuxed = os.path.join(work_dir, "remuxed_tmp.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-fflags", "+genpts+discardcorrupt", "-err_detect", "ignore_err",
             "-i", original_path, "-c", "copy", "-an", remuxed],
            capture_output=True, text=True,
        )
        cmd_remux = ["ffmpeg", "-y", "-i", remuxed, "-t", f"{orig_duration:.2f}",
                     *out_flags, proc_video]
        subprocess.run(cmd_remux, capture_output=True, text=True)
        try:
            os.remove(remuxed)
        except Exception:
            pass
        if os.path.exists(proc_video):
            dur = _check_duration(proc_video)
            if dur >= orig_duration - 2.0:
                print(f"    ✓ {dur:.1f}s — matches original")
                success = True
            else:
                print(f"    ✗ truncated to {dur:.1f}s")

    if not success:
        dur = _check_duration(proc_video) if os.path.exists(proc_video) else 0
        print(f"  ⚠ All strategies truncated. Best result: {dur:.1f}s / {orig_duration:.1f}s")
        print(f"  Proceeding with available video — last {orig_duration - dur:.1f}s will have no scenarios")

    print("Pre-processing done.")
    return proc_video, orig_duration


# ──────────────────────────────────────────────
# CHUNK EXTRACTION
# ──────────────────────────────────────────────

def extract_chunk(video_path, chunk_start, chunk_dur, chunk_path):
    """Extract a chunk using output seeking (-ss after -i) for reliable decord reading."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-ss", f"{chunk_start:.2f}",
        "-t", f"{chunk_dur:.2f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-an",
        chunk_path
    ]
    ff = subprocess.run(cmd, capture_output=True, text=True)
    if ff.returncode != 0:
        raise RuntimeError(f"ffmpeg chunk error: {ff.stderr[-500:]}")


# ──────────────────────────────────────────────
# PER-CHUNK INFERENCE
# ──────────────────────────────────────────────

def run_chunk(chunk_path, chunk_start, chunk_end, nframes, model, processor):
    """Run Qwen3-VL inference on a single video chunk. Returns (parsed_dict, raw_string)."""
    chunk_dur = chunk_end - chunk_start
    prompt_text = PEGASUS_PROMPT.format(chunk_dur=chunk_dur, nframes=nframes)

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": chunk_path, "nframes": nframes,
             "min_pixels": 256 * 28 * 28, "max_pixels": 768 * 28 * 28},
            {"type": "text", "text": prompt_text}
        ]
    }]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)

    if "fps" in video_kwargs:
        fv = video_kwargs["fps"]
        if isinstance(fv, list):
            fv = float(fv[0]) if len(fv) > 0 else 1.0
        video_kwargs["fps"] = float(fv)

    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt", **video_kwargs
    ).to(model.device)

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.1,
        )

    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return robust_parse_scenarios(raw), raw


# ──────────────────────────────────────────────
# FRAME SNAPSHOT EXTRACTION
# ──────────────────────────────────────────────

def extract_frame_snapshots(video_path, chunk_records, frames_dir):
    """
    Extract 5 evenly-spaced frame snapshots per chunk for engineer verification.
    Returns dict mapping chunk_id -> list of frame filenames.
    """
    os.makedirs(frames_dir, exist_ok=True)
    extracted = 0
    chunk_frames_map = {}

    for cr in chunk_records:
        ci = cr["chunk"]
        cs, ce = cr["start"], cr["end"]
        chunk_dur = ce - cs

        frame_times = [cs + i * chunk_dur / 4 for i in range(5)]
        chunk_fnames = []
        for fi, ft in enumerate(frame_times):
            fname = f"chunk_{ci:02d}_frame{fi}_{ft:.1f}s.jpg"
            fpath = os.path.join(frames_dir, fname)
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{ft:.3f}",
                "-i", video_path,
                "-frames:v", "1",
                "-q:v", "2",
                fpath
            ]
            ff = subprocess.run(cmd, capture_output=True, text=True)
            if ff.returncode == 0:
                extracted += 1
                chunk_fnames.append(fname)
        chunk_frames_map[ci] = chunk_fnames

    print(f"   ✓ extracted {extracted} frames across {len(chunk_records)} chunks")
    return chunk_frames_map


# ──────────────────────────────────────────────
# MAIN PIPELINE ENTRY POINT
# ──────────────────────────────────────────────

def process_video(video_path, work_dir, model, processor):
    """
    Full Stage 1 pipeline: video → PEGASUS scenarios.

    Args:
        video_path: Path to the input video (.mp4)
        work_dir:   Directory for temp files (chunks, processed video, frames)
        model:      Loaded Qwen3VLForConditionalGeneration
        processor:  Loaded AutoProcessor

    Returns:
        dict with keys:
            - scenarios:     list of scenario dicts (PEGASUS format)
            - frames_dir:    path to directory containing evidence frame JPGs
            - chunk_records: list of per-chunk timing/diagnostic info
            - duration_s:    video duration in seconds
            - total_time_s:  total pipeline wall-clock time
    """
    pipeline_start = time.time()
    os.makedirs(work_dir, exist_ok=True)
    frames_dir = os.path.join(work_dir, "frames")

    # ── 1. Pre-process video ──
    proc_video, orig_duration = preprocess_video(video_path, work_dir)

    # ── 2. Probe processed video duration ──
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", proc_video],
        capture_output=True, text=True,
    )
    meta = json.loads(probe.stdout)
    duration_s = float(meta["format"]["duration"])

    print(f"Processed video: {proc_video}  duration={duration_s:.1f}s ({fmt_ts(duration_s)})")
    if abs(duration_s - orig_duration) > 2.0:
        print(f"⚠ WARNING: processed ({duration_s:.1f}s) doesn't match original ({orig_duration:.1f}s)")
        print(f"  Using original duration for chunk calculations")
        duration_s = orig_duration
    else:
        print(f"✓ Duration matches original ({orig_duration:.1f}s)")

    # ── 3. Calculate chunks ──
    n_chunks = max(1, math.ceil((duration_s - CHUNK_OVERLAP) / (CHUNK_SECONDS - CHUNK_OVERLAP)))
    print(f"Will process {n_chunks} chunks of ~{CHUNK_SECONDS:.0f}s (overlap {CHUNK_OVERLAP:.0f}s)")

    # ── 4. Process each chunk ──
    all_scenarios = []
    chunk_records = []
    step = CHUNK_SECONDS - CHUNK_OVERLAP

    for ci in range(n_chunks):
        cs = ci * step
        ce = min(duration_s, cs + CHUNK_SECONDS)
        if ce - cs < 1.0:
            break

        chunk_dur = ce - cs
        chunk_available_frames = int(chunk_dur * PROC_FPS)
        chunk_nframes = min(NFRAMES, max(2, chunk_available_frames))
        chunk_path = os.path.join(work_dir, f"chunk_{ci:03d}.mp4")

        # Extract chunk
        try:
            extract_chunk(proc_video, cs, chunk_dur, chunk_path)
        except RuntimeError as e:
            print(f"   ⚠ chunk {ci + 1} extraction failed: {e} — skipping")
            continue

        print(f"\n--- Chunk {ci + 1}/{n_chunks}  {fmt_ts(cs)} -> {fmt_ts(ce)}  "
              f"({chunk_dur:.1f}s, {chunk_nframes} frames) ---")

        # Inference with retry
        t0 = time.time()
        try:
            parsed, raw = run_chunk(chunk_path, cs, ce, chunk_nframes, model, processor)
        except Exception as e:
            print(f"   ⚠ chunk {ci + 1} failed: {e}")
            print(f"   retrying once...")
            try:
                extract_chunk(proc_video, cs, chunk_dur, chunk_path)
                parsed, raw = run_chunk(chunk_path, cs, ce, chunk_nframes, model, processor)
            except Exception as e2:
                print(f"   ⚠ chunk {ci + 1} failed again: {e2} — skipping")
                try:
                    os.remove(chunk_path)
                except Exception:
                    pass
                continue
        dt = time.time() - t0
        chunk_scn = parsed.get("scenarios", []) or []

        # Diagnostics
        approx_tokens = len(raw.split())
        print(f"   raw output ~{approx_tokens} words ({len(raw)} chars)")

        if len(chunk_scn) == 0:
            print(f"   DEBUG raw: {repr(raw[:300])}")

        # Attach chunk-level timestamps to each scenario
        for s in chunk_scn:
            all_scenarios.append({
                "id": len(all_scenarios) + 1,
                "name": s.get("name", ""),
                "description": s.get("description", ""),
                "start_time_sec": round(cs, 2),
                "end_time_sec": round(ce, 2),
                "start_timestamp": fmt_ts(cs),
                "end_timestamp": fmt_ts(ce),
                "duration_sec": round(ce - cs, 2),
                "chunk": ci,
                "L1": s.get("L1", {}),
                "L2": s.get("L2", {}),
                "L3": s.get("L3", {}),
                "L4": s.get("L4", {}),
                "L5": s.get("L5", {}),
                "L6": s.get("L6", {"status": "not_available"}),
            })

        chunk_records.append({
            "chunk": ci, "start": cs, "end": ce,
            "n_scenarios": len(chunk_scn), "nframes": chunk_nframes, "seconds": dt,
        })
        print(f"   parsed {len(chunk_scn)} scenarios in {dt:.1f}s")

        if len(chunk_scn) > 6:
            print(f"   ⚠ anomalous chunk: {len(chunk_scn)} scenarios (expected ≤5 for {CHUNK_SECONDS:.0f}s chunk)")

        # Clean up chunk file
        try:
            os.remove(chunk_path)
        except Exception:
            pass

    # ── 5. Dedup, sort, post-process ──
    all_scenarios = dedup_scenarios(all_scenarios)
    all_scenarios.sort(key=lambda s: (s["start_time_sec"], s["end_time_sec"]))
    for i, s in enumerate(all_scenarios, 1):
        s["id"] = i

    # NPC count validation
    npc_fixes = 0
    for s in all_scenarios:
        L4 = s.get("L4", {})
        vehicles = L4.get("npc_vehicles", [])
        reported = L4.get("npc_count", 0)
        if reported != len(vehicles):
            L4["npc_count"] = len(vehicles)
            s.setdefault("corrections", []).append(f"npc_count {reported}→{len(vehicles)}")
            npc_fixes += 1
    if npc_fixes:
        print(f"   ⚠ npc validation: fixed {npc_fixes} mismatched npc_count values")

    # ── 6. Extract frame snapshots ──
    chunk_frames_map = extract_frame_snapshots(proc_video, chunk_records, frames_dir)

    for s in all_scenarios:
        s["evidence_frames"] = chunk_frames_map.get(s["chunk"], [])

    # ── 7. Summary ──
    total_time = time.time() - pipeline_start
    print(f"\n=== TOTAL: {len(all_scenarios)} scenarios across {len(chunk_records)} chunks ===")
    print(f"=== Total pipeline time: {total_time:.1f}s ===\n")
    for s in all_scenarios:
        n_frames = len(s.get("evidence_frames", []))
        corrections = s.get("corrections", [])
        corr_str = f"  ⚠ [{', '.join(corrections)}]" if corrections else ""
        print(f"[scn_{s['id']:02d}] {s['start_timestamp']} -> {s['end_timestamp']} "
              f"({s['duration_sec']}s) {s['name']}  [{n_frames} frames]{corr_str}")

    # Clean up processed video
    try:
        os.remove(proc_video)
    except Exception:
        pass

    return {
        "scenarios": all_scenarios,
        "frames_dir": frames_dir,
        "chunk_records": chunk_records,
        "duration_s": duration_s,
        "total_time_s": round(total_time, 2),
    }