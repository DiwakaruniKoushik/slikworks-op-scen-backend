"""
SLIKWORKS Stage 1 — RunPod Serverless Handler
 
This file is the entry point for the RunPod serverless worker.
- Model loads ONCE when the container starts (module-level).
- Each request: download video from R2 → run pipeline → upload frames → return scenarios.
 
Environment variables (set on RunPod endpoint):
    R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
    R2_BUCKET_NAME, HF_HOME
"""

import os
import sys
import shutil
import json
import time

# ── Environment setup (must happen before importing model/pipeline) ──
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
os.environ.setdefault("HF_HOME", "/runpod-volume/huggingface")

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import runpod

from pipeline import process_video
from r2_client import download_video, upload_frames

# ──────────────────────────────────────────────
# MODEL LOADING — runs once per container
# ──────────────────────────────────────────────

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

print(f"[INIT] Loading model: {MODEL_ID}")
print(f"[INIT] HF_HOME: {os.environ.get('HF_HOME', 'default')}")
print(f"[INIT] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[INIT] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INIT] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
t0 = time.time()

model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()

load_time = time.time() - t0
print(f"[INIT] Model loaded in {load_time:.1f}s")
print(f"[INIT] VRAM used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")


# ──────────────────────────────────────────────
# REQUEST HANDLER — runs per job
# ──────────────────────────────────────────────

def handler(event):
    """
    RunPod handler function.
 
    Expected input:
        {
            "video_key": "uploads/abc123.mp4",   # R2 object key
            "job_id": "job-abc123"                # unique job identifier
        }
 
    Returns:
        {
            "job_id": "job-abc123",
            "status": "completed",
            "duration_s": 220.5,
            "total_scenarios": 15,
            "processing_time_s": 180.3,
            "scenarios": [...]
        }
    """
    input_data = event["input"]
    video_key = input_data["video_key"]
    job_id = input_data["job_id"]
    
    print(f"\n[JOB {job_id}] Starting — video_key={video_key}")
    job_start = time.time()
    
    # Create isolated work directory for this job
    work_dir = f"/tmp/slikworks-{job_id}"
    os.makedirs(work_dir, exist_ok=True)
    
    try:
        #---- 1. Download video from R2 ----
        local_video = os.path.join(work_dir, "input.mp4")
        download_video(video_key, local_video)
        
        #---- 2. Run pipeline ---- 
        print(f"[JOB {job_id}] Starting pipeline...")
        result = process_video(local_video, work_dir, model, processor)
        
        #---- 3. Upload evidence frames to R2 ----
        frame_keys = upload_frames(result["frames_dir"], job_id)
        
        # ── 4. Replace local frame filenames with R2 keys in scenario output ──
        for scenario in result["scenarios"]:
            r2_frames = []
            for fname in scenario.get("evidence_frames", []):
                if fname in frame_keys:
                    r2_frames.append(frame_keys[fname])
                else:
                    r2_frames.append(fname)  # keep original if upload missed
            scenario["evidence_frames"] = r2_frames
            
        #---- 5. Build response ----
        job_time = time.time() - job_start
        response = {
            "job_id": job_id,
            "status": "completed",
            "duration_s": result["duration_s"],
            "total_scenarios": len(result["scenarios"]),
            "processing_time_s": result["total_time_s"],
            "total_job_time_s": round(job_time, 2),
            "scenarios": result["scenarios"],
            "chunk_records": result["chunk_records"],
        }
 
        print(f"[JOB {job_id}] ✓ Completed — {len(result['scenarios'])} scenarios in {job_time:.1f}s")

        return response
    
    except Exception as e:
        job_time = time.time() - job_start
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"[JOB {job_id}] ✗ Failed after {job_time:.1f}s — {error_msg}")
        return {
            "job_id": job_id,
            "status": "failed",
            "error": error_msg,
            "processing_time_s": round(job_time, 2),
        }
        
    finally:
        #---- Cleanup: delete all temp files ----
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass
        

# --------------------------
# ENTRY POINT
# --------------------------

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})