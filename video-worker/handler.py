"""
SLIKWORKS Stage 1 — RunPod Serverless Handler (v2)
Loads: Qwen3-VL + RT-DETR + OWLv2
"""
import os, shutil, json, time

os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
os.environ.setdefault("HF_HOME", "/runpod-volume/huggingface")

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import runpod
from pipeline import process_video
from r2_client import download_video, upload_chunks, upload_directory

# ── MODEL LOADING ──
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
print(f"[INIT] Loading Qwen3-VL")
t0 = time.time()
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()
print(f"[INIT] Qwen3-VL loaded ({time.time()-t0:.0f}s)")

SIGN_DIR = os.environ.get("SIGN_MODEL_DIR", "/models/sign_detector")
sign_model = sign_proc = None
try:
    from transformers import RTDetrV2ForObjectDetection, RTDetrImageProcessor
    if os.path.exists(SIGN_DIR):
        sign_model = RTDetrV2ForObjectDetection.from_pretrained(SIGN_DIR).cuda().eval()
        sign_proc = RTDetrImageProcessor.from_pretrained(SIGN_DIR)
        print(f"[INIT] RT-DETR loaded")
except Exception as e:
    print(f"[INIT] RT-DETR failed: {e}")

owlv2 = None
try:
    from transformers import pipeline as hf_pipeline
    owlv2 = hf_pipeline("zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble", device=0)
    print(f"[INIT] OWLv2 loaded")
except Exception as e:
    print(f"[INIT] OWLv2 failed: {e}")

print(f"[INIT] Ready: VLM=Y RTDETR={'Y' if sign_model else 'N'} OWL={'Y' if owlv2 else 'N'}")
detectors = {"sign_model": sign_model, "sign_processor": sign_proc, "owlv2": owlv2}

def handler(event):
    inp = event["input"]
    video_key, job_id = inp["video_key"], inp["job_id"]
    print(f"\n[JOB {job_id}] Start — {video_key}")
    t0 = time.time()
    wd = f"/tmp/slikworks-{job_id}"
    os.makedirs(wd, exist_ok=True)
    try:
        local_vid = os.path.join(wd, "input.mp4")
        download_video(video_key, local_vid)
        result = process_video(local_vid, wd, model, processor, detectors)
        ck = upload_chunks(result["chunks_dir"], result["chunk_records"], job_id)
        fk = upload_directory(result.get("frames_dir",""), f"jobs/{job_id}/frames", "image/jpeg") if result.get("frames_dir") else {}
        sk = upload_directory(result.get("signs_dir",""), f"jobs/{job_id}/signs", "image/jpeg") if result.get("signs_dir") else {}
        for s in result["scenarios"]:
            s["evidence_chunk_key"] = ck.get(s.get("chunk"))
            s["evidence_frame_keys"] = [fk[f] for f in s.get("evidence_frames",[]) if f in fk]
            for sg in s.get("L2",{}).get("signs",[]):
                if isinstance(sg,dict) and sg.get("snapshot_file"): sg["snapshot_key"]=sk.get(sg["snapshot_file"])
        dt = time.time()-t0
        print(f"[JOB {job_id}] Done: {len(result['scenarios'])}scn {len(fk)}frames {len(sk)}signs ({dt:.0f}s)")
        return {"job_id":job_id,"status":"completed","video_key":video_key,
                "duration_s":result["duration_s"],"total_scenarios":len(result["scenarios"]),
                "total_frames":len(fk),"total_sign_crops":len(sk),
                "processing_time_s":result["total_time_s"],"total_job_time_s":round(dt,2),
                "scenarios":result["scenarios"],"chunk_records":result["chunk_records"]}
    except Exception as e:
        print(f"[JOB {job_id}] FAILED: {e}")
        return {"job_id":job_id,"status":"failed","error":str(e),"processing_time_s":round(time.time()-t0,2)}
    finally:
        shutil.rmtree(wd, ignore_errors=True)

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})