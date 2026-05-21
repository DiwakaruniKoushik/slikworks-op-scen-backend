"""
SLIKWORKS Stage 1 — Video -> PEGASUS Pipeline (v3)
Adds: multi-frame road environment analysis (lanes, geometry, markings, features)
"""
import os, subprocess, json, re, math, time, shutil, torch
import torchvision.ops as ops
from PIL import Image
from collections import Counter
from qwen_vl_utils import process_vision_info

try:
    import json5
except ImportError:
    json5 = None

# ── CONFIG ──
PROC_FPS = 10
CHUNK_SECONDS = 10.0
CHUNK_OVERLAP = 2.0
NFRAMES = 24
MAX_NEW_TOKENS = 4096
RT_CONF = 0.05
RT_EVERY = 3
OWL_CONF = 0.15
OWL_FRAMES = 5
MIN_TRACK = 3
IOU_T = 0.3
IOU_M = 0.5

OWL_LABELS = [
    "overhead highway sign", "green highway directional sign",
    "electronic variable message sign", "lane assignment sign above road",
    "overhead gantry sign", "large blue information sign",
    "highway exit sign", "overhead speed limit sign",
]

# ── VALIDATION SETS ──
VALID_MARKINGS = {
    "lane_divider_dashed_white", "lane_divider_solid_white",
    "center_line_double_yellow", "center_line_single_yellow",
    "edge_line_white", "edge_line_yellow",
    "crosswalk", "stop_line", "yield_line",
    "arrows_straight", "arrows_turn", "arrows_merge",
    "hash_markings", "bike_lane", "bus_lane", "gore_area_markings",
}

VALID_FEATURES = {
    "guardrail", "concrete_barrier", "building", "tree_line", "sidewalk",
    "shoulder_paved", "shoulder_gravel", "median_grass", "median_concrete",
    "lamp_post", "utility_pole", "fence", "wall", "embankment",
    "noise_barrier", "bus_stop", "curb",
}

VALID_GEOM_TYPES = {"straight", "merge", "diverge", "curve_left", "curve_right", "intersection", "roundabout"}

# ── PROMPTS ──
PEGASUS_PROMPT = """You are analysing a {chunk_dur:.1f}-second dashcam video segment ({nframes} frames).

CRITICAL: ALWAYS output at least one scenario.

L1: road_type ("highway"|"urban"|"rural"|"tunnel"|"parking"), road_geometry: null, lane_count: null, speed_limit_kmh or null
L2: signs: [] (detected separately), markings: [] (detected separately), roadside_features: [] (detected separately)
L3: structure_type, entry_position_m: null
L4: ego_speed_ms: null, ego_start_position_m: 0, npc_count (identifiable only), npc_vehicles
L5: lighting, precipitation, sun_intensity
L6: status: "not_available"

Rules: signs=[], markings=[], roadside_features=[], road_geometry=null, lane_count=null, ego_speed_ms=null. ISO 26262 style.

Output ONLY JSON:
{{
  "scenarios": [{{
    "id":1, "name":"...", "description":"50-100 words ISO 26262",
    "L1":{{"road_type":"highway","road_geometry":null,"lane_count":null,"speed_limit_kmh":null}},
    "L2":{{"signs":[],"markings":[],"roadside_features":[]}},
    "L3":{{"structure_type":"none","entry_position_m":null}},
    "L4":{{"ego_speed_ms":null,"ego_start_position_m":0,"npc_count":1,"npc_vehicles":[{{"type":"car","position":"ahead","behaviour":"traveling"}}]}},
    "L5":{{"lighting":"daylight","precipitation":"dry","sun_intensity":0.8}},
    "L6":{{"status":"not_available"}}
  }}]
}}"""

ROAD_ENV_PROMPT = """Look at this dashcam image of the road ahead. Analyze four things.

1. LANE COUNT
Count travel lanes in the SAME DIRECTION as the camera vehicle.
Rules:
- COUNT: regular travel lanes, HOV/carpool lanes, exit-only lanes if they run the full visible length
- DO NOT COUNT: shoulders (paved or gravel), emergency/breakdown lanes, bike lanes, parking lanes, bus-only lanes
- DO NOT COUNT: oncoming/opposing traffic lanes
- DO NOT COUNT: turn-only pockets that appear briefly and end at an intersection
- At merge zones: count lanes AFTER the merge completes (the stable count)
- At diverge zones: count lanes BEFORE the split begins (the stable count)
- If lane markings are faded or unclear: count the MINIMUM number of clearly distinguishable lanes
- Primary evidence: dashed white lines separating lanes, solid white/yellow edge lines, visible lane width

2. ROAD MARKINGS
List every marking type you can see. Use ONLY these exact strings:
"lane_divider_dashed_white", "lane_divider_solid_white",
"center_line_double_yellow", "center_line_single_yellow",
"edge_line_white", "edge_line_yellow",
"crosswalk", "stop_line", "yield_line",
"arrows_straight", "arrows_turn", "arrows_merge",
"hash_markings", "bike_lane", "bus_lane", "gore_area_markings"

3. ROADSIDE FEATURES
List features visible alongside the road. Use ONLY these exact strings:
"guardrail", "concrete_barrier", "building", "tree_line", "sidewalk",
"shoulder_paved", "shoulder_gravel", "median_grass", "median_concrete",
"lamp_post", "utility_pole", "fence", "wall", "embankment",
"noise_barrier", "bus_stop", "curb"

4. ROAD GEOMETRY
type: "straight" | "merge" | "diverge" | "curve_left" | "curve_right" | "intersection" | "roundabout"
subtype (null for straight/curves):
  merge: "lane_drop" | "on_ramp" | "road_join" | "zipper" | "turn_lane_end"
  diverge: "lane_add" | "off_ramp" | "turn_lane_start" | "road_split" | "passing_lane"
side: "left" | "right" | "both" | null
visual_cues: list of what you see (e.g. "gore area", "dashed line ending", "exit only marking")

Reply ONLY with valid JSON:
{{"lane_count": <int 1-8 or null>, "markings": ["..."], "roadside_features": ["..."], "road_geometry": {{"type": "...", "subtype": null, "side": null, "visual_cues": []}}}}"""

SIGN_CLS_PROMPT = """Cropped dashcam image. Is this a TRAFFIC sign from a road authority?
NOT: gas station prices, store signs, billboards, vehicle logos, commercial displays.
If YES: {{"relevant":true,"category":"regulatory|warning|directional|information|traffic_signal","subtype":"...","text":"readable text or null"}}
If NO: {{"relevant":false}}
JSON only."""

# ── HELPERS ──
def fmt_ts(t):
    if t is None: return None
    t = max(0.0, float(t))
    h=int(t//3600); m=int((t%3600)//60); s=t-h*3600-m*60
    return f"{h:02d}:{m:02d}:{s:04.1f}"

def _parse(raw):
    txt = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", txt, re.S)
    if m: txt = m.group(1).strip()
    for p in [json.loads]+([json5.loads] if json5 else []):
        try: return p(txt)
        except: pass
    scns=[]; i=txt.find("[")
    if i<0: return {"scenarios":[]}
    d=0; st=None
    for j in range(i+1,len(txt)):
        if txt[j]=="{":
            if d==0: st=j
            d+=1
        elif txt[j]=="}":
            d-=1
            if d==0 and st:
                for p in [json.loads]+([json5.loads] if json5 else []):
                    try: scns.append(p(txt[st:j+1])); break
                    except: pass
                st=None
    return {"scenarios":scns}

def _parse_json(raw):
    """Parse a single JSON object from VLM output."""
    clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw.strip()).strip()
    for p in [json.loads]+([json5.loads] if json5 else []):
        try: return p(clean)
        except: pass
    return None

def _check_dur(path):
    p=subprocess.run(["ffprobe","-v","quiet","-print_format","json","-show_format",path],capture_output=True,text=True)
    return float(json.loads(p.stdout)["format"]["duration"])

def _iou(b1,b2):
    x1=max(b1[0],b2[0]);y1=max(b1[1],b2[1]);x2=min(b1[2],b2[2]);y2=min(b1[3],b2[3])
    i=max(0,x2-x1)*max(0,y2-y1)
    return i/((b1[2]-b1[0])*(b1[3]-b1[1])+(b2[2]-b2[0])*(b2[3]-b2[1])-i+1e-6)

def _vlm_image(img_path, prompt, mdl, proc):
    msgs=[{"role":"user","content":[{"type":"image","image":f"file://{img_path}"},{"type":"text","text":prompt}]}]
    t=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ii,vi=process_vision_info(msgs)
    inp=proc(text=[t],images=ii,videos=vi,padding=True,return_tensors="pt").to(mdl.device)
    with torch.inference_mode():
        oi=mdl.generate(**inp,max_new_tokens=512,do_sample=False,repetition_penalty=1.05)
    return proc.batch_decode([o[len(i):] for i,o in zip(inp.input_ids,oi)],
                             skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()

# ── VIDEO PREPROCESSING ──
def preprocess_video(original_path, work_dir):
    proc_video = os.path.join(work_dir, "proc_720p.mp4")
    orig_dur = _check_dur(original_path)
    print(f"Original: {orig_dur:.1f}s")
    strats = [
        ["ffmpeg","-y","-i",original_path,"-vf",f"scale=-2:720,fps={PROC_FPS}",
         "-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p",
         "-an","-max_muxing_queue_size","1024",proc_video],
        ["ffmpeg","-y","-fflags","+genpts","-i",original_path,"-vf",f"scale=-2:720,fps={PROC_FPS}",
         "-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p",
         "-an","-max_muxing_queue_size","1024",proc_video],
    ]
    ok = False
    for cmd in strats:
        if os.path.exists(proc_video): os.remove(proc_video)
        subprocess.run(cmd, capture_output=True, text=True)
        if os.path.exists(proc_video) and _check_dur(proc_video) >= orig_dur - 2.0:
            ok=True; break
    if not ok:
        print("  Fallback: using original")
        proc_video = original_path
    return proc_video, orig_dur

# ── CHUNK EXTRACTION ──
def extract_chunk(video_path, cs, dur, cp):
    cmd=["ffmpeg","-y","-i",video_path,"-ss",f"{cs:.2f}","-t",f"{dur:.2f}",
         "-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-an",
         "-max_muxing_queue_size","1024",cp]
    ff=subprocess.run(cmd,capture_output=True,text=True)
    if ff.returncode!=0: raise RuntimeError(ff.stderr[-500:])

# ── VLM CHUNK INFERENCE ──
def run_chunk(chunk_path, cs, ce, nframes, mdl, proc):
    cd = ce-cs
    msgs=[{"role":"user","content":[
        {"type":"video","video":chunk_path,"nframes":nframes,"min_pixels":256*28*28,"max_pixels":768*28*28},
        {"type":"text","text":PEGASUS_PROMPT.format(chunk_dur=cd,nframes=nframes)}
    ]}]
    t=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    ii,vi,vk=process_vision_info(msgs,return_video_kwargs=True)
    if "fps" in vk:
        fv=vk["fps"]; vk["fps"]=float(fv[0]) if isinstance(fv,list) and fv else float(fv)
    inp=proc(text=[t],images=ii,videos=vi,padding=True,return_tensors="pt",**vk).to(mdl.device)
    with torch.inference_mode():
        oi=mdl.generate(**inp,max_new_tokens=MAX_NEW_TOKENS,do_sample=False,repetition_penalty=1.1)
    raw=proc.batch_decode([o[len(i):] for i,o in zip(inp.input_ids,oi)],
                          skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
    return _parse(raw), raw

# ── ROAD ENVIRONMENT ANALYSIS (multi-frame) ──
def _vlm_road_env_frame(frame_path, mdl, proc):
    """Run road environment VLM on a single cropped frame."""
    img = Image.open(frame_path)
    w, h = img.size
    crop = img.crop((0, 0, w, int(h * 0.75)))
    cp = frame_path.replace(".jpg", "_crop.jpg")
    crop.save(cp, quality=90)

    raw = _vlm_image(cp, ROAD_ENV_PROMPT, mdl, proc)
    try: os.remove(cp)
    except: pass

    result = _parse_json(raw)
    if result is None:
        return None

    # Validate lane_count
    lc = result.get("lane_count")
    if not (isinstance(lc, int) and 1 <= lc <= 8):
        result["lane_count"] = None

    # Validate markings
    result["markings"] = [m for m in result.get("markings", [])
                          if isinstance(m, str) and m in VALID_MARKINGS]

    # Validate roadside features
    result["roadside_features"] = [f for f in result.get("roadside_features", [])
                                    if isinstance(f, str) and f in VALID_FEATURES]

    # Validate road geometry
    geom = result.get("road_geometry")
    if isinstance(geom, dict):
        if geom.get("type") not in VALID_GEOM_TYPES:
            result["road_geometry"] = None
    else:
        result["road_geometry"] = None

    return result


def _aggregate_road_env(frame_results):
    """Aggregate multi-frame results into final road environment."""
    n = len(frame_results)
    min_votes = max(2, n // 3)

    # Lane count: median
    lcs = sorted([r["lane_count"] for r in frame_results if r.get("lane_count") is not None])
    lane_count = lcs[len(lcs) // 2] if lcs else None

    # Markings: keep if seen in >=min_votes frames
    mfreq = {}
    for r in frame_results:
        for m in set(r.get("markings", [])):
            mfreq[m] = mfreq.get(m, 0) + 1
    markings = sorted([m for m, c in mfreq.items() if c >= min_votes])

    # Roadside features: keep if seen in >=min_votes frames
    ffreq = {}
    for r in frame_results:
        for f in set(r.get("roadside_features", [])):
            ffreq[f] = ffreq.get(f, 0) + 1
    features = sorted([f for f, c in ffreq.items() if c >= min_votes])

    # Road geometry: majority vote on type, pick richest cues
    geom_types = [r["road_geometry"]["type"] for r in frame_results
                  if isinstance(r.get("road_geometry"), dict) and r["road_geometry"].get("type")]
    road_geometry = None
    if geom_types:
        winner = Counter(geom_types).most_common(1)[0][0]
        for r in frame_results:
            g = r.get("road_geometry")
            if isinstance(g, dict) and g.get("type") == winner:
                if road_geometry is None or len(g.get("visual_cues", [])) > len(road_geometry.get("visual_cues", [])):
                    road_geometry = g

    return lane_count, road_geometry, markings, features


def analyze_road_environment(video_path, chunk_start, chunk_dur, mdl, proc):
    """Sample 5 frames across chunk, run VLM on each, aggregate results."""
    pid = os.getpid()
    tmpdir = os.path.join("/tmp", f"_road_env_{pid}_{int(chunk_start)}")
    os.makedirs(tmpdir, exist_ok=True)

    positions = [chunk_start + chunk_dur * f for f in [0.1, 0.3, 0.5, 0.7, 0.9]]
    frame_results = []

    for fi, t in enumerate(positions):
        fp = os.path.join(tmpdir, f"f{fi}.jpg")
        subprocess.run(["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", video_path,
                        "-frames:v", "1", "-q:v", "2", fp], capture_output=True, text=True)
        if not os.path.exists(fp):
            continue
        try:
            result = _vlm_road_env_frame(fp, mdl, proc)
            if result:
                frame_results.append(result)
                lc = result.get("lane_count", "?")
                nm = len(result.get("markings", []))
                nf = len(result.get("roadside_features", []))
                gt = result.get("road_geometry")
                gt_str = gt.get("type", "?") if isinstance(gt, dict) else "?"
                print(f"      frame {fi}: lanes={lc} markings={nm} features={nf} geom={gt_str}")
        except Exception as e:
            print(f"      frame {fi} error: {e}")

    shutil.rmtree(tmpdir, ignore_errors=True)

    if not frame_results:
        return None, None, [], []

    return _aggregate_road_env(frame_results)

# ── SIGN DETECTION ──
def detect_signs(original_video, cs, cd, ci, signs_dir, mdl, proc, detectors):
    sm=detectors.get("sign_model"); sp=detectors.get("sign_processor"); ow=detectors.get("owlv2")
    if not sm and not ow: return []

    fd=os.path.join("/tmp",f"_sf_{os.getpid()}_{ci}")
    os.makedirs(fd,exist_ok=True)
    subprocess.run(["ffmpeg","-y","-ss",f"{cs:.2f}","-t",f"{cd:.2f}","-i",original_video,
                    "-vf",f"fps={PROC_FPS}","-q:v","2",f"{fd}/f_%04d.jpg"],capture_output=True,text=True)
    ff=sorted([f for f in os.listdir(fd) if f.endswith(".jpg")])
    if not ff: shutil.rmtree(fd,ignore_errors=True); return []
    n=len(ff)

    # RT-DETR
    ad=[]; rc=0
    if sm and sp:
        for fi,fn in enumerate(ff):
            if fi%RT_EVERY!=0: continue
            img=Image.open(os.path.join(fd,fn)); w,h=img.size
            inp={k:v.cuda() for k,v in sp(images=img,return_tensors="pt").items()}
            with torch.inference_mode(): out=sm(**inp)
            res=sp.post_process_object_detection(out,threshold=RT_CONF,target_sizes=torch.tensor([[h,w]]).cuda())[0]
            ds=[]
            for b,s in zip(res["boxes"],res["scores"]):
                x1,y1,x2,y2=b.cpu().tolist(); bw=x2-x1; bh=y2-y1
                if bw<15 or bh<15 or bw>w*.5 or bh>h*.5: continue
                ds.append({"bbox":[x1,y1,x2,y2],"score":s.item(),"area":bw*bh,"source":"rtdetr"})
            ds.sort(key=lambda d:-d["score"]); ds=ds[:10]
            if ds: ad.append((fi,cs+fi/PROC_FPS,ds)); rc+=len(ds)

    # OWLv2
    oc=0
    if ow:
        for fi in [min(int(n*f),n-1) for f in [.1,.3,.5,.7,.9]]:
            img=Image.open(os.path.join(fd,ff[fi])); w,h=img.size
            sc=720/h; sm2=img.resize((int(w*sc),720),Image.BILINEAR)
            rs=ow(sm2,candidate_labels=OWL_LABELS,threshold=OWL_CONF)
            if not rs: continue
            bx=torch.tensor([[r["box"]["xmin"],r["box"]["ymin"],r["box"]["xmax"],r["box"]["ymax"]] for r in rs],dtype=torch.float32)
            sc2=torch.tensor([r["score"] for r in rs],dtype=torch.float32)
            keep=ops.nms(bx,sc2,iou_threshold=0.5); kept=[rs[i] for i in keep[:10]]
            od=[]
            for r in kept:
                b=r["box"];x1=int(b["xmin"]/sc);y1=int(b["ymin"]/sc);x2=int(b["xmax"]/sc);y2=int(b["ymax"]/sc)
                bw=x2-x1;bh=y2-y1
                if bw<30 or bh<20 or bw>w*.6 or bh>h*.6: continue
                od.append({"bbox":[x1,y1,x2,y2],"score":r["score"],"area":bw*bh,"source":"owlv2"})
            if not od: continue
            ft=cs+fi/PROC_FPS; ex=None
            for idx,(fi2,_,_) in enumerate(ad):
                if abs(fi2-fi)<=1: ex=idx; break
            if ex is not None:
                old=ad[ex][2]; nw=[d for d in od if not any(_iou(d["bbox"],r["bbox"])>IOU_M for r in old)]
                ad[ex]=(ad[ex][0],ad[ex][1],old+nw); oc+=len(nw)
            else: ad.append((fi,ft,od)); oc+=len(od)

    if not ad: shutil.rmtree(fd,ignore_errors=True); return []
    print(f"      RT-DETR:{rc} OWLv2:{oc}")

    # Track
    trks=[]
    for fi,ft,ds in ad:
        for d in ds:
            mt=False
            for tr in trks:
                la=tr[-1]
                if fi-la[0]>5: continue
                if _iou(d["bbox"],la[1])>IOU_T: tr.append((fi,d["bbox"],d["score"],d["area"],d.get("source","?"))); mt=True; break
            if not mt: trks.append([(fi,d["bbox"],d["score"],d["area"],d.get("source","?"))])

    vl=[]
    for tr in trks:
        sr=[f[4] for f in tr]; mf=1 if "owlv2" in sr else MIN_TRACK
        if len(tr)>=mf:
            b=max(tr,key=lambda f:f[3])
            vl.append({"bbox":b[1],"score":b[2],"best_fi":b[0],"track_len":len(tr),
                        "source":"owlv2" if "owlv2" in sr else "rtdetr"})
    print(f"      {len(vl)} unique after tracking")

    # Split cap
    rt=sorted([s for s in vl if s["source"]=="rtdetr"],key=lambda s:-s["score"])[:20]
    ow2=sorted([s for s in vl if s["source"]=="owlv2"],key=lambda s:-s["score"])[:20]
    cands=sorted(rt+ow2,key=lambda s:-s["score"])

    # Classify + crop
    conf=[]
    for sg in cands:
        fi=sg["best_fi"]; fn=ff[fi] if fi<len(ff) else ff[-1]; fp=os.path.join(fd,fn)
        if not os.path.exists(fp): continue
        img=Image.open(fp); w,h=img.size
        x1,y1,x2,y2=sg["bbox"]; bw=x2-x1; bh=y2-y1
        px=int(bw*.3); py=int(bh*.3)
        cr=img.crop((max(0,int(x1-px)),max(0,int(y1-py)),min(w,int(x2+px)),min(h,int(y2+py))))
        cp=os.path.join("/tmp",f"_cls_{os.getpid()}.jpg"); cr.save(cp,quality=90)
        raw=_vlm_image(cp,SIGN_CLS_PROMPT,mdl,proc)
        r=_parse_json(raw)
        try: os.remove(cp)
        except: pass
        if not r or not r.get("relevant"): continue
        cn=f"chunk_{ci:02d}_sign{len(conf)}.jpg"; cr.save(os.path.join(signs_dir,cn),quality=90)
        conf.append({"category":r.get("category","?"),"subtype":r.get("subtype","?"),
                      "snapshot_file":cn,"detection_score":sg["score"]})

    # Dedup by category+subtype
    if conf:
        seen={}; dd=[]
        for s in conf:
            key = f"{s.get('category','')}/{s.get('subtype','')}".lower()
            if key not in seen: seen[key]=len(dd); dd.append(s)
            elif s["detection_score"]>dd[seen[key]]["detection_score"]: dd[seen[key]]=s
        conf=dd

    shutil.rmtree(fd,ignore_errors=True)
    return conf

# ── DEDUP ──
def dedup_scenarios(scenarios, th=0.85):
    if len(scenarios)<2: return scenarios
    kept=[scenarios[0]]
    for s in scenarios[1:]:
        p=set(kept[-1]["description"].lower().split()); c=set(s["description"].lower().split())
        if not p or not c: kept.append(s); continue
        if len(p&c)/max(len(p|c),1)<th: kept.append(s)
    return kept

# --- SCENARIO GROUPING ---
def group_scenarios(scenarios):
    """Assign scenario_group to consecutive scenarios with matching signature."""
    if not scenarios: 
        return scenarios
    
    
    def _sig(s):
        l1 = s.get("L1", {})
        l5 = s.get("L5", {})
        g = l1.get("road_geometry")
        gt = g.get("type", "?") if isinstance(g, dict) else "?"
        return (l1.get("road_type", "?"), gt, l5.get("lighting", "?"), l5.get("precipitation", "?"))
    
    current_sig = _sig(scenarios[0])
    current_group = scenarios[0].get("name") or "Unnamed Scenario"
    scenarios[0]["scenario_group"] = current_group
    
    for i in range(1, len(scenarios)):
        sig = _sig(scenarios[i])
        if sig == current_sig:
            scenarios[i]["scenario_group"] = current_group
        else:
            current_sig = sig
            current_group = scenarios[i].get("name") or "Unnamed Scenario"
            scenarios[i]["scenario_group"] = current_group

    return scenarios


# ── MAIN PIPELINE ──
def process_video(video_path, work_dir, model, processor, detectors=None):
    if detectors is None: detectors = {}
    t_start = time.time()
    os.makedirs(work_dir, exist_ok=True)
    signs_dir = os.path.join(work_dir, "signs")
    os.makedirs(signs_dir, exist_ok=True)

    proc_video, orig_dur = preprocess_video(video_path, work_dir)
    duration_s = _check_dur(proc_video)
    if abs(duration_s - orig_dur) > 2.0: duration_s = orig_dur

    nc = max(1, math.ceil((duration_s - CHUNK_OVERLAP) / (CHUNK_SECONDS - CHUNK_OVERLAP)))
    step = CHUNK_SECONDS - CHUNK_OVERLAP
    print(f"{nc} chunks")

    all_scn = []; chunk_recs = []

    for ci in range(nc):
        cs = ci*step; ce = min(duration_s, cs+CHUNK_SECONDS)
        if ce-cs<1: break
        cd = ce-cs; cnf = min(NFRAMES, max(2, int(cd*PROC_FPS)))
        cp = os.path.join(work_dir, f"chunk_{ci:03d}.mp4")

        try: extract_chunk(proc_video, cs, cd, cp)
        except: print(f"  chunk {ci+1} failed"); continue

        print(f"\n--- Chunk {ci+1}/{nc} {fmt_ts(cs)}->{fmt_ts(ce)} ({cd:.1f}s) ---")

        # A: VLM scenarios
        t0=time.time()
        try: parsed,raw=run_chunk(cp,cs,ce,cnf,model,processor)
        except:
            try: extract_chunk(proc_video,cs,cd,cp); parsed,raw=run_chunk(cp,cs,ce,cnf,model,processor)
            except: continue
        cscn = parsed.get("scenarios",[]) or []
        print(f"  {len(cscn)} scenarios ({time.time()-t0:.0f}s)")

        # B: Road environment (lanes, geometry, markings, features) — 5-frame analysis
        t1=time.time()
        lc, geom, env_markings, env_features = analyze_road_environment(
            proc_video, cs, cd, model, processor)
        dt1 = time.time()-t1

        for s in cscn:
            if lc is not None:
                s.setdefault("L1",{})["lane_count"] = lc
            if geom:
                s.setdefault("L1",{})["road_geometry"] = geom
            if env_markings:
                s.setdefault("L2",{})["markings"] = env_markings
            if env_features:
                s.setdefault("L2",{})["roadside_features"] = env_features

        gt_str = "?"
        if geom:
            gt = geom.get("type","?"); gs = geom.get("subtype",""); gsd = geom.get("side","")
            gt_str = gt + (f"/{gs}" if gs else "") + (f" ({gsd})" if gsd else "")
        print(f"  lanes={lc} geom={gt_str} markings={env_markings} features={env_features} ({dt1:.1f}s)")

        # C: Signs
        t2=time.time()
        signs = detect_signs(video_path, cs, cd, ci, signs_dir, model, processor, detectors)
        if signs:
            for s in cscn: s.setdefault("L2",{})["signs"]=signs
        print(f"  {len(signs)} signs ({time.time()-t2:.0f}s)")

        for s in cscn:
            all_scn.append({
                "id":len(all_scn)+1,"name":s.get("name",""),"description":s.get("description",""),
                "start_time_sec":round(cs,2),"end_time_sec":round(ce,2),
                "start_timestamp":fmt_ts(cs),"end_timestamp":fmt_ts(ce),
                "duration_sec":round(cd,2),"chunk":ci,
                "L1":s.get("L1",{}),"L2":s.get("L2",{}),"L3":s.get("L3",{}),
                "L4":s.get("L4",{}),"L5":s.get("L5",{}),
                "L6":s.get("L6",{"status":"not_available"}),
            })
        chunk_recs.append({"chunk":ci,"start":cs,"end":ce,"n_scenarios":len(cscn)})

    # Post-process
    all_scn = dedup_scenarios(all_scn)
    all_scn = group_scenarios(all_scn)
    all_scn.sort(key=lambda s:(s["start_time_sec"],s["end_time_sec"]))
    for i,s in enumerate(all_scn,1): s["id"]=i
    for s in all_scn:
        l4=s.get("L4",{}); vs=l4.get("npc_vehicles",[]); rp=l4.get("npc_count",0)
        if rp!=len(vs): l4["npc_count"]=len(vs)

    total_t = time.time()-t_start
    print(f"\nTotal: {len(all_scn)} scenarios in {total_t:.0f}s")

    try: os.remove(proc_video)
    except: pass

    return {
        "scenarios": all_scn,
        "chunks_dir": work_dir,
        "signs_dir": signs_dir,
        "chunk_records": chunk_recs,
        "duration_s": duration_s,
        "total_time_s": round(total_t, 2),
    }