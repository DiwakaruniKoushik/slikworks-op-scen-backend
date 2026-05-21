"""
SLIKWORKS — R2 Client (v2)
Adds: upload_directory for batch uploading frames/signs
"""
import os, boto3
from botocore.config import Config

def _client():
    return boto3.client("s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4", retries={"max_attempts":3,"mode":"adaptive"}),
        region_name="auto")

def _bucket(): return os.environ["R2_BUCKET_NAME"]

def download_video(video_key, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    _client().download_file(_bucket(), video_key, local_path)
    print(f"  Downloaded {os.path.getsize(local_path)/1e6:.1f}MB")

def upload_file(local_path, r2_key, content_type=None):
    extra = {}
    if content_type: extra["ContentType"] = content_type
    elif local_path.endswith(".mp4"): extra["ContentType"] = "video/mp4"
    elif local_path.endswith((".jpg",".jpeg")): extra["ContentType"] = "image/jpeg"
    elif local_path.endswith(".json"): extra["ContentType"] = "application/json"
    _client().upload_file(local_path, _bucket(), r2_key, ExtraArgs=extra or None)

def upload_chunks(chunks_dir, chunk_records, job_id):
    keys = {}
    if not os.path.isdir(chunks_dir): return keys
    for cr in chunk_records:
        ci = cr["chunk"]; fname = f"chunk_{ci:03d}.mp4"
        lp = os.path.join(chunks_dir, fname)
        if not os.path.exists(lp): continue
        k = f"jobs/{job_id}/chunks/{fname}"
        upload_file(lp, k, "video/mp4")
        keys[ci] = k
    print(f"  Uploaded {len(keys)} chunks")
    return keys

def upload_directory(local_dir, r2_prefix, content_type="image/jpeg"):
    """Upload all files in a directory to R2. Returns {filename: r2_key}."""
    keys = {}
    if not local_dir or not os.path.isdir(local_dir): return keys
    for fn in os.listdir(local_dir):
        fp = os.path.join(local_dir, fn)
        if not os.path.isfile(fp): continue
        k = f"{r2_prefix}/{fn}"
        upload_file(fp, k, content_type)
        keys[fn] = k
    if keys: print(f"  Uploaded {len(keys)} files to {r2_prefix}/")
    return keys

def get_presigned_url(r2_key, expires_in=3600):
    return _client().generate_presigned_url(
        "get_object", Params={"Bucket":_bucket(),"Key":r2_key}, ExpiresIn=expires_in)