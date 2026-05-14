"""
SLIKWORKS — Cloudflare R2 Client

Thin boto3 wrapper for S3-compatible R2 operations.
Reads config from environment variables set on the RunPod endpoint.
"""

import os
import boto3
from botocore.config import Config


def _get_client():
    """Create a boto3 S3 client configured for Cloudflare R2."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "adaptive"},
        ),
        region_name="auto",  # R2 uses "auto" as region
    )


def _bucket():
    return os.environ["R2_BUCKET_NAME"]


def download_video(video_key, local_path):
    """
    Download a video from R2 to a local path.

    Args:
        video_key:  Object key in R2 (e.g. "uploads/abc123.mp4")
        local_path: Where to save locally (e.g. "/tmp/job-001/input.mp4")
    """
    client = _get_client()
    print(f"Downloading R2://{_bucket()}/{video_key} → {local_path}")
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    client.download_file(_bucket(), video_key, local_path)
    size_mb = os.path.getsize(local_path) / (1024 * 1024)
    print(f"   ✓ downloaded {size_mb:.1f} MB")


def upload_file(local_path, r2_key, content_type=None):
    """
    Upload a local file to R2.

    Args:
        local_path:    Local file path
        r2_key:        Destination key in R2 (e.g. "jobs/001/frames/chunk_00_frame0.jpg")
        content_type:  Optional MIME type (auto-detected from extension if not provided)
    """
    client = _get_client()

    extra_args = {}
    if content_type:
        extra_args["ContentType"] = content_type
    elif local_path.endswith(".jpg") or local_path.endswith(".jpeg"):
        extra_args["ContentType"] = "image/jpeg"
    elif local_path.endswith(".json"):
        extra_args["ContentType"] = "application/json"

    client.upload_file(local_path, _bucket(), r2_key, ExtraArgs=extra_args or None)


def upload_frames(frames_dir, job_id):
    """
    Upload all frame JPGs from a directory to R2 under jobs/{job_id}/frames/.

    Args:
        frames_dir: Local directory containing frame JPGs
        job_id:     Job identifier for R2 path

    Returns:
        dict mapping local filename → R2 key
    """
    frame_keys = {}
    if not os.path.isdir(frames_dir):
        print(f"   ⚠ frames dir not found: {frames_dir}")
        return frame_keys

    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    print(f"Uploading {len(files)} frames to R2://jobs/{job_id}/frames/")

    for fname in files:
        local_path = os.path.join(frames_dir, fname)
        r2_key = f"jobs/{job_id}/frames/{fname}"
        upload_file(local_path, r2_key)
        frame_keys[fname] = r2_key

    print(f"   ✓ uploaded {len(frame_keys)} frames")
    return frame_keys


def get_presigned_url(r2_key, expires_in=3600):
    """
    Generate a presigned URL for temporary access to an R2 object.

    Args:
        r2_key:     Object key in R2
        expires_in: URL validity in seconds (default 1 hour)

    Returns:
        Presigned URL string
    """
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": _bucket(), "Key": r2_key},
        ExpiresIn=expires_in,
    )