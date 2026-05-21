"""Scenario Generation Backend — FastAPI Application."""

import sys
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings
from app.db import connect_to_mongo, close_mongo_connection, get_database
from app.api.v1 import batch, video


# CORS origins come from settings (driven by CORS_ORIGINS env var).
CORS_ORIGINS = settings.CORS_ORIGINS


class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        print(f">>> {request.method} {request.url.path} from {request.headers.get('origin', '?')}", flush=True)
        sys.stdout.flush()
        try:
            response = await call_next(request)
            print(f"<<< {request.method} {request.url.path} -> {response.status_code}", flush=True)
            sys.stdout.flush()
            return response
        except Exception as exc:
            # Log the traceback so it's visible in terminal even when the outer
            # CORS middleware swallows the exception channel.
            print(f"!!! UNHANDLED {request.method} {request.url.path}: {exc}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            raise


async def ensure_indexes():
    """Create MongoDB indexes for scenario and batch collections."""
    db = await get_database()

    await db.scenario_batches.create_index("project_id")
    await db.scenario_batches.create_index("batch_id", unique=True)

    await db.test_scenarios.create_index("batch_id")
    await db.test_scenarios.create_index("project_id")
    await db.test_scenarios.create_index(
        [("batch_id", 1), ("scenario_id", 1)], unique=True
    )
    await db.test_scenarios.create_index("status")

    print("  MongoDB indexes ensured")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    await connect_to_mongo()
    await ensure_indexes()
    yield
    await close_mongo_connection()


app = FastAPI(
    title="Scenario Generation Backend API",
    description="FastAPI + MongoDB backend for AV/ADAS test scenario batch generation",
    version="1.0.0",
    lifespan=lifespan,
)

# Order matters: the LAST middleware added becomes the OUTERMOST wrapper.
# CORSMiddleware must be outermost so it can add Access-Control-* headers
# to ALL responses — including 500s that propagate from inner middlewares.
app.add_middleware(RequestLogMiddleware)   # inner — runs after CORS
app.add_middleware(                        # outer — always runs first & last
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(batch.router, prefix="/api/v1", tags=["batch"])
app.include_router(video.router, prefix="/api/v1", tags=["video"])

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all: ensures a JSON 500 is returned (not a bare TCP close) and
    that the CORS origin header is echoed so the browser can read the body."""
    print(f"!!! unhandled exception on {request.method} {request.url}: {exc}", flush=True)
    traceback.print_exc()
    origin = request.headers.get("origin", "")
    cors_headers = {}
    if origin in CORS_ORIGINS or (origin and origin.endswith(".vercel.app")):
        cors_headers = {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Credentials": "true",
        }
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
        headers=cors_headers,
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "scenario-backend"}
