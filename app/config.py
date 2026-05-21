import os
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env into the process environment BEFORE the Settings class is evaluated.
# This ensures all os.getenv() calls in field defaults pick up .env values even
# when pydantic-settings v2's env_file reader has precedence-order edge cases.
try:
    from dotenv import load_dotenv
    # override=True: .env file always wins for local dev.
    # Real production env vars (set on Railway) take precedence because they are
    # already in os.environ when load_dotenv() is called, but locally the .env
    # may override a stale empty value left in the Windows system environment.
    load_dotenv(dotenv_path=".env", override=True)
except ImportError:
    pass


class Settings(BaseSettings):
    """
    Scenario Generation Backend Configuration.

    All secrets and production URLs MUST come from environment variables.
    Only localhost fallbacks remain for local development convenience.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # MongoDB
    MONGODB_URI: str = os.getenv(
        "MONGODB_URI",
        os.getenv("MONGOURL", "mongodb://localhost:27017"),
    )
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "fmea_db_preview")

    # Supabase (all from env — no hardcoded defaults)
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
    SUPABASE_JWT_SECRET: str = os.getenv("SUPABASE_JWT_SECRET", "")

    # AI
    # Source of truth for available model IDs:
    # https://platform.claude.com/docs/en/about-claude/models/overview
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL_DEFAULT: str = os.getenv("ANTHROPIC_MODEL_DEFAULT", "claude-sonnet-4-6")
    ANTHROPIC_MODEL_HAIKU: str = os.getenv("ANTHROPIC_MODEL_HAIKU", "claude-haiku-4-5")

    # Redis (for Celery task queue)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # esmini
    ESMINI_PATH: str = os.getenv("ESMINI_PATH", "/opt/esmini")
    ESMINI_TIMEOUT_SECONDS: int = int(os.getenv("ESMINI_TIMEOUT_SECONDS", "60"))

    # Server
    PORT: int = int(os.getenv("PORT", "5005"))
    HOST: str = os.getenv("HOST", "0.0.0.0")

    # Cross-backend URLs (from env — only localhost fallback)
    COLLABORATION_BACKEND_URL: str = os.getenv(
        "COLLABORATION_BACKEND_URL",
        "http://127.0.0.1:5002",
    )
    
    # RunPod
    RUNPOD_API_KEY: str
    RUNPOD_ENDPOINT_ID: str = "r3te8715ubl2r4"
    

    # Cloudflare R2
    R2_ENDPOINT_URL: str          # e.g. "https://<account-id>.r2.cloudflarestorage.com"
    R2_ACCESS_KEY_ID: str
    R2_SECRET_ACCESS_KEY: str
    R2_BUCKET_NAME: str = "slikworks-videos"


    # CORS — driven by CORS_ORIGINS env var (comma-separated).
    # NOT a pydantic field — pydantic-settings v2 tries to JSON-parse List[str]
    # env vars, which would crash on a comma-separated string. We read the raw
    # value via os.getenv and split it ourselves.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        origins = [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
        ]
        custom = os.getenv("CORS_ORIGINS", "")
        if custom:
            origins.extend([o.strip() for o in custom.split(",") if o.strip()])
        # Set as a plain attribute (not a pydantic field) so we can assign freely.
        object.__setattr__(self, "CORS_ORIGINS", origins)
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print(f"  Scenario Backend Configuration:")
        print(f"   Environment: {env}")
        print(f"   Database: {self.MONGODB_DATABASE}")
        print(f"   Port: {self.PORT}")
        print(f"   Redis: {self.REDIS_URL}")
        print(f"   esmini: {self.ESMINI_PATH}")
        print(f"   Collaboration Backend: {self.COLLABORATION_BACKEND_URL}")

        self._warn_if_missing_required()

    def _warn_if_missing_required(self) -> None:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return
        required = {
            "SUPABASE_URL": self.SUPABASE_URL,
            "SUPABASE_ANON_KEY": self.SUPABASE_ANON_KEY,
            "SUPABASE_JWT_SECRET": self.SUPABASE_JWT_SECRET,
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            print(f"⚠️  Scenario Backend: missing required env vars in {env}: {missing}")


settings = Settings()
