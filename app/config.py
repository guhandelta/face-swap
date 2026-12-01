"""Runtime settings for local virtual staging."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    max_upload_mb: float = float(os.getenv("STAGING_MAX_UPLOAD_MB", "15"))
    max_pixels: int = int(os.getenv("STAGING_MAX_PIXELS", "24000000"))
    generation_side: int = int(os.getenv("STAGING_GENERATION_SIDE", "768"))
    base_model: str = os.getenv("STAGING_BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
    controlnet_model: str = os.getenv("STAGING_CONTROLNET_MODEL", "lllyasviel/control_v11f1p_sd15_depth")
    depth_model: str = os.getenv("STAGING_DEPTH_MODEL", "Intel/dpt-hybrid-midas")
    adapter_model: str = os.getenv("STAGING_ADAPTER_MODEL", "h94/IP-Adapter")
    local_files_only: bool = os.getenv("STAGING_LOCAL_FILES_ONLY", "true").lower() in ("1", "true", "yes")


settings = Settings()
