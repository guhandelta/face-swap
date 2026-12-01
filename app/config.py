"""Document processing settings."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    max_upload_mb: float = float(os.getenv("DOCOCR_MAX_UPLOAD_MB", "10"))
    max_side: int = int(os.getenv("DOCOCR_MAX_SIDE", "3000"))
    tesseract_cmd: str = os.getenv("DOCOCR_TESSERACT_CMD", "tesseract")
    language: str = os.getenv("DOCOCR_LANGUAGE", "eng")
    timeout_seconds: int = int(os.getenv("DOCOCR_TIMEOUT_SECONDS", "45"))


settings = Settings()
