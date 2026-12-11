"""Application configuration.

All tunable values live here and can be overridden with DOCUMIND_* environment
variables or a local .env file. Nothing else in the app reads os.environ.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCUMIND_",
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- server -----------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # --- storage ----------------------------------------------------------
    data_dir: Path = ROOT_DIR / "data"
    vault_dir: Path | None = None

    # --- viewer -----------------------------------------------------------
    viewer_dpi: int = 144
    viewer_max_dpi: int = 240

    # --- ollama -----------------------------------------------------------
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    embed_model: str = "nomic-embed-text"
    llm_num_ctx: int = 8192
    llm_keep_alive: str = "30m"
    llm_timeout: float = 240.0
    llm_temperature: float = 0.0
    embed_batch: int = 16
    embed_dim: int = 768

    # --- ingestion --------------------------------------------------------
    chunk_tokens: int = 800
    chunk_overlap: int = 120
    max_pages: int = 500
    max_upload_mb: int = 200
    ocr_min_chars_per_page: int = 100
    ocr_confidence_floor: int = 55
    ocr_dpi: int = 200
    vision_fallback: bool = True
    tesseract_cmd: str | None = None

    # --- retrieval --------------------------------------------------------
    retrieval_chunks: int = 6
    retrieval_max_per_doc: int = 2
    retrieval_candidate_k: int = 30
    vector_min_similarity: float = 0.45
    # Keep only hits reasonably close to the best one. Embeddings on a small
    # corpus are densely packed, so an absolute floor alone is not enough.
    vector_relative_floor: float = 0.88
    answer_max_context_tokens: int = 5000

    # --- ai ---------------------------------------------------------------
    analysis_head_chars: int = 9000
    analysis_tail_chars: int = 2000
    ai_max_attempts: int = 2
    enable_llm: bool = True

    # --- derived paths ----------------------------------------------------
    @property
    def vault_path(self) -> Path:
        return self.vault_dir or (self.data_dir / "vault")

    @property
    def staging_path(self) -> Path:
        return self.data_dir / "staging"

    @property
    def trash_path(self) -> Path:
        return self.data_dir / "trash"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "documind.db"

    @property
    def logs_path(self) -> Path:
        return self.data_dir.parent / "logs"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.vault_path,
            self.staging_path,
            self.trash_path,
            self.cache_path,
            self.logs_path,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
