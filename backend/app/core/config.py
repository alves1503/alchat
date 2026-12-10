"""Configuração central lida de variáveis de ambiente (12-factor).

Todas as configurações passam por aqui: nenhum outro módulo lê `os.environ` diretamente.
Isso torna explícito o que pode ser configurado e permite validar tipos na inicialização.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    # --- Aplicação ---
    app_name: str = "ALCHAT"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # --- Segurança ---
    # Chave exigida (header X-API-Key) por endpoints administrativos.
    admin_api_key: SecretStr = SecretStr("change-me")
    rate_limit_chat_per_minute: int = 30
    rate_limit_upload_per_minute: int = 10

    # --- Banco de dados ---
    database_url: str = "mysql+pymysql://alchat:alchat@mysql:3306/alchat?charset=utf8mb4"
    database_echo: bool = False

    # --- Redis / filas ---
    redis_url: str = "redis://redis:6379/0"

    # --- Qdrant ---
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "alchat_documents"

    # --- Inferência ---
    inference_provider: Literal["transformers", "ollama"] = "transformers"
    default_model_key: str = "qwen3-0.6b"
    ollama_url: str = "http://ollama:11434"
    transformers_dtype: Literal["float32", "bfloat16"] = "bfloat16"
    torch_num_threads: int = 0  # 0 = deixar o PyTorch decidir
    default_context_window: int = 4096
    max_context_window: int = 8192
    autoload_model: bool = False
    generation_lock_timeout_s: float = 120.0

    # --- Embeddings / RAG ---
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 120
    rag_top_k: int = 4
    rag_score_threshold: float = 0.35

    # --- Armazenamento ---
    models_dir: Path = Path("/models")
    storage_dir: Path = Path("/storage")
    training_dir: Path = Path("/training")
    prompt_sets_dir: Path = Path("/app/prompt_sets")
    max_upload_mb: int = 20

    # --- Treino ---
    training_min_free_ram_gb: float = 3.0
    training_allow_cpu: bool = True

    @property
    def adapters_dir(self) -> Path:
        return self.training_dir / "adapters"

    @property
    def checkpoints_dir(self) -> Path:
        return self.training_dir / "checkpoints"

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_dir / "hf"


@lru_cache
def get_settings() -> Settings:
    return Settings()
