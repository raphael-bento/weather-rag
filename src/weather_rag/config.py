"""Central configuration, read once from environment variables (and `.env`).

Every component imports `settings` from here, so an experiment is fully
described by its `.env` file plus the command line that was run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Location:
    id: str
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Settings:
    # Infrastructure
    kafka_bootstrap: str = _env("KAFKA_BOOTSTRAP", "localhost:9092")
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = _env("QDRANT_COLLECTION", "weather_events")

    # Kafka topics
    topic_alerts: str = "weather.alerts"      # NWS CAP alerts (one message per alert version)
    topic_nowcast: str = "weather.nowcast"    # Open-Meteo 15-min nowcasts (one message per location per slot)
    topic_dlq: str = "weather.dlq"            # messages the indexer could not parse
    topic_partitions: int = 3
    indexer_group: str = "weather-indexer"
    # Kafka message key: "entity" (one key per alert chain / location) or "event_type"
    # (legacy, hot partition; only for experiment 4). See partitioning.py.
    partition_key_strategy: str = _env("PARTITION_KEY", "entity")
    # How long the group waits for a silent indexer before giving its partitions to
    # another member. librdkafka's default (45 s) is also how long a restarted indexer
    # waits after a crash before it gets any partition (see scripts/fault_tolerance.py).
    consumer_session_timeout_ms: int = int(_env("KAFKA_SESSION_TIMEOUT_MS", "10000"))

    # Sources
    nws_user_agent: str = _env("NWS_USER_AGENT", "dsp-weather-rag/0.1 (M2 DS student project)")
    nws_poll_seconds: float = float(_env("NWS_POLL_SECONDS", "30"))
    nowcast_poll_seconds: float = float(_env("NOWCAST_POLL_SECONDS", "300"))
    locations_file: Path = PROJECT_ROOT / _env("LOCATIONS_FILE", "config/locations.yaml")

    # Embeddings / retrieval
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    top_k: int = int(_env("RETRIEVAL_TOP_K", "8"))
    recency_half_life_min: float = float(_env("RECENCY_HALF_LIFE_MIN", "30"))
    w_semantic: float = float(_env("W_SEMANTIC", "1.0"))
    w_recency: float = float(_env("W_RECENCY", "0"))
    w_severity: float = float(_env("W_SEVERITY", "0"))

    # Generation
    llm_backend: str = _env("LLM_BACKEND", "anthropic")
    llm_model: str = _env("LLM_MODEL", "claude-haiku-5-5")
    llm_effort: str = _env("LLM_EFFORT", "low")
    ollama_url: str = _env("OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "qwen3:8b")

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    seed: int = int(_env("SEED", "42"))

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def metrics_dir(self) -> Path:
        return self.data_dir / "metrics"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"


settings = Settings()


def load_locations(path: Path | None = None) -> list[Location]:
    path = path or settings.locations_file
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Location(**loc) for loc in raw["locations"]]
