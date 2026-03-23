from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_url: str
    data_dir: Path
    sse_poll_seconds: float



def get_settings() -> Settings:
    data_dir = Path(os.getenv("RL_ATLAS_DATA_DIR", "data")).resolve()
    db_url = os.getenv("RL_ATLAS_DB_URL", f"sqlite:///{data_dir / 'atlas.db'}")
    sse_poll_seconds = float(os.getenv("RL_ATLAS_SSE_POLL_SECONDS", "0.5"))
    return Settings(db_url=db_url, data_dir=data_dir, sse_poll_seconds=sse_poll_seconds)
