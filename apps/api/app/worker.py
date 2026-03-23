from __future__ import annotations

import time

from .artifacts import ArtifactManager
from .config import get_settings
from .runner import process_next_queued_run_once
from .storage import build_store


def run_worker() -> None:
    settings = get_settings()
    store = build_store(settings.db_url)
    artifacts = ArtifactManager(settings.data_dir)

    while True:
        processed = process_next_queued_run_once(store=store, artifacts=artifacts)
        if not processed:
            time.sleep(0.5)


if __name__ == "__main__":
    run_worker()
