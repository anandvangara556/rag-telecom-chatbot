"""Append-only JSONL interaction + feedback log (FR-05a)."""
import json
import threading
from datetime import datetime, timezone

import config

_lock = threading.Lock()


def log_event(event: dict) -> None:
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    event = {"ts": datetime.now(timezone.utc).isoformat(), **event}
    with _lock, open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
