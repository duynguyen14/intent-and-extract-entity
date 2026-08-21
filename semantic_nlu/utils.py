from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


logger = logging.getLogger(__name__)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def clamp_top_n(value: Optional[int], default: int, max_value: int) -> int:
    if value is None:
        value = default
    return max(1, min(int(value), max_value))


def collect_raw_entities(entities: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    raw_entities: Dict[str, Any] = {}
    for ent in entities:
        name = ent.get("entity")
        value = ent.get("raw") or ent.get("value")
        if not name or value is None:
            continue
        if name in raw_entities:
            existing = raw_entities[name]
            if isinstance(existing, list):
                if value not in existing:
                    existing.append(value)
            elif existing != value:
                raw_entities[name] = [existing, value]
        else:
            raw_entities[name] = value
    return raw_entities


def find_first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None
