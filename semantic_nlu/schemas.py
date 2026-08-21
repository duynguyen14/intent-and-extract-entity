from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ParseRequest(BaseModel):
    text: str
    message_id: Optional[str] = None
    module_code: Optional[str] = None
    api_key: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    lang: Optional[str] = "vi"


class TopCandidatesParseRequest(ParseRequest):
    top_n: Optional[int] = None


class EntityOnlyRequest(ParseRequest):
    pass


class EntitySpan(BaseModel):
    entity: str
    start: int
    end: int
    value: str
    raw: str


class IntentCandidate(BaseModel):
    label: str
    intent: str
    confidence: float
    moduleCode: Optional[str] = None
    intentType: Optional[str] = None
    apiKey: Optional[str] = None
    rank: int
