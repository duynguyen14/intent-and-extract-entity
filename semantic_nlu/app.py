from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .intent_model import IntentModel
from .ner_model import NerModel
from .normalizer_adapter import NormalizerAdapter
from .schemas import EntityOnlyRequest, ParseRequest, TopCandidatesParseRequest
from .utils import clamp_top_n

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("semantic_nlu")

intent_model: Optional[IntentModel] = None
ner_model: Optional[NerModel] = None
normalizer: Optional[NormalizerAdapter] = None


def resolve_device() -> torch.device:
    if settings.device.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(settings.device)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global intent_model, ner_model, normalizer

    device = resolve_device()
    logger.info("Semantic NLU starting. Device=%s", device)

    logger.info("Loading normalizer data from: %s", settings.data_dir)
    normalizer = NormalizerAdapter(str(settings.data_dir))

    intent_model = IntentModel(settings.intent_model_dir, device)
    if settings.load_intent_model:
        intent_model.load()
    else:
        intent_model.ready = False
        intent_model.error = "Intent model loading disabled by SEMANTIC_NLU_LOAD_INTENT_MODEL=false."

    ner_model = NerModel(settings.ner_model_dir, device)
    if settings.load_ner_model:
        ner_model.load()
    else:
        ner_model.ready = False
        ner_model.error = "NER model loading disabled by SEMANTIC_NLU_LOAD_NER_MODEL=false."

    yield

    logger.info("Semantic NLU shutting down.")


app = FastAPI(
    title="Semantic NLU API",
    description="Intent candidate + NER entity extractor with Rasa-compatible response schema.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_text(text: str) -> None:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")


def ensure_intent_ready() -> IntentModel:
    if not intent_model or not intent_model.ready:
        raise HTTPException(
            status_code=503,
            detail=f"Intent model chưa sẵn sàng: {intent_model.error if intent_model else 'not initialized'}",
        )
    return intent_model


def ensure_ner_ready() -> NerModel:
    if not ner_model or not ner_model.ready:
        raise HTTPException(
            status_code=503,
            detail=f"NER model chưa sẵn sàng: {ner_model.error if ner_model else 'not initialized'}",
        )
    return ner_model


def ensure_normalizer_ready() -> NormalizerAdapter:
    if not normalizer:
        raise HTTPException(status_code=503, detail="Normalizer chưa sẵn sàng")
    return normalizer


def normalize_candidate(
    text: str,
    candidate: Any,
    raw_entities: Dict[str, Any],
    context: Optional[Dict[str, Any]],
    lang: Optional[str],
    module_code_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> Dict[str, Any]:
    candidate_api_key = api_key_override or candidate.apiKey
    candidate_module_code = module_code_override or candidate.moduleCode
    if not candidate_api_key:
        return {
            "normalizerStatus": "success",
            "intent": candidate.intent,
            "confidence": candidate.confidence,
            "moduleCode": candidate_module_code or "GENERAL",
            "intentType": candidate.intentType or "UNKNOWN",
            "apiKey": None,
            "arguments": {},
            "validation": {"isValid": True, "errors": []},
            "debug": {
                "rawEntities": raw_entities,
                "mappedFields": [],
            },
            "error": None,
        }

    n = ensure_normalizer_ready()
    result = n.normalize(
        text=text,
        intent=candidate.intent,
        confidence=candidate.confidence,
        raw_entities=raw_entities,
        module_code=candidate_module_code,
        api_key=candidate_api_key,
        context=context,
        lang=lang or "vi",
    )
    data = result.get("data", {})
    return {
        "normalizerStatus": result.get("status"),
        "intent": data.get("intent", candidate.intent),
        "confidence": data.get("confidence", candidate.confidence),
        "moduleCode": data.get("moduleCode", candidate.moduleCode),
        "intentType": data.get("intentType", candidate.intentType),
        "apiKey": data.get("apiKey", candidate.apiKey),
        "arguments": data.get("arguments", {}),
        "validation": data.get("validation", {"isValid": True, "errors": []}),
        "debug": data.get("debug", {}),
        "error": result.get("error"),
    }


def fallback_candidate_from_override(request: ParseRequest):
    class Candidate:
        intent = None
        confidence = 0.0
        moduleCode = request.module_code
        intentType = "API_ACTION" if request.api_key else "UNKNOWN"
        apiKey = request.api_key

    return Candidate()


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": str(resolve_device()),
        "cudaAvailable": torch.cuda.is_available(),
        "normalizer": normalizer is not None,
        "intentModel": {
            "ready": bool(intent_model and intent_model.ready),
            "dir": str(settings.intent_model_dir),
            "error": None if not intent_model else intent_model.error,
        },
        "nerModel": {
            "ready": bool(ner_model and ner_model.ready),
            "dir": str(settings.ner_model_dir),
            "error": None if not ner_model else ner_model.error,
        },
    }


@app.post("/model/parse")
@app.post("/api/v1/parse")
async def parse_text(request: ParseRequest) -> Dict[str, Any]:
    ensure_text(request.text)
    model = ensure_intent_ready()
    extractor = ensure_ner_ready()

    candidates = model.predict(request.text, top_n=1)
    top = candidates[0]
    ner_result = extractor.extract(request.text)
    normalized = normalize_candidate(
        text=request.text,
        candidate=top,
        raw_entities=ner_result["rawEntities"],
        context=request.context,
        lang=request.lang,
        module_code_override=request.module_code,
        api_key_override=request.api_key,
    )

    # Keep Rasa-compatible top-level shape.
    if normalized.get("normalizerStatus") == "success":
        return {
            "status": "success",
            "data": {
                **{
                    "text": request.text,
                    "entities": ner_result["entities"],
                    "rawEntities": ner_result["rawEntities"],
                },
                **{
                    k: v
                    for k, v in normalized.items()
                    if k not in ("normalizerStatus", "error")
                },
            },
        }
    return {
        "status": normalized.get("normalizerStatus", "error"),
        "error": normalized.get("error"),
        "data": {
            "text": request.text,
            "entities": ner_result["entities"],
            "rawEntities": ner_result["rawEntities"],
        },
    }


@app.post("/api/v1/parse/top-candidates")
async def parse_top_candidates(request: TopCandidatesParseRequest) -> Dict[str, Any]:
    ensure_text(request.text)
    model = ensure_intent_ready()
    extractor = ensure_ner_ready()

    top_n = clamp_top_n(request.top_n, settings.top_n, settings.max_top_n)
    candidates = model.predict(request.text, top_n=top_n)
    ner_result = extractor.extract(request.text)

    normalized_candidates: List[Dict[str, Any]] = []
    for candidate in candidates:
        normalized = normalize_candidate(
            text=request.text,
            candidate=candidate,
            raw_entities=ner_result["rawEntities"],
            context=request.context,
            lang=request.lang,
            module_code_override=request.module_code,
            api_key_override=request.api_key,
        )
        normalized["rank"] = candidate.rank
        normalized_candidates.append(normalized)

    top = candidates[0]
    return {
        "status": "success",
        "data": {
            "text": request.text,
            "intent": top.intent,
            "confidence": top.confidence,
            "entities": ner_result["entities"],
            "rawEntities": ner_result["rawEntities"],
            "topCandidates": normalized_candidates,
            "rasa": {
                "intentRanking": [
                    {
                        "name": c.intent,
                        "confidence": c.confidence,
                    }
                    for c in candidates
                ],
            },
            "provider": "SEMANTIC_NLU",
        },
    }


@app.post("/api/v1/entities/extract")
@app.post("/api/v1/extract-entities")
async def extract_entities(request: EntityOnlyRequest) -> Dict[str, Any]:
    ensure_text(request.text)
    extractor = ensure_ner_ready()
    ner_result = extractor.extract(request.text)

    mapped_data: Dict[str, Any] = {}
    if request.api_key or request.module_code:
        candidate = fallback_candidate_from_override(request)
        normalized = normalize_candidate(
            text=request.text,
            candidate=candidate,
            raw_entities=ner_result["rawEntities"],
            context=request.context,
            lang=request.lang,
            module_code_override=request.module_code,
            api_key_override=request.api_key,
        )
        mapped_data = {
            "moduleCode": normalized.get("moduleCode", request.module_code),
            "apiKey": normalized.get("apiKey", request.api_key),
            "arguments": normalized.get("arguments", {}),
            "validation": normalized.get("validation", {"isValid": True, "errors": []}),
            "mappedFields": normalized.get("debug", {}).get("mappedFields", []),
        }

    return {
        "status": "success",
        "data": {
            "text": request.text,
            "entities": ner_result["entities"],
            "rawEntities": ner_result["rawEntities"],
            "moduleCode": mapped_data.get("moduleCode", request.module_code),
            "apiKey": mapped_data.get("apiKey", request.api_key),
            "arguments": mapped_data.get("arguments", {}),
            "validation": mapped_data.get("validation", {"isValid": True, "errors": []}),
            "debug": {
                "mappedFields": mapped_data.get("mappedFields", []),
            },
            "provider": "SEMANTIC_NLU",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Semantic NLU API server")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    args = parser.parse_args()
    uvicorn.run("semantic_nlu.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
