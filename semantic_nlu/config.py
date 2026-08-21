from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


class Settings:
    host: str = os.getenv("SEMANTIC_NLU_HOST", "0.0.0.0")
    port: int = int(os.getenv("SEMANTIC_NLU_PORT", "5006"))

    data_dir: Path = Path(os.getenv("SEMANTIC_NLU_DATA_DIR", ROOT_DIR / "data_goc"))
    intent_model_dir: Path = Path(
        os.getenv("SEMANTIC_NLU_INTENT_MODEL_DIR", ROOT_DIR / "models" / "intent")
    )
    ner_model_dir: Path = Path(
        os.getenv("SEMANTIC_NLU_NER_MODEL_DIR", ROOT_DIR / "models" / "ner")
    )

    top_n: int = int(os.getenv("SEMANTIC_NLU_TOP_N_CANDIDATES", "3"))
    max_top_n: int = int(os.getenv("SEMANTIC_NLU_MAX_TOP_N_CANDIDATES", "10"))
    device: str = os.getenv("SEMANTIC_NLU_DEVICE", "auto")

    load_intent_model: bool = os.getenv("SEMANTIC_NLU_LOAD_INTENT_MODEL", "true").lower() == "true"
    load_ner_model: bool = os.getenv("SEMANTIC_NLU_LOAD_NER_MODEL", "true").lower() == "true"


settings = Settings()
