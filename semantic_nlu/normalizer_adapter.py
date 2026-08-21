from __future__ import annotations

from typing import Any, Dict, Optional

from normalizer import Normalizer


class NormalizerAdapter:
    def __init__(self, data_dir: str):
        self.normalizer = Normalizer(data_dir)

    def normalize(
        self,
        text: str,
        intent: Optional[str],
        confidence: float,
        raw_entities: Dict[str, Any],
        module_code: Optional[str],
        api_key: Optional[str],
        context: Optional[Dict[str, Any]],
        lang: str,
    ) -> Dict[str, Any]:
        return self.normalizer.process(
            text=text,
            intent=intent,
            confidence=confidence,
            raw_entities=raw_entities,
            module_code=module_code,
            api_key=api_key,
            context=context,
            lang=lang or "vi",
        )
