"""
normalizer.py
-------------
Orchestrator chính. Kết nối tất cả các module lại.

Flow:
  1. Nhận: text, intent, confidence, raw_entities, module_code, api_key, context
  2. Resolve intent → (module_code, api_key) nếu chưa có
  3. Lookup api_config từ registry
  4. FieldMapper: raw_entities → mapped_args
  5. ValidationEngine: kiểm tra required fields
  6. ResponseBuilder: tạo output chuẩn
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import Registry
from .dictionary_matcher import DictionaryMatcher
from .transform_engine import TransformEngine
from .field_mapper import FieldMapper
from .validation_engine import ValidationEngine
from .response_builder import ResponseBuilder

logger = logging.getLogger(__name__)

# Intent type không có API action
_NON_API_INTENT_TYPES = {"CONSULTING", "OUT_OF_SCOPE", "FALLBACK", "GREETING", "UNKNOWN"}


class Normalizer:

    def __init__(self, data_dir: str):
        self.registry = Registry()
        self.registry.load(data_dir)

        self.dict_matcher = DictionaryMatcher(self.registry)
        self.transform_engine = TransformEngine()
        self.field_mapper = FieldMapper(
            self.registry, self.dict_matcher, self.transform_engine
        )
        self.validation_engine = ValidationEngine()
        self.response_builder = ResponseBuilder()

        logger.info("Normalizer initialized.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        text: str,
        intent: Optional[str],
        confidence: float,
        raw_entities: Dict[str, Any],
        module_code: Optional[str] = None,
        api_key: Optional[str] = None,
        context: Optional[Dict] = None,
        lang: str = "vi",
    ) -> Dict[str, Any]:
        """
        Main entry point.

        Params:
          text         - câu gốc user
          intent       - tên intent từ Rasa
          confidence   - score từ Rasa
          raw_entities - { "passportNo": "C123", "applicationStatus": "đang xử lý", ... }
          module_code  - "VOA" / "EVISA" (optional, tự resolve từ intent nếu không có)
          api_key      - override apiKey (optional)
          context      - { "currentEntityType": "VOA_APPLICATION", "currentEntityIds": [123] }
          lang         - ngôn ngữ ("vi" / "en" / "zh")
        """
        try:
            return self._process_internal(
                text, intent, confidence, raw_entities,
                module_code, api_key, context, lang
            )
        except Exception as e:
            logger.exception(f"Lỗi không xử lý được: {e}")
            return self.response_builder.build_error(
                text, "INTERNAL_ERROR", str(e)
            )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_internal(
        self, text, intent, confidence, raw_entities,
        module_code, api_key, context, lang
    ) -> Dict[str, Any]:

        # --- Step 1: Resolve intent → (module_code, api_key) ---
        if not api_key or not module_code:
            resolved_module, resolved_api = self.registry.resolve_intent(intent)
            module_code = module_code or resolved_module
            api_key = api_key or resolved_api

        # --- Step 2: Kiểm tra có API action không ---
        if not api_key:
            # Không có API → CONSULTING / FALLBACK / OUT_OF_SCOPE
            intent_type = self._guess_intent_type(intent)
            return self.response_builder.build_fallback(
                text=text,
                intent=intent,
                confidence=confidence,
                module_code=module_code,
                intent_type=intent_type,
                raw_entities=raw_entities,
            )

        # --- Step 3: Lấy API config ---
        api_config = self.registry.get_api_config(module_code, api_key)
        if not api_config:
            logger.error(f"Không tìm thấy config cho {module_code}.{api_key}")
            return self.response_builder.build_error(
                text,
                "API_CONFIG_NOT_FOUND",
                f"Không tìm thấy config cho API '{api_key}' trong module '{module_code}'"
            )

        argument_mode: str = api_config.get("argumentMode", "flat_arguments")
        workflow_key: Optional[str] = api_config.get("workflowKey")
        slot_defaults: Dict = api_config.get("slotDefaults", {})

        # --- Step 4: Context injection (cho context_action mode) ---
        enriched_entities = dict(raw_entities)
        if argument_mode == "context_action" and context:
            enriched_entities = self._inject_context(enriched_entities, api_config, context)

        # --- Step 5: Field mapping ---
        map_result = self.field_mapper.map(enriched_entities, api_config, module_code, lang)
        mapped_args: Dict = map_result["mapped"]
        field_errors: List = map_result["errors"]
        mapped_fields: List = map_result["debug"]

        # --- Step 6: Validation ---
        validation = self.validation_engine.validate(mapped_args, api_config, field_errors)

        # --- Step 7: Build response ---
        return self.response_builder.build(
            text=text,
            intent=intent,
            confidence=confidence,
            module_code=module_code,
            api_key=api_key,
            argument_mode=argument_mode,
            workflow_key=workflow_key,
            slot_defaults=slot_defaults,
            mapped_args=mapped_args,
            validation=validation,
            raw_entities=raw_entities,
            mapped_fields=mapped_fields,
        )

    def _inject_context(
        self, entities: Dict, api_config: Dict, context: Dict
    ) -> Dict:
        """
        Với context_action: nếu entity cần thiết chưa có trong Rasa output
        thì lấy từ context (currentEntityIds, workflowSessionId...).
        """
        result = dict(entities)
        fields_config = api_config.get("fields", {})

        # Xác định những field cần id/guid
        id_fields = [k for k in fields_config if k in ("id", "guid", "workflowSessionId")]

        for f in id_fields:
            if f not in result or result[f] is None:
                ids = context.get("currentEntityIds", [])
                if ids:
                    result[f] = ids[0]  # lấy id đầu tiên trong context
                    logger.debug(f"Injected context: {f} = {result[f]}")

        return result

    def _guess_intent_type(self, intent: Optional[str]) -> str:
        if not intent:
            return "UNKNOWN"
        intent_lower = (intent or "").lower()
        if "consulting" in intent_lower:
            return "CONSULTING"
        if "fallback" in intent_lower or "nlu_fallback" in intent_lower:
            return "FALLBACK"
        if "out_of_scope" in intent_lower:
            return "OUT_OF_SCOPE"
        return "UNKNOWN"
