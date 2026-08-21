"""
response_builder.py
-------------------
Xây dựng response chuẩn cho tất cả API.

Output format:
{
  "status": "success",
  "data": {
    "text": "...",
    "intent": "...",
    "confidence": 0.99,
    "moduleCode": "VOA",
    "intentType": "API_ACTION",
    "apiKey": "SEARCH_VOA_APPLICATIONS",
    "arguments": { ... },          ← flat_arguments hoặc workflow_slots
    "validation": { "isValid": true, "errors": [] },
    "debug": { "rawEntities": {}, "mappedFields": [] }
  }
}
"""

from typing import Any, Dict, List, Optional


class ResponseBuilder:

    def build(
        self,
        text: str,
        intent: Optional[str],
        confidence: float,
        module_code: Optional[str],
        api_key: Optional[str],
        argument_mode: str,
        workflow_key: Optional[str],
        slot_defaults: Dict[str, Any],
        mapped_args: Dict[str, Any],
        validation: Dict[str, Any],
        raw_entities: Dict[str, Any],
        mapped_fields: List[Dict],
        intent_type: str = "API_ACTION",
    ) -> Dict[str, Any]:

        arguments = self._build_arguments(
            argument_mode, workflow_key, slot_defaults, mapped_args
        )

        return {
            "status": "success",
            "data": {
                "text": text,
                "intent": intent,
                "confidence": round(confidence, 4),
                "moduleCode": module_code,
                "intentType": intent_type,
                "apiKey": api_key,
                "arguments": arguments,
                "validation": validation,
                "debug": {
                    "rawEntities": raw_entities,
                    "mappedFields": mapped_fields,
                },
            },
        }

    def build_fallback(
        self,
        text: str,
        intent: Optional[str],
        confidence: float,
        module_code: Optional[str] = None,
        intent_type: str = "FALLBACK",
        raw_entities: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Dùng cho intent không có API action (CONSULTING, OUT_OF_SCOPE, FALLBACK)."""
        return {
            "status": "success",
            "data": {
                "text": text,
                "intent": intent,
                "confidence": round(confidence, 4),
                "moduleCode": module_code or "GENERAL",
                "intentType": intent_type,
                "apiKey": None,
                "arguments": {},
                "validation": {"isValid": True, "errors": []},
                "debug": {
                    "rawEntities": raw_entities or {},
                    "mappedFields": [],
                },
            },
        }

    def build_error(self, text: str, error_code: str, message: str) -> Dict[str, Any]:
        """Dùng khi có lỗi hệ thống (không parse được, config thiếu...)."""
        return {
            "status": "error",
            "error": {
                "code": error_code,
                "message": message,
            },
            "data": {
                "text": text,
                "intent": None,
                "confidence": 0.0,
                "moduleCode": None,
                "intentType": "ERROR",
                "apiKey": None,
                "arguments": {},
                "validation": {"isValid": False, "errors": []},
                "debug": {"rawEntities": {}, "mappedFields": []},
            },
        }

    # ------------------------------------------------------------------

    def _build_arguments(
        self,
        argument_mode: str,
        workflow_key: Optional[str],
        slot_defaults: Dict[str, Any],
        mapped_args: Dict[str, Any],
    ) -> Dict[str, Any]:

        if argument_mode == "workflow_slots":
            # Merge: defaults bị override bởi mapped_args
            slots = {**slot_defaults, **mapped_args}
            return {
                "workflowKey": workflow_key,
                "slots": slots,
            }

        if argument_mode == "flat_arguments":
            return dict(mapped_args)

        if argument_mode == "context_action":
            return dict(mapped_args)

        # Fallback
        return dict(mapped_args)
