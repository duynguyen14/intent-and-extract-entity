"""
validation_engine.py
--------------------
Kiểm tra mapped arguments có đủ required fields không.

Hỗ trợ 2 kiểu:
  requiredFields  → TẤT CẢ phải có
  requiredAnyOf   → ÍT NHẤT 1 phải có
"""

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class ValidationEngine:

    def validate(
        self,
        mapped_args: Dict[str, Any],
        api_config: Dict[str, Any],
        field_errors: List[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Trả về:
        {
          "isValid": True/False,
          "errors": [
            { "code": "MISSING_REQUIRED_FIELD", "field": "passportNo" },
            { "code": "MISSING_REQUIRED_ANY_OF", "fields": ["passportNo", "id"] },
            { "code": "AMBIGUOUS_VALUE", "field": "...", ... }
          ]
        }
        """
        errors: List[Dict] = []

        # --- Lỗi từ field mapper (ambiguous, dict not matched) ---
        for fe in (field_errors or []):
            reason = fe.get("reason", "UNKNOWN")
            if reason == "AMBIGUOUS_VALUE":
                errors.append({
                    "code": "AMBIGUOUS_VALUE",
                    "field": fe.get("entity"),
                    "rawValue": fe.get("rawValue"),
                    "candidates": fe.get("candidates", []),
                })
            elif reason == "DICT_NOT_MATCHED":
                errors.append({
                    "code": "INVALID_DICTIONARY_VALUE",
                    "field": fe.get("entity"),
                    "rawValue": fe.get("rawValue"),
                    "dictionary": fe.get("dictionary"),
                    "message": f"Giá trị '{fe.get('rawValue')}' không thuộc danh mục '{fe.get('dictionary')}'",
                })

        # --- requiredFields: tất cả phải có ---
        for field in api_config.get("requiredFields", []):
            val = mapped_args.get(field)
            if val is None or val == "":
                errors.append({
                    "code": "MISSING_REQUIRED_FIELD",
                    "field": field,
                })

        # --- requiredAnyOf: ít nhất 1 phải có ---
        any_of: List[str] = api_config.get("requiredAnyOf", [])
        if any_of:
            has_any = any(
                mapped_args.get(f) not in (None, "")
                for f in any_of
            )
            if not has_any:
                errors.append({
                    "code": "MISSING_REQUIRED_ANY_OF",
                    "fields": any_of,
                    "message": f"Cần có ít nhất 1 trong: {any_of}",
                })

        return {
            "isValid": len(errors) == 0,
            "errors": errors,
        }
