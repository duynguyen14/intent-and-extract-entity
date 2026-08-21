"""
field_mapper.py
---------------
Map raw_entities (từ Rasa) → backend arguments theo config của từng API.

Logic:
  for each (entity_name, raw_value) in raw_entities:
    find field_config in api_config.fields matching entity_name
    if field has "dictionary" → DictionaryMatcher.match()
    if field has "transform"  → TransformEngine.apply()
    if field has both         → dictionary first, then transform (hiếm)
    target có thể là string hoặc list[str] (ví dụ date_range → 2 fields)
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class FieldMapper:

    def __init__(self, registry, dict_matcher, transform_engine):
        self.registry = registry
        self.dict_matcher = dict_matcher
        self.transform_engine = transform_engine

    def map(
        self,
        raw_entities: Dict[str, Any],
        api_config: Dict[str, Any],
        module_code: str,
        lang: str = "vi",
    ) -> Dict[str, Any]:
        """
        Trả về:
        {
          "mapped": { "status_": "PROCESSING", "fromCreatedDate": "15/08/2026" },
          "debug":  [ { "entity": "applicationStatus", "raw": "đang xử lý", ... } ],
          "errors": [ { "entity": "...", "reason": "..." } ]
        }
        """
        fields_config: Dict[str, Any] = api_config.get("fields", {})
        mapped: Dict[str, Any] = {}
        debug: List[Dict] = []
        errors: List[Dict] = []

        for entity_name, raw_value in raw_entities.items():
            # Bỏ qua entity name là None (Rasa đôi khi trả None)
            if entity_name is None:
                continue
            if raw_value is None:
                continue

            # --- Xử lý khi Rasa extract ra list cho cùng 1 entity ---
            # VD: numberDaysTemporaryStay = ["ngày", "15"] → chọn "15"
            if isinstance(raw_value, list):
                raw_value = self._pick_best_from_list(raw_value)


            field_conf = fields_config.get(entity_name)
            if not field_conf:
                # Entity Rasa bắt được nhưng API không cần → bỏ qua
                logger.debug(f"Entity '{entity_name}' không có trong field config của API → skip")
                continue

            target = field_conf.get("target")
            dictionary = field_conf.get("dictionary")
            transform = field_conf.get("transform")

            # --- Bước 1: Dictionary lookup ---
            resolved_value = raw_value
            dict_result = None

            if dictionary:
                dict_result = self.dict_matcher.match(
                    str(raw_value), dictionary, module_code, lang
                )
                if dict_result["code"] == "AMBIGUOUS_VALUE":
                    errors.append({
                        "entity": entity_name,
                        "reason": "AMBIGUOUS_VALUE",
                        "rawValue": raw_value,
                        "candidates": dict_result.get("candidates", []),
                    })
                    debug.append({
                        "entity": entity_name,
                        "raw": raw_value,
                        "dictionary": dictionary,
                        "dictResult": dict_result,
                        "transform": transform,
                        "target": target,
                        "value": None,
                    })
                    continue  # skip field này, không map
                elif dict_result["code"] is None:
                    errors.append({
                        "entity": entity_name,
                        "reason": "DICT_NOT_MATCHED",
                        "rawValue": raw_value,
                        "dictionary": dictionary,
                    })
                    debug.append({
                        "entity": entity_name,
                        "raw": raw_value,
                        "dictionary": dictionary,
                        "dictResult": dict_result,
                        "transform": transform,
                        "target": target,
                        "value": None,
                    })
                    continue  # skip field này, không đưa giá trị sai từ điển vào arguments
                else:
                    resolved_value = dict_result["code"]

            # --- Bước 2: Transform ---
            if transform:
                transformed = self.transform_engine.apply(resolved_value, transform)

                # date_range trả về dict {"from": ..., "to": ...}
                # target phải là list[str] với 2 phần tử
                if isinstance(transformed, dict) and isinstance(target, list):
                    keys = list(transformed.values())
                    for i, t_key in enumerate(target):
                        if i < len(keys):
                            mapped[t_key] = keys[i]
                    debug.append({
                        "entity": entity_name,
                        "raw": raw_value,
                        "transform": transform,
                        "targets": target,
                        "values": transformed,
                    })
                    continue
                else:
                    resolved_value = transformed

            # --- Bước 3: Gán vào target ---
            if isinstance(target, list):
                # Nếu target là list nhưng transform không trả dict → gán hết
                for t_key in target:
                    mapped[t_key] = resolved_value
            elif isinstance(target, str):
                mapped[target] = resolved_value
            else:
                logger.warning(f"target không hợp lệ cho entity '{entity_name}': {target}")

            debug.append({
                "entity": entity_name,
                "raw": raw_value,
                "dictionary": dictionary,
                "dictResult": dict_result,
                "transform": transform,
                "target": target,
                "value": resolved_value,
            })

        return {"mapped": mapped, "debug": debug, "errors": errors}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_best_from_list(values: list) -> str:
        """
        Khi Rasa extract cùng 1 entity thành nhiều giá trị (list),
        chọn ra giá trị tốt nhất để dùng.

        Ví dụ:
          ["ngày", "15"]   → "15"   (số nguyên ưu tiên)
          ["hôm", "nay"]   → "hôm nay"  (join nếu không có số)
          ["30"]           → "30"
          ["du lịch", "4"] → "4"    (số ưu tiên)
        """
        import re

        str_values = [str(v).strip() for v in values if v is not None and str(v).strip()]

        if not str_values:
            return ""

        # Ưu tiên 1: phần tử là số nguyên thuần
        pure_numbers = [v for v in str_values if re.match(r"^\d+$", v)]
        if pure_numbers:
            # Lấy số lớn nhất (VD: ["1", "15"] → "15")
            return max(pure_numbers, key=lambda x: int(x))

        # Ưu tiên 2: phần tử dài nhất (thường là cụm nghĩa nhất)
        longest = max(str_values, key=len)
        if len(longest) > 2:
            return longest

        # Fallback: join tất cả
        return " ".join(str_values)
