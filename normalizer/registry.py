"""
registry.py
-----------
Load tất cả JSON config từ data_goc/ và xây dựng registry dùng chung.

Structure trong registry:
{
  "VOA": {
    "dictionaries": { "VOA_STATUS": [...], "PRIORITY": [...], ... },
    "apiMappings":  { "PREPARE_CREATE_VOA_APPLICATION": {...}, ... }
  },
  "EVISA": { ... }
}
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class Registry:
    def __init__(self):
        # moduleCode -> { dictionaries: {...}, apiMappings: {...} }
        self._modules: Dict[str, Dict[str, Any]] = {}

        # intent -> (moduleCode, apiKey)
        self._intent_to_api: Dict[str, Tuple[str, str]] = {}

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self, data_dir: str) -> None:
        """Đọc tất cả *.json trong data_dir và đăng ký vào registry."""
        data_path = Path(data_dir)
        json_files = list(data_path.glob("*.json"))

        if not json_files:
            logger.warning(f"Không tìm thấy file JSON nào trong: {data_dir}")
            return

        for file_path in json_files:
            try:
                self._load_file(file_path)
            except Exception as e:
                logger.error(f"Lỗi khi load {file_path.name}: {e}")

        logger.info(
            f"Registry loaded: {list(self._modules.keys())} "
            f"| {len(self._intent_to_api)} intent mappings"
        )

    def _load_file(self, file_path: Path) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        module_code: str = data.get("module", file_path.stem.upper())

        # Gộp tất cả keys có dạng dict chứa list (dictionaries, dictionaries_status, ...)
        combined_dicts: Dict[str, List] = {}
        for key, value in data.items():
            if key in ("module", "version", "apiMappings"):
                continue
            if isinstance(value, dict):
                # Mỗi sub-key là 1 dictionary (list of entries)
                for dict_name, entries in value.items():
                    if isinstance(entries, list):
                        combined_dicts[dict_name] = entries

        api_mappings: Dict[str, Any] = data.get("apiMappings", {})

        self._modules[module_code] = {
            "dictionaries": combined_dicts,
            "apiMappings": api_mappings,
        }

        # Build intent → (moduleCode, apiKey) map
        for api_key, api_conf in api_mappings.items():
            intent = api_conf.get("intent")
            if intent:
                self._intent_to_api[intent] = (module_code, api_key)

        logger.info(
            f"Loaded module '{module_code}': "
            f"{len(combined_dicts)} dicts, {len(api_mappings)} APIs"
        )

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def get_api_config(self, module_code: str, api_key: str) -> Optional[Dict]:
        """Trả về config của 1 API, hoặc None nếu không tìm thấy."""
        module = self._modules.get(module_code)
        if not module:
            return None
        return module["apiMappings"].get(api_key)

    def get_dictionary(self, module_code: str, dict_name: str) -> List[Dict]:
        """Trả về danh sách entries của 1 dictionary."""
        module = self._modules.get(module_code)
        if not module:
            return []
        # Tìm trong module trước, fallback sang tất cả modules
        result = module["dictionaries"].get(dict_name)
        if result is not None:
            return result
        # Shared dict (VD: RESULT_STATUS có thể ở module khác)
        for mod in self._modules.values():
            result = mod["dictionaries"].get(dict_name)
            if result is not None:
                return result
        return []

    def resolve_intent(self, intent: str) -> Tuple[Optional[str], Optional[str]]:
        """intent -> (moduleCode, apiKey). Trả (None, None) nếu không tìm thấy."""
        return self._intent_to_api.get(intent, (None, None))

    def list_modules(self) -> List[str]:
        return list(self._modules.keys())

    def list_apis(self, module_code: str) -> List[str]:
        module = self._modules.get(module_code, {})
        return list(module.get("apiMappings", {}).keys())
