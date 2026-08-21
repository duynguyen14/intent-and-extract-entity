"""
dictionary_matcher.py
---------------------
Tìm code trong dictionary dựa trên raw text từ user.

Thứ tự ưu tiên match:
  1. Exact code match         ("PROCESSING" → "PROCESSING")
  2. Exact alias/name match   ("hôm nay" → exact trong aliases list)
  3. Normalized match         ("hom nay" → sau khi bỏ dấu)
  4. Contains match           ("đang trong quá trình xử lý" chứa "xử lý")
  5. AMBIGUOUS nếu ≥2 kết quả cùng score
  6. None nếu không tìm thấy
"""

import logging
import unicodedata
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Text utils
# ------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lowercase + bỏ dấu tiếng Việt + strip khoảng trắng."""
    if not text:
        return ""
    # Bỏ dấu: NFD decompose rồi lọc bỏ combining chars
    nfd = unicodedata.normalize("NFD", text.lower().strip())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


# ------------------------------------------------------------------
# DictionaryMatcher
# ------------------------------------------------------------------

class DictionaryMatcher:

    def __init__(self, registry):
        self.registry = registry

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def match(
        self,
        raw_value: str,
        dict_name: str,
        module_code: str,
        lang: str = "vi",
    ) -> Dict[str, Any]:
        """
        Trả về:
          { "code": "PROCESSING", "matchType": "exact_alias", "rawValue": "đang xử lý" }
          { "code": "AMBIGUOUS_VALUE", "candidates": [...], "rawValue": "..." }
          { "code": None, "rawValue": "..." }
        """
        entries = self.registry.get_dictionary(module_code, dict_name)
        if not entries:
            logger.warning(f"Dictionary '{dict_name}' không tìm thấy trong module '{module_code}'")
            return {"code": None, "rawValue": raw_value, "matchType": "dict_not_found"}

        raw_str = str(raw_value).strip()
        raw_norm = normalize_text(raw_str)

        # --- Pass 1: exact code match ---
        for entry in entries:
            if raw_str == entry.get("code") or raw_norm == normalize_text(entry.get("code", "")):
                return {"code": entry["code"], "matchType": "exact_code", "rawValue": raw_str}

        # --- Pass 2: exact alias / name match (with lang priority) ---
        candidates_pass2 = []
        for entry in entries:
            if self._exact_match(raw_str, raw_norm, entry, lang):
                candidates_pass2.append(entry["code"])

        if len(candidates_pass2) == 1:
            return {"code": candidates_pass2[0], "matchType": "exact_alias", "rawValue": raw_str}
        if len(candidates_pass2) > 1:
            return self._ambiguous(raw_str, candidates_pass2)

        # --- Pass 3: contains match ---
        candidates_pass3 = []
        for entry in entries:
            if self._contains_match(raw_norm, entry, lang):
                candidates_pass3.append(entry["code"])

        if len(candidates_pass3) == 1:
            return {"code": candidates_pass3[0], "matchType": "contains", "rawValue": raw_str}
        if len(candidates_pass3) > 1:
            return self._ambiguous(raw_str, candidates_pass3)

        # --- Not found ---
        logger.debug(f"Không match '{raw_str}' trong dict '{dict_name}'")
        return {"code": None, "rawValue": raw_str, "matchType": "not_found"}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_all_aliases(self, entry: Dict, lang: str) -> List[str]:
        """Lấy tất cả aliases + name theo lang, fallback sang các lang khác."""
        texts = []

        # name
        name = entry.get("name", {})
        for l in [lang, "vi", "en", "zh"]:
            val = name.get(l)
            if val:
                texts.append(val)

        # aliases
        aliases = entry.get("aliases", {})
        for l in [lang, "vi", "en", "zh"]:
            for alias in aliases.get(l, []):
                texts.append(alias)

        # deduplicate giữ thứ tự
        seen = set()
        result = []
        for t in texts:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result

    def _exact_match(self, raw_str: str, raw_norm: str, entry: Dict, lang: str) -> bool:
        for alias in self._get_all_aliases(entry, lang):
            if raw_str == alias or raw_norm == normalize_text(alias):
                return True
        return False

    def _contains_match(self, raw_norm: str, entry: Dict, lang: str) -> bool:
        for alias in self._get_all_aliases(entry, lang):
            alias_norm = normalize_text(alias)
            # raw chứa alias HOẶC alias chứa raw (cho phép user gõ ngắn)
            if alias_norm and (alias_norm in raw_norm or raw_norm in alias_norm):
                return True
        return False

    def _ambiguous(self, raw_str: str, candidates: List[str]) -> Dict:
        return {
            "code": "AMBIGUOUS_VALUE",
            "rawValue": raw_str,
            "matchType": "ambiguous",
            "candidates": candidates,
        }
