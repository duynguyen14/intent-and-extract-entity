"""
transform_engine.py
-------------------
Xử lý tất cả các loại transform:

  copy            → giữ nguyên giá trị
  number          → tách số từ string ("30 ngày" → "30")
  boolean         → "có"/"không" → True/False
  date_ddMMyyyy   → parse ngày → format dd/MM/yyyy
  date_range      → relative date → { from: "dd/MM/yyyy", to: "dd/MM/yyyy" }
  array_string    → list → "A,B,C"
"""

import logging
import re
import unicodedata
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _norm(text: str) -> str:
    """Lowercase + bỏ dấu."""
    nfd = unicodedata.normalize("NFD", text.lower().strip())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def _fmt(d: date) -> str:
    """Định dạng date → dd/MM/yyyy."""
    return d.strftime("%d/%m/%Y")


def _week_bounds(ref: date) -> Tuple[date, date]:
    """Thứ Hai → Chủ Nhật của tuần chứa ref."""
    start = ref - timedelta(days=ref.weekday())  # Monday
    end = start + timedelta(days=6)              # Sunday
    return start, end


def _month_bounds(year: int, month: int) -> Tuple[date, date]:
    import calendar
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


# ------------------------------------------------------------------
# Date range patterns (Vietnamese)
# ------------------------------------------------------------------

# Exact string → resolver key
_EXACT_DATE_PATTERNS: Dict[str, str] = {
    # hôm nay
    "hom nay": "TODAY", "ngay hom nay": "TODAY", "nay": "TODAY",
    # hôm qua
    "hom qua": "YESTERDAY", "ngay qua": "YESTERDAY", "ngay hom qua": "YESTERDAY",
    # hôm kia
    "hom kia": "DAY_BEFORE", "ngay kia": "DAY_BEFORE", "ngay hom kia": "DAY_BEFORE",
    # tuần này
    "tuan nay": "THIS_WEEK", "trong tuan": "THIS_WEEK", "tuan nay": "THIS_WEEK",
    # tuần trước
    "tuan truoc": "LAST_WEEK", "tuan qua": "LAST_WEEK",
    # tháng này
    "thang nay": "THIS_MONTH", "trong thang": "THIS_MONTH",
    # tháng trước
    "thang truoc": "LAST_MONTH", "thang qua": "LAST_MONTH",
    # năm nay
    "nam nay": "THIS_YEAR", "trong nam": "THIS_YEAR", "nam nay": "THIS_YEAR",
    # năm trước
    "nam truoc": "LAST_YEAR", "nam qua": "LAST_YEAR",
}

# Regex → resolver key + n extractor
_REGEX_DATE_PATTERNS = [
    # "7 ngày qua/trước/gần đây"
    (re.compile(r"(\d+)\s*ngay\s*(truoc|qua|gan day|nay)?"), "LAST_N_DAYS"),
    # "2 tuần qua/trước"
    (re.compile(r"(\d+)\s*tuan\s*(truoc|qua)?"), "LAST_N_WEEKS"),
    # "3 tháng qua/trước"
    (re.compile(r"(\d+)\s*thang\s*(truoc|qua)?"), "LAST_N_MONTHS"),
    # "2 năm qua/trước"
    (re.compile(r"(\d+)\s*nam\s*(truoc|qua)?"), "LAST_N_YEARS"),
]


def _resolve_date_pattern(key: str, n: int, today: date) -> Tuple[date, date]:
    """Chuyển resolver key → (from_date, to_date)."""
    if key == "TODAY":
        return today, today
    if key == "YESTERDAY":
        d = today - timedelta(days=1)
        return d, d
    if key == "DAY_BEFORE":
        d = today - timedelta(days=2)
        return d, d
    if key == "THIS_WEEK":
        return _week_bounds(today)
    if key == "LAST_WEEK":
        last_monday = today - timedelta(days=today.weekday() + 7)
        return _week_bounds(last_monday)
    if key == "THIS_MONTH":
        return _month_bounds(today.year, today.month)
    if key == "LAST_MONTH":
        first_this = date(today.year, today.month, 1)
        last_month_end = first_this - timedelta(days=1)
        return _month_bounds(last_month_end.year, last_month_end.month)
    if key == "THIS_YEAR":
        return date(today.year, 1, 1), today
    if key == "LAST_YEAR":
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if key == "LAST_N_DAYS":
        return today - timedelta(days=n - 1), today
    if key == "LAST_N_WEEKS":
        return today - timedelta(weeks=n), today
    if key == "LAST_N_MONTHS":
        # Trừ n tháng
        month = today.month - n
        year = today.year
        while month <= 0:
            month += 12
            year -= 1
        start, _ = _month_bounds(year, month)
        return start, today
    if key == "LAST_N_YEARS":
        return date(today.year - n, 1, 1), today
    return today, today


# ------------------------------------------------------------------
# Boolean patterns
# ------------------------------------------------------------------

_TRUE_WORDS = {"co", "roi", "dung", "yes", "true", "1", "duoc"}
_FALSE_WORDS = {"khong", "chua", "sai", "no", "false", "0", "khong co"}


# ------------------------------------------------------------------
# Date format parsers
# ------------------------------------------------------------------

_DATE_FORMATS = [
    "%d/%m/%Y",   # 01/09/2026
    "%d-%m-%Y",   # 01-09-2026
    "%Y-%m-%d",   # 2026-09-01
    "%d/%m/%y",   # 01/09/26
    "%d.%m.%Y",   # 01.09.2026
]


def _parse_date(raw: str) -> Optional[date]:
    raw = raw.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


# ------------------------------------------------------------------
# TransformEngine
# ------------------------------------------------------------------

class TransformEngine:

    def apply(
        self,
        raw_value: Any,
        transform_type: str,
        today: Optional[date] = None,
    ) -> Any:
        """
        Áp dụng transform lên raw_value.
        Trả về giá trị đã transform, hoặc dict {"from": ..., "to": ...} với date_range.
        """
        if today is None:
            today = date.today()

        t = transform_type.lower()

        if t == "copy":
            return self._copy(raw_value)
        if t == "number":
            return self._number(raw_value)
        if t == "boolean":
            return self._boolean(raw_value)
        if t == "date_ddmmyyyy":
            return self._date_ddMMyyyy(raw_value)
        if t == "date_range":
            return self._date_range(raw_value, today)
        if t == "array_string":
            return self._array_string(raw_value)
        if t == "date_iso":
            return self._date_iso(raw_value)

        logger.warning(f"Transform không xác định: '{transform_type}'")
        return raw_value

    # ------------------------------------------------------------------

    def _copy(self, raw: Any) -> Any:
        return raw

    def _number(self, raw: Any) -> Optional[str]:
        """Tách số đầu tiên từ chuỗi. '30 ngày' → '30'."""
        raw_str = str(raw)
        m = re.search(r"\d+", raw_str)
        if m:
            return m.group()
        logger.debug(f"Không tìm thấy số trong: '{raw_str}'")
        return None

    def _boolean(self, raw: Any) -> bool:
        norm = _norm(str(raw))
        if norm in _TRUE_WORDS:
            return True
        if norm in _FALSE_WORDS:
            return False
        # default: nếu có nội dung → True
        return bool(str(raw).strip())

    def _date_ddMMyyyy(self, raw: Any) -> Optional[str]:
        """Parse ngày cụ thể → 'dd/MM/yyyy'."""
        d = _parse_date(str(raw))
        if d:
            return _fmt(d)
        logger.debug(f"Không parse được ngày: '{raw}'")
        return str(raw)  # giữ nguyên nếu không parse được

    def _date_iso(self, raw: Any) -> Optional[str]:
        """Parse ngày → ISO format 'yyyy-MM-dd'."""
        d = _parse_date(str(raw))
        if d:
            return d.isoformat()
        return str(raw)

    def _date_range(self, raw: Any, today: date) -> Dict[str, str]:
        """
        Relative date string → {"from": "dd/MM/yyyy", "to": "dd/MM/yyyy"}
        """
        raw_str = str(raw).strip().upper()
        
        # --- Pass 0: Xử lý nếu raw là MÃ CODE từ Dictionary (VD: LAST_7_DAYS, TODAY) ---
        if raw_str in ["TODAY", "YESTERDAY", "DAY_BEFORE", "THIS_WEEK", "LAST_WEEK", 
                       "THIS_MONTH", "LAST_MONTH", "THIS_YEAR", "LAST_YEAR"]:
            from_d, to_d = _resolve_date_pattern(raw_str, 0, today)
            return {"from": _fmt(from_d), "to": _fmt(to_d)}
            
        m_code = re.match(r"LAST_(\d+)_(DAYS|WEEKS|MONTHS|YEARS)", raw_str)
        if m_code:
            n = int(m_code.group(1))
            unit = m_code.group(2)
            key = f"LAST_N_{unit}"
            from_d, to_d = _resolve_date_pattern(key, n, today)
            return {"from": _fmt(from_d), "to": _fmt(to_d)}

        # --- Pass 1 & 2: Xử lý nếu raw là text Tiếng Việt (hom nay, 7 ngay qua) ---
        norm = _norm(str(raw).strip())

        # Pass 1: exact pattern map
        key = _EXACT_DATE_PATTERNS.get(norm)
        if key:
            from_d, to_d = _resolve_date_pattern(key, 0, today)
            return {"from": _fmt(from_d), "to": _fmt(to_d)}

        # Pass 2: regex patterns
        for pattern, resolver_key in _REGEX_DATE_PATTERNS:
            m = pattern.search(norm)
            if m:
                n = int(m.group(1))
                from_d, to_d = _resolve_date_pattern(resolver_key, n, today)
                return {"from": _fmt(from_d), "to": _fmt(to_d)}

        # Pass 3: thử parse ngày cụ thể (VD: user nhập "01/08/2026")
        d = _parse_date(str(raw).strip())
        if d:
            return {"from": _fmt(d), "to": _fmt(d)}

        # Không nhận ra → trả raw để debug
        logger.warning(f"Không resolve được date range: '{str(raw)}'")
        return {"from": str(raw), "to": str(raw)}

    def _array_string(self, raw: Any) -> str:
        """List → comma-separated string."""
        if isinstance(raw, list):
            return ",".join(str(v) for v in raw)
        return str(raw)
