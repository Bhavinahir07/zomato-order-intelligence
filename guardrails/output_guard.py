import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "helpcenter.example.com",
    "support.example.com",
    "status.example.com",
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
MOBILE_10_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)")
CARD_16_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){15}\d(?!\d)")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
BARE_URL_RE = re.compile(r"(?<!\]\()(?<!\()\bhttps?://[^\s<>)\]]+")


def _is_allowed_url(url: str) -> bool:
    parsed = urlparse(url.strip().rstrip(".,;!?"))
    host = (parsed.hostname or "").lower().removeprefix("www.")
    return host in ALLOWED_DOMAINS


def _digits_only(match_text: str) -> str:
    return re.sub(r"\D", "", match_text)


def mask_pii(text: str) -> str:
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", text)

    def _card_sub(m: re.Match) -> str:
        digits = _digits_only(m.group(0))
        return "[REDACTED_CARD]" if len(digits) == 16 else m.group(0)

    def _mobile_sub(m: re.Match) -> str:
        digits = _digits_only(m.group(0))
        core_10 = digits[-10:] if len(digits) >= 10 else digits
        return "[REDACTED_PHONE]" if len(core_10) == 10 else m.group(0)

    masked = CARD_16_RE.sub(_card_sub, masked)
    masked = MOBILE_10_RE.sub(_mobile_sub, masked)
    return masked


def filter_links(text: str) -> str:
    def _md_link_sub(m: re.Match) -> str:
        label, url = m.group(1), m.group(2)
        return m.group(0) if _is_allowed_url(url) else f"{label} [blocked link]"

    def _bare_url_sub(m: re.Match) -> str:
        url = m.group(0)
        return url if _is_allowed_url(url) else "[blocked link]"

    filtered = MARKDOWN_LINK_RE.sub(_md_link_sub, text)
    filtered = BARE_URL_RE.sub(_bare_url_sub, filtered)
    return filtered


def sanitize_output(text: str) -> str:
    return filter_links(mask_pii(text))