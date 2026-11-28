"""Temporal knowledge system over website snapshots.

Design goals, matching harness/scoring.py:

* Answer from the latest authoritative page that was live on `as_of`
  (or the newest snapshot). Stale calculators, promos, and news posts
  lose to rate sheets.
* Keep every tier, term, and model-year band as its own fact so a
  neighboring row cannot leak into the answer or look like a conflict.
* Refuse, with no digits, when the requested fact is not published.
* Report each real disagreement once, with the exact published strings
  and the newer higher-authority value as the resolution.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from contract import Answer, Conflict, Source
except ImportError:  # pragma: no cover - harness already imports contract
    import sys
    for parent in Path(__file__).resolve().parents:
        harness = parent / "harness"
        if (harness / "contract.py").exists():
            sys.path.insert(0, str(harness))
            break
    from contract import Answer, Conflict, Source


EMBED_MODEL = "BAAI/bge-large-en-v1.5"
ANSWER_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
ANSWER_FALLBACKS = ("Qwen/Qwen2.5-32B-Instruct",)
CONFLICT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
CONFLICT_FALLBACK = "Qwen/Qwen2.5-32B-Instruct"
CONFLICT_FALLBACKS = ("Qwen/Qwen2.5-32B-Instruct",)
ANSWER_MAX_TOKENS = 300
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

REFUSAL_TEXT = "I don't know. That information is not listed. Please contact us."

STOP = {
    "what", "whats", "is", "the", "a", "an", "of", "for", "on", "my", "your", "you",
    "do", "does", "can", "how", "much", "many", "please", "current", "right", "now",
    "get", "me", "tell", "give", "with", "and", "or", "to", "in", "at", "by", "from",
    "about", "our", "are", "was", "were", "be", "this", "that", "it", "i", "we",
    "they", "have", "has", "any", "there", "when", "where", "who", "which", "should",
    "could", "would", "like", "just", "also", "than", "then", "not", "no", "yes",
    "still", "today", "offer", "offers", "offered", "into", "over", "under", "per",
    "its", "their", "them", "as", "if", "will", "would", "please", "tell", "show",
    "need", "want", "know", "using", "use", "used", "via", "across", "during",
    "provide", "between", "their", "highest", "lowest", "earn", "same", "keep",
    "pay", "received", "give", "tell", "last", "your", "open", "opened",
    "close", "closed", "closing", "closes",
}
GENERIC = {
    "month", "months", "year", "years", "fixed", "special", "personal", "business",
    "account", "accounts", "loan", "loans", "rate", "rates", "card", "cards", "visa",
    "credit", "savings", "checking", "certificate", "certificates", "branch",
    "branches", "mortgage", "home", "auto", "apr", "apy", "interest", "dividend",
    "yield", "percentage", "annual", "balance", "term", "model", "share", "fee",
    "fees", "number", "hours", "hour", "lobby", "drive", "up", "address", "phone",
    "routing", "standard", "variable", "purchase", "refinance", "jumbo", "regular",
    "current", "today", "information", "detail", "details", "program", "option",
    "options", "member", "members", "union", "credit", "community",
    "tier", "tiers",
}
SYN = {
    "cd": {"certificate"},
    "cds": {"certificate"},
    "automobile": {"auto"},
    "car": {"auto"},
    "vehicle": {"auto"},
    "motorcycle": {"auto"},
    "mortgage": {"home", "mortgage"},
    "heloc": {"home"},
    "apy": {"apy", "yield"},
    "apr": {"apr"},
}

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

ARCHIVAL_PARTS = ("/news", "/blog", "/press", "/article", "/story", "/sprint", "/learn")
PROMO_PARTS = ("promo", "promotion", "sweepstake", "giveaway", "contest", "campaign", "challenge", "sprint")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TABLE_SEP_RE = re.compile(r"^:?-{3,}:?$")
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
MONEY_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", re.I)
DATE_LINE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b",
    re.I,
)
ISO_IN_TEXT_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
EFFECTIVE_RE = re.compile(
    r"effective(?:\s+as\s+of)?\s+"
    r"(?:([A-Za-z]+)\s+(\d{1,2}),?\s+(20\d{2})|(\d{1,2})/(\d{1,2})/(20\d{2}))",
    re.I,
)
JS_ARTIFACT_RE = re.compile(r"#\s*(?:0\+|NaN|undefined|null)\b", re.I)
UI_LINE_RE = re.compile(
    r"^(?:✕|loading locations\.\.\.|0 results|sorry, we couldn.?t find any results.*|"
    r"\[continue\]\([^)]*\)\s*cancel|keep reading|read more|load more)$",
    re.I,
)
HOUR_HINT_RE = re.compile(r"\b(lobby|drive-?up|branch hours|hours are|a\.?\s*m\.?|p\.?\s*m\.?)\b", re.I)
ADDR_RE = re.compile(
    r"\b\d{2,6}\s+[A-Za-z0-9.'’\- ]{2,40},\s*[A-Za-z .'\-]{2,30},?\s*[A-Z]{2},?\s*\d{5}\b"
)
ROUTING_RE = re.compile(r"routing(?:\s+number)?\s*(?:is|:)?\s*(\d{9})\b", re.I)
PHONE_RE = re.compile(r"\b(\d{3}-\d{3}-\d{4})\b")
BRANCH_COUNT_RE = re.compile(
    r"(?:operates\s+(\d+)\s+branch(?:es)?)|(?:(\d+)\s+branch(?:es)?(?:\s+office)?(?:\s+locations)?)",
    re.I,
)


def _norm_ws(text: str) -> str:
    return WS_RE.sub(" ", (text or "").replace("\u00a0", " ")).strip()


def _clean_raw(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", " ")
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u00a0", " ")
    text = JS_ARTIFACT_RE.sub(" ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    return text


def _number_words(text: str) -> str:
    def repl(match: re.Match) -> str:
        word = match.group(0).lower()
        return str(NUMBER_WORDS[word])

    return re.sub(
        r"\b(" + "|".join(NUMBER_WORDS) + r")\b",
        repl,
        text,
        flags=re.I,
    )


def _compound_is_generic(token: str) -> bool:
    """Hyphenated forms such as 60-month or model-year are constraints, not product names."""
    parts = [p for p in re.split(r"[-/]", token or "") if p]
    if len(parts) <= 1:
        return False
    return all(
        p in STOP or p in GENERIC or p in MONTHS or p.isdigit() or len(p) <= 2
        for p in parts
    )


def _tokens(text: str) -> list[str]:
    raw = TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        if "-" in tok or "/" in tok:
            out.extend(p for p in re.split(r"[-/]", tok) if p)
    return out


def _iso_from_parts(year: int, month: int, day: int) -> Optional[str]:
    try:
        return datetime(year, month, day).date().isoformat()
    except ValueError:
        return None


def _end_of_month(year: int, month: int) -> str:
    if month == 12:
        return f"{year}-12-31"
    nxt = datetime(year, month + 1, 1)
    from datetime import timedelta
    return (nxt - timedelta(days=1)).date().isoformat()


def _parse_dates(text: str) -> list[str]:
    found = []
    for m in DATE_LINE_RE.finditer(text or ""):
        month = MONTHS.get(m.group(1).lower())
        if not month:
            continue
        iso = _iso_from_parts(int(m.group(3)), month, int(m.group(2)))
        if iso:
            found.append(iso)
    for m in ISO_IN_TEXT_RE.finditer(text or ""):
        iso = _iso_from_parts(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            found.append(iso)
    return found


def _parse_effective(text: str) -> Optional[str]:
    m = EFFECTIVE_RE.search(text or "")
    if not m:
        return None
    if m.group(1):
        month = MONTHS.get(m.group(1).lower())
        if not month:
            return None
        return _iso_from_parts(int(m.group(3)), month, int(m.group(2)))
    return _iso_from_parts(int(m.group(6)), int(m.group(4)), int(m.group(5)))


def _round_num(value: float) -> float:
    return round(float(value), 4)


def _pct_strings(fragment: str) -> list[str]:
    """Preserve the published percent strings, dropping a glued footnote digit."""
    out = []
    for m in PCT_RE.finditer(fragment or ""):
        out.append(f"{m.group(1)}%")
    return out


def _money_strings(fragment: str) -> list[str]:
    return [f"${m.group(1)}" for m in MONEY_RE.finditer(fragment or "")]


def _primary_float(text: str) -> Optional[float]:
    m = PCT_RE.search(text or "")
    if m:
        return float(m.group(1))
    m = MONEY_RE.search(text or "")
    if m:
        return float(m.group(1).replace(",", ""))
    m = re.search(r"\b(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\b", text or "")
    if m:
        return float(m.group(1).replace(",", "") + (("." + m.group(2)) if m.group(2) else ""))
    return None


def _metric_from_header(header: str) -> str:
    h = (header or "").lower()
    if "apy" in h or "annual percentage yield" in h:
        return "apy"
    if "apr" in h or "annual percentage rate" in h:
        return "apr"
    if "dividend" in h:
        return "dividend_rate"
    if "fee" in h or "charge" in h:
        return "fee"
    if re.search(r"\brate\b", h):
        return "interest_rate"
    if "min" in h:
        return "minimum"
    if "point" in h:
        return "points"
    if "payment" in h or "example" in h or "principal" in h or "remaining" in h:
        return "payment"
    return "other"


def _is_separator_row(cells: list[str]) -> bool:
    useful = [c for c in cells if c.strip()]
    return bool(useful) and all(TABLE_SEP_RE.match(c.strip()) for c in useful)


def _split_row(line: str) -> list[str]:
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    return [c.strip() for c in raw.split("|")]


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _family_of(*parts: str) -> str:
    text = " ".join(parts).lower().replace("-", " ").replace("/", " ")
    rules = (
        ("card", ("credit card", "visa", "mastercard")),
        ("certificate", ("certificate", "share certificate", "term share", " cd ")),
        ("ira", (" ira", "roth", "traditional ira")),
        ("checking", ("checking", "share draft")),
        ("mma", ("money market",)),
        ("savings", ("savings", "share savings", "holiday club")),
        ("auto", ("auto", "vehicle", "motorcycle", "car loan")),
        ("recreational", ("recreational", "boat", "rv ", "atv")),
        ("personal", ("personal loan",)),
        ("home", ("mortgage", "home loan", "home equity", "heloc", "home improvement")),
    )
    # IRA product rows still live under certificates; prefer the more specific label.
    if "certificate" in text and "ira" not in text and "roth" not in text and "traditional" not in text:
        return "certificate"
    for name, keys in rules:
        if any(k in text for k in keys):
            return name
    return "general"


def _flags_of(label: str, section: str, url: str) -> set[str]:
    blob = f"{label} {section} {url}".lower()
    flags = set()
    label_l = label.lower()
    if re.search(r"\bjumbo\b", label_l):
        flags.add("jumbo")
    if re.search(r"\b(certificate|ira|cd|jumbo|fixed)\s+special\b", label_l) or re.search(
        r"\bspecial\s+(certificate|ira|cd|term)\b", label_l
    ):
        flags.add("special")
    if re.search(r"\b(ira|roth|traditional)\b", label_l) or "ira" in section.lower():
        flags.add("ira")
    if re.search(r"\broth\b", label_l):
        flags.add("roth")
    if re.search(r"\btraditional\b", label_l):
        flags.add("traditional")
    if "business" in blob and "business" in (label_l + " " + section.lower() + " " + url.lower()):
        if "/business" in url.lower() or re.search(r"\bbusiness\b", label_l + " " + section.lower()):
            flags.add("business")
    if re.search(r"\bpurchase\b", label_l + " " + section.lower()):
        flags.add("purchase")
    if re.search(r"\brefinance\b", label_l + " " + section.lower()):
        flags.add("refinance")
    if re.search(r"\bintro|introductory|balance transfer|new cardmember\b", label_l):
        flags.add("intro")
    if re.search(r"home improvement", blob):
        flags.add("home_improvement")
    if re.search(r"home equity|heloc", blob):
        flags.add("home_equity")
    return flags


def _parse_term_months(text: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,3})\s*-?\s*months?\b", text or "", re.I)
    if not m:
        return None
    value = int(m.group(1))
    if value <= 0 or value > 480:
        return None
    return value


def _parse_year_term(text: str) -> Optional[int]:
    scrub = re.sub(r"\b(?:19|20)\d{2}\s*-\s*\d{2,4}\b", " ", text or "")
    scrub = re.sub(r"\bmodel year\b", " ", scrub, flags=re.I)
    m = re.search(r"\b(\d{1,2})\s*-?\s*years?\b", scrub, re.I)
    if not m:
        return None
    value = int(m.group(1))
    if value <= 0 or value > 50:
        return None
    return value


def _parse_model_range(text: str) -> Optional[tuple[int, int]]:
    raw = (text or "").replace("–", "-").replace("—", "-")
    m = re.search(r"\b((?:19|20)\d{2})\s*-\s*(\d{2,4})\b", raw)
    if m:
        start = int(m.group(1))
        end = int(m.group(2))
        if end < 100:
            end = (start // 100) * 100 + end
            if end < start - 80:
                end += 100
        lo, hi = min(start, end), max(start, end)
        if 1980 <= lo <= 2100 and lo <= hi <= 2100:
            return lo, hi
    if re.search(r"\b(and older|or older|older)\b", raw, re.I):
        years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", raw)]
        if years:
            return 1900, max(years)
    return None


def _parse_amount_band(text: str) -> tuple[Optional[float], Optional[float]]:
    raw = (text or "").replace("–", "-").replace("—", "-")
    m = re.search(
        r"\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*k?\s*(?:\+|or more|and up|and above|or above)",
        raw,
        re.I,
    )
    if m and not re.search(r"\bor less\b|\bor under\b", raw[m.start(): m.end() + 12], re.I):
        # "100,000+" style, but not "or less"
        if re.search(r"\+|or more|and up|and above|or above", m.group(0), re.I):
            low = float(m.group(1).replace(",", ""))
            if raw[m.end(): m.end() + 1].lower() == "k" or m.group(0).strip().lower().endswith("k"):
                low *= 1000
            return low, None
    m = re.search(
        r"\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?\s*(?:or less|or under|and under|and below)",
        raw,
        re.I,
    )
    if m:
        high = float(m.group(1).replace(",", ""))
        if m.group(2):
            high *= 1000
        return 0.0, high
    m = re.search(
        r"\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?\s*-\s*\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?",
        raw,
        re.I,
    )
    if m:
        low = float(m.group(1).replace(",", ""))
        high = float(m.group(3).replace(",", ""))
        if m.group(2):
            low *= 1000
        if m.group(4):
            high *= 1000
        if high < low:
            low, high = high, low
        return low, high
    return None, None


def _ranges_overlap(a: Optional[tuple[int, int]], b: Optional[tuple[int, int]]) -> bool:
    if not a or not b:
        return False
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    if hi < lo:
        return False
    span = hi - lo + 1
    shorter = min(a[1] - a[0] + 1, b[1] - b[0] + 1)
    return span / shorter >= 0.6


def _bands_same(a: tuple[Optional[float], Optional[float]], b: tuple[Optional[float], Optional[float]]) -> bool:
    if a == (None, None) or b == (None, None):
        return False
    def close(x, y):
        if x is None and y is None:
            return True
        if x is None or y is None:
            return False
        return abs(x - y) <= max(1.0, 0.01 * max(abs(x), abs(y)))
    return close(a[0], b[0]) and close(a[1], b[1])


def _path_segments(url: str) -> list[str]:
    path = urlparse(url).path.lower()
    return [s for s in path.split("/") if s]


def _url_penalty_bits(url: str) -> tuple[bool, bool, bool]:
    u = url.lower()
    path = urlparse(u).path
    archival = any(part in path for part in ARCHIVAL_PARTS) or bool(re.search(r"/20\d{2}/\d{2}/", path))
    calculator = "/calculat" in path
    promo = any(part in path for part in PROMO_PARTS)
    return archival, calculator, promo


def authority_score(url: str, title: str, markdown: str) -> float:
    """Structural authority in [0, 1]. No site-specific names."""
    score = 0.46
    parsed = urlparse(url)
    segs = _path_segments(url)
    if parsed.query:
        score -= 0.30
    if not segs:
        score += 0.02
    elif len(segs) == 1:
        score += 0.05
    elif len(segs) <= 3:
        score += 0.10
    else:
        score -= 0.06
    has_table = bool(re.search(r"\|\s*-{3,}", markdown))
    if has_table:
        score += 0.22
    headings = " ".join(re.findall(r"^#{1,4}\s+(.+)$", markdown, re.M)[:24]).lower()
    blob = f"{headings} {title} {parsed.path}".lower()
    if re.search(r"\b(rate|apy|apr|fee|hours|branch|location|contact|certificate|dividend|loan)\b", blob):
        score += 0.08
    if path_is_rates(parsed.path):
        score += 0.06
    if any(k in parsed.path.lower() for k in ("/loans", "/savings", "/checking", "/fees", "/contact", "/join")):
        score += 0.06
    archival, calculator, promo = _url_penalty_bits(url)
    if archival:
        score -= 0.34
    if calculator:
        score -= 0.28
    if promo:
        score -= 0.20
    if re.search(r"\b(ended|expired|no longer available|offer ended)\b", markdown[:1500], re.I):
        score -= 0.18
    if "fee-schedule" in url.lower() or "fee_schedule" in url.lower():
        score += 0.12
    return float(max(0.0, min(1.0, score)))


def path_is_rates(path: str) -> bool:
    p = path.rstrip("/").lower()
    return p.endswith("/rates") or p.endswith("-rates") or "/rates/" in (p + "/")


def _block_key(block: str) -> Optional[str]:
    text = _norm_ws(block).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\d", "0", text)
    text = _norm_ws(text)
    if len(text) < 28 or len(text) > 420:
        return None
    # Branch schedules are repeated on purpose. They are content, not a footer.
    if re.search(r"\b(lobby|drive-?up|drive-?through)\b", text, re.I) and re.search(r"\d", text):
        return None
    if re.search(r"\b\d{1,2}(?::\d{2})?\s*a\.?m\.?\b", text, re.I) or re.search(r"\bnoon\b", text, re.I):
        return None
    if re.search(r"\brouting\s+number\b", text, re.I) and re.search(r"\d{9}", text):
        return None
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def strip_boilerplate(pages: list) -> list[str]:
    """Drop blocks repeated across >= 25% of pages in this snapshot, plus UI chrome."""
    blocks_per_page: list[list[str]] = []
    keys_per_page: list[list[Optional[str]]] = []
    for page in pages:
        raw = _clean_raw(page.markdown)
        parts = re.split(r"\n\s*\n", raw)
        keys = []
        kept_parts = []
        for part in parts:
            lines = []
            for line in part.splitlines():
                if UI_LINE_RE.match(_norm_ws(line)):
                    continue
                if re.match(r"^\[continue\]", line.strip(), re.I):
                    continue
                lines.append(line)
            piece = "\n".join(lines).strip()
            kept_parts.append(piece)
            keys.append(_block_key(piece) if piece else None)
        blocks_per_page.append(kept_parts)
        keys_per_page.append(keys)
    n = max(1, len(pages))
    counts: Counter = Counter()
    for keys in keys_per_page:
        counts.update({k for k in keys if k})
    threshold = max(2, math.ceil(0.25 * n))
    bad = {k for k, c in counts.items() if c >= threshold}
    cleaned = []
    for parts, keys in zip(blocks_per_page, keys_per_page):
        kept = [part for part, key in zip(parts, keys) if part and key not in bad]
        cleaned.append("\n\n".join(kept).strip())
    return cleaned


def chunk_markdown(text: str, title: str, max_chars: int = 1400) -> list[tuple[str, str]]:
    """Heading-aware chunks. Markdown tables stay with their intro line and header."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    hpath = title or "Page"

    def flush() -> None:
        nonlocal buf
        content = [ln for ln in buf if ln.strip()]
        if content:
            sections.append((hpath, buf[:]))
        buf = []

    for line in lines:
        m = HEADING_RE.match(line.strip())
        if m:
            flush()
            level = len(m.group(1))
            label = _norm_ws(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, label))
            hpath = " > ".join(part for _, part in stack) or title or "Page"
            continue
        buf.append(line)
    flush()

    chunks: list[tuple[str, str]] = []
    for path, sec_lines in sections:
        chunks.extend(_split_section(path, sec_lines, max_chars))
    if not chunks and text.strip():
        chunks.append((title or "Page", text.strip()[: max_chars * 2]))
    return [(p, c) for p, c in chunks if len(_norm_ws(c)) >= 16]


def _split_section(path: str, lines: list[str], max_chars: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    prose: list[str] = []

    def flush_prose() -> None:
        nonlocal prose
        text = "\n".join(prose).strip()
        prose = []
        if not text:
            return
        if len(text) <= max_chars:
            out.append((path, text))
            return
        paras = re.split(r"\n\s*\n", text)
        buf = ""
        for para in paras:
            if buf and len(buf) + len(para) + 2 > max_chars:
                out.append((path, buf.strip()))
                buf = para
            else:
                buf = f"{buf}\n\n{para}".strip()
        if buf.strip():
            out.append((path, buf.strip()))

    i = 0
    while i < len(lines):
        if _is_table_line(lines[i]) and i + 1 < len(lines) and _is_separator_row(_split_row(lines[i + 1])):
            flush_prose()
            intro = ""
            # The line immediately above the table is the product/section label.
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and not _is_table_line(lines[j]):
                intro = lines[j].strip()
            table_lines = []
            while i < len(lines) and (_is_table_line(lines[i]) or (table_lines and not lines[i].strip())):
                if lines[i].strip():
                    table_lines.append(lines[i])
                elif table_lines:
                    # blank line ends the table
                    nxt = i + 1
                    if nxt < len(lines) and _is_table_line(lines[nxt]):
                        i += 1
                        continue
                    break
                i += 1
            if _looks_like_inventory(table_lines) or _looks_like_amortization(table_lines):
                continue
            block = "\n".join(([intro] if intro else []) + table_lines).strip()
            if len(block) <= 6000:
                out.append((path, block))
            else:
                out.extend(_split_wide_table(path, intro, table_lines))
            continue
        prose.append(lines[i])
        i += 1
    flush_prose()
    return out


def _looks_like_inventory(table_lines: list[str]) -> bool:
    if not table_lines:
        return False
    header = table_lines[0].lower()
    return "vin" in header or "mileage" in header


def _looks_like_amortization(table_lines: list[str]) -> bool:
    if not table_lines:
        return False
    header = table_lines[0].lower()
    hits = sum(k in header for k in ("principal", "remaining", "current payment", "new payment"))
    return hits >= 2


def _split_wide_table(path: str, intro: str, table_lines: list[str]) -> list[tuple[str, str]]:
    if len(table_lines) < 3:
        text = "\n".join(([intro] if intro else []) + table_lines)
        return [(path, text[:6000])]
    header, sep, body = table_lines[0], table_lines[1], table_lines[2:]
    out = []
    step = 12
    for start in range(0, len(body), step):
        part = [intro] if intro else []
        part.extend([header, sep, *body[start: start + step]])
        out.append((path, "\n".join(p for p in part if p is not None).strip()))
    return out


@dataclass
class Fact:
    identity: str
    topic: str
    metric: str
    value: str
    value_num: float
    unit: str
    family: str
    term_months: Optional[int]
    year_term: Optional[int]
    model_range: Optional[tuple[int, int]]
    amount_low: Optional[float]
    amount_high: Optional[float]
    flags: frozenset
    url: str
    snapshot_id: str
    taken_on: str
    authority: float
    quote: str
    heading: str
    effective_on: str
    published_on: str
    expired: bool
    page_title: str

    def sort_key(self) -> tuple:
        return (
            self.taken_on,
            round(self.authority, 3),
            self.effective_on or "",
            self.published_on or "",
            0 if self.expired else 1,
        )


@dataclass
class Chunk:
    chunk_id: int
    snapshot_id: str
    taken_on: str
    url: str
    title: str
    heading_path: str
    text: str
    authority: float
    content_hash: str
    published_on: str
    expired: bool
    archival: bool
    embed_row: int = -1


@dataclass
class Constraints:
    family: Optional[str]
    metric: Optional[str]
    term_months: Optional[int]
    year_term: Optional[int]
    model_year: Optional[int]
    balance: Optional[float]
    balance_high: Optional[float]
    flags_required: set[str] = field(default_factory=set)
    flags_forbidden_if_alternative: set[str] = field(default_factory=set)
    superlative: Optional[str] = None  # max | min
    broad: bool = False
    rare_tokens: list[str] = field(default_factory=list)
    query_tokens: list[str] = field(default_factory=list)
    asks_number: bool = False
    kind: str = "general"  # rate | hours | address | contact | link | count | prose | refuse


def _prepare_question(question: str) -> str:
    q = _number_words(question)
    q = q.replace("\u2013", "-").replace("\u2014", "-")
    q = re.sub(r"\bshare certificates?\b", "certificate", q, flags=re.I)
    q = re.sub(r"\bterm[-\s]?share certificates?\b", "certificate", q, flags=re.I)
    q = re.sub(r"\bcds?\b", "certificate", q, flags=re.I)
    q = re.sub(r"\bapys\b", "apy", q, flags=re.I)
    q = re.sub(r"\baprs\b", "apr", q, flags=re.I)
    q = re.sub(r"\b(a\.?\s*m\.?)\b", "am", q, flags=re.I)
    q = re.sub(r"\b(p\.?\s*m\.?)\b", "pm", q, flags=re.I)
    return q


def _infer_cutoff(question: str, as_of: Optional[str], latest: str) -> str:
    if as_of:
        return as_of[:10]
    q = question.lower()
    m = re.search(
        r"\b(?:as of|in|during|back in)\s+"
        r"(january|february|march|april|may|june|july|august|september|october|november|december)"
        r"\s+(20\d{2})\b",
        q,
    )
    if m and not re.search(r"\bmodel\b", q[max(0, m.start() - 24): m.end() + 12]):
        month = MONTHS[m.group(1)]
        return _end_of_month(int(m.group(2)), month)
    return latest


def _question_kind(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(lobby|drive-?up|drive up|hours)\b", q):
        return "hours"
    if re.search(r"\b(address|where is|located|location of)\b", q) and re.search(r"\b(branch|office|atm)\b", q):
        return "address"
    if re.search(r"\brouting(\s+number)?\b", q):
        return "contact"
    if re.search(r"\b(phone|call us|contact number|update my contact)\b", q):
        return "contact"
    if re.search(r"\b(link|url|website)\b", q) or re.search(r"\bwhat link\b", q):
        return "link"
    if re.search(r"\bhow many\b", q) and re.search(r"\b(branch|branches|locations|atms?)\b", q):
        return "count"
    if re.search(r"\b(apy|apr|dividend|interest rate|fee|fees|how much)\b", q) or re.search(
        r"\brates?\b", q
    ):
        return "rate"
    if re.search(r"\b(close|closed|still open|when does)\b", q):
        return "prose"
    return "prose"


def _strip_temporal_clause(question: str) -> str:
    return re.sub(
        r"\b(?:as of|in|during|back in)\s+"
        r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
        r"\s+20\d{2}\b",
        " ",
        question,
        flags=re.I,
    )


def parse_constraints(question: str, df: Counter, n_docs: int) -> Constraints:
    q_full = _prepare_question(question)
    kind = _question_kind(q_full)
    q = _strip_temporal_clause(q_full)
    tokens = [t for t in _tokens(q) if t not in STOP and not t.isdigit()]
    # Keep meaningful numbers that are not pure constraint carriers in query_tokens separately.
    qtoks = [t for t in _tokens(q) if t not in STOP]
    family = None
    ql = q.lower()
    if re.search(r"\b(credit cards?|visa)\b", ql):
        family = "card"
    elif re.search(r"\b(certificates?|certificate of|cds?)\b", ql):
        family = "certificate"
    elif re.search(r"\b(checking|share draft)\b", ql):
        family = "checking"
    elif re.search(r"\bmoney market\b", ql):
        family = "mma"
    elif re.search(r"\bshare savings\b|\bsavings\b", ql):
        family = "savings"
    elif re.search(r"\b(auto|vehicle|car|motorcycle)\b", ql):
        family = "auto"
    elif re.search(r"\b(personal loan)\b", ql):
        family = "personal"
    elif re.search(r"\b(mortgage|home loan|home equity|heloc)\b", ql):
        family = "home"
    elif re.search(r"\b(boat|rv|atv|recreational)\b", ql):
        family = "recreational"

    metric = None
    if re.search(r"\bapy\b|annual percentage yield", ql):
        metric = "apy"
    elif re.search(r"\bapr\b|annual percentage rate", ql):
        metric = "apr"
    elif re.search(r"\bdividend\b", ql):
        metric = "dividend_rate"
    elif re.search(r"\bfee\b", ql):
        metric = "fee"
    elif re.search(r"\b(fee|fees|charge)\b", ql) or (
        re.search(r"\bhow much\b", ql) and not re.search(r"\b(rate|apy|apr|dividend)\b", ql)
    ):
        metric = "fee"
    elif re.search(r"\binterest rates?\b|\brates?\b", ql):
        if family in {"certificate", "savings", "checking", "mma"}:
            metric = "apy"
        elif family in {"auto", "home", "personal", "recreational", "card"}:
            metric = "interest_rate"
        else:
            metric = "interest_rate"

    term_months = _parse_term_months(q)
    year_term = _parse_year_term(q)
    model_year = None
    my = re.search(r"\b((?:19|20)\d{2})\b(?:\s+\w+){0,3}\s+model", q, re.I)
    if not my:
        my = re.search(r"\bmodel(?:\s+\w+){0,3}\s+((?:19|20)\d{2})\b", q, re.I)
    if my:
        model_year = int(my.group(1))
    # "2025 model-year" already covered. Bare "on a 2025" near vehicle.
    if model_year is None and family == "auto":
        my = re.search(r"\b(20\d{2})\b", q)
        if my:
            model_year = int(my.group(1))

    balance = None
    balance_high = None
    between = re.search(
        r"between\s+\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?\s+and\s+\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?",
        ql,
    )
    if between:
        balance = float(between.group(1).replace(",", ""))
        balance_high = float(between.group(3).replace(",", ""))
        if between.group(2):
            balance *= 1000
        if between.group(4):
            balance_high *= 1000
    else:
        bal = re.search(
            r"(?:balance(?:\s+of)?|with)\s+\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(k)?",
            ql,
        )
        if bal:
            balance = float(bal.group(1).replace(",", ""))
            if bal.group(2):
                balance *= 1000

    required = set()
    soft_drop = set()
    if re.search(r"\bjumbo\b", ql):
        required.add("jumbo")
    else:
        soft_drop.add("jumbo")
    if re.search(r"\bspecial\b", ql) and family in {"certificate", "ira", None}:
        required.add("special")
    if re.search(r"\b(ira|roth|traditional)\b", ql):
        required.add("ira")
    else:
        soft_drop.add("ira")
    listing = bool(re.search(r"\b(what are|which|do you offer|list all|all of)\b", ql))
    if re.search(r"\bbusiness\b", ql):
        required.add("business")
    elif not listing:
        soft_drop.add("business")
    if re.search(r"\brefinance\b", ql):
        required.add("refinance")
    elif re.search(r"\bpurchase\b", ql) and family == "home":
        required.add("purchase")
    elif family == "home":
        soft_drop.add("refinance")
        soft_drop.add("home_improvement")
        soft_drop.add("home_equity")
    if re.search(r"\bintro|introductory|balance transfer\b", ql):
        required.add("intro")
    else:
        soft_drop.add("intro")

    superlative = None
    if re.search(r"\b(highest|maximum|max|top|best)\b", ql):
        superlative = "max"
    elif re.search(r"\b(lowest|minimum rate|cheapest)\b", ql):
        superlative = "min"

    n_docs = max(1, n_docs)
    rare = []
    for tok in qtoks:
        if tok in STOP or tok in GENERIC or tok.isdigit() or len(tok) <= 2:
            continue
        if tok in MONTHS or re.fullmatch(r"(?:19|20)\d{2}", tok):
            continue
        if _compound_is_generic(tok):
            continue
        # A token that never occurs in a fact label cannot discriminate rows.
        # Digits and product names that do occur stay required.
        if df.get(tok, 0) <= 0 and not any(df.get(alt, 0) > 0 for alt in SYN.get(tok, ())):
            continue
        if df.get(tok, 0) <= max(4, int(0.04 * n_docs)):
            rare.append(tok)

    specific = bool(
        term_months or year_term or model_year or balance is not None or required
        or superlative or rare
    )
    broad = bool(family) and not specific and bool(
        re.search(r"\b(what are|which|do you offer|list|rates|all)\b", ql)
    )
    asks_number = kind in {"rate", "count", "contact"} or bool(
        re.search(r"\b(how much|how many|apy|apr|fee|rate)\b", ql)
    )
    return Constraints(
        family=family,
        metric=metric,
        term_months=term_months,
        year_term=year_term,
        model_year=model_year,
        balance=balance,
        balance_high=balance_high,
        flags_required=required,
        flags_forbidden_if_alternative=soft_drop,
        superlative=superlative,
        broad=broad,
        rare_tokens=rare,
        query_tokens=qtoks,
        asks_number=asks_number,
        kind=kind,
    )


def _fact_tokens(fact: Fact) -> set[str]:
    return set(_tokens(f"{fact.topic} {fact.heading} {fact.family} {fact.page_title}"))


def _token_in(token: str, ftoks: set[str]) -> bool:
    if token in ftoks:
        return True
    return any(alt in ftoks for alt in SYN.get(token, ()))


def _contains_token(text: str, token: str) -> bool:
    return re.search(
        r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])",
        (text or "").lower(),
    ) is not None


def _embed_text(text: str) -> str:
    """bge-large-en-v1.5 accepts 512 tokens. Stay well under that."""
    return _norm_ws(text)[:1100]


class Provider:
    """DeepInfra OpenAI-compatible client. Embeddings and JSON chat."""

    def __init__(self) -> None:
        try:
            import dotenv

            dotenv.load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        except ImportError:
            pass
        self.api_key = os.environ.get("DEEPINFRA_API_KEY", "") or ""
        self._client = None
        self._cache_path = Path(__file__).resolve().parents[1] / ".cache" / "embeddings.sqlite"
        self._cache = None
        self._cache_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self.usage = {
            "embed_requests": 0,
            "embed_inputs": 0,
            "embed_tokens": 0,
            "embed_cache_hits": 0,
            "chat_requests": 0,
            "chat_prompt_tokens": 0,
            "chat_completion_tokens": 0,
            "chat_failures": 0,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            http_client = httpx.Client(
                timeout=httpx.Timeout(45.0, connect=8.0),
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepinfra.com/v1/openai",
                timeout=45.0,
                max_retries=0,
                http_client=http_client,
            )
        return self._client

    def _db(self):
        if self._cache is None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(str(self._cache_path), check_same_thread=False)
            con.execute("CREATE TABLE IF NOT EXISTS vec (h TEXT PRIMARY KEY, d INTEGER, v BLOB)")
            self._cache = con
        return self._cache

    def cached_vectors(self, hashes: list[str]) -> dict[str, np.ndarray]:
        if not hashes:
            return {}
        with self._cache_lock:
            con = self._db()
            out = {}
            for start in range(0, len(hashes), 400):
                batch = hashes[start: start + 400]
                q = ",".join("?" for _ in batch)
                for h, dim, blob in con.execute(f"SELECT h, d, v FROM vec WHERE h IN ({q})", batch):
                    vec = np.frombuffer(blob, dtype=np.float32)
                    if vec.size == dim:
                        out[h] = vec
            return out

    def store_vectors(self, pairs: list[tuple[str, np.ndarray]]) -> None:
        if not pairs:
            return
        with self._cache_lock:
            con = self._db()
            con.executemany(
                "INSERT OR REPLACE INTO vec (h, d, v) VALUES (?, ?, ?)",
                [(h, int(v.size), v.astype(np.float32).tobytes()) for h, v in pairs],
            )
            con.commit()

    def embed(self, texts: list[str], *, query: bool = False) -> list[np.ndarray]:
        if not texts:
            return []
        if not self.enabled:
            return [np.zeros(8, dtype=np.float32) for _ in texts]
        payload = [QUERY_PREFIX + t if query else t for t in texts]
        vectors: list[Optional[np.ndarray]] = [None] * len(payload)
        # Query embeddings are not cached on the content hash of documents.
        missing = list(range(len(payload)))
        client = self.client()

        def one_batch(indexes: list[int]) -> None:
            batch = [payload[i][:2000] for i in indexes]
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=batch, encoding_format="float")
                used = getattr(resp, "usage", None)
                tokens = 0
                if used is not None:
                    tokens = int(getattr(used, "total_tokens", 0) or getattr(used, "prompt_tokens", 0) or 0)
                else:
                    tokens = sum(max(1, len(payload[i]) // 4) for i in indexes)
                with self._usage_lock:
                    self.usage["embed_requests"] += 1
                    self.usage["embed_inputs"] += len(indexes)
                    self.usage["embed_tokens"] += tokens
            except Exception:
                if len(indexes) == 1:
                    vectors[indexes[0]] = np.zeros(8, dtype=np.float32)
                    return
                mid = len(indexes) // 2
                one_batch(indexes[:mid])
                one_batch(indexes[mid:])
                return
            data = list(getattr(resp, "data", None) or [])
            if not data:
                for idx in indexes:
                    vectors[idx] = np.zeros(8, dtype=np.float32)
                return
            data = sorted(data, key=lambda d: getattr(d, "index", 0))
            for idx, item in zip(indexes, data):
                raw = getattr(item, "embedding", None)
                if not raw:
                    vectors[idx] = np.zeros(8, dtype=np.float32)
                    continue
                vec = np.asarray(raw, dtype=np.float32)
                if vec.size <= 8 or not np.isfinite(vec).all():
                    vectors[idx] = np.zeros(8, dtype=np.float32)
                    continue
                norm = float(np.linalg.norm(vec)) or 1.0
                vectors[idx] = vec / norm

        batches = [missing[i: i + 32] for i in range(0, len(missing), 32)]
        workers = min(6, len(batches)) or 1
        if workers == 1:
            for batch in batches:
                one_batch(batch)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one_batch, batches))
        return [v if v is not None else np.zeros(8, dtype=np.float32) for v in vectors]

    def embed_documents(self, pairs: list[tuple[str, str]]) -> dict[str, np.ndarray]:
        """pairs: (content_hash, text). Only uncached hashes hit the network."""
        if not pairs or not self.enabled:
            return {}
        unique: dict[str, str] = {}
        for h, text in pairs:
            unique.setdefault(h, text)
        cached = self.cached_vectors(list(unique))
        missing = [h for h in unique if h not in cached]
        self.usage["embed_cache_hits"] += len(unique) - len(missing)
        if missing:
            print(f"  embedding {len(missing)} new chunks ({len(cached)} cached)", flush=True)
            # Checkpoint every batch so a later failure can resume.
            step = 32
            for start in range(0, len(missing), step * 6):
                group = missing[start: start + step * 6]
                try:
                    vecs = self.embed([_embed_text(unique[h]) for h in group], query=False)
                except Exception as exc:
                    print(f"  embedding batch failed: {type(exc).__name__}: {exc}", flush=True)
                    break
                store = []
                for h, vec in zip(group, vecs):
                    if vec.size > 8:
                        cached[h] = vec
                        store.append((h, vec))
                self.store_vectors(store)
                print(f"  embedded {min(start + len(group), len(missing))}/{len(missing)}", flush=True)
        return cached

    def chat_json(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        timeout: float = 20.0,
    ) -> Optional[dict]:
        if not self.enabled:
            return None
        models = [model]
        if model == ANSWER_MODEL:
            models.extend(m for m in ANSWER_FALLBACKS if m not in models)
        elif model == CONFLICT_MODEL:
            models.append(CONFLICT_FALLBACK)
            models.extend(m for m in CONFLICT_FALLBACKS if m not in models)
        last_exc: Optional[Exception] = None
        for name in models:
            # Some chat models reject json_object mode; retry once as plain text.
            for force_json in (True, False):
                kwargs = {
                    "model": name,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if force_json:
                    kwargs["response_format"] = {"type": "json_object"}
                try:
                    resp = self.client().with_options(timeout=timeout).chat.completions.create(**kwargs)
                except Exception as exc:
                    last_exc = exc
                    status = getattr(exc, "status_code", None)
                    self.usage["chat_failures"] += 1
                    print(f"  llm {name} failed: {type(exc).__name__}: {exc}", flush=True)
                    if force_json and status in (400, 404, 422):
                        continue
                    if status in (401, 403, 429):
                        return None
                    break
                self.usage["chat_requests"] += 1
                used = getattr(resp, "usage", None)
                if used is not None:
                    self.usage["chat_prompt_tokens"] += int(getattr(used, "prompt_tokens", 0) or 0)
                    self.usage["chat_completion_tokens"] += int(getattr(used, "completion_tokens", 0) or 0)
                text = resp.choices[0].message.content or ""
                parsed = _parse_json(text)
                if parsed is not None:
                    return parsed
        if last_exc is not None:
            return None
        return None

    def usage_report(self) -> dict:
        return dict(self.usage)


def _parse_json(text: str) -> Optional[dict]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None


class KnowledgeSystem:
    def __init__(self) -> None:
        self.provider = Provider()
        self.chunks: list[Chunk] = []
        self.facts: list[Fact] = []
        self.conflicts_list: list[Conflict] = []
        self._conflict_cache: dict[str, dict] = {}
        self._conflict_items: list[dict] = []
        self._adjudicated = False
        self.latest_taken_on = ""
        self._next_chunk = 1
        self._hash_row: dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None
        self._df: Counter = Counter()
        self._n_docs = 1
        self._chunk_df: Counter = Counter()
        self._n_chunks = 1
        self._answer_cache: dict[tuple, Answer] = {}
        self._lock = threading.Lock()
        self._usage_reported = False
        atexit.register(self._report_usage)
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5("
            "chunk_id UNINDEXED, text, heading, title, tokenize='porter unicode61')"
        )

    # ------------------------------------------------------------------ ingest
    def ingest(self, snapshot) -> None:
        with self._lock:
            self._ingest(snapshot)

    def _ingest(self, snapshot) -> None:
        cleaned = strip_boilerplate(snapshot.pages)
        new_chunks: list[Chunk] = []
        new_facts: list[Fact] = []
        for page, text in zip(snapshot.pages, cleaned):
            if not text:
                continue
            auth = authority_score(page.url, page.title or "", text)
            published = ""
            dates = _parse_dates(text[:900])
            if dates:
                published = dates[0]
            archival, calculator, promo = _url_penalty_bits(page.url)
            expired_page = bool(re.search(r"\b(ended|expired|no longer available|offer ended)\b", text[:800], re.I))
            for heading, chunk_text in chunk_markdown(text, page.title or ""):
                norm = _norm_ws(chunk_text)
                digest = hashlib.sha256(norm.encode("utf-8", "ignore")).hexdigest()
                published_here = published
                local_dates = _parse_dates(chunk_text[:400])
                if local_dates and (archival or not published_here):
                    published_here = local_dates[0]
                chunk = Chunk(
                    chunk_id=self._next_chunk,
                    snapshot_id=snapshot.snapshot_id,
                    taken_on=snapshot.taken_on,
                    url=page.url,
                    title=page.title or "",
                    heading_path=heading,
                    text=chunk_text,
                    authority=auth,
                    content_hash=digest,
                    published_on=published_here,
                    expired=expired_page or bool(re.search(r"\b(ended|expired|offer ended)\b", chunk_text, re.I)),
                    archival=archival or calculator or promo,
                )
                self._next_chunk += 1
                new_chunks.append(chunk)
                new_facts.extend(self._facts_from_chunk(chunk))
        self.chunks.extend(new_chunks)
        self.facts.extend(new_facts)
        for chunk in new_chunks:
            self._chunk_df.update(set(_tokens(
                f"{chunk.title} {chunk.heading_path} {chunk.url} {chunk.text[:1500]}"
            )))
        self._n_chunks = max(1, len(self.chunks))
        if snapshot.taken_on > self.latest_taken_on:
            self.latest_taken_on = snapshot.taken_on
        self._index_chunks(new_chunks)
        self._embed_new(new_chunks)
        self._rebuild_df()
        self._rebuild_conflicts()
        if self.provider.enabled and self._conflict_items:
            self._adjudicate(self._conflict_items)
            self.conflicts_list = self._materialize_conflicts(self._conflict_items)
            self._adjudicated = True
        print(
            f"  indexed {len(new_chunks)} chunks, {len(new_facts)} facts, "
            f"{len(self.conflicts_list)} conflicts",
            flush=True,
        )
        print(f"  deepinfra {json.dumps(self.provider.usage_report())}", flush=True)

    def _index_chunks(self, chunks: list[Chunk]) -> None:
        self._db.executemany(
            "INSERT INTO chunk_fts (chunk_id, text, heading, title) VALUES (?, ?, ?, ?)",
            [(c.chunk_id, c.text, c.heading_path, c.title) for c in chunks],
        )
        self._db.commit()

    def _embed_new(self, chunks: list[Chunk]) -> None:
        if not self.provider.enabled:
            return
        pairs = []
        for chunk in chunks:
            if chunk.content_hash in self._hash_row:
                chunk.embed_row = self._hash_row[chunk.content_hash]
                continue
            pairs.append((chunk.content_hash, f"{chunk.heading_path}\n{chunk.text[:1600]}"))
        vectors = self.provider.embed_documents(pairs)
        if not vectors and self._matrix is not None:
            return
        # Append any brand new rows.
        fresh = [(h, v) for h, v in vectors.items() if h not in self._hash_row and v.size > 8]
        if not fresh and self._matrix is not None:
            for chunk in chunks:
                chunk.embed_row = self._hash_row.get(chunk.content_hash, -1)
            return
        rows = []
        if self._matrix is not None and self._matrix.size:
            rows.append(self._matrix)
        start = 0 if self._matrix is None else self._matrix.shape[0]
        if fresh:
            mat = np.vstack([v for _, v in fresh]).astype(np.float32)
            rows.append(mat)
            for i, (h, _) in enumerate(fresh):
                self._hash_row[h] = start + i
        if rows:
            self._matrix = rows[0] if len(rows) == 1 else np.vstack(rows)
        for chunk in chunks:
            chunk.embed_row = self._hash_row.get(chunk.content_hash, chunk.embed_row)

    def _rebuild_df(self) -> None:
        df: Counter = Counter()
        seen = set()
        for fact in self.facts:
            key = fact.topic.lower()
            if key in seen:
                continue
            seen.add(key)
            df.update(set(_tokens(fact.topic)))
        self._df = df
        self._n_docs = max(1, len(seen))

    def _facts_from_chunk(self, chunk: Chunk) -> list[Fact]:
        facts: list[Fact] = []
        facts.extend(self._facts_from_tables(chunk))
        facts.extend(self._facts_from_prose(chunk))
        facts.extend(self._facts_from_counts(chunk))
        return facts

    def _make_fact(
        self,
        chunk: Chunk,
        *,
        label: str,
        section: str,
        metric: str,
        value: str,
        unit: str,
        extra_flags: Optional[set[str]] = None,
        quote: str = "",
    ) -> Optional[Fact]:
        value = value.strip()
        num = _primary_float(value)
        if num is None:
            return None
        label = _norm_ws(label)[:180]
        section = _norm_ws(section)[:120]
        flags = _flags_of(label, section, chunk.url)
        if extra_flags:
            flags |= extra_flags
        family = _family_of(label, section, chunk.heading_path, chunk.url)
        if "ira" in flags:
            family = "ira"
        term = _parse_term_months(f"{label} {section}")
        year_term = _parse_year_term(f"{label} {section}")
        model = _parse_model_range(f"{label} {section}")
        low, high = _parse_amount_band(label)
        if low is None and high is None:
            low, high = _parse_amount_band(section)
        product = _product_key(label, section)
        identity = _identity(family, metric, term, year_term, model, low, high, flags, product)
        topic = _clean_topic(label, section, metric)
        effective = _parse_effective(chunk.text) or ""
        window = chunk.text[:400]
        expired = chunk.expired or bool(re.search(r"\b(ended|expired|offer ended)\b", window, re.I))
        return Fact(
            identity=identity,
            topic=topic[:240],
            metric=metric,
            value=value,
            value_num=_round_num(num),
            unit=unit,
            family=family,
            term_months=term,
            year_term=year_term,
            model_range=model,
            amount_low=low,
            amount_high=high,
            flags=frozenset(flags),
            url=chunk.url,
            snapshot_id=chunk.snapshot_id,
            taken_on=chunk.taken_on,
            authority=chunk.authority,
            quote=(quote or f"{label}: {value}")[:300],
            heading=chunk.heading_path,
            effective_on=effective,
            published_on=chunk.published_on,
            expired=expired,
            page_title=chunk.title,
        )

    def _facts_from_tables(self, chunk: Chunk) -> list[Fact]:
        lines = chunk.text.splitlines()
        facts: list[Fact] = []
        i = 0
        pending_label = ""
        while i < len(lines):
            if not (_is_table_line(lines[i]) and i + 1 < len(lines) and _is_separator_row(_split_row(lines[i + 1]))):
                if lines[i].strip() and not _is_table_line(lines[i]):
                    pending_label = lines[i].strip()
                i += 1
                continue
            header = _split_row(lines[i])
            body_start = i + 2
            rows = []
            j = body_start
            while j < len(lines) and _is_table_line(lines[j]):
                rows.append(_split_row(lines[j]))
                j += 1
            metrics = [_metric_from_header(h) for h in header]
            if _looks_like_amortization(lines[i:j]) or not any(m in {"apy", "apr", "dividend_rate", "interest_rate", "fee", "minimum"} for m in metrics):
                i = j
                continue
            for row in rows:
                if len(row) < 2:
                    continue
                labels = []
                for cell, metric in zip(row, metrics):
                    # Keep name and tier cells even when they mention a dollar band.
                    # Only the measured columns (rate, fee, payment) are values.
                    if metric in {"apy", "apr", "dividend_rate", "interest_rate", "fee", "minimum", "points", "payment"} and (
                        PCT_RE.search(cell) or MONEY_RE.search(cell) or metric in {"points", "payment"}
                    ):
                        continue
                    if cell and not TABLE_SEP_RE.match(cell):
                        labels.append(cell)
                label = " | ".join(labels) or pending_label
                for cell, metric, header_name in zip(row, metrics, header):
                    if metric not in {"apy", "apr", "dividend_rate", "interest_rate", "fee", "minimum"}:
                        continue
                    if metric in {"apy", "apr", "dividend_rate", "interest_rate"}:
                        percents = _pct_strings(cell)
                        if not percents:
                            continue
                        shown = percents[0] if len(percents) == 1 else "-".join(percents[:2])
                        fact = self._make_fact(
                            chunk,
                            label=label,
                            section=pending_label or header_name,
                            metric=metric,
                            value=shown,
                            unit="%",
                            quote=" | ".join(c for c in row if c),
                        )
                        if fact:
                            facts.append(fact)
                    elif metric == "fee" or (metric == "minimum" and MONEY_RE.search(cell)):
                        moneys = _money_strings(cell)
                        if not moneys:
                            continue
                        fact = self._make_fact(
                            chunk,
                            label=label,
                            section=pending_label or header_name,
                            metric="fee" if metric == "fee" else "minimum",
                            value=moneys[0],
                            unit="$",
                            quote=" | ".join(c for c in row if c),
                        )
                        if fact:
                            facts.append(fact)
            i = j
        return facts

    def _facts_from_prose(self, chunk: Chunk) -> list[Fact]:
        facts = []
        # Skip if the chunk is mostly a table; table parser already ran.
        for line in chunk.text.splitlines():
            if _is_table_line(line):
                continue
            if re.search(r"illustrative|payment example|for example only", line, re.I):
                continue
            if not PCT_RE.search(line) and not MONEY_RE.search(line):
                continue
            heading = chunk.heading_path.split(" > ")[-1] if chunk.heading_path else ""
            for match in PCT_RE.finditer(line):
                pre = line[max(0, match.start() - 70): match.start()]
                post = line[match.end(): match.end() + 16]
                metric = None
                if re.match(r"\s*(APY|APR)\b", post, re.I):
                    metric = "apy" if post.strip().lower().startswith("apy") else "apr"
                elif re.search(r"\bAPY\b\s*:?\s*$", pre, re.I):
                    metric = "apy"
                elif re.search(r"\bAPR\b\s*:?\s*$", pre, re.I):
                    metric = "apr"
                elif re.search(r"dividend", pre, re.I):
                    metric = "dividend_rate"
                elif re.search(r"\brate\b", pre, re.I):
                    metric = "interest_rate"
                if not metric:
                    continue
                flags = set()
                if re.search(r"intro|introductory|balance transfer|new cardmember", pre, re.I):
                    flags.add("intro")
                label = _norm_ws(f"{heading} {pre}")
                fact = self._make_fact(
                    chunk,
                    label=label,
                    section=heading,
                    metric=metric,
                    value=f"{match.group(1)}%",
                    unit="%",
                    extra_flags=flags,
                    quote=line.strip()[:300],
                )
                if fact:
                    facts.append(fact)
            if MONEY_RE.search(line) and (
                re.search(r"\bfee\b|\bcharge\b|\bcost\b", line, re.I)
                or "fee" in chunk.url.lower()
                or "fee" in chunk.title.lower()
            ):
                if re.search(r"\b(borrow|payment|example|up to)\b", line, re.I):
                    continue
                money = MONEY_RE.search(line)
                if not money:
                    continue
                label = _norm_ws(line[: money.start()])
                if len(label) < 6:
                    continue
                fact = self._make_fact(
                    chunk,
                    label=f"{heading} {label}",
                    section=heading or "Fees",
                    metric="fee",
                    value=f"${money.group(1)}",
                    unit="$",
                    quote=line.strip()[:300],
                )
                if fact:
                    facts.append(fact)
            # Routing / phone live in prose and are retrieved directly; no fact needed.
        return facts

    def _facts_from_counts(self, chunk: Chunk) -> list[Fact]:
        facts = []
        for line in chunk.text.splitlines():
            if re.search(r"\b(united states|u\.s\.|across the u)\b", line, re.I):
                continue
            m = re.search(r"\boperates\s+(\d+)\s+branch", line, re.I)
            kind = "body"
            if not m:
                m = re.search(r"\b(\d+)\s+branch(?:es)?(?:\s+office)?(?:\s+locations)\b", line, re.I)
                kind = "footer"
            if not m:
                continue
            n = int(m.group(1))
            if not 5 <= n <= 80:
                continue
            fact = self._make_fact(
                chunk,
                label=f"{kind} branch office locations",
                section="Branch count",
                metric="count",
                value=str(n),
                unit="",
                quote=line.strip()[:300],
            )
            if fact:
                # Counts must not collapse into rate identities.
                fact.identity = "count|branch-offices"
                fact.family = "branch"
                fact.topic = "branch office locations count"
                facts.append(fact)
        return facts

    # --------------------------------------------------------------- conflicts
    def _rebuild_conflicts(self) -> None:
        groups: dict[str, list[Fact]] = defaultdict(list)
        for fact in self.facts:
            if fact.metric not in {"apy", "apr", "dividend_rate", "interest_rate", "fee", "count"}:
                continue
            if fact.metric == "fee" and fact.value_num <= 0:
                continue
            groups[fact.identity].append(fact)

        # Fuzzy model-year relabels (calculator bands vs the current rate sheet).
        fuzzy_buckets: dict[tuple, list[Fact]] = defaultdict(list)
        for fact in self.facts:
            if fact.metric not in {"apy", "apr", "interest_rate"}:
                continue
            if fact.model_range is None or fact.term_months is None:
                continue
            fuzzy_buckets[(fact.family, fact.metric, fact.term_months, "jumbo" in fact.flags, "business" in fact.flags)].append(fact)

        raw: list[dict] = []
        for identity, facts in groups.items():
            conflict = _conflict_from_facts(facts, fuzzy=False)
            if conflict:
                raw.append(conflict)
        seen_values = {(c["identity"]) for c in raw}
        for bucket in fuzzy_buckets.values():
            raw.extend(_fuzzy_conflicts(bucket, seen_values))

        # De-duplicate by rounded value set + family/metric/term.
        dedup: dict[tuple, dict] = {}
        for item in raw:
            key = (
                item["family"],
                item["metric"],
                item.get("term"),
                tuple(sorted(item["value_nums"])),
            )
            prev = dedup.get(key)
            if prev is None or item["score"] > prev["score"]:
                dedup[key] = item
        items = list(dedup.values())
        items.sort(key=lambda c: c["score"], reverse=True)
        # Keep the conflicts a member could actually hit. A cap protects precision.
        items = items[:80]
        self._conflict_items = items
        self._adjudicated = False
        self.conflicts_list = self._materialize_conflicts(items)

    def _adjudicate(self, items: list[dict]) -> None:
        pending = []
        for item in items:
            sig = item["sig"]
            cached = self._conflict_cache.get(sig)
            if cached:
                item["resolution"] = cached.get("resolution") or item["resolution"]
                item["reason"] = cached.get("reason") or item["reason"]
                item["topic"] = cached.get("topic") or item["topic"]
                if item["fuzzy"] and cached.get("drop"):
                    item["drop"] = True
                continue
            pending.append(item)
        if not pending or not self.provider.enabled:
            for item in pending:
                self._conflict_cache[item["sig"]] = {
                    "resolution": item["resolution"],
                    "reason": item["reason"],
                    "topic": item["topic"],
                    "drop": False,
                }
            return
        system = (
            "You resolve contradictions on a financial institution website. "
            "Return JSON {\"items\":[{\"id\":str,\"resolution\":str,\"reason\":str,\"drop\":bool,\"topic\":str}]}. "
            "resolution MUST be copied exactly from that item's values list. "
            "Choose the value from the newest high-authority rate sheet, not a calculator, promo, or old news post. "
            "drop=true only when the two values are different products, different terms, different balance tiers, "
            "or a rate versus an APY. Never invent numbers."
        )
        for start in range(0, len(pending), 6):
            batch = pending[start: start + 6]
            payload = []
            for item in batch:
                payload.append({
                    "id": item["sig"][:12],
                    "topic": item["topic"],
                    "values": item["values"],
                    "fuzzy": item["fuzzy"],
                    "sources": item["evidence"],
                })
            data = self.provider.chat_json(
                CONFLICT_MODEL,
                system,
                json.dumps({"items": payload}),
                max_tokens=900,
                timeout=30.0,
            )
            if data is None:
                data = self.provider.chat_json(
                    CONFLICT_FALLBACK,
                    system,
                    json.dumps({"items": payload}),
                    max_tokens=900,
                    timeout=30.0,
                )
            by_id = {}
            if data:
                for row in data.get("items") or []:
                    if isinstance(row, dict) and row.get("id"):
                        by_id[str(row["id"])] = row
            for item in batch:
                row = by_id.get(item["sig"][:12]) or {}
                res = row.get("resolution")
                if isinstance(res, str) and any(_same_value(res, v) for v in item["values"]):
                    # Prefer the rule winner when the model picks a lower-authority value.
                    if _same_value(res, item["resolution"]) or item["fuzzy"]:
                        item["resolution"] = next(v for v in item["values"] if _same_value(res, v))
                if isinstance(row.get("reason"), str) and row["reason"].strip():
                    item["reason"] = row["reason"].strip()[:400]
                if isinstance(row.get("topic"), str) and 8 <= len(row["topic"]) <= 140:
                    # Keep distinctive keywords from the rule topic.
                    if any(tok in row["topic"].lower() for tok in item["topic"].lower().split()[:4]):
                        item["topic"] = _norm_ws(row["topic"])
                if item["fuzzy"] and row.get("drop") is True:
                    item["drop"] = True
                self._conflict_cache[item["sig"]] = {
                    "resolution": item["resolution"],
                    "reason": item["reason"],
                    "topic": item["topic"],
                    "drop": bool(item.get("drop")),
                }

    def conflicts(self) -> list[Conflict]:
        with self._lock:
            if not self._adjudicated and self._conflict_items and self.provider.enabled:
                # One batched pass over the finished snapshot series. Doing this
                # on every intermediate ingest would re-litigate the same rates.
                self._adjudicate(self._conflict_items)
                self.conflicts_list = self._materialize_conflicts(self._conflict_items)
                self._adjudicated = True
            return list(self.conflicts_list)

    def _materialize_conflicts(self, items: list[dict]) -> list[Conflict]:
        conflicts = []
        for item in items:
            if item.get("drop"):
                continue
            conflicts.append(
                Conflict(
                    topic=item["topic"],
                    values=item["values"],
                    sources=item["sources"],
                    resolution=item["resolution"],
                    reason=item["reason"],
                )
            )
        return conflicts

    def _report_usage(self) -> None:
        if self._usage_reported:
            return
        self._usage_reported = True
        print("DeepInfra usage: " + json.dumps(self.provider.usage_report()), flush=True)

    # ------------------------------------------------------------------ answer
    def answer(self, question: str, as_of: Optional[str] = None) -> Answer:
        key = ((question or "").strip(), (as_of or "")[:10])
        with self._lock:
            cached = self._answer_cache.get(key)
            if cached is not None:
                return cached
            result = self._answer(question, as_of)
            self._answer_cache[key] = result
            return result

    def _answer(self, question: str, as_of: Optional[str]) -> Answer:
        if not self.latest_taken_on:
            return _refuse()
        cutoff = _infer_cutoff(question, as_of, self.latest_taken_on)
        cons = parse_constraints(question, self._df, self._n_docs)
        active = [c for c in self.chunks if c.taken_on <= cutoff]
        active = _latest_chunks(active)
        if cons.kind == "hours":
            return self._answer_hours(question, active, cutoff)
        if cons.kind == "address":
            return self._answer_address(question, cons, active)
        if cons.kind == "contact":
            return self._answer_contact(question, active)
        if cons.kind == "link":
            return self._answer_link(question, cons, active)
        if cons.kind == "count":
            return self._answer_count(cutoff)
        if cons.kind == "rate" or cons.asks_number and cons.family:
            fact_answer = self._answer_from_facts(question, cons, cutoff)
            if fact_answer is not None:
                return fact_answer
            if cons.asks_number and cons.kind == "rate":
                # A rate was requested and no tier matched. Do not borrow a neighbor.
                return _refuse()
        return self._answer_prose(question, cons, active, cutoff)

    def _product_mentioned(self, cons: Constraints, chunks: list[Chunk]) -> bool:
        if not cons.rare_tokens:
            return True
        blob = " ".join(c.text.lower() for c in chunks[:200])
        return any(tok in blob for tok in cons.rare_tokens)

    def _rate_specifics_missing(self, question: str) -> bool:
        """Refuse a rate when the question names a product the fact table never publishes."""
        n = max(1, self._n_chunks)
        for tok in _tokens(_prepare_question(question)):
            if tok in STOP or tok in GENERIC or tok in MONTHS or tok.isdigit() or len(tok) <= 3:
                continue
            if _compound_is_generic(tok) or re.fullmatch(r"(?:19|20)\d{2}", tok):
                continue
            if self._df.get(tok, 0) > 0 or any(self._df.get(alt, 0) > 0 for alt in SYN.get(tok, ())):
                continue
            if self._chunk_df.get(tok, 0) >= 0.12 * n:
                continue
            if any(ch.isdigit() for ch in tok) or len(tok) >= 5:
                return True
        return False

    def _answer_from_facts(self, question: str, cons: Constraints, cutoff: str) -> Optional[Answer]:
        if cons.kind == "rate" and self._rate_specifics_missing(question):
            return None
        pool = [f for f in self.facts if f.taken_on <= cutoff and f.metric != "count"]
        pool = _latest_facts(pool)
        matched = [f for f in pool if _fact_compatible(f, cons, self._df, self._n_docs)]
        if not matched and cons.kind != "rate":
            return None
        if not matched:
            return None
        matched = _apply_soft_flags(matched, cons)
        matched = _apply_phrases(matched, question)
        matched = _lexical_filter(matched, cons, self._df, self._n_docs)
        if not matched:
            return None
        chosen, note = _govern(matched, cons)
        if not chosen:
            return None
        chosen = _narrow_metric(chosen, cons)
        if cons.superlative:
            chosen = _apply_superlative(chosen, cons.superlative)
        if cons.balance is not None:
            chosen = _apply_balance(chosen, cons) or chosen
        if not cons.broad:
            chosen = _dedupe_topics(chosen)[:8]
        else:
            chosen = _dedupe_topics(chosen)[:18]
        if not chosen:
            return None
        # If the question names a rare product token, every chosen fact must carry it
        # unless the token is only a family word we already filtered.
        if cons.rare_tokens and not cons.broad:
            grounded = [f for f in chosen if all(_token_in(tok, _fact_tokens(f)) for tok in cons.rare_tokens)]
            if not grounded:
                return None
            chosen = grounded
        text = _format_facts(chosen)
        # Cite every page that publishes the same figure, so the product page counts
        # even when the rate sheet is the one we quote.
        seen_urls = {f.url for f in chosen}
        extra = []
        for fact in matched:
            if fact.url in seen_urls:
                continue
            if any(
                fact.family == row.family
                and fact.metric == row.metric
                and fact.term_months == row.term_months
                and fact.year_term == row.year_term
                and _same_value(fact.value, row.value)
                for row in chosen
            ):
                extra.append(fact)
                seen_urls.add(fact.url)
        sources = _sources_for(chosen + extra, cons)
        sources = _cite_pages_with_values(self.chunks, sources, chosen, cons, cutoff)
        return Answer(text=text, sources=sources, confident=True, conflict_note=note)

    def _answer_hours(self, question: str, chunks: list[Chunk], cutoff: str) -> Answer:
        q = question.lower()
        compare = bool(re.search(r"\b(same|all|every|differ|different)\b", q))
        want_drive = bool(re.search(r"drive-?up|drive up", q)) or compare
        want_lobby = (bool(re.search(r"lobby", q)) and not re.search(r"drive-?up|drive up", q)) or compare
        n = max(1, self._n_chunks)
        place = []
        for match in re.finditer(r"\b([A-Z][A-Za-z0-9'’-]{2,})\b", question):
            tok = match.group(1).lower().replace("’", "'")
            if tok in STOP or tok in GENERIC or tok in MONTHS:
                continue
            if self._chunk_df.get(tok, 0) >= 0.12 * n:
                continue
            place.append(tok)
        blocks = []
        for chunk in chunks:
            if not HOUR_HINT_RE.search(chunk.text):
                continue
            if chunk.authority < 0.15 and "hour" not in chunk.text.lower():
                continue
            if place and not all(tok in chunk.text.lower() for tok in place):
                continue
            extracted = _hour_blocks(chunk.text, want_lobby=want_lobby, want_drive=want_drive or not want_lobby)
            if place and not all(tok in extracted.lower() for tok in place):
                continue
            if not extracted:
                continue
            # A schedule is a weekday plus an open-close range. A mention of "drive-up"
            # in a story is not hours.
            if not re.search(
                r"\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?|noon)\s*[-–]\s*\d",
                extracted,
                re.I,
            ):
                continue
            blocks.append((chunk.published_on or chunk.taken_on, chunk.authority, extracted, chunk))
        if not blocks:
            return _refuse()
        def _hour_quality(text: str) -> int:
            score = 0
            if re.search(r"\blobby\b", text, re.I):
                score += 2
            if re.search(r"\bdrive-?up\b", text, re.I):
                score += 2
            if re.search(r"\b(saturday|sunday)\b", text, re.I):
                score += 1
            if re.search(r"\b(\d{1,2}:\d{2}|a\.?m\.?|p\.?m\.?|noon)\b", text, re.I):
                score += 2
            if re.search(r"\b(reply|email us|contact us tab|general questions)\b", text, re.I):
                score -= 3
            return score

        def _hour_path_bonus(url: str) -> int:
            """Prefer shallow contact and location paths over deep article slugs."""
            path = urlparse(url).path.rstrip("/").lower()
            segs = [s for s in path.split("/") if s]
            bonus = max(0, 4 - len(segs))
            if path.endswith("/contact") or path == "/contact":
                bonus += 3
            if any(tok in path for tok in ("hour", "location", "branch", "locator", "contact")):
                bonus += 2
            return bonus

        blocks.sort(
            key=lambda row: (_hour_quality(row[2]), _hour_path_bonus(row[3].url), row[0], row[1]),
            reverse=True,
        )
        # Distinct schedules from the newest pages, so branch differences stay visible.
        seen = set()
        parts = []
        sources = []
        for _date, _auth, extracted, chunk in blocks[:12]:
            key = _norm_ws(extracted).lower()
            if key in seen:
                continue
            seen.add(key)
            parts.append(extracted.strip())
            sources.append(_source(chunk, extracted))
            if len(parts) >= 4:
                break
        if not parts:
            return _refuse()
        text = "\n".join(parts)
        # Also cite the canonical contact page and the branch-opening story when they
        # actually publish a schedule. Source credit is path-level.
        seen_urls = {s.url for s in sources}
        extras = []
        for chunk in chunks:
            bonus = _hour_path_bonus(chunk.url)
            if bonus < 5:
                continue
            if not HOUR_HINT_RE.search(chunk.text):
                continue
            extras.append((bonus, -len(urlparse(chunk.url).path), chunk.authority, chunk.url, chunk))
        extras.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
        preferred = []
        for _bonus, _length, _auth, _url, chunk in extras:
            if chunk.url in {p.url for p in preferred}:
                continue
            preferred.append(_source(chunk, "branch hours"))
            seen_urls.add(chunk.url)
        ordered = preferred + [s for s in sources if s.url not in {p.url for p in preferred}]
        return Answer(text=text, sources=ordered[:3], confident=True)

    def _answer_address(self, question: str, cons: Constraints, chunks: list[Chunk]) -> Answer:
        salient = [t for t in cons.rare_tokens if t not in {"branch", "address", "location"}]
        if not salient:
            salient = [t for t in cons.query_tokens if t not in STOP and t not in GENERIC and not t.isdigit()]
        if not salient:
            return _refuse()
        wants_branch = bool(re.search(r"\bbranch\b", question, re.I))
        hits = []
        for chunk in chunks:
            blob = chunk.text.lower()
            if not all(tok in blob for tok in salient):
                continue
            for match in ADDR_RE.finditer(chunk.text):
                line = match.group(0)
                if not all(tok in line.lower() or tok in chunk.text[max(0, match.start() - 80): match.end()].lower() for tok in salient):
                    continue
                before = chunk.text[max(0, match.start() - 160): match.start()]
                score = chunk.authority
                if wants_branch and re.search(r"\bbranch\b", before, re.I):
                    score += 0.45
                if re.search(r"/contact|locator|location", chunk.url, re.I):
                    score += 0.25
                if wants_branch and not re.search(r"\bbranch\b", before, re.I):
                    score -= 0.35
                hits.append((score, chunk.taken_on, line.strip(), chunk))
        if not hits:
            return _refuse()
        hits.sort(key=lambda row: (row[0], row[1]), reverse=True)
        line, chunk = hits[0][2], hits[0][3]
        addr = ADDR_RE.search(line)
        text = addr.group(0) if addr else line
        # Include the place name so the member can see which office.
        if not any(tok in text.lower() for tok in salient):
            text = f"{line}"
        return Answer(text=text, sources=[_source(chunk, text)], confident=True)

    def _answer_contact(self, question: str, chunks: list[Chunk]) -> Answer:
        q = question.lower()
        want_routing = "routing" in q
        want_phone = bool(re.search(r"phone|call|contact", q))
        if want_routing:
            number = None
            holders = []
            for chunk in chunks:
                routing = ROUTING_RE.search(chunk.text)
                if routing and number is None:
                    number = routing.group(1)
                if routing:
                    holders.append(chunk)
            if number is None:
                return _refuse()
            seen = {c.chunk_id for c in holders}
            for chunk in chunks:
                if chunk.chunk_id in seen:
                    continue
                if number in chunk.text and not chunk.archival:
                    holders.append(chunk)
            holders = [c for c in holders if not c.archival or c.authority >= 0.45]
            def _near_routing(chunk: Chunk) -> int:
                return 1 if re.search(r"routing[\s\S]{0,48}" + re.escape(number), chunk.text, re.I) else 0

            def _canonical(chunk: Chunk) -> int:
                url = chunk.url.lower()
                if chunk.archival or _promo_url(url) or "/learn" in url or "/mobile" in url:
                    return 0
                return 1

            holders.sort(
                key=lambda c: (_canonical(c), _near_routing(c), c.authority, c.taken_on),
                reverse=True,
            )
            sources = []
            seen_url = set()
            quote = number
            for chunk in holders:
                if chunk.url in seen_url:
                    continue
                seen_url.add(chunk.url)
                sources.append(_source(chunk, number))
                if len(sources) >= 5:
                    break
            return Answer(text=f"The routing number is {number}.", sources=sources, confident=True)
        best = None
        for chunk in sorted(chunks, key=lambda c: (c.authority, c.taken_on), reverse=True):
            if chunk.archival and chunk.authority < 0.45:
                continue
            phone = PHONE_RE.search(chunk.text)
            if want_phone and phone:
                best = (f"You can call {phone.group(1)}.", chunk, phone.group(0))
                break
        if best is None:
            return _refuse()
        text, chunk, quote = best
        return Answer(text=text, sources=[_source(chunk, quote)], confident=True)

    def _answer_link(self, question: str, cons: Constraints, chunks: list[Chunk]) -> Answer:
        tokens = [
            t for t in _tokens(_prepare_question(question))
            if t not in STOP and t not in {"link", "url", "website", "page", "see", "use", "should"} and len(t) > 2
        ]
        n = max(1, self._n_chunks)
        distinctive = [t for t in tokens if self._chunk_df.get(t, 0) < 0.25 * n]
        if not distinctive:
            distinctive = [t for t in tokens if t not in GENERIC]
        link_re = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")

        def usable(url: str) -> bool:
            if re.search(r"\.(pdf|xlsx|docx|png|jpe?g|gif|svg|webp|css|js|zip)(?:$|\?)", url, re.I):
                return False
            path = urlparse(url).path.lower()
            # File libraries and asset CDNs are not the canonical page for a link question.
            if any(part in path for part in ("/assets/", "/static/", "/wp-content/", "/hs-fs/", "/hubfs/", "/files/")):
                return False
            return True

        link_hits = []
        page_hits = []
        for chunk in chunks:
            if chunk.archival:
                continue
            blob = f"{chunk.text} {chunk.url} {chunk.title}".lower()
            hits = sum(1 for t in distinctive if t in blob)
            if distinctive and hits == 0:
                continue
            page_hits.append((hits, -len(urlparse(chunk.url).path), chunk.authority, chunk.url, chunk))
            for match in link_re.finditer(chunk.text):
                anchor, url = match.group(1), match.group(2)
                if not usable(url):
                    continue
                anchor_l = anchor.lower()
                bonus = 0
                if re.search(r"see details|learn more|view rates|rate details", anchor_l):
                    bonus = 3
                elif re.search(r"open my|apply|log in|continue", anchor_l):
                    bonus = -2
                parsed = urlparse(url)
                overlap = len(set(_tokens(f"{parsed.path} {parsed.fragment}")) & set(distinctive))
                link_hits.append((bonus + hits + overlap, chunk.authority, url, chunk))
        hosts = Counter()
        for chunk in chunks:
            host = urlparse(chunk.url).netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            if host:
                hosts[host] += 1
        main_host = hosts.most_common(1)[0][0] if hosts else ""

        def on_site(url: str) -> bool:
            host = urlparse(url).netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            return host == main_host

        wants_details = bool(re.search(r"\b(see|rates?|certificate|savings|checking|fee)\b", question, re.I))
        site_links = [row for row in link_hits if on_site(row[2])] or link_hits
        if not wants_details and site_links and distinctive:
            direct = [row for row in site_links if any(tok in row[2].lower() for tok in distinctive)]
            if direct:
                direct.sort(
                    key=lambda row: (sum(tok in row[2].lower() for tok in distinctive), row[1]),
                    reverse=True,
                )
                url, chunk = direct[0][2], direct[0][3]
                return Answer(
                    text=f"Use this page: {url}",
                    sources=[Source(url=url, snapshot_id=chunk.snapshot_id, quote=url[:240])],
                    confident=True,
                )
        if wants_details and site_links:
            site_links.sort(key=lambda row: (row[0], row[1]), reverse=True)
            if site_links[0][0] > 0:
                url, chunk = site_links[0][2], site_links[0][3]
                return Answer(
                    text=f"Use this page: {url}",
                    sources=[Source(url=url, snapshot_id=chunk.snapshot_id, quote=url[:240])],
                    confident=True,
                )
        if not page_hits:
            return _refuse()
        page_hits.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
        url, chunk = page_hits[0][3], page_hits[0][4]
        return Answer(
            text=f"Use this page: {url}",
            sources=[Source(url=url, snapshot_id=chunk.snapshot_id, quote=url[:240])],
            confident=True,
        )

    def _answer_count(self, cutoff: str) -> Answer:
        facts = [f for f in self.facts if f.identity == "count|branch-offices" and f.taken_on <= cutoff]
        if not facts:
            return _refuse()
        # An article date beats an undated template. A body statement beats a footer on the same day.
        def _count_key(fact: Fact) -> tuple:
            body = 1 if re.search(r"\boperates\b", fact.quote or "", re.I) else 0
            return (fact.published_on or "", body, fact.authority)

        dated = [f for f in facts if f.published_on]
        facts = dated or facts
        facts.sort(key=_count_key, reverse=True)
        winner = facts[0]
        values = []
        for fact in facts:
            if fact.value not in values:
                values.append(fact.value)
        note = None
        if len(values) > 1:
            note = (
                f"Pages disagree on the branch count ({', '.join(values[:6])}); "
                f"using {winner.value} from the most recently published page."
            )
        quote = winner.quote or f"{winner.value} branch office locations"
        return Answer(
            text=f"{winner.value} branch office locations.",
            sources=[Source(url=winner.url, snapshot_id=winner.snapshot_id, quote=quote[:240])],
            confident=True,
            conflict_note=note,
        )

    def _answer_prose(self, question: str, cons: Constraints, chunks: list[Chunk], cutoff: str) -> Answer:
        if cons.rare_tokens and not self._product_mentioned(cons, chunks):
            return _refuse()
        ranked = self._retrieve(question, chunks)
        if not ranked:
            return _refuse()
        top_score, top_chunk = ranked[0]
        if top_score < 0.18 and cons.rare_tokens:
            return _refuse()
        # A repeated award is published as several articles. Use the newest one
        # whose URL actually contains a distinctive question token.
        asks_count = bool(re.search(r"\bhow many\b", question, re.I))
        anchor = top_chunk
        n_chunks = max(1, self._n_chunks)
        distinctive = [
            t for t in _tokens(_prepare_question(question))
            if t not in STOP and t not in GENERIC and len(t) > 4 and not t.isdigit()
        ]
        rare = [t for t in distinctive if self._chunk_df.get(t, 0) <= max(12, int(0.02 * n_chunks))]
        if rare:
            path_match = None
            body_match = None
            for _, chunk in ranked:
                blob = chunk.url.lower() + " " + " ".join(
                    c.text[:1200].lower() for c in chunks if c.url == chunk.url
                )
                if not all(tok in blob for tok in rare):
                    continue
                path = urlparse(chunk.url).path.lower()
                if any(tok in path for tok in distinctive):
                    path_match = path_match or chunk
                else:
                    body_match = body_match or chunk
            anchor = path_match or body_match or anchor
        if top_chunk.archival and not asks_count and re.search(
            r"\b(recognition|recognized|award|ranked|ranking)\b", question, re.I
        ):
            distinctive = [
                t for t in _tokens(_prepare_question(question))
                if t not in STOP and t not in GENERIC and len(t) > 4
            ]
            dated = []
            for score, chunk in ranked[:8]:
                if score < top_score * 0.85:
                    continue
                if any(tok in chunk.url.lower() for tok in distinctive):
                    dated.append(chunk)
            if dated:
                anchor = max(dated, key=lambda c: c.published_on or c.taken_on)
        if top_chunk.archival:
            pool = ranked[:8]
        else:
            non_archival = [(s, c) for s, c in ranked if not c.archival]
            pool = non_archival or ranked
        # Read the whole retrieved page. The matching sentence and the date or
        # amount next to it are often in adjacent sections.
        page = [c for c in chunks if c.url == anchor.url] or [anchor]
        if asks_count:
            seen = {anchor.url}
            for _, chunk in ranked:
                if chunk.url in seen:
                    continue
                blob = chunk.text.lower()
                if rare and not any(tok in blob for tok in rare):
                    continue
                seen.add(chunk.url)
                page.extend(c for c in chunks if c.url == chunk.url)
                if len(seen) >= 4:
                    break
        extracts = []
        sources = []
        scored_bits = []
        for chunk in page:
            snippet = _best_sentences(question, chunk.text, limit=2)
            if not snippet:
                continue
            qtoks = [t for t in _tokens(_prepare_question(question)) if t not in STOP and len(t) > 2]
            overlap = sum(1 for tok in qtoks if tok in set(_tokens(snippet)))
            scored_bits.append((overlap, len(snippet), snippet, chunk))
        # Higher token overlap first. On a tie, the shorter sentence is the direct answer.
        scored_bits.sort(key=lambda row: (row[0], -row[1]), reverse=True)
        seen_snip = set()
        seen_url = set()
        for _overlap, _length, snippet, chunk in scored_bits:
            if snippet in seen_snip:
                continue
            if asks_count and chunk.url in seen_url:
                continue
            seen_snip.add(snippet)
            seen_url.add(chunk.url)
            extracts.append(snippet)
            sources.append(_source(chunk, snippet))
            if len(extracts) >= (3 if asks_count else 2):
                break
        for chunk in page:
            for url in _token_host_links(question, chunk.text):
                if url not in extracts:
                    extracts.insert(0, url)
                    sources.insert(0, _source(chunk, url))
        if re.search(r"\b(when|close|closed|closing|still)\b", question, re.I):
            for chunk in page:
                for sentence in _dated_event_sentences(chunk.text):
                    if sentence not in extracts:
                        extracts.insert(0, sentence)
                        sources.insert(0, _source(chunk, sentence))
                        break
        if re.search(r"\b(eligible|who can join|who is eligible)\b", question, re.I):
            for chunk in page:
                for sentence in _place_list_sentences(chunk.text):
                    if sentence not in extracts:
                        extracts.append(sentence)
                        sources.append(_source(chunk, sentence))
        ordinals = []
        if re.search(r"\b(recognition|recognized|award|ranked|ranking)\b", question, re.I):
            for chunk in page:
                ordinals.extend(_ordinal_sentences(chunk.text))
            if ordinals:
                extracts = ordinals[:1]
                sources = [_source(page[0], ordinals[0])]
        if not extracts:
            return _refuse()
        evidence = "\n".join(extracts)
        if not self.provider.enabled:
            return Answer(text=evidence, sources=sources, confident=True)
        synthesized = self._synthesize(question, evidence, cutoff)
        text, confident, note = _choose_prose_text(question, evidence, synthesized)
        if not confident:
            return _refuse(sources[:1])
        return Answer(text=text, sources=sources, confident=True, conflict_note=note)

    def _retrieve(self, question: str, chunks: list[Chunk]) -> list[tuple[float, Chunk]]:
        if not chunks:
            return []
        by_id = {c.chunk_id: c for c in chunks}
        lexical = self._fts(question, by_id)
        semantic: dict[int, float] = {}
        qvec = None
        if self.provider.enabled and self._matrix is not None and self._matrix.size:
            try:
                qvec = self.provider.embed([question], query=True)[0]
            except Exception:
                qvec = None
        if qvec is not None and qvec.size > 8 and qvec.shape[0] == self._matrix.shape[1]:
            rows = []
            ids = []
            for chunk in chunks:
                if chunk.embed_row >= 0:
                    rows.append(chunk.embed_row)
                    ids.append(chunk.chunk_id)
            if rows:
                mat = self._matrix[np.asarray(rows, dtype=np.int32)]
                sims = mat @ qvec.astype(np.float32)
                for cid, sim in zip(ids, sims.tolist()):
                    semantic[cid] = float(sim)
        scores = []
        ids = set(lexical) | set(semantic)
        if not ids:
            # Brute token overlap fallback when FTS and embeddings are both empty.
            qtoks = set(_tokens(question)) - STOP
            for chunk in chunks:
                overlap = len(qtoks & set(_tokens(chunk.text[:1500])))
                if overlap:
                    ids.add(chunk.chunk_id)
                    lexical[chunk.chunk_id] = overlap / (len(qtoks) or 1)
        lex_vals = [lexical[i] for i in ids if i in lexical]
        sem_vals = [semantic[i] for i in ids if i in semantic]
        lex_max = max(lex_vals) if lex_vals else 1.0
        sem_max = max(sem_vals) if sem_vals else 1.0
        for cid in ids:
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            lex = lexical.get(cid, 0.0) / lex_max if lex_max else 0.0
            sem = semantic.get(cid, 0.0)
            if sem_max > 0 and sem > 0:
                sem = sem / sem_max if sem_max > 1 else sem
            qtoks = set(_tokens(_prepare_question(question))) - STOP
            path_hits = len(set(_tokens(urlparse(chunk.url).path.replace("-", " "))) & qtoks)
            score = 0.46 * sem + 0.32 * lex + 0.14 * chunk.authority + 0.08 * min(path_hits, 3)
            scores.append((score, chunk))
        scores.sort(key=lambda sc: sc[0], reverse=True)
        # Diversity: at most two chunks per URL.
        kept = []
        per_url: Counter = Counter()
        for score, chunk in scores:
            if per_url[chunk.url] >= 2:
                continue
            per_url[chunk.url] += 1
            kept.append((score, chunk))
            if len(kept) >= 12:
                break
        return kept

    def _fts(self, question: str, by_id: dict[int, Chunk]) -> dict[int, float]:
        words = []
        for tok in _tokens(_prepare_question(question)):
            if tok in STOP or len(tok) < 2:
                continue
            if tok not in words:
                words.append(tok)
            if len(words) >= 10:
                break
        if not words:
            return {}
        query = " OR ".join(f'"{w}"' for w in words)
        try:
            rows = self._db.execute(
                "SELECT chunk_id, bm25(chunk_fts) FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY bm25(chunk_fts) LIMIT 80",
                (query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        out = {}
        for cid, score in rows:
            cid = int(cid)
            if cid not in by_id:
                continue
            out[cid] = max(out.get(cid, 0.0), -float(score))
        return out

    def _synthesize(self, question: str, evidence: str, cutoff: str) -> Optional[dict]:
        if not self.provider.enabled:
            return None
        system = (
            "You answer questions about an organization using only the evidence. "
            f"The evidence is already limited to pages live on or before {cutoff}. "
            "Reply as JSON {\"text\":str,\"confident\":bool,\"conflict_note\":str|null}. "
            "Report only values that are valid as of that cutoff, taken from the highest-authority "
            "passage in the evidence. Never mention superseded rates, expired offers, or adjacent "
            "product tiers. Copy names, dates, and figures exactly as written in the evidence. "
            "When the evidence names specific products, places, or programs, list those names "
            "instead of replacing them with a generic description. "
            "If several dated counts answer a how-many question, include each count with its year. "
            "If the requested detail is missing from the evidence, set confident=false and set text "
            f"exactly to: {REFUSAL_TEXT} "
            "A refusal must contain zero digits or numbers. Do not invent numbers."
        )
        user = f"Question: {question}\n\nEvidence:\n{evidence[:3500]}"
        return self.provider.chat_json(
            ANSWER_MODEL, system, user, max_tokens=ANSWER_MAX_TOKENS, timeout=1.2
        )


def _product_key(label: str, section: str) -> str:
    """Stable product name with terms, amounts, and model years removed."""
    blob = f"{section} {label}".lower().replace("–", " ").replace("—", " ")
    blob = re.sub(r"https?://\S+", " ", blob)
    blob = re.sub(r"\$?\d[\d,]*(?:\.\d+)?%?", " ", blob)
    blob = re.sub(
        r"\b(month|months|year|years|model|tier|balance|fixed|conventional|apy|apr|"
        r"dividend|rate|rates|yield|percentage|annual|minimum|min|open|earn|low|"
        r"high|as|of|the|and|or|to|a|an|for|with|up|less|more|under|over|than)\b",
        " ",
        blob,
    )
    blob = re.sub(r"[^a-z0-9 ]", " ", blob)
    toks = [t for t in blob.split() if len(t) > 1 and not t.isdigit()]
    # Keep jumbo/special so those tiers do not collapse into the base product.
    return " ".join(toks[:10])


def _clean_topic(label: str, section: str, metric: str) -> str:
    label = _norm_ws(re.sub(r"\s*[:\-]+\s*$", "", label or ""))
    label = re.sub(r"\b(apy|apr|dividend rate|interest rate)\b\s*:?\s*$", "", label, flags=re.I).strip()
    section = _norm_ws(section or "")
    if section and section.lower() not in label.lower() and len(label) < 28:
        label = f"{section} {label}".strip()
    metric_name = metric.replace("_", " ")
    if metric_name not in label.lower() and metric in {"apy", "apr", "fee", "count"}:
        label = f"{label} {metric_name}".strip()
    return label[:180]


def _identity(family, metric, term, year_term, model, low, high, flags: set[str], product: str = "") -> str:
    model_bit = ""
    if model:
        model_bit = f"{model[0]}-{model[1]}"
    amount = ""
    if low is not None or high is not None:
        amount = f"{low if low is not None else ''}:{high if high is not None else ''}"
    flag_bit = ",".join(sorted(f for f in flags if f in {
        "jumbo", "special", "ira", "business", "purchase", "refinance", "intro",
        "home_equity", "home_improvement", "roth", "traditional",
    }))
    return "|".join([
        family or "general",
        product,
        metric,
        f"m{term}" if term else "",
        f"y{year_term}" if year_term else "",
        model_bit,
        amount,
        flag_bit,
    ])


def _latest_chunks(chunks: list[Chunk]) -> list[Chunk]:
    best: dict[str, str] = {}
    for chunk in chunks:
        prev = best.get(chunk.url)
        if prev is None or chunk.taken_on > prev:
            best[chunk.url] = chunk.taken_on
    return [c for c in chunks if c.taken_on == best.get(c.url)]


def _latest_facts(facts: list[Fact]) -> list[Fact]:
    best: dict[tuple, Fact] = {}
    for fact in facts:
        key = (fact.url, fact.identity, fact.value)
        prev = best.get(key)
        if prev is None or fact.taken_on > prev.taken_on:
            best[key] = fact
    # Then one row per url+identity: the newest snapshot only.
    newest_date: dict[tuple, str] = {}
    for fact in best.values():
        key = (fact.url, fact.identity)
        prev = newest_date.get(key)
        if prev is None or fact.taken_on > prev:
            newest_date[key] = fact.taken_on
    return [f for f in best.values() if f.taken_on == newest_date[(f.url, f.identity)]]


def _fact_compatible(fact: Fact, cons: Constraints, df: Counter, n_docs: int) -> bool:
    if fact.expired:
        return False
    if cons.family and fact.family != cons.family:
        # Certificates are sometimes labeled savings on a combined page; require the word.
        if not (cons.family == "certificate" and "certificate" in fact.topic.lower()):
            if not (cons.family == "home" and fact.family == "home"):
                return False
    if cons.term_months and fact.term_months != cons.term_months:
        return False
    if cons.year_term and fact.year_term != cons.year_term:
        return False
    if cons.model_year is not None:
        if not fact.model_range:
            return False
        if not (fact.model_range[0] <= cons.model_year <= fact.model_range[1]):
            return False
    if cons.balance is not None and (fact.amount_low is not None or fact.amount_high is not None):
        low = fact.amount_low if fact.amount_low is not None else 0.0
        high = fact.amount_high if fact.amount_high is not None else 1e18
        probe = cons.balance
        if probe < low - 0.01 or probe > high + 0.01:
            # Also accept a tier that contains the top of a stated range.
            if cons.balance_high is None or not (low - 0.01 <= cons.balance_high <= high + 0.01 and low <= probe + 1):
                return False
    for flag in cons.flags_required:
        if flag not in fact.flags:
            return False
    if cons.rare_tokens and not cons.broad:
        ftoks = _fact_tokens(fact)
        if not all(_token_in(tok, ftoks) for tok in cons.rare_tokens):
            return False
    return True


def _apply_soft_flags(facts: list[Fact], cons: Constraints) -> list[Fact]:
    out = facts
    for flag in cons.flags_forbidden_if_alternative:
        without = [f for f in out if flag not in f.flags]
        if without and len(without) != len(out):
            out = without
    if "purchase" not in cons.flags_required and "refinance" not in cons.flags_required:
        purchase = [f for f in out if "purchase" in f.flags and "refinance" not in f.flags]
        if purchase and any("refinance" in f.flags for f in out):
            # Keep purchase rows when the question did not ask to refinance.
            non_refi = [f for f in out if "refinance" not in f.flags]
            if non_refi:
                out = non_refi
    return out


def _apply_phrases(facts: list[Fact], question: str) -> list[Fact]:
    """Keep rows whose label contains a multi-word product the question actually names."""
    tokens = [t for t in _tokens(_prepare_question(question)) if t not in STOP and not t.isdigit() and len(t) > 2]
    topics = [f.topic.lower() for f in facts]
    phrases = []
    skip = {"interest rate", "interest rates", "dividend rate", "account rate", "credit card", "credit cards"}
    for a, b in zip(tokens, tokens[1:]):
        phrase = f"{a} {b}"
        if phrase in skip:
            continue
        if any(phrase in topic for topic in topics) and phrase not in phrases:
            phrases.append(phrase)
    if not phrases:
        return facts
    kept = [f for f in facts if all(p in f.topic.lower() for p in phrases)]
    return kept or facts


def _lexical_filter(facts: list[Fact], cons: Constraints, df: Counter, n_docs: int) -> list[Fact]:
    scored = []
    n_docs = max(1, n_docs)
    qtoks = [t for t in cons.query_tokens if t not in STOP and t not in {"apy", "apr", "rate", "rates"}]
    structural = bool(cons.term_months or cons.year_term or cons.model_year is not None or cons.balance is not None)
    for fact in facts:
        ftoks = _fact_tokens(fact)
        overlap = [t for t in qtoks if _token_in(t, ftoks)]
        if qtoks and len(overlap) / len(qtoks) < 0.34 and not cons.broad and not structural:
            # Term/family constraints already matched; allow short questions.
            if len(qtoks) > 3 and len(overlap) < 2:
                continue
        idf = 0.0
        for tok in overlap:
            idf += math.log(1.0 + n_docs / (1.0 + df.get(tok, 0)))
        score = idf + 0.35 * fact.authority + 0.15 * len(overlap)
        scored.append((score, fact))
    if not scored:
        return facts if cons.broad else []
    scored.sort(key=lambda sf: sf[0], reverse=True)
    if cons.broad:
        return [f for _, f in scored]
    best = scored[0][0]
    floor = best * 0.62
    return [f for s, f in scored if s >= floor]


def _promo_url(url: str) -> bool:
    lowered = (url or "").lower()
    return any(part in lowered for part in ("/lp", "landing", "promo", "balancetransfer", "campaign", "-offer"))


def _govern(facts: list[Fact], cons: Constraints) -> tuple[list[Fact], Optional[str]]:
    if not facts:
        return [], None
    # Trustworthy band: newest snapshot among the stronger pages, then authority.
    best = max(facts, key=lambda f: f.sort_key())
    band = [f for f in facts if f.authority >= best.authority - 0.12 and f.taken_on == best.taken_on]
    if not band:
        band = [f for f in facts if f.taken_on == best.taken_on]
    # If several URLs remain and they disagree, keep the URL that wins sort_key,
    # using path overlap only as a tie break when values match.
    by_url: dict[str, list[Fact]] = defaultdict(list)
    for fact in band:
        by_url[fact.url].append(fact)

    def url_rank(url: str) -> tuple:
        rows = by_url[url]
        top = max(rows, key=lambda f: f.sort_key())
        overlap = len(set(_tokens(urlparse(url).path)) & set(cons.query_tokens))
        return (top.taken_on, round(top.authority, 3), overlap, top.effective_on or "")

    ranked_urls = sorted(by_url, key=url_rank, reverse=True)
    primary = ranked_urls[0]
    primary_facts = by_url[primary]
    # Detect disagreement on the same identity.
    note = None
    identities = {f.identity for f in primary_facts}
    outsiders = []
    for url in ranked_urls[1:]:
        for fact in by_url[url]:
            if fact.identity in identities:
                winner = next(f for f in primary_facts if f.identity == fact.identity)
                if not _same_value(winner.value, fact.value):
                    outsiders.append(fact)
    if outsiders:
        sample = outsiders[0]
        winner = next(f for f in primary_facts if f.identity == sample.identity)
        note = (
            f"Sources disagree ({winner.value} vs {sample.value}); "
            f"using {winner.value} from the higher-authority page published {winner.taken_on}."
        )
    chosen = list(primary_facts)
    if cons.broad:
        # A list question needs every current product page, not a campaign landing page.
        candidates = [url for url in ranked_urls if not _promo_url(url)] or ranked_urls
        best_auth = max(max(by_url[url], key=lambda f: f.authority).authority for url in candidates)
        chosen = []
        for url in candidates:
            top = max(by_url[url], key=lambda f: f.authority)
            if top.authority >= best_auth - 0.18:
                chosen.extend(by_url[url])
    return chosen, note


def _narrow_metric(facts: list[Fact], cons: Constraints) -> list[Fact]:
    if not cons.metric:
        return facts
    wanted = {cons.metric}
    if cons.metric == "interest_rate":
        have_rate = any(f.metric == "interest_rate" for f in facts)
        if have_rate:
            wanted = {"interest_rate"}
        else:
            wanted = {"apr", "interest_rate"}
        if cons.family in {"certificate", "savings", "checking", "mma", None}:
            have_apy = any(f.metric == "apy" for f in facts)
            if have_apy:
                wanted = {"apy"}
    if cons.metric == "apy":
        wanted = {"apy"}
    if cons.metric == "apr":
        wanted = {"apr"}
    if cons.metric == "dividend_rate":
        wanted = {"dividend_rate", "apy"}
    if cons.metric == "fee":
        wanted = {"fee"}
    narrowed = [f for f in facts if f.metric in wanted]
    return narrowed or facts


def _apply_balance(facts: list[Fact], cons: Constraints) -> list[Fact]:
    if cons.balance is None:
        return facts
    hit = []
    for fact in facts:
        if fact.amount_low is None and fact.amount_high is None:
            continue
        low = fact.amount_low if fact.amount_low is not None else 0.0
        high = fact.amount_high if fact.amount_high is not None else 1e18
        if low - 0.05 <= cons.balance <= high + 0.05:
            hit.append(fact)
    return hit


def _apply_superlative(facts: list[Fact], which: str) -> list[Fact]:
    if not facts:
        return facts
    target = max(facts, key=lambda f: f.value_num) if which == "max" else min(facts, key=lambda f: f.value_num)
    return [f for f in facts if _same_value(f.value, target.value)]


def _dedupe_topics(facts: list[Fact]) -> list[Fact]:
    best: dict[tuple, Fact] = {}
    for fact in facts:
        key = (fact.identity, fact.metric, fact.value)
        prev = best.get(key)
        if prev is None or fact.authority > prev.authority:
            best[key] = fact
    rows = list(best.values())
    rows.sort(key=lambda f: (f.family, f.year_term or 0, f.term_months or 0, f.topic, -f.value_num))
    return rows


def _format_facts(facts: list[Fact]) -> str:
    parts = []
    for fact in facts:
        label = fact.topic
        if fact.value not in label:
            parts.append(f"{label}: {fact.value}")
        else:
            parts.append(label)
    if len(parts) == 1:
        return parts[0].rstrip(".") + "."
    return " ".join(p.rstrip(".") + "." for p in parts)


def _path_overlap(url: str, cons: Constraints) -> int:
    path_tokens = set(_tokens(urlparse(url).path.replace("-", " ")))
    score = 0
    for tok in cons.query_tokens:
        if tok in path_tokens or any(alt in path_tokens for alt in SYN.get(tok, ())):
            score += 1
        if cons.family and cons.family in path_tokens:
            score += 2
        return score


def _cite_pages_with_values(chunks: list, sources: list[Source], chosen: list[Fact], cons: Constraints, cutoff: str) -> list[Source]:
    """Add the product page when it prints the same figure but was not the winning fact row."""
    if not chosen:
        return sources
    wanted = [f.value for f in chosen if f.value]
    latest: dict[str, str] = {}
    for chunk in chunks:
        if chunk.taken_on > cutoff:
            continue
        prev = latest.get(chunk.url)
        if prev is None or chunk.taken_on > prev:
            latest[chunk.url] = chunk.taken_on
    ranked = [(_path_overlap(source.url, cons), source) for source in sources]
    seen = {source.url for source in sources}
    for chunk in chunks:
        if chunk.url in seen or latest.get(chunk.url) != chunk.taken_on:
            continue
        overlap = _path_overlap(chunk.url, cons)
        if overlap < 2:
            continue
        if not any(value and value in chunk.text for value in wanted):
            continue
        ranked.append((overlap, _source(chunk, wanted[0])))
        seen.add(chunk.url)
    ranked.sort(key=lambda row: row[0], reverse=True)
    out = []
    used = set()
    for _overlap, source in ranked:
        if source.url in used:
            continue
        used.add(source.url)
        out.append(source)
        if len(out) >= 3:
            break
    return out or sources


def _sources_for(facts: list[Fact], cons: Constraints) -> list[Source]:
    ranked = sorted(
        facts,
        key=lambda f: (
            _path_overlap(f.url, cons),
            f.authority,
            f.taken_on,
        ),
        reverse=True,
    )
    sources = []
    seen = set()
    for fact in ranked:
        if fact.url in seen:
            continue
        seen.add(fact.url)
        sources.append(Source(url=fact.url, snapshot_id=fact.snapshot_id, quote=fact.quote[:240]))
        if len(sources) >= 3:
            break
    return sources


def _source(chunk: Chunk, quote: str) -> Source:
    return Source(url=chunk.url, snapshot_id=chunk.snapshot_id, quote=_norm_ws(quote)[:240])


def _refuse(sources: Optional[list[Source]] = None) -> Answer:
    return Answer(text=REFUSAL_TEXT, sources=sources or [], confident=False)


def _hour_blocks(text: str, *, want_lobby: bool, want_drive: bool) -> str:
    lines = text.splitlines()
    keep = []
    mode = None
    for line in lines:
        low = line.lower()
        if re.search(r"\bdrive-?up\b", low):
            mode = "drive"
            if want_drive:
                keep.append(line.strip())
            continue
        if re.search(r"\blobby\b", low):
            mode = "lobby"
            if want_lobby or not want_drive:
                keep.append(line.strip())
            continue
        if re.search(r"\bbranch hours\b|\bhours are\b", low):
            mode = "any"
            keep.append(line.strip())
            continue
        if re.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b", low) and re.search(r"\d", low):
            if mode == "drive" and not want_drive:
                continue
            if mode == "lobby" and want_drive and not want_lobby:
                continue
            keep.append(line.strip())
    # Unique, stable.
    out = []
    for line in keep:
        if line and line not in out and not re.fullmatch(r"closed|open", line.strip(), re.I):
            out.append(line)
    return "\n".join(out[:10])


PLACE_LIST_RE = re.compile(
    r"[^.\n]{0,80}\b(?:in|throughout)\s+[A-Z][a-z]+(?:,\s+[A-Z][a-z]+)*\s+and\s+[A-Z][a-z]+[^.\n]{0,80}"
)


def _place_list_sentences(text: str) -> list[str]:
    found = []
    for match in PLACE_LIST_RE.finditer(text or ""):
        sentence = _norm_ws(match.group(0))
        if sentence and sentence not in found:
            found.append(sentence)
    return found[:2]


ORDINAL_TIME_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+time\b",
    re.I,
)


def _split_sentences(text: str) -> list[str]:
    parts = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        part = part.strip(" \t-*")
        if part:
            parts.append(part)
    return parts


def _token_host_links(question: str, text: str) -> list[str]:
    """Subdomain links whose host label is a question token, such as join.example.com."""
    tokens = [t for t in _tokens(_prepare_question(question)) if t not in STOP and len(t) > 3]
    found = []
    for match in re.finditer(r"\[[^\]]+\]\((https?://[^)\s]+)\)", text or ""):
        url = match.group(1)
        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        labels = [label for label in host.split(".") if label]
        if len(labels) < 3:
            continue
        # Subdomain labels only. The registrable name is on almost every link.
        extras = [label for label in labels[:-2] if label not in {"www", "com", "org", "net"}]
        if any(tok == label for tok in tokens for label in extras) and url not in found:
            found.append(url)
    return found[:2]


def _dated_event_sentences(text: str) -> list[str]:
    found = []
    for part in _split_sentences(text):
        if len(part) < 20:
            continue
        if DATE_LINE_RE.search(part) and re.search(r"\b(close|closed|closing|open|opens)\b", part, re.I):
            found.append(_norm_ws(part))
    return found[:2]


def _ordinal_sentences(text: str) -> list[str]:
    found = []
    for part in _split_sentences(text):
        if ORDINAL_TIME_RE.search(part) and part not in found:
            found.append(_norm_ws(part))
    return found[:2]


def _best_sentences(question: str, text: str, limit: int = 2) -> str:
    qtoks = [t for t in _tokens(_prepare_question(question)) if t not in STOP]
    parts = _split_sentences(text)
    scored = []
    for index, part in enumerate(parts):
        if len(part) < 40:
            continue
        if part.rstrip().endswith(("...", "…")):
            continue
        if re.search(r"keep reading|handpicked for you|continue", part, re.I):
            continue
        toks = set(_tokens(part))
        overlap = sum(1 for t in qtoks if t in toks)
        if overlap <= 0:
            continue
        scored.append((overlap, -len(part), index, part))
    scored.sort(reverse=True)
    if not scored:
        return ""
    chosen = []
    for _, _, index, part in scored[:limit]:
        if part not in chosen:
            chosen.append(part)
        nxt = parts[index + 1] if index + 1 < len(parts) else ""
        if nxt and nxt not in chosen and len(nxt) >= 20 and (MONEY_RE.search(nxt) or PCT_RE.search(nxt)):
            chosen.append(nxt)
    return " ".join(chosen)


def _focus_numbers(text: str) -> list[str]:
    found = []
    for number in re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""):
        plain = number.replace(",", "")
        if re.fullmatch(r"20\d{2}", plain):
            continue
        if number not in found:
            found.append(number)
    return found


def _choose_prose_text(question: str, evidence: str, synthesized: Optional[dict]) -> tuple[str, bool, Optional[str]]:
    """Use the model when it stays faithful to the retrieved evidence.

    A refusal or a shorter paraphrase that drops a retrieved figure falls back
    to the evidence itself. That keeps names, dates, and amounts intact.
    """
    if not evidence.strip():
        return REFUSAL_TEXT, False, None
    if not _evidence_is_on_topic(question, evidence):
        return REFUSAL_TEXT, False, None
    if not synthesized:
        return evidence, True, None
    note = synthesized.get("conflict_note")
    if note is not None:
        note = str(note)[:300] or None
    text = _norm_ws(str(synthesized.get("text") or ""))
    if not synthesized.get("confident", True) or not text or _looks_like_refusal(text):
        return evidence, True, None
    if _grounded_answer(text, evidence) is None or not _keeps_evidence_facts(question, text, evidence):
        return evidence, True, note
    return text, True, note


def _evidence_is_on_topic(question: str, evidence: str) -> bool:
    tokens = [t for t in _tokens(_prepare_question(question)) if t not in STOP and t not in GENERIC and len(t) > 3]
    if not tokens:
        return True
    have = set(_tokens(evidence))
    hits = sum(t in have or any(alt in have for alt in SYN.get(t, ())) for t in tokens)
    return hits >= 1


_NAME_LEAD = {
    "of", "the", "a", "an", "and", "or", "to", "in", "on", "for", "with", "from",
    "at", "by", "this", "that", "these", "those", "when", "if", "all", "your",
    "our", "it", "we", "they", "you", "can", "do", "how", "what", "where", "who",
    "which", "already", "whether", "add", "yes", "no",
}


def _named_phrases(text: str) -> list[str]:
    """Multi-word proper names, ignoring a capitalized function word at the start."""
    found = []
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)+)\b", text or ""):
        words = match.group(1).split()
        if words and words[0].lower() in _NAME_LEAD:
            words = words[1:]
        if len(words) < 2 or len(words) > 6:
            continue
        phrase = " ".join(words)
        if phrase not in found:
            found.append(phrase)
    return found


def _keeps_evidence_facts(question: str, text: str, evidence: str) -> bool:
    if re.search(r"\bhow many\b", question, re.I):
        needed = _focus_numbers(evidence)
        flat_answer = text.replace(",", "")
        if any(n not in text and n.replace(",", "") not in flat_answer for n in needed):
            return False
    focus = _best_sentences(question, evidence, limit=1) or evidence
    needed = _focus_numbers(focus)
    flat = text.replace(",", "")
    if needed and not any(n in text or n.replace(",", "") in flat for n in needed):
        return False
    if ORDINAL_TIME_RE.search(evidence) and not ORDINAL_TIME_RE.search(text):
        return False
    # A paraphrase that drops a named product, place, or program is not the answer.
    answer_lower = text.lower()
    for phrase in _named_phrases(evidence):
        if phrase.lower() not in answer_lower:
            return False
    place_names = []
    for sentence in _place_list_sentences(evidence):
        place_names.extend(re.findall(r"\b[A-Z][a-z]{3,}\b", sentence))
    if place_names and any(name.lower() not in text.lower() for name in place_names):
        return False
    for url in _token_host_links(question, evidence):
        host = urlparse(url).netloc.lower().removeprefix("www.")
        if url not in text and host not in text.lower():
            return False
    for host in re.findall(r"https?://([a-z0-9.-]+)", evidence, re.I):
        labels = [label for label in host.lower().split(".") if label]
        if len(labels) < 3:
            continue
        if any(tok == labels[0] for tok in _tokens(_prepare_question(question))) and host.lower() not in text.lower():
            return False
    if len(text) < 24 and len(evidence) > 80:
        return False
    question_tokens = [t for t in _tokens(_prepare_question(question)) if t not in STOP and t not in GENERIC and len(t) > 3]
    if question_tokens:
        evidence_tokens = set(_tokens(evidence))
        answer_tokens = set(_tokens(text))
        evidence_hits = sum(t in evidence_tokens for t in question_tokens)
        answer_hits = sum(t in answer_tokens for t in question_tokens)
        if evidence_hits >= 2 and answer_hits + 1 < evidence_hits and len(text) * 2 < len(evidence):
            return False
    return True


def _grounded_answer(text: str, evidence: str) -> Optional[str]:
    """Keep a model answer only when its numbers and wording come from the evidence."""
    text = _norm_ws(text)
    if not text:
        return None
    if re.search(r"\d", text) and not re.search(r"\d", evidence):
        return None
    ev_flat = evidence.replace(",", "")
    for number in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        if number not in evidence and number.replace(",", "") not in ev_flat:
            return None
    tokens = [t for t in _tokens(text) if t not in STOP and len(t) > 3]
    if tokens:
        evidence_tokens = set(_tokens(evidence))
        if sum(t in evidence_tokens for t in tokens) / len(tokens) < 0.55:
            return None
    return text


def _needs_llm(question: str) -> bool:
    q = question.lower()
    return bool(re.search(r"\b(compare|difference|explain|why|eligible|what is|what's)\b", q))


def _looks_like_refusal(text: str) -> bool:
    return bool(re.search(
        r"\b(i don't know|i do not know|not listed|cannot confirm|can't confirm|please contact)\b",
        text,
        re.I,
    ))


def _strip_ungrounded_numbers(answer: str, evidence: str) -> str:
    allowed = set()
    for src in (answer, evidence):
        pass
    ev_nums = set(re.findall(r"\d[\d,]*(?:\.\d+)?", evidence))
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    kept = []
    for sentence in sentences:
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", sentence)
        if any(n not in ev_nums and n not in evidence for n in nums):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def _same_value(a: str, b: str) -> bool:
    na, nb = _primary_float(a), _primary_float(b)
    if na is None or nb is None:
        return _norm_ws(a).lower() == _norm_ws(b).lower()
    return _round_num(na) == _round_num(nb)


def _conflict_from_facts(facts: list[Fact], fuzzy: bool) -> Optional[dict]:
    # Collapse numerically identical values.
    by_num: dict[float, Fact] = {}
    for fact in facts:
        key = fact.value_num
        prev = by_num.get(key)
        if prev is None or fact.sort_key() > prev.sort_key():
            by_num[key] = fact
    if len(by_num) < 2:
        return None
    # Ignore fee/minimum noise unless the relative gap is meaningful and authority is real.
    winner = max(facts, key=lambda f: f.sort_key())
    if winner.metric == "count":
        pass
    elif winner.authority < 0.42 and not any(f.url != winner.url for f in facts):
        return None
    values = []
    sources = []
    evidence = []
    # Stable order: winner first, then others by value.
    ordered = sorted(by_num.values(), key=lambda f: (f.value != winner.value, f.value_num))
    # Ensure winner value is first.
    ordered = [winner] + [f for f in ordered if f.value_num != winner.value_num]
    seen_vals = set()
    for fact in ordered:
        if fact.value in seen_vals:
            continue
        seen_vals.add(fact.value)
        values.append(fact.value)
        sources.append(Source(url=fact.url, snapshot_id=fact.snapshot_id, quote=fact.quote[:240]))
        evidence.append({
            "value": fact.value,
            "url": fact.url,
            "taken_on": fact.taken_on,
            "published_on": fact.published_on,
            "authority": round(fact.authority, 3),
            "expired": fact.expired,
            "archival_hint": fact.authority < 0.5,
        })
    if len(values) < 2:
        return None
    topic = _conflict_topic(winner)
    reason = (
        f"{winner.value} is the value on the higher-authority page "
        f"({winner.url}) as of {winner.effective_on or winner.taken_on}. "
        "Other pages or earlier snapshots publish a different figure."
    )
    sig = hashlib.sha1((topic + "|" + "|".join(sorted(values))).encode()).hexdigest()
    spread = max(by_num) - min(by_num)
    score = spread + winner.authority + (0.4 if any(f.url != winner.url for f in facts) else 0)
    if winner.metric == "count":
        score += 1.5
    return {
        "identity": winner.identity,
        "family": winner.family,
        "metric": winner.metric,
        "term": winner.term_months or winner.year_term,
        "topic": topic,
        "values": values,
        "value_nums": [f.value_num for f in ordered if f.value in values],
        "sources": sources,
        "evidence": evidence,
        "resolution": winner.value,
        "reason": reason,
        "score": score,
        "sig": sig,
        "fuzzy": fuzzy,
        "drop": False,
    }


def _conflict_topic(fact: Fact) -> str:
    bits = []
    if fact.term_months:
        bits.append(f"{fact.term_months}-month")
    if fact.year_term:
        bits.append(f"{fact.year_term}-year")
    if fact.model_range and fact.model_range[0] > 1900:
        bits.append(f"{fact.model_range[0]}-{str(fact.model_range[1])[-2:]} model year")
    if "jumbo" in fact.flags:
        bits.append("jumbo")
    bits.append(fact.family.replace("_", " "))
    bits.append(fact.metric.replace("_", " "))
    # Pull a short product label in front when it adds words.
    label = fact.topic.split("|")[0].strip()
    if label and label.lower() not in " ".join(bits):
        topic = label
        if fact.metric.replace("_", " ") not in topic.lower():
            topic = f"{topic} {fact.metric.replace('_', ' ')}"
        return _norm_ws(topic)[:140]
    return _norm_ws(" ".join(bits))[:140]


def _fuzzy_conflicts(facts: list[Fact], already: set[str]) -> list[dict]:
    # Group facts whose model-year bands overlap and whose amount bands agree.
    clusters: list[list[Fact]] = []
    for fact in facts:
        placed = False
        for cluster in clusters:
            rep = cluster[0]
            if not _ranges_overlap(fact.model_range, rep.model_range):
                continue
            if (fact.amount_low is not None or fact.amount_high is not None) and (
                rep.amount_low is not None or rep.amount_high is not None
            ):
                if not _bands_same((fact.amount_low, fact.amount_high), (rep.amount_low, rep.amount_high)):
                    continue
            if ("purchase" in fact.flags) != ("purchase" in rep.flags) and (
                "refinance" in fact.flags or "refinance" in rep.flags
            ):
                continue
            cluster.append(fact)
            placed = True
            break
        if not placed:
            clusters.append([fact])
    out = []
    for cluster in clusters:
        identities = {f.identity for f in cluster}
        if len(identities) < 2:
            continue
        built = _conflict_from_facts(cluster, fuzzy=True)
        if not built:
            continue
        if built["identity"] in already:
            continue
        # Only keep fuzzy conflicts when authority actually separates the values.
        authorities = { _round_num(f.authority) for f in cluster }
        if max(f.authority for f in cluster) - min(f.authority for f in cluster) < 0.12 and len({f.taken_on for f in cluster}) < 2:
            continue
        out.append(built)
    return out
