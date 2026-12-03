"""Turning the place a user names into the area or subarea the listings are stored under.

Handles Lagos shorthand ("VI", "Lekki Ph 1"), places stored as a subarea ("Lekki Phase 1",
"Oniru", "Sangotedo"), close misspellings ("Yabba"), and nearby covered areas for places
we don't cover yet ("Mile 12").
"""

import re
import time

from loguru import logger
from sqlalchemy import text

from db import get_engine
from scraping.location_normalizer import normalize_location

# Shorthand people type -> the name the listings use.
ALIASES = {
    "vi": "Victoria Island", "v.i": "Victoria Island", "v.i.": "Victoria Island", "v/i": "Victoria Island",
    "victoria island": "Victoria Island", "victoria": "Victoria Island",
    "lekki phase 1": "Lekki Phase 1", "lekki phase one": "Lekki Phase 1", "lekki ph 1": "Lekki Phase 1",
    "lekki ph1": "Lekki Phase 1", "phase 1": "Lekki Phase 1", "phase one": "Lekki Phase 1",
    "lekki phase 2": "Lekki Phase 2", "lekki phase two": "Lekki Phase 2", "lekki ph 2": "Lekki Phase 2",
    "ikeja gra": "Ikeja", "gra ikeja": "Ikeja", "ikeja g.r.a": "Ikeja",
    "somolu": "Shomolu", "sholumu": "Shomolu", "obalende": "Ikoyi",
    "festac town": "Festac", "sango": "Sangotedo",
}

# Places a user might name -> covered areas close to them, nearest first.
NEARBY = {
    "mile 12": ["Ketu", "Ogudu", "Kosofe", "Ikorodu", "Maryland", "Magodo"],
    "ketu": ["Ogudu", "Kosofe", "Maryland", "Magodo", "Ikorodu"],
    "ojota": ["Ogudu", "Ketu", "Maryland", "Magodo", "Gbagada"],
    "egbeda": ["Alimosho", "Isolo", "Agege", "Ikeja"],
    "ikotun": ["Alimosho", "Isolo", "Ago Palace Okota"],
    "idimu": ["Alimosho", "Isolo", "Ikeja"],
    "ipaja": ["Alimosho", "Agege", "Ikeja"],
    "iyana ipaja": ["Alimosho", "Agege", "Ikeja"],
    "abule egba": ["Agege", "Alimosho", "Ogba", "Ikeja"],
    "badagry": ["Amuwo Odofin", "Festac", "Surulere"],
    "ojo": ["Amuwo Odofin", "Festac", "Surulere"],
    "satellite town": ["Amuwo Odofin", "Festac", "Surulere"],
    "festac": ["Amuwo Odofin", "Isolo", "Surulere"],
    "ajao estate": ["Isolo", "Ikeja", "Mushin", "Surulere"],
    "oshodi": ["Isolo", "Mushin", "Ikeja", "Surulere"],
    "makoko": ["Yaba", "Surulere", "Shomolu"],
    "ebute metta": ["Yaba", "Surulere", "Shomolu"],
    "oyingbo": ["Yaba", "Surulere"],
    "akoka": ["Yaba", "Bariga", "Shomolu", "Gbagada"],
    "palmgrove": ["Shomolu", "Ilupeju", "Yaba", "Maryland"],
    "ojuelegba": ["Surulere", "Yaba", "Mushin"],
    "anthony": ["Maryland", "Ilupeju", "Gbagada", "Ogudu"],
    "berger": ["Ojodu", "Magodo", "Ogba", "Ketu"],
    "okota": ["Ago Palace Okota", "Isolo", "Surulere"],
    "apapa": ["Surulere", "Amuwo Odofin", "Ikoyi"],
    "lagos island": ["Ikoyi", "Victoria Island", "Surulere"],
    "ibeju lekki": ["Lekki Ibeju", "Ajah", "Lekki"],
    "epe": ["Lekki Ibeju", "Ajah", "Ikorodu"],
    "agege": ["Ogba", "Ikeja", "Alimosho"],
    "ogba": ["Ikeja", "Agege", "Ojodu", "Maryland"],
    "ikeja": ["Ogba", "Maryland", "Ilupeju", "Ojodu"],
    "maryland": ["Ikeja", "Ilupeju", "Ogudu", "Gbagada"],
    "yaba": ["Shomolu", "Bariga", "Surulere", "Gbagada"],
    "surulere": ["Yaba", "Mushin", "Ilupeju", "Isolo"],
    "shomolu": ["Bariga", "Yaba", "Gbagada", "Ilupeju"],
    "bariga": ["Shomolu", "Gbagada", "Yaba"],
    "gbagada": ["Bariga", "Shomolu", "Ogudu", "Maryland"],
    "ikorodu": ["Ketu", "Ogudu", "Kosofe"],
    "ajah": ["Sangotedo", "Lekki", "Lekki Ibeju"],
    "lekki": ["Ajah", "Victoria Island", "Ikoyi"],
    "victoria island": ["Ikoyi", "Lekki"],
    "ikoyi": ["Victoria Island", "Lekki"],
    "magodo": ["Ojodu", "Ogudu", "Ketu", "Gbagada"],
    "ojodu": ["Magodo", "Ogba", "Ikeja"],
    "isolo": ["Ago Palace Okota", "Mushin", "Surulere", "Ikeja"],
    "mushin": ["Surulere", "Isolo", "Yaba", "Ilupeju"],
    "ilupeju": ["Maryland", "Mushin", "Surulere", "Shomolu"],
}

# Words that trail a place name in chat but are not part of it ("for Lekki o", "Yaba sha").
_TRAILING = re.compile(r"(?:\s+(?:o+|oh|sha|abeg|ehn|na|now|please|pls|abi|area|side|axis|lagos))+$", re.IGNORECASE)

_TTL_SECONDS = 600
_cache: dict = {"at": 0.0, "areas": [], "subareas": {}}


def known_names() -> tuple[list[str], dict[str, str]]:
    """Areas with rent listings (busiest first) and every stored subarea (lowercase -> stored name).

    Cached for ten minutes. Raises if the database is unreachable.
    """
    if time.monotonic() - _cache["at"] > _TTL_SECONDS:
        with get_engine().connect() as conn:
            areas = conn.execute(text(
                "SELECT area FROM listings WHERE is_duplicate_of IS NULL AND listing_type = 'rent' AND area IS NOT NULL "
                "GROUP BY area ORDER BY COUNT(*) DESC")).scalars().all()
            subs = conn.execute(text(
                "SELECT subarea FROM listings WHERE is_duplicate_of IS NULL AND subarea IS NOT NULL "
                "GROUP BY subarea ORDER BY COUNT(*) DESC")).scalars().all()
        sub_map: dict[str, str] = {}
        for s in subs:  # busiest spelling wins
            sub_map.setdefault(s.lower(), s)
        _cache.update(at=time.monotonic(), areas=list(areas), subareas=sub_map)
    return _cache["areas"], _cache["subareas"]


def _names_or_empty() -> tuple[list[str], dict[str, str]]:
    try:
        return known_names()
    except Exception as exc:
        logger.warning("known area names unavailable: {}", exc)
        return [], {}


def clean(place: str | None) -> str:
    return _TRAILING.sub("", " ".join((place or "").replace(",", " ").split())).strip()


def resolve(place: str | None) -> str | None:
    """The stored area or subarea name to search for what the user typed."""
    if not place or not place.strip():
        return None
    raw = clean(place) or place.strip()
    low = raw.lower()
    if low in ALIASES:
        raw = ALIASES[low]
        low = raw.lower()
    areas, subareas = _names_or_empty()
    for a in areas:
        if a.lower() == low:
            return a
    if low in subareas:
        return subareas[low]
    try:
        return normalize_location(raw).get("area") or raw
    except Exception:
        return raw


def correction(place: str | None, question: str = "") -> tuple[str | None, bool]:
    """(name to search, whether it is a spelling fix worth telling the user about).

    Returns (None, False) when the place is fine as typed. Only a close spelling match to a
    covered area counts as a fix, and never when that name already appears in the question.
    """
    if not place or not place.strip():
        return None, False
    cleaned = clean(place)
    resolved = resolve(place)
    areas, subareas = _names_or_empty()
    if not areas:
        return None, False
    known = {a.lower() for a in areas} | set(subareas)
    if resolved and resolved.lower() in known:
        changed = resolved.lower() != place.strip().lower()
        return (resolved if changed else None), False
    from rapidfuzz import fuzz, process

    match = process.extractOne(cleaned.title(), areas, scorer=fuzz.ratio, score_cutoff=80)
    if not match:
        return None, False
    in_question = re.search(rf"(?<![a-z]){re.escape(match[0].lower())}(?![a-z])", (question or "").lower())
    return match[0], not in_question


def nearby(place: str | None, limit: int = 4) -> list[str]:
    """Covered areas near a place, nearest first; empty when we have no map for it."""
    key = clean(place).lower()
    key = ALIASES.get(key, key).lower()
    if key not in NEARBY:
        return []
    areas, subareas = _names_or_empty()
    covered = {a.lower(): a for a in areas} | subareas
    out = [covered[n.lower()] for n in NEARBY[key] if n.lower() in covered]
    return out[:limit]
