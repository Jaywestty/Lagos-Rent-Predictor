"""What people call a property, matched to how listing sites label it.

Users say "self con", "selfcon", "room", "mini flat". Sites store "Self Contained",
"Mini Flats", "Flats Apartments", or a plain "Flat-Apartment" whose title says
"Self Con". Matching the user's words literally against property_type finds
nothing, so every search, figure and comparison goes through the groups here.
"""

import re

# group -> (words people use, SQL that finds the group in property_type or the title)
_SELF_CON_TITLE = r"self[ -]?con|selfcon|studio|single room|room and parlou?r? self"
_GROUPS: dict[str, dict] = {
    "self_contain": {
        "label": "self contain",
        "words": r"self[ -]?con(tain(ed)?)?|selfcon|self[ -]?contained|studio|single room|room self|a room|one room|1 room",
        # A room in a shared flat is a different, cheaper thing, so it is left out.
        "sql": f"((property_type ILIKE '%self%' OR title ~* '{_SELF_CON_TITLE}') AND COALESCE(title, '') !~* 'shared')",
    },
    "mini_flat": {
        "label": "mini flat",
        "words": r"mini[ -]?flats?|room and parlou?r",
        "sql": (f"(property_type ILIKE '%mini%' OR title ~* 'mini[ -]?flat|room and parlou?r' "
                f"OR (bedrooms = 1 AND COALESCE(property_type, '') NOT ILIKE '%self%' "
                f"AND COALESCE(title, '') !~* '{_SELF_CON_TITLE}'))"),
    },
    "flat": {
        "label": "flat",
        "words": r"flats?",
        "sql": "(property_type ILIKE '%flat%' OR property_type ILIKE '%apartment%')",
    },
    "duplex": {
        "label": "duplex",
        "words": r"duplex(es)?|detached|semi[ -]?detached|terraced?",
        "sql": "(property_type ILIKE '%duplex%' OR property_type ILIKE '%detached%' "
               "OR property_type ILIKE '%terrace%' OR title ILIKE '%duplex%')",
    },
    "bungalow": {
        "label": "bungalow",
        "words": r"bungalows?",
        "sql": "(property_type ILIKE '%bungalow%' OR title ILIKE '%bungalow%')",
    },
    "penthouse": {
        "label": "penthouse",
        "words": r"penthouses?",
        "sql": "(property_type ILIKE '%penthouse%' OR title ILIKE '%penthouse%')",
    },
}
# Checked in this order, so "mini flat" is never read as a plain "flat"
# and "a room and parlour" is never read as "a room".
_ORDER = ["mini_flat", "self_contain", "duplex", "bungalow", "penthouse", "flat"]
_WORDS = {g: re.compile(rf"(?<![a-z])(?:{_GROUPS[g]['words']})(?![a-z])", re.IGNORECASE) for g in _ORDER}
_ANY_TYPE = re.compile(r"(?<![a-z])(?:" + "|".join(_GROUPS[g]["words"] for g in _ORDER) + r")(?![a-z])", re.IGNORECASE)


def group_of(property_type: str | None) -> str | None:
    """The group a user's property type belongs to, or None if it names no known group."""
    text = (property_type or "").strip()
    if not text:
        return None
    for g in _ORDER:
        if _WORDS[g].search(text):
            return g
    return None


def label(property_type: str | None) -> str | None:
    """A plain name for what the user asked for: "self contain", "mini flat", or their own words."""
    g = group_of(property_type)
    return _GROUPS[g]["label"] if g else (property_type.strip().lower() if property_type else None)


def sql_filter(property_type: str | None, params: dict) -> str | None:
    """A WHERE fragment that finds this property type, or None when no type was asked for.

    A type outside the known groups is matched loosely on the label or the title, so an
    unusual word narrows the search instead of emptying it.
    """
    if not property_type or not property_type.strip():
        return None
    g = group_of(property_type)
    if g:
        return _GROUPS[g]["sql"]
    params["property_type_like"] = f"%{property_type.strip()}%"
    return "(property_type ILIKE :property_type_like OR title ILIKE :property_type_like)"


def is_self_contain(property_type: str | None, title: str | None = None) -> bool:
    if re.search(r"shared", title or "", re.IGNORECASE):
        return False
    if "self" in (property_type or "").lower():
        return True
    return bool(re.search(_SELF_CON_TITLE, title or "", re.IGNORECASE))


def mentions_type(text: str | None) -> bool:
    """True when the user's own words name a property type."""
    return bool(_ANY_TYPE.search(text or ""))


def type_in_words(text: str | None) -> str | None:
    """The property type the user's own words name ("room and parlour" -> "mini flat"), or None.

    A plain "flat" is ignored: "2 bedroom flat" is how most people say "2 bedroom".
    """
    g = group_of(text)
    return _GROUPS[g]["label"] if g and g != "flat" else None
