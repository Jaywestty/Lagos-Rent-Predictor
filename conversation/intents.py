"""Two questions people ask that are answered from listings, not from the web.

"My landlord wants 5m for a 2 bedroom in Surulere, is that too much?" -> a price check:
the asked price set against what that size goes for in that area.

"Which area is cheapest?" / "which side cheap pass?" -> the cheapest covered areas.
"""

import re

from conversation.replies import naira

# An amount: 5m, 1.2m, 500k, 5 million, ₦1,200,000. A bare small number ("2 bedroom") is not one.
_AMOUNT = re.compile(
    r"(?:₦|\bn|\bngn)?\s*(\d+(?:[.,]\d+)*)\s*(million|mil|m|thousand|k|b|billion)?(?![a-z])",
    re.IGNORECASE,
)
_MONTHLY = re.compile(r"\b(per|a|every|each|for one|for a|/)\s*month\b|\bmonthly\b|\bp\.?m\b|\bmonth\b", re.IGNORECASE)
_FAIRNESS = re.compile(
    r"too much|too high|too expensive|too cost|over ?priced|rip(ped)? ?off|fair|reasonable|worth it|normal price|"
    r"good price|good deal|is (that|this|it|am) (ok|okay|good|normal|cheap|expensive|high|much|bad)|"
    r"e cheap|e cost|e too|e plenty|e high|na fair|abi e|e make sense|"
    r"(landlord|agent|caretaker|owner)\b.{0,30}\b(want|wants|ask|asks|asking|charge|charges|charging|quote|quoted|dey ask|say)",
    re.IGNORECASE,
)
_BUDGET_WORDS = re.compile(r"\b(i have|i get|my budget|budget|i fit spend|i can spend|i can afford|with)\b", re.IGNORECASE)
_CHEAPEST = re.compile(
    r"\b(cheapest|cheaper|cheap|affordable|lowest|least expensive|cheap pass|low rent)\b.{0,40}"
    r"\b(area|areas|place|places|side|sides|location|locations|neighbou?rhoods?|part|parts|axis)\b"
    r"|\b(which|what|where)\b.{0,30}\b(area|areas|side|place|places|part|axis)?\b.{0,30}"
    r"\b(cheapest|cheaper|cheap pass|cheap|most affordable|affordable)\b",
    re.IGNORECASE,
)
_SCALE = {"m": 1e6, "mil": 1e6, "million": 1e6, "k": 1e3, "thousand": 1e3, "b": 1e9, "billion": 1e9}


def amounts(text: str) -> list[float]:
    """Naira amounts in the text. A number counts only with a unit (5m, 500k) or when it is 10,000 or more."""
    out = []
    for m in _AMOUNT.finditer(text or ""):
        digits, unit = m.group(1), (m.group(2) or "").lower()
        try:
            value = float(digits.replace(",", "")) if not unit else float(digits.replace(",", "."))
        except ValueError:
            continue
        if unit:
            value *= _SCALE[unit]
        elif value < 10_000:
            continue
        if value >= 10_000:
            out.append(value)
    return out


def asked_price(question: str) -> dict | None:
    """The price a user wants checked, as {"amount", "period", "yearly"}, or None if this isn't a price check."""
    q = question or ""
    if not _FAIRNESS.search(q):
        return None
    found = amounts(q)
    if not found:
        return None
    if _BUDGET_WORDS.search(q) and not re.search(r"(landlord|agent|caretaker|owner|too much|fair|e cost|e cheap)", q, re.I):
        return None  # "I have 2m, is that enough?" is a budget question, handled as affordability
    amount = found[0]
    period = "month" if _MONTHLY.search(q) else "year"
    return {"amount": amount, "period": period, "yearly": amount * (12 if period == "month" else 1)}


def wants_cheapest(question: str) -> bool:
    """True for "which area is cheapest?", "cheapest place to rent", "which side cheap pass?"."""
    q = question or ""
    if amounts(q):
        return False  # a budget or price makes it an affordability or price-check question
    return bool(_CHEAPEST.search(q))


def verdict(yearly: float, answer: dict) -> str | None:
    """"below", "about", "above", "well_below" or "well_above" against the area's figures."""
    median = answer.get("median")
    head = answer.get("headline") or {}
    lo, hi = head.get("min"), head.get("max")
    if not median or not answer.get("listing_count"):
        return None
    if lo is not None and yearly < lo:
        return "well_below"
    if hi is not None and yearly > hi:
        return "well_above"
    ratio = yearly / median
    if ratio < 0.85:
        return "below"
    if ratio <= 1.15:
        return "about"
    return "above"


def verdict_line(asked: dict, answer: dict, what: str | None, language: str = "en") -> str | None:
    v = verdict(asked["yearly"], answer)
    if not v:
        return None
    pcm = language == "pcm"
    area = answer.get("area") or answer.get("location") or "this area"
    thing = what or ("house" if pcm else "a place")
    price = naira(asked["amount"]) + (" a month" if asked["period"] == "month" else " a year")
    if asked["period"] == "month":
        price += f" ({naira(asked['yearly'])} a year)"
    median = naira(answer.get("median"))
    head = answer.get("headline") or {}
    rng = f"{naira(head.get('min'))}–{naira(head.get('max'))}"
    n = int(answer.get("listing_count") or 0)
    if pcm:
        lines = {
            "well_below": f"{price} dey well below wetin {thing} for {area} dey go for ({rng}). E cheap, but check the place well before you pay.",
            "below": f"{price} dey below the normal {median} a year for {thing} for {area}. Na fair price.",
            "about": f"{price} na about normal: {thing} for {area} dey go for around {median} a year.",
            "above": f"{price} pass the normal {median} a year for {thing} for {area}, but e still dey the range. You fit price am down.",
            "well_above": f"{price} too cost: {thing} for {area} dey go for {rng}. Price am down or check other places.",
        }
        caveat = f" (Na only {n} listing we see, so take am as rough guide.)" if n < 4 else ""
        if not what:
            caveat += " Tell me how many rooms e get make I check am well."
    else:
        lines = {
            "well_below": f"{price} is well below what {thing} in {area} usually goes for ({rng}). That's a good price, so check the place carefully before you pay.",
            "below": f"{price} is below the typical {median} a year for {thing} in {area}, so it's a fair to good price.",
            "about": f"{price} is about typical: {thing} in {area} usually goes for around {median} a year.",
            "above": f"{price} is above the typical {median} a year for {thing} in {area}, but still within the usual range, so there's room to negotiate.",
            "well_above": f"{price} is more than {thing} in {area} usually goes for ({rng}). It's worth negotiating or looking around.",
        }
        caveat = f" (Based on only {n} listing{'s' if n != 1 else ''}, so treat it as a rough guide.)" if n < 4 else ""
        if not what:
            caveat += " That's against all sizes there, so tell me the number of bedrooms for a closer check."
    return lines[v] + caveat
