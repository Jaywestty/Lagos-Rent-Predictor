"""Wale's one-line reply above each answer, in English or Pidgin.

The line is written from the figures already on the answer card, never by the model,
so every number in it is one the user can see and trace to listings. It also says
what Wale did with the question: corrected a spelling, kept the size from the last
question, or widened a search that found nothing.
"""

from query import property_types

BUCKET_WORDS = {
    "self_contain": "Self contain",
    "one_bedroom": "1 bedroom",
    "two_bedroom": "2 bedroom",
    "three_bedroom": "3 bedroom",
}


def naira(value) -> str:
    """₦850k, ₦3.5M, the same short form as the answer card."""
    if value is None:
        return "-"
    v = float(value)
    if v >= 1e9:
        return f"₦{_trim(v / 1e9)}B"
    if v >= 1e6:
        return f"₦{_trim(v / 1e6)}M"
    if v >= 1e3:
        return f"₦{round(v / 1e3)}k"
    return f"₦{round(v)}"


def _trim(n: float) -> str:
    if n >= 100:
        return str(round(n))
    return (f"{n:.0f}" if n >= 10 else f"{n:.1f}").removesuffix(".0")


def describe(beds: int | None, property_type: str | None) -> str | None:
    """"2 bedroom flat", "self contain", "3 bedroom", or None for no size or type."""
    kind = property_types.label(property_type)
    if beds is not None and kind == "self contain":
        return kind
    parts = [f"{beds} bedroom" if beds is not None else None, kind]
    return " ".join(p for p in parts if p) or None


def _plural(n: int, word: str = "listing") -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _prefix(language: str, area: str | None, corrected_from: str | None, carried: str | None) -> str:
    out = ""
    if corrected_from and area:
        out += (f"I think say na {area} you mean. " if language == "pcm"
                else f"Showing {area}, which I think is what you meant by “{corrected_from}”. ")
    if carried and area:
        out += (f"We still dey on {carried}, but now for {area}. " if language == "pcm"
                else f"Still on {carried}, now in {area}. ")
    return out


def _lookup_line(answer: dict, asked: str | None, widened_from: str | None, language: str) -> str | None:
    area = answer.get("area") or answer.get("location")
    n = int(answer.get("listing_count") or 0)
    median = answer.get("median")
    status = answer.get("status")
    if status == "no_data" or n == 0 or median is None:
        return None
    pcm = language == "pcm"
    where = f" for {area}" if pcm and area else (f" in {area}" if area else "")
    if widened_from:
        if pcm:
            return f"I no see {widened_from}{where} for now. See wetin dey there instead: {_plural(n)}, about {naira(median)} a year."
        return f"I couldn't find a {widened_from}{where} right now, so here's what is listed there instead: {_plural(n)}, typically {naira(median)} a year."
    what = asked or "rent"
    if status == "low_data":
        if pcm:
            return f"Na only {_plural(n)} dey for {what}{where} now, so take {naira(median)} a year as rough guide."
        return f"Only {_plural(n)} for {what}{where} right now, so treat {naira(median)} a year as a rough guide."
    if pcm:
        return f"{what[0].upper() + what[1:]}{where} dey go for about {naira(median)} a year, from {_plural(n)} wey we see."
    if asked:
        return f"A {asked}{where} typically goes for about {naira(median)} a year, based on {_plural(n)}."
    return f"Typical rent{where} is about {naira(median)} a year, based on {_plural(n)}."


def _budget_line(answer: dict, language: str) -> str | None:
    b = answer.get("budget")
    if not b:
        return None
    pcm = language == "pcm"
    amount = naira(b.get("yearly"))
    area = answer.get("area")
    where = (f" for {area}" if pcm else f" in {area}") if area else ""
    within, stretch = int(b.get("within_count") or 0), int(b.get("stretch_count") or 0)
    places = [a["area"] for a in (b.get("areas") or []) if a.get("area")][:3]
    mostly = f", mostly {'for' if pcm else 'in'} {', '.join(places)}" if places and not area else ""
    if within:
        if pcm:
            return f"With {amount} a year, {_plural(within)} fit your pocket{where}{mostly}."
        return f"With {amount} a year, {_plural(within)} fit your budget{where}{mostly}."
    if stretch:
        if pcm:
            return f"{amount} a year never reach anything{where} yet, but {_plural(stretch)} dey within 15% above am."
        return f"Nothing fits {amount} a year{where} yet, but {_plural(stretch)} are within 15% above it."
    if pcm:
        return f"{amount} a year never reach anything{where} for now."
    return f"Nothing fits {amount} a year{where} right now."


def _comparison_line(answer: dict, language: str) -> str | None:
    options = [o for o in (answer.get("comparison") or {}).get("options") or [] if o.get("median") is not None]
    if len(options) < 2:
        if len(options) == 1:
            o = options[0]
            return (f"Na only {o['label']} get listings, about {naira(o['median'])} a year." if language == "pcm"
                    else f"I only found listings for {o['label']}, typically {naira(o['median'])} a year.")
        return None
    cheap, dear = sorted(options, key=lambda o: o["median"])[0], sorted(options, key=lambda o: o["median"])[-1]
    if language == "pcm":
        return f"{cheap['label']} cheap pass: about {naira(cheap['median'])} a year, while {dear['label']} na {naira(dear['median'])}."
    return f"{cheap['label']} is the cheaper option, typically {naira(cheap['median'])} a year against {naira(dear['median'])} for {dear['label']}."


def reply(answer: dict, *, query_type: str, beds: int | None = None, property_type: str | None = None,
          language: str = "en", widened_from: str | None = None, corrected_from: str | None = None,
          carried: str | None = None) -> str | None:
    """Wale's line for a listing answer, or None when the card says it all (for example no data)."""
    if answer.get("status") in ("clarification", "no_data", "out_of_scope", "error"):
        return None  # Wale is asking a question or the card explains the gap: no figure to quote
    if query_type == "comparison":
        line = _comparison_line(answer, language)
    elif query_type == "affordability":
        line = _budget_line(answer, language)
    else:
        line = _lookup_line(answer, describe(beds, property_type), widened_from, language)
    if not line:
        return None
    if widened_from and query_type == "comparison":
        line = (f"I no see {widened_from} for these places, so I compare everything wey dey there. " if language == "pcm"
                else f"There's no {widened_from} listed in these areas, so I compared everything listed there. ") + line
    return _prefix(language, answer.get("area"), corrected_from, carried) + _capitalise(line)


def _capitalise(line: str) -> str:
    return line[:1].upper() + line[1:]


def cheapest_line(ranked: list[dict], what: str | None, language: str = "en", near: str | None = None) -> str:
    """Wale's line for "which area is cheapest?", naming the top three with their typical yearly rent."""
    pcm = language == "pcm"
    thing = what or ("house" if pcm else "rent")
    if not ranked:
        if pcm:
            return f"Listing never plenty reach to rank areas for {thing} yet."
        return f"There aren't enough listings to rank areas for {thing} yet."
    top = [f"{o['area']} ({naira(o['median'])})" for o in ranked[:3]]
    names = top[0] if len(top) == 1 else ", ".join(top[:-1]) + " and " + top[-1]
    if pcm:
        where = f" near {near}" if near else ""
        return f"Area wey cheap pass{where} for {thing} now na {names} a year, from wetin listings dey show."
    lead = f"Near {near}, the cheapest" if near else "The cheapest"
    return f"{lead} areas for {thing} right now are {names} a year, going by typical rent in areas with at least 4 listings."


def follow_ups(area: str | None, area_buckets: dict[str, int], asked_bucket: str | None, median: float | None) -> list[str]:
    """Next questions built from what the area actually has, so a tap never lands on nothing."""
    if not area:
        return ["How much is rent in Yaba?", "How much is rent in Ikeja?"]
    ups = [f"{BUCKET_WORDS[b]} in {area}" for b in BUCKET_WORDS
           if b != asked_bucket and area_buckets.get(b, 0) > 0]
    if median:
        ups.append(f"What can {naira(median)} get me in Lagos?")
    ups.append(f"Is {area} a good area to live in?")
    return ups[:3]
