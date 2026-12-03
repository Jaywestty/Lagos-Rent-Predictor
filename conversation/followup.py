"""Deciding what a follow-up question keeps from the one before it.

"What about Ikeja?" after "self con in Ogba" means self con in Ikeja, so the size and
type carry over. "How much is rent in Ogba?" is a complete question of its own, so it
starts fresh, even if the model carried the earlier filters over. These checks run on
the user's own words after the model has read the question.
"""

import re

from query import property_types
from query.entities import PropertyEntities, QueryType

# Short follow-ups that lean on the previous question.
_ELLIPTICAL_START = re.compile(
    r"^\s*(and|what about|how about|what of|wetin about|how e be for|how about for|then|same (thing|for)|"
    r"ok(ay)?,? (what about|and|now)|now|also|abeg (what about|and))\b",
    re.IGNORECASE,
)
_PRICE_WORDS = re.compile(r"\b(how much|rent|price|prices|cost|afford|budget|cheap|listing|listings|house|houses)\b", re.IGNORECASE)
_BEDS_WORDS = re.compile(
    r"(?<![a-z])(\d+|one|two|three|four|five|six)\s*-?\s*(bed|beds|bedroom|bedrooms|br|room|rooms)(?![a-z])"
    r"|\bsingle room\b|\bself[ -]?con",
    re.IGNORECASE,
)


def is_elliptical(question: str) -> bool:
    """True for a short follow-up such as "what about Yaba?", "and 3 bedroom?" or just "Ikeja?"."""
    q = (question or "").strip()
    if _ELLIPTICAL_START.search(q):
        return True
    return len(q.split()) <= 3 and not _PRICE_WORDS.search(q)


def says_beds(question: str) -> bool:
    """True when the user's own words state a size ("2 bedroom", "3 bed", "single room")."""
    return bool(_BEDS_WORDS.search(question or ""))


def _comparison_follow_up(question: str, entities: PropertyEntities) -> PropertyEntities:
    """"What about 3 bed?" after comparing self contains: compare 3 bedrooms, not 3 bedroom self contains."""
    beds, kind = says_beds(question), property_types.mentions_type(question)
    if beds == kind:
        return entities
    from conversation.replies import describe

    field = "property_type" if beds else "beds"
    options = []
    for o in entities.comparison_options or []:
        o = o.model_copy(update={field: None})
        if o.area:  # the label named the old size or type ("self contain in Ajah"), so rewrite it
            what = describe(o.beds, o.property_type)
            o = o.model_copy(update={"label": f"{what} in {o.area}" if what else o.area})
        options.append(o)
    return entities.model_copy(update={"comparison_options": options})


def _carried(field: str, entities: PropertyEntities, previous: PropertyEntities | None) -> bool:
    value = getattr(entities, field)
    return previous is not None and value is not None and value == getattr(previous, field)


def drop_stale_carryover(question: str, entities: PropertyEntities,
                         previous: PropertyEntities | None) -> PropertyEntities:
    """Remove a size or type the model carried over into a complete, new question."""
    if previous is not None and entities.query_type == QueryType.COMPARISON:
        return _comparison_follow_up(question, entities)
    if previous is None or entities.query_type not in (QueryType.LOOKUP, QueryType.AFFORDABILITY):
        return entities
    update: dict = {}
    says_beds = bool(_BEDS_WORDS.search(question))
    says_type = property_types.mentions_type(question)
    # Even in a short follow-up, a new size replaces the old type ("and 2 bedroom?" after self con),
    # and a new type replaces the old size ("Egbeda mini flat" after a 5 bedroom flat).
    if says_beds and not says_type and _carried("property_type", entities, previous):
        update["property_type"] = None
    if (says_type and not says_beds and _carried("beds", entities, previous)
            and property_types.group_of(entities.property_type) != property_types.group_of(previous.property_type)):
        update["beds"] = None
    if is_elliptical(question):
        return entities.model_copy(update=update) if update else entities
    if _carried("property_type", entities, previous) and not says_type:
        update["property_type"] = None
    if _carried("beds", entities, previous) and not says_beds:
        update["beds"] = None
    return entities.model_copy(update=update) if update else entities


def carried_label(question: str, entities: PropertyEntities, previous: PropertyEntities | None) -> str | None:
    """What a follow-up kept from before, in words ("self contain", "2 bedroom"), when the area changed."""
    if previous is None or entities.area is None or previous.area is None:
        return None
    if entities.area.strip().lower() == previous.area.strip().lower():
        return None
    parts = []
    if _carried("beds", entities, previous) and not _BEDS_WORDS.search(question):
        parts.append(f"{entities.beds} bedroom")
    if _carried("property_type", entities, previous) and not property_types.mentions_type(question):
        parts.append(property_types.label(entities.property_type))
    return " ".join(p for p in parts if p) or None
