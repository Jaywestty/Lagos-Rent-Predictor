"""Edge cases from testing the chat like a local house hunter: price checks, "which area is
cheapest?", comparison follow-ups, shorthand areas, Pidgin phrasing and bad listing prices."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from conversation import followup, intents, persona, replies
from query import property_types
from query.entities import ComparisonOption, PropertyEntities, QueryType

# ---- amounts and price checks ------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("my landlord wants 5m", [5e6]), ("e be 1.2m", [1.2e6]), ("500k monthly", [5e5]),
    ("₦1,200,000 a year", [1.2e6]), ("5 million naira", [5e6]), ("2 bedroom in Yaba", []), ("3bed ikeja", []),
])
def test_amounts(text, expected):
    assert intents.amounts(text) == expected


@pytest.mark.parametrize("q,yearly", [
    ("my landlord wants 5m for 2 bedroom in surulere, is that too much?", 5e6),
    ("my house for gbagada na 1.2m, e cheap abi e cost?", 1.2e6),
    ("agent is asking 150k per month for a mini flat in Yaba", 1.8e6),
    ("is 3m fair for a self con in Lekki", 3e6),
])
def test_price_checks_are_recognised(q, yearly):
    assert intents.asked_price(q)["yearly"] == yearly


@pytest.mark.parametrize("q", ["I have 2m, what can I get in Yaba?", "how much is a 2 bedroom in Yaba", "rent in Ogba"])
def test_budgets_and_lookups_are_not_price_checks(q):
    assert intents.asked_price(q) is None


ANSWER = {"status": "success", "area": "Surulere", "listing_count": 12, "median": 5e6, "headline": {"min": 3e6, "max": 8e6}}


@pytest.mark.parametrize("yearly,verdict", [(2e6, "well_below"), (4e6, "below"), (5.3e6, "about"), (6.5e6, "above"), (9e6, "well_above")])
def test_verdict_against_area_figures(yearly, verdict):
    assert intents.verdict(yearly, ANSWER) == verdict


def test_verdict_line_in_english_and_pidgin():
    asked = {"amount": 5e6, "period": "year", "yearly": 5e6}
    assert intents.verdict_line(asked, ANSWER, "2 bedroom").startswith("₦5M a year is about typical: 2 bedroom in Surulere")
    pcm = intents.verdict_line({"amount": 9e6, "period": "year", "yearly": 9e6}, ANSWER, "2 bedroom", "pcm")
    assert pcm.startswith("₦9M a year too cost")


def test_monthly_quote_is_shown_with_its_yearly_figure():
    line = intents.verdict_line({"amount": 4e5, "period": "month", "yearly": 4.8e6}, ANSWER, "2 bedroom")
    assert line.startswith("₦400k a month (₦4.8M a year) is about typical")


# ---- cheapest areas ------------------------------------------------------------


@pytest.mark.parametrize("q,expected", [
    ("cheapest place to rent in lagos", True), ("e too cost, which side cheap pass?", True),
    ("which area is cheapest for a mini flat", True), ("where is cheap to rent", True),
    ("is it cheaper in ajah?", False), ("what can 2m get me", False), ("how much is rent in Yaba", False),
])
def test_cheapest_area_questions(q, expected):
    assert intents.wants_cheapest(q) is expected


def test_cheapest_line_names_the_top_three():
    ranked = [{"area": "Ikorodu", "median": 1e6}, {"area": "Shomolu", "median": 1.5e6}, {"area": "Mushin", "median": 1.6e6}]
    line = replies.cheapest_line(ranked, "mini flat")
    assert line.startswith("The cheapest areas for mini flat right now are Ikorodu (₦1M), Shomolu (₦1.5M) and Mushin (₦1.6M)")
    assert replies.cheapest_line([], None, "pcm").startswith("Listing never plenty")


# ---- comparison follow-ups -------------------------------------------------------


def _comparison(beds=None, ptype=None):
    return PropertyEntities(query_type=QueryType.COMPARISON, comparison_options=[
        ComparisonOption(label="Ajah", area="Ajah", beds=beds, property_type=ptype),
        ComparisonOption(label="Lekki", area="Lekki", beds=beds, property_type=ptype)])


def test_new_size_in_a_comparison_follow_up_drops_the_old_type():
    out = followup.drop_stale_carryover("what about 3 bed", _comparison(3, "self contain"), _comparison(None, "self contain"))
    assert all(o.beds == 3 and o.property_type is None for o in out.comparison_options)
    assert [o.label for o in out.comparison_options] == ["3 bedroom in Ajah", "3 bedroom in Lekki"]


def test_verdict_without_a_size_asks_for_one():
    line = intents.verdict_line({"amount": 1.2e6, "period": "year", "yearly": 1.2e6}, ANSWER, None)
    assert line.endswith("tell me the number of bedrooms for a closer check.")


def test_small_flats_priced_like_mansions_are_left_out():
    from query.stats import PLAUSIBLE_PRICE_SQL

    assert "> 30000000" in PLAUSIBLE_PRICE_SQL


def test_new_type_in_a_comparison_follow_up_drops_the_old_size():
    out = followup.drop_stale_carryover("and for mini flat?", _comparison(2, "mini flat"), _comparison(2))
    assert all(o.beds is None and o.property_type == "mini flat" for o in out.comparison_options)


# ---- words, Pidgin, shared rooms, replies ------------------------------------------


@pytest.mark.parametrize("q,kind", [("abeg how much be room and parlour for Ikorodu", "mini flat"),
                                    ("a room and parlor in Yaba", "mini flat"), ("how much is a room in lekki", "self contain"),
                                    ("2 bedroom flat in Yaba", None), ("rent in Ogba", None)])
def test_type_from_the_users_words(q, kind):
    assert property_types.type_in_words(q) == kind


@pytest.mark.parametrize("q", ["e too cost, which side cheap pass?", "e cheap abi e cost?", "my money no reach"])
def test_more_pidgin_is_detected(q):
    assert persona.language_of(q) == "pcm"


def test_shared_rooms_are_not_self_contains():
    assert not property_types.is_self_contain("Self Contained", "Clean Room in a Shared Apartment (Only Male)")
    assert "shared" in property_types.sql_filter("self con", {})


def test_no_reply_line_while_asking_which_area():
    assert replies.reply({"status": "clarification", "listing_count": 1493, "median": 12e6}, query_type="lookup") is None


def test_pidgin_comparison_line_starts_with_a_capital():
    comp = {"comparison": {"options": [{"label": "mini flat in Ogba", "median": 2.3e6}, {"label": "mini flat in Ikeja", "median": 9e6}]}}
    assert replies.reply(comp, query_type="comparison", language="pcm").startswith("Mini flat in Ogba cheap pass")


def test_implausible_prices_are_left_out_of_figures():
    from query.query_engine import build_lookup_query
    from query.stats import PLAUSIBLE_PRICE_SQL

    sql, _ = build_lookup_query(PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba"))
    assert PLAUSIBLE_PRICE_SQL in str(sql)
    assert "price_ngn > 3000000" in PLAUSIBLE_PRICE_SQL


# ---- end to end ----------------------------------------------------------------------

STATS = {"buckets": {"self_contain": [], "one_bedroom": [], "two_bedroom": [5e6] * 6, "three_bedroom": []},
         "all_values": [3e6, 4e6, 5e6, 5e6, 6e6, 8e6], "data_as_of": None, "area": "Surulere"}
ROW = {"id": 1, "source": "x", "listing_type": "rent", "url": "https://example.com/1", "title": "2 Bedroom Flat",
       "price_ngn": 5e6, "price_period": "year", "area": "Surulere", "subarea": None, "bedrooms": 2, "bathrooms": 2,
       "toilets": 3, "parking": None, "property_type": "Flat-Apartment", "listed_at": None, "annual_price": 5e6}


def _post(q, entities, **extra):
    from entrypoints.api import app

    patches = [patch("entrypoints.api.extract_entities", return_value=entities), patch("entrypoints.api.limiter"),
               patch("query.places.correction", return_value=(None, False)),
               patch("entrypoints.api.fetch_rent_stats", return_value=STATS),
               patch("entrypoints.api.run_lookup", return_value=[ROW])]
    for target, value in extra.items():
        patches.append(patch(target, return_value=value))
    for p in patches:
        p.start()
    try:
        return TestClient(app).post("/api/chat", json={"query": q}).json()
    finally:
        for p in patches:
            p.stop()


def test_landlord_price_question_gets_a_verdict_from_listings_not_the_web():
    advice = PropertyEntities(query_type=QueryType.ADVICE, resolved_query="Is 5m too much for a 2 bedroom in Surulere?")
    with patch("entrypoints.api.answer_advice_query") as web:
        body = _post("my landlord wants 5m for 2 bedroom in surulere, is that too much?", advice)
    web.assert_not_called()
    answer = body["answer"]
    assert answer["price_check"]["verdict"] == "about"
    assert answer["lead"].startswith("₦5M a year is about typical: 2 bedroom in Surulere")


def test_cheapest_area_question_ranks_areas():
    ranked = [{"label": "Ikorodu", "area": "Ikorodu", "beds": None, "property_type": None, "median": 1e6, "min": 5e5,
               "max": 2e6, "count": 8, "confidence": "limited", "caveat": None},
              {"label": "Shomolu", "area": "Shomolu", "beds": None, "property_type": None, "median": 1.5e6, "min": 8e5,
               "max": 3e6, "count": 31, "confidence": "normal", "caveat": None}]
    lookup = PropertyEntities(query_type=QueryType.LOOKUP)
    body = _post("cheapest place to rent in lagos", lookup, **{"query.query_engine.cheapest_areas": ranked})
    answer = body["answer"]
    assert body["query_type"] == "cheapest"
    assert [o["area"] for o in answer["comparison"]["options"]] == ["Ikorodu", "Shomolu"]
    assert answer["lead"].startswith("The cheapest areas for rent right now are Ikorodu (₦1M) and Shomolu (₦1.5M)")
    assert answer["status"] == "success" and answer["clarification"] is None
