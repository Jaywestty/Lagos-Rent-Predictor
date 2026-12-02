"""Self contain searches, follow-ups, widened searches and Wale's reply line.

Replays the conversation that failed on the live site: "Self con in ogba" found nothing,
then "How much is rent in Ogba?" carried "self contain" over and found nothing again.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from conversation import followup, replies
from query import property_types
from query.entities import PropertyEntities, QueryType
from query.stats import bucket_for

# ---- property types -------------------------------------------------------


@pytest.mark.parametrize("said,group", [
    ("self contain", "self_contain"), ("Self con", "self_contain"), ("selfcon", "self_contain"),
    ("self-contained", "self_contain"), ("single room", "self_contain"), ("studio", "self_contain"),
    ("mini flat", "mini_flat"), ("Mini Flats", "mini_flat"), ("room and parlour", "mini_flat"),
    ("flat", "flat"), ("duplex", "duplex"), ("semi-detached", "duplex"), ("bungalow", "bungalow"),
    ("castle", None), (None, None),
])
def test_what_people_say_maps_to_a_group(said, group):
    assert property_types.group_of(said) == group


def test_type_filter_matches_site_labels_not_the_users_words():
    params: dict = {}
    sql = property_types.sql_filter("self con", params)
    assert "ILIKE '%self%'" in sql and "title ~*" in sql
    assert params == {}  # a known group needs no user text in the query


def test_unknown_type_is_matched_loosely_instead_of_exactly():
    params: dict = {}
    sql = property_types.sql_filter("maisonette", params)
    assert "ILIKE :property_type_like" in sql
    assert params["property_type_like"] == "%maisonette%"


def test_no_type_means_no_filter():
    assert property_types.sql_filter(None, {}) is None


def test_lookup_query_applies_type_and_checks_subarea():
    from query.query_engine import build_lookup_query

    sql, params = build_lookup_query(PropertyEntities(query_type=QueryType.LOOKUP, area="ogba", property_type="self contain"))
    text = str(sql)
    assert "lower(subarea) = lower(:area)" in text
    assert "ILIKE '%self%'" in text
    assert params["area"] == "Ogba"
    sql_rent, _ = build_lookup_query(PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba", listing_type="rent"))
    assert str(sql_rent).count("listing_type = ") == 1  # filtered once, not twice


def test_self_con_posted_as_a_flat_counts_as_self_contain():
    assert bucket_for(1, "Flat-Apartment", "Massive Studio Self Con Apartment") == "self_contain"
    assert bucket_for(None, "Self Contained") == "self_contain"
    assert bucket_for(1, "Mini Flats", "1 Bedroom Mini Flat") == "one_bedroom"


@pytest.mark.parametrize("text,expected", [("Self con in ogba", True), ("How much is rent in Ogba?", False),
                                           ("any mini flat?", True), ("flatmate wanted", False)])
def test_mentions_type(text, expected):
    assert property_types.mentions_type(text) is expected


# ---- follow-ups -------------------------------------------------------------

SELF_CON_OGBA = PropertyEntities(query_type=QueryType.LOOKUP, area="Ogba", property_type="self contain")


def test_complete_question_drops_carried_type():
    carried = PropertyEntities(query_type=QueryType.LOOKUP, area="Ogba", property_type="self contain")
    out = followup.drop_stale_carryover("How much is rent in Ogba?", carried, SELF_CON_OGBA)
    assert out.property_type is None and out.area == "Ogba"


def test_short_follow_up_keeps_type():
    carried = PropertyEntities(query_type=QueryType.LOOKUP, area="Ikeja", property_type="self contain")
    for q in ["What about Ikeja?", "and Ikeja", "Ikeja?", "how about for Ikeja"]:
        assert followup.drop_stale_carryover(q, carried, SELF_CON_OGBA).property_type == "self contain"


def test_type_the_user_repeats_is_kept():
    again = PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba", property_type="self contain")
    assert followup.drop_stale_carryover("How much is a self con in Yaba?", again, SELF_CON_OGBA).property_type == "self contain"


def test_carried_beds_dropped_from_a_new_question_but_stated_beds_kept():
    prev = PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba", beds=2)
    assert followup.drop_stale_carryover("rent in Surulere", prev.model_copy(update={"area": "Surulere"}), prev).beds is None
    assert followup.drop_stale_carryover("how much is a 2 bedroom in Surulere", prev.model_copy(update={"area": "Surulere"}), prev).beds == 2


def test_new_size_replaces_carried_type_even_in_a_short_follow_up():
    prev = PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba", property_type="self contain")
    carried = prev.model_copy(update={"beds": 2})
    out = followup.drop_stale_carryover("and 2 bedroom?", carried, prev)
    assert out.beds == 2 and out.property_type is None


def test_new_type_replaces_carried_size():
    prev = PropertyEntities(query_type=QueryType.LOOKUP, area="Yaba", beds=5, property_type="flat")
    carried = PropertyEntities(query_type=QueryType.LOOKUP, area="Egbeda", beds=5, property_type="mini flat")
    out = followup.drop_stale_carryover("Egbeda mini flat", carried, prev)
    assert out.beds is None and out.property_type == "mini flat"


def test_no_previous_question_changes_nothing():
    assert followup.drop_stale_carryover("How much is rent in Ogba?", SELF_CON_OGBA, None) is SELF_CON_OGBA


def test_carried_label_names_what_was_kept():
    now = PropertyEntities(query_type=QueryType.LOOKUP, area="Ikeja", property_type="self contain")
    assert followup.carried_label("what about Ikeja?", now, SELF_CON_OGBA) == "self contain"
    assert followup.carried_label("what about Ogba?", SELF_CON_OGBA, SELF_CON_OGBA) is None


# ---- area spelling ------------------------------------------------------------


NAMES = (["Lekki", "Yaba", "Ikorodu", "Ogba", "Victoria Island", "Ajah", "Shomolu", "Ketu", "Ogudu"],
         {"ifako ogba": "Ifako Ogba", "lekki phase 1": "Lekki Phase 1", "sangotedo": "Sangotedo"})


def test_misspelt_area_is_corrected_but_uncovered_area_is_not():
    from query import places

    with patch.object(places, "known_names", return_value=NAMES):
        assert places.correction("Yabba", "self con in Yabba") == ("Yaba", True)
        assert places.correction("Ikorodo") == ("Ikorodu", True)
        assert places.correction("Yaba") == (None, False)
        assert places.correction("Badagry") == (None, False)
        assert places.correction("Ifako Ogba") == (None, False)  # a known subarea is searched as it is


def test_shorthand_and_subareas_resolve_without_claiming_a_typo():
    from query import places

    with patch.object(places, "known_names", return_value=NAMES):
        assert places.resolve("VI") == "Victoria Island"
        assert places.resolve("v.i") == "Victoria Island"
        assert places.resolve("Lekki phase 1") == "Lekki Phase 1"
        assert places.resolve("lekki ph 1") == "Lekki Phase 1"
        assert places.resolve("sangotedo") == "Sangotedo"
        assert places.correction("VI", "rent in VI") == ("Victoria Island", False)


def test_pidgin_particle_after_an_area_is_not_a_typo():
    from query import places

    with patch.object(places, "known_names", return_value=NAMES):
        name, is_fix = places.correction("lekki o", "omo rent don cost for lekki o")
        assert name == "Lekki" and is_fix is False


def test_nearby_areas_for_places_we_dont_cover():
    from query import places

    with patch.object(places, "known_names", return_value=NAMES):
        assert places.nearby("Mile 12")[:2] == ["Ketu", "Ogudu"]
        assert places.nearby("somewhere unknown") == []


# ---- Wale's reply ---------------------------------------------------------------


@pytest.mark.parametrize("value,text", [(850_000, "₦850k"), (3_500_000, "₦3.5M"), (12_000_000, "₦12M"), (None, "-")])
def test_naira_matches_the_card(value, text):
    assert replies.naira(value) == text


ANSWER = {"status": "success", "area": "Ogba", "listing_count": 15, "median": 2_500_000}


def test_reply_for_a_lookup():
    line = replies.reply(ANSWER, query_type="lookup", property_type="self con")
    assert line == "A self contain in Ogba typically goes for about ₦2.5M a year, based on 15 listings."
    assert replies.reply(ANSWER, query_type="lookup") == "Typical rent in Ogba is about ₦2.5M a year, based on 15 listings."


def test_reply_says_when_the_search_was_widened():
    line = replies.reply(ANSWER, query_type="lookup", widened_from="self contain", carried="self contain")
    assert line.startswith("Still on self contain, now in Ogba. I couldn't find a self contain in Ogba")
    assert "15 listings" in line and "₦2.5M" in line


def test_reply_in_pidgin_and_after_spelling_fix():
    line = replies.reply({**ANSWER, "area": "Yaba"}, query_type="lookup", beds=2, language="pcm", corrected_from="Yabba")
    assert line.startswith("I think say na Yaba you mean. 2 bedroom for Yaba dey go for about ₦2.5M")


def test_low_data_reply_is_cautious():
    line = replies.reply({**ANSWER, "status": "low_data", "listing_count": 2}, query_type="lookup", property_type="self contain")
    assert line.startswith("Only 2 listings for self contain in Ogba") and "rough guide" in line


def test_no_data_has_no_reply():
    assert replies.reply({"status": "no_data", "area": "Badagry", "listing_count": 0}, query_type="lookup") is None


def test_budget_and_comparison_replies():
    budget = {"status": "success", "budget": {"yearly": 2_000_000, "within_count": 12, "stretch_count": 3,
                                              "areas": [{"area": "Ikeja"}, {"area": "Yaba"}]}}
    assert replies.reply(budget, query_type="affordability") == "With ₦2M a year, 12 listings fit your budget, mostly in Ikeja, Yaba."
    comp = {"comparison": {"options": [{"label": "Yaba", "median": 3_000_000}, {"label": "Surulere", "median": 2_400_000}]}}
    assert replies.reply(comp, query_type="comparison").startswith("Surulere is the cheaper option, typically ₦2.4M")


def test_follow_ups_come_from_sizes_the_area_has():
    ups = replies.follow_ups("Ogba", {"self_contain": 1, "one_bedroom": 6, "two_bedroom": 0}, "self_contain", 2_500_000)
    assert ups[0] == "1 bedroom in Ogba"
    assert not any("2 bedroom" in u or "Self contain" in u for u in ups)


# ---- the conversation that failed, end to end ------------------------------------

ROW = {"id": 1, "source": "x", "listing_type": "rent", "url": "https://example.com/1", "title": "2 Bedroom Flat",
       "price_ngn": 2_500_000, "price_period": "year", "area": "Ogba", "subarea": None, "bedrooms": 2,
       "bathrooms": 2, "toilets": 3, "parking": None, "property_type": "Flat-Apartment", "listed_at": None,
       "annual_price": 2_500_000}
STATS = {"buckets": {"self_contain": [], "one_bedroom": [1_800_000] * 6, "two_bedroom": [2_500_000] * 5, "three_bedroom": []},
         "all_values": [1_800_000] * 6 + [2_500_000] * 5, "data_as_of": None, "area": "Ogba"}


def _chat(question, entities, previous=None, lookup=None):
    from entrypoints.api import app

    with patch("entrypoints.api.extract_entities", return_value=entities), \
         patch("entrypoints.api.load_session_entities", return_value=previous), \
         patch("entrypoints.api.save_session_entities"), \
         patch("entrypoints.api.limiter"), \
         patch("query.places.correction", return_value=(None, False)), \
         patch("entrypoints.api.fetch_rent_stats", return_value=STATS), \
         patch("entrypoints.api.run_lookup", side_effect=lookup or (lambda e: [ROW])) as run:
        body = TestClient(app).post("/api/chat", json={"query": question, "session_id": "6f1c2d3e-0000-4000-8000-000000000001"}).json()
    return body, run


def test_self_con_with_none_listed_shows_what_the_area_has():
    body, run = _chat("Self con in ogba", SELF_CON_OGBA, lookup=lambda e: [] if e.property_type else [ROW])
    answer = body["answer"]
    assert answer["status"] == "success"
    assert answer["widened_from"] == "self contain"
    assert answer["lead"].startswith("I couldn't find a self contain in Ogba right now")
    assert run.call_args_list[-1].args[0].property_type is None
    assert body["results"][0]["url"] == ROW["url"]


def test_complete_follow_up_does_not_inherit_self_con():
    carried = PropertyEntities(query_type=QueryType.LOOKUP, area="Ogba", property_type="self contain")
    body, run = _chat("How much is rent in Ogba?", carried, previous=SELF_CON_OGBA)
    assert run.call_args_list[0].args[0].property_type is None
    assert body["answer"]["status"] == "success"
    assert body["answer"]["lead"].startswith("Typical rent in Ogba is about")
    assert "widened_from" not in body["answer"] or body["answer"]["widened_from"] is None


def test_misspelt_area_is_searched_as_the_real_area():
    from entrypoints.api import app

    typo = PropertyEntities(query_type=QueryType.LOOKUP, area="Yabba", property_type="self contain")
    with patch("entrypoints.api.extract_entities", return_value=typo), \
         patch("entrypoints.api.limiter"), \
         patch("query.places.correction", return_value=("Yaba", True)), \
         patch("entrypoints.api.fetch_rent_stats", return_value={**STATS, "area": "Yaba"}), \
         patch("entrypoints.api.run_lookup", return_value=[ROW]) as run:
        answer = TestClient(app).post("/api/chat", json={"query": "self contain in Yabba"}).json()["answer"]
    assert run.call_args.args[0].area == "Yaba"
    assert answer["lead"].startswith("Showing Yaba, which I think is what you meant by “Yabba”.")
