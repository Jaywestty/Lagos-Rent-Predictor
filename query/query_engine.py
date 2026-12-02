from typing import Any

from loguru import logger
from sqlalchemy import text

from db import get_engine
from observability.tracer import record_call
from query import property_types
from query.entities import PropertyEntities, QueryType
from query.stats import PLAUSIBLE_PRICE_SQL

LOOKUP_RESULT_LIMIT = 10
AFFORDABILITY_RESULT_LIMIT = 30
AFFORDABILITY_STRETCH_FACTOR = 1.15
COMPARISON_RESULT_LIMIT = 5
SPARSE_AREA_THRESHOLD = 3


def resolve_area(area: str | None) -> str | None:
    """The stored area or subarea name for what the user typed ("VI" -> "Victoria Island")."""
    from query.places import resolve

    return resolve(area)


def _area_filter(area: str, params: dict) -> str:
    # A listing posted as "Ogba, Ikeja" is stored under Ikeja with Ogba as its subarea,
    # so a search for Ogba checks both.
    params["area"] = area
    return "(lower(area) = lower(:area) OR lower(subarea) = lower(:area))"


def build_lookup_query(entities: PropertyEntities):
    filters = ["is_duplicate_of IS NULL", PLAUSIBLE_PRICE_SQL]
    params: dict[str, Any] = {"limit": LOOKUP_RESULT_LIMIT}

    if entities.area:
        filters.append(_area_filter(resolve_area(entities.area), params))

    if entities.beds is not None:
        filters.append("bedrooms = :beds")
        params["beds"] = entities.beds

    type_filter = property_types.sql_filter(entities.property_type, params)
    if type_filter:
        filters.append(type_filter)

    if entities.listing_type is not None:
        filters.append("listing_type = :listing_type")
        params["listing_type"] = entities.listing_type.value
    else:
        filters.append("listing_type = 'rent'")

    where_clause = " AND ".join(filters)
    sql = text(f"""
        SELECT id, source, listing_type, url, title, price_ngn, price_period,
               area, subarea, bedrooms, bathrooms, toilets, parking, property_type, listed_at,
               (CASE WHEN price_period = 'month' THEN price_ngn * 12 ELSE price_ngn END) AS annual_price
        FROM listings
        WHERE {where_clause}
        ORDER BY (CASE WHEN price_period = 'month' THEN price_ngn * 12 ELSE price_ngn END) ASC NULLS LAST
        LIMIT :limit
    """)
    return sql, params

def _annualized_price_expr() -> str:
    return "(CASE WHEN price_period = 'month' THEN price_ngn * 12 ELSE price_ngn END)"


def annual_budget(entities: PropertyEntities) -> float | None:
    """Rent is compared per year: a budget stated per month is multiplied by 12."""
    if entities.budget_ngn is None:
        return None
    period = getattr(entities.budget_period, "value", entities.budget_period)
    return float(entities.budget_ngn) * (12 if period == "month" else 1)


def build_affordability_query(entities: PropertyEntities):
    annual_price = _annualized_price_expr()
    filters = ["is_duplicate_of IS NULL", "price_ngn IS NOT NULL", PLAUSIBLE_PRICE_SQL]
    params: dict[str, Any] = {
        "stretch_budget": annual_budget(entities) * AFFORDABILITY_STRETCH_FACTOR,
        "limit": AFFORDABILITY_RESULT_LIMIT,
    }
    filters.append(f"{annual_price} <= :stretch_budget")

    if entities.area:
        filters.append(_area_filter(resolve_area(entities.area), params))

    if entities.beds is not None:
        filters.append("bedrooms = :beds")
        params["beds"] = entities.beds

    if entities.listing_type is not None:
        filters.append("listing_type = :listing_type")
        params["listing_type"] = entities.listing_type.value

    type_filter = property_types.sql_filter(entities.property_type, params)
    if type_filter:
        filters.append(type_filter)

    where_clause = " AND ".join(filters)
    sql = text(f"""
        SELECT id, source, listing_type, url, title, price_ngn, price_period,
               area, subarea, bedrooms, bathrooms, toilets, parking, property_type, listed_at,
               {annual_price} AS annual_price
        FROM listings
        WHERE {where_clause}
        ORDER BY annual_price ASC
        LIMIT :limit
    """)
    return sql, params

def run_lookup(entities: PropertyEntities) -> list[dict]:
    if entities.query_type != QueryType.LOOKUP:
        raise ValueError(f"run_lookup called with non-lookup query_type: {entities.query_type}")

    if entities.area is None and entities.beds is None and entities.listing_type is None and entities.property_type is None:
        logger.warning("Lookup query has no usable filters, refusing to run an unfiltered scan")
        return []
    stmt, params = build_lookup_query(entities)
    engine = get_engine()
    record_call("db")
    with engine.connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()

    logger.info(
        "Lookup returned {} rows for area={} beds={} listing_type={}",
        len(rows), entities.area, entities.beds, entities.listing_type,
    )
    return [dict(row) for row in rows]

def run_affordability(entities: PropertyEntities) -> dict:
    if entities.query_type != QueryType.AFFORDABILITY:
        raise ValueError(f"run_affordability called with non-affordability query_type: {entities.query_type}")

    if entities.budget_ngn is None:
        logger.warning("Affordability query has no budget, refusing to run")
        return {"within_budget": {}, "stretch": {}, "total_matches": 0}

    stmt, params = build_affordability_query(entities)
    engine = get_engine()
    record_call("db")
    with engine.connect() as conn:
        rows = [dict(row) for row in conn.execute(stmt, params).mappings().all()]

    budget = annual_budget(entities)
    within_budget = [r for r in rows if r["annual_price"] <= budget]
    stretch = [r for r in rows if r["annual_price"] > budget]

    grouped_within: dict[str, list[dict]] = {}
    for row in within_budget:
        grouped_within.setdefault(row["area"] or "unspecified", []).append(row)

    grouped_stretch: dict[str, list[dict]] = {}
    for row in stretch:
        grouped_stretch.setdefault(row["area"] or "unspecified", []).append(row)

    logger.info(
        "Affordability query returned {} within budget, {} in stretch band for budget={}",
        len(within_budget), len(stretch), entities.budget_ngn,
    )
    return {
        "within_budget": grouped_within,
        "stretch": grouped_stretch,
        "total_matches": len(within_budget),
    }


def run_comparison(entities: PropertyEntities) -> dict:
    if entities.query_type != QueryType.COMPARISON:
        raise ValueError(f"run_comparison called with non-comparison query_type: {entities.query_type}")

    if not entities.comparison_options or len(entities.comparison_options) < 2:
        logger.warning("Comparison query has fewer than 2 options, refusing to run")
        return {}

    results: dict[str, list[dict]] = {}
    engine = get_engine()

    for option in entities.comparison_options:
        sub_entities = PropertyEntities(
            query_type=QueryType.LOOKUP,
            beds=option.beds,
            area=option.area,
            property_type=option.property_type,
            listing_type=option.listing_type,
        )
        if (
            sub_entities.area is None
            and sub_entities.beds is None
            and sub_entities.listing_type is None
            and sub_entities.property_type is None
        ):
            logger.warning("Comparison option '{}' has no usable filters, skipping", option.label)
            results[option.label] = []
            continue

        stmt, params = build_lookup_query(sub_entities)
        params["limit"] = COMPARISON_RESULT_LIMIT
        record_call("db")
        with engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        results[option.label] = [dict(row) for row in rows]

    return results


def fetch_rent_stats(area=None, beds=None, property_type=None):
    from query.stats import annualized_price, bucket_for

    normalized_area = resolve_area(area)
    filters = ["is_duplicate_of IS NULL", "price_ngn IS NOT NULL", "price_ngn > 0", "listing_type = 'rent'", PLAUSIBLE_PRICE_SQL]
    params: dict[str, Any] = {}
    if normalized_area:
        filters.append(_area_filter(normalized_area, params))
    if beds is not None:
        filters.append("bedrooms = :beds")
        params["beds"] = beds
    type_filter = property_types.sql_filter(property_type, params)
    if type_filter:
        filters.append(type_filter)
    where_clause = " AND ".join(filters)
    sql = text(
        f"SELECT price_ngn, price_period, bedrooms, property_type, title, created_at, scraped_at FROM listings WHERE {where_clause}"
    )
    engine = get_engine()
    record_call("db")
    with engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    all_values = []
    buckets: dict[str, list] = {"self_contain": [], "one_bedroom": [], "two_bedroom": [], "three_bedroom": []}
    data_as_of = None
    for row in rows:
        annual = annualized_price(row["price_ngn"], row["price_period"])
        if annual is None:
            continue
        all_values.append(annual)
        bucket = bucket_for(row["bedrooms"], row["property_type"], row.get("title"))
        if bucket in buckets:
            buckets[bucket].append(annual)
        for key in ("created_at", "scraped_at"):
            val = row[key]
            if val and (data_as_of is None or val > data_as_of):
                data_as_of = val
    return {"buckets": buckets, "all_values": all_values, "data_as_of": data_as_of, "area": normalized_area}


def cheapest_areas(beds=None, property_type=None, among: list[str] | None = None,
                   min_count: int = 4, limit: int = 5) -> list[dict]:
    """Covered areas ranked by typical (median) yearly rent, cheapest first.

    Only areas with at least `min_count` matching listings are ranked, so one cheap listing
    can't make an area look cheap. `among` limits the ranking to those areas (and subareas).
    """
    from query.stats import annualized_price, classify, summarize_values

    filters = ["is_duplicate_of IS NULL", "price_ngn IS NOT NULL", "price_ngn > 0", "listing_type = 'rent'",
               "area IS NOT NULL", PLAUSIBLE_PRICE_SQL]
    params: dict[str, Any] = {}
    if beds is not None:
        filters.append("bedrooms = :beds")
        params["beds"] = beds
    type_filter = property_types.sql_filter(property_type, params)
    if type_filter:
        filters.append(type_filter)
    names = [a.lower() for a in among or []]
    group_expr = "area"
    if names:
        # A place we store as a subarea (Sangotedo) is ranked as itself, not as its parent area.
        params["names"] = names
        filters.append("(lower(area) = ANY(:names) OR lower(subarea) = ANY(:names))")
        group_expr = "CASE WHEN lower(subarea) = ANY(:names) THEN subarea ELSE area END"
    sql = text(f"SELECT {group_expr} AS place, price_ngn, price_period FROM listings WHERE {' AND '.join(filters)}")
    record_call("db")
    with get_engine().connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    by_place: dict[str, list[float]] = {}
    for r in rows:
        v = annualized_price(r["price_ngn"], r["price_period"])
        if v is not None:
            by_place.setdefault(r["place"], []).append(v)
    ranked = []
    for place, values in by_place.items():
        if len(values) < min_count:
            continue
        s = summarize_values(values)
        _, confidence = classify(len(values))
        ranked.append({"label": place, "area": place, "beds": beds, "property_type": property_type,
                       "median": s["median"], "min": s["min"], "max": s["max"], "count": s["count"],
                       "confidence": confidence, "caveat": None})
    ranked.sort(key=lambda o: o["median"])
    return ranked[:limit]
