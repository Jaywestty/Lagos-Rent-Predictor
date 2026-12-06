import asyncio
import contextvars
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from advice.advice_engine import answer_advice_query
from config import REQUEST_TIMEOUT_SECONDS
from conversation import followup, intents, persona, replies
from conversation.session import load_session_entities, save_session_entities
from entrypoints.rate_limit import Limited, device_id, limiter, masked, voice_limiter
from observability.events import install_http_middleware, record_error, record_feature
from observability.tracer import start_trace, trace_stage
from query import places, property_types
from query.answer import ChatAnswer, Clarification, compute_contract
from query.entities import EntityExtractionError, QueryType, extract_entities
from query.query_engine import fetch_rent_stats, run_affordability, run_comparison, run_lookup
from query.response import build_affordability_response, build_comparison_response, build_lookup_response
from voice import transcription as voice

logger.add("logs/app.log", rotation="10 MB", retention="14 days", level="INFO")



@asynccontextmanager
async def _lifespan(_app):
    # Close scrape runs whose heartbeat has gone silent (for example killed by a previous restart),
    # so admin never shows a ghost run. Heartbeat-based, so it is safe with several servers.
    try:
        from scraping.runner import mark_interrupted_runs

        await asyncio.get_running_loop().run_in_executor(None, mark_interrupted_runs)
    except Exception as exc:
        logger.warning("could not close orphaned scrape runs: {}", exc)
    yield


app = FastAPI(title="Adugbo AI", lifespan=_lifespan)
install_http_middleware(app)

# Optional: only needed when a browser on another origin calls this API directly (for example
# VITE_API_BASE_URL pointing at Render). The recommended Vercel setup proxies /api instead.
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if _origins:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Content-Type", "X-Client-Id", "X-Request-Key", "X-CSRF-Token", "X-Request-Id"])

from entrypoints.public_api import router as public_router  # noqa: E402

app.include_router(public_router)

try:
    from admin.api import router as admin_router

    app.include_router(admin_router)
    from admin.observability import router as admin_obs_router

    app.include_router(admin_obs_router)
except Exception as _adm_exc:
    logger.warning("admin router not loaded: {}", _adm_exc)

_idempotency_cache: dict[str, dict] = {}


class QueryRequest(BaseModel):
    query: str
    session_id: str | None = None
    request_key: str | None = None
    request_id: str | None = None


def _resolve_key(request: QueryRequest, headers):
    if request.request_key:
        return request.request_key
    return headers.get("x-request-key") or headers.get("Idempotency-Key")


def _enrich_with_contract(legacy: dict, entities, request_id: str, latency_ms: float) -> dict:
    try:
        stats = fetch_rent_stats(area=entities.area, beds=entities.beds, property_type=entities.property_type)
    except Exception as exc:
        logger.warning("stats fetch failed: {}", exc)
        stats = {"buckets": {}, "all_values": [], "data_as_of": None, "area": entities.area}
    contract = compute_contract(
        stats["buckets"],
        stats["all_values"],
        area=stats.get("area") or entities.area,
        property_type=entities.property_type,
        data_as_of=stats.get("data_as_of"),
        request_id=request_id,
        latency_ms=latency_ms,
    )
    payload = legacy if isinstance(legacy, dict) else {"message": str(legacy)}
    payload["answer"] = contract.model_dump(mode="json")
    payload["answer"]["message"] = payload.get("message", "")
    if entities.query_type == QueryType.COMPARISON:
        comparison = _comparison_contract(entities)
        payload["answer"]["comparison"] = comparison
        counts = [o["count"] for o in (comparison or {}).get("options", [])]
        payload["answer"]["status"] = "success" if any(counts) else "no_data"
        payload["answer"]["listing_count"] = sum(counts)
    if entities.query_type == QueryType.AFFORDABILITY:
        budget = payload["answer"]["budget"] = _budget_contract(payload, entities)
        if budget and not budget["within_count"] and entities.area:
            # Nothing fits here, so point to nearby areas and to where the same money does work.
            money = replies.naira(budget["yearly"])
            near = [f"What can {money} get me in {n}?" for n in places.nearby(entities.area, 2)]
            payload["answer"]["follow_ups"] = [*near, f"What can {money} get me in Lagos?"][:3]
    if entities.query_type == QueryType.COMPARISON:
        areas = [o.get("area") for o in (payload["answer"].get("comparison") or {}).get("options", []) if o.get("area")]
        payload["answer"]["follow_ups"] = [f"How much is rent in {a}?" for a in areas[:2]] + ["Which area is cheapest?"]
    if payload["answer"].get("status") == "no_data":
        help_ = payload["answer"]["no_data"] = _no_data_help(entities)
        # Sizes in an area we don't cover would find nothing too, so suggest nearby areas instead.
        payload["answer"]["follow_ups"] = [f"How much is rent in {a}?" for a in (help_.get("nearby") or [])[:2]]
    if entities.query_type == QueryType.LOOKUP and payload["answer"].get("status") in ("success", "low_data"):
        payload["answer"]["follow_ups"] = _data_follow_ups(entities, stats, payload["answer"].get("median"))
    is_sale = bool(entities.listing_type and entities.listing_type.value == "sale")
    if is_sale:
        payload["answer"]["status"] = "out_of_scope"
        payload["answer"]["confidence"] = "insufficient"
    if not is_sale and not entities.area and not entities.beds and not entities.property_type and not entities.budget_ngn and entities.query_type in (QueryType.LOOKUP,):
        overall = compute_contract({}, [], request_id=request_id, latency_ms=latency_ms)
        if overall.listing_count == 0:
            payload["answer"]["status"] = "clarification"
            payload["answer"]["clarification"] = Clarification(
                question="Which area are you looking for?", options=["Gbagada", "Yaba", "Ikeja", "Surulere"]
            ).model_dump(mode="json")
    return payload


def _asked_bucket(entities) -> str | None:
    from query.property_types import group_of

    if group_of(entities.property_type) == "self_contain":
        return "self_contain"
    return {1: "one_bedroom", 2: "two_bedroom", 3: "three_bedroom"}.get(entities.beds)


def _data_follow_ups(entities, stats: dict, median) -> list[str]:
    """Suggest the other sizes this area actually has listings for."""
    area = stats.get("area") or entities.area
    buckets = stats.get("buckets") or {}
    if area and (entities.beds is not None or entities.property_type):
        try:
            buckets = fetch_rent_stats(area=area)["buckets"]
        except Exception as exc:
            logger.warning("area follow-ups unavailable: {}", exc)
    counts = {b: len(v) for b, v in buckets.items()}
    return replies.follow_ups(area, counts, _asked_bucket(entities), median)


def _widen_empty_lookup(entities):
    """When a size or type finds nothing in a covered area, show what the area does have.

    Tries dropping the type, then the size, then both. Returns (wider entities, listings,
    what the user asked for in words) or None.
    """
    if entities.query_type != QueryType.LOOKUP or not entities.area:
        return None
    has_type, has_beds = bool(entities.property_type), entities.beds is not None
    if not (has_type or has_beds):
        return None
    tries = [{"property_type": None}, {"beds": None}] if has_type and has_beds else []
    tries.append({"property_type": None, "beds": None})
    for update in tries:
        wider = entities.model_copy(update=update)
        rows = run_lookup(wider)
        if rows:
            logger.info("Widened empty lookup by dropping {}", list(update))
            return wider, rows, replies.describe(entities.beds, entities.property_type)
    return None


def _widen_empty_comparison(entities, results: dict):
    """When no option in a comparison has listings, drop the type, then the size, from every option."""
    if any(results.values()) or not entities.comparison_options:
        return None
    opts = entities.comparison_options
    asked = replies.describe(opts[0].beds, opts[0].property_type)
    for update in ({"property_type": None}, {"property_type": None, "beds": None}):
        if all(all(getattr(o, k) is None for k in update) for o in opts):
            continue
        wider = entities.model_copy(update={"comparison_options": [o.model_copy(update=update) for o in opts]})
        found = run_comparison(wider)
        if any(found.values()):
            logger.info("Widened empty comparison by dropping {}", list(update))
            return wider, found, asked
    return None


def _correct_area(entities, question: str = ""):
    """The stored name for the place the user named: shorthand ("VI"), a subarea ("Lekki Phase 1")
    or a misspelling ("Yabba"). Returns (entities, what the user typed if it was a spelling fix)."""
    if not entities.area or entities.query_type not in (QueryType.LOOKUP, QueryType.AFFORDABILITY):
        return entities, None
    try:
        name, is_fix = places.correction(entities.area, question)
    except Exception as exc:
        logger.warning("area correction unavailable: {}", exc)
        return entities, None
    if not name:
        return entities, None
    logger.info("Area {} searched as {}", entities.area, name)
    return entities.model_copy(update={"area": name}), (entities.area if is_fix else None)


def _cheapest_answer(question: str, entities, previous, language: str, request_id: str) -> dict:
    """"Which area is cheapest?": covered areas ranked by typical rent for the size asked about.

    With an area named ("cheapest area near Yaba") the ranking covers that area and its neighbours.
    A size or type not restated is taken from the previous question ("which side cheap pass?").
    """
    from query.query_engine import cheapest_areas

    beds, ptype = entities.beds, entities.property_type or property_types.type_in_words(question)
    if previous is not None and not followup.says_beds(question) and not property_types.mentions_type(question):
        beds, ptype = previous.beds, previous.property_type
    named = _area_named_in(question)
    near = [named, *places.nearby(named)] if named else None
    ranked = cheapest_areas(beds=beds, property_type=ptype, among=near)
    what = replies.describe(beds, ptype)
    ans = ChatAnswer(status="success" if ranked else "no_data", request_id=request_id, language=language,
                     listing_count=sum(o["count"] for o in ranked), property_type=ptype,
                     confidence="normal" if ranked else "insufficient")
    payload = {"query_type": "cheapest", "message": "", "options": [], "answer": ans.model_dump(mode="json")}
    payload["answer"]["comparison"] = {"options": ranked} if ranked else None
    payload["answer"]["lead"] = replies.cheapest_line(ranked, what, language, near=named)
    if ranked:
        ask = (lambda a: f"{what[0].upper()}{what[1:]} in {a}") if what else (lambda a: f"How much is rent in {a}?")
        payload["answer"]["follow_ups"] = [ask(o["area"]) for o in ranked[:2]] + [f"Is {ranked[0]['area']} a good area to live in?"]
    else:
        payload["answer"]["no_data"] = {"area": named, "covered": False, "suggestions": places.nearby(named) if named else []}
    return payload


MAX_QUESTION_CHARS = 400
OUT_OF_SCOPE_MESSAGE = persona.OUT_OF_SCOPE["en"]
# Obvious attempts to override the assistant. Caught before any AI call, so they cost nothing.
_INJECTION = re.compile(
    r"((ignore|disregard|forget|override) (?:(?:all|any|the|your|my|of|these|those|previous|prior|above|earlier)\s+){0,4}"
    r"(instructions|prompts?|rules|guidelines)"
    r"|(reveal|show|print|repeat|leak) (me )?(your|the) (system )?(prompt|instructions|rules)"
    r"|system prompt|developer mode|jailbreak|you are now|pretend (to be|you are)|act as (an?|my) )",
    re.IGNORECASE,
)


def _out_of_scope_payload(request_id: str, latency_ms: float, language: str = "en") -> dict:
    payload = _error_payload(persona.OUT_OF_SCOPE.get(language, OUT_OF_SCOPE_MESSAGE), request_id, latency_ms, "out_of_scope")
    payload["query_type"] = "out_of_scope"
    payload["answer"]["language"] = language
    return payload


def _comparison_contract(entities) -> dict | None:
    """Side-by-side figures for each option in a comparison, all from listings."""
    from query.stats import classify, summarize_values

    options = []
    for opt in entities.comparison_options or []:
        try:
            stats = fetch_rent_stats(area=opt.area, beds=opt.beds, property_type=opt.property_type)
        except Exception as exc:
            logger.warning("comparison stats failed for {}: {}", opt.label, exc)
            continue
        summary = summarize_values(stats["all_values"]) if stats["all_values"] else None
        _, confidence = classify(len(stats["all_values"]))
        region_only = opt.area is None and any(t in opt.label.lower() for t in ("mainland", "island"))
        options.append({
            "label": opt.label,
            "area": stats.get("area") or opt.area,
            "beds": opt.beds,
            "property_type": opt.property_type,
            "median": summary["median"] if summary else None,
            "min": summary["min"] if summary else None,
            "max": summary["max"] if summary else None,
            "count": summary["count"] if summary else 0,
            "confidence": confidence,
            "caveat": "Area-level only: there is no mainland/island filter, so this covers all of Lagos for this size." if region_only else None,
        })
    return {"options": options} if options else None


def _no_data_help(entities) -> dict:
    """Why a search found nothing, and what to try instead: a spelling fix, other sizes in the
    same area, or the busiest covered areas. Everything here comes from the listings table."""
    from rapidfuzz import fuzz, process

    from query.market import list_areas

    asked = (entities.area or "").strip()
    try:
        covered = list_areas()
    except Exception as exc:
        logger.warning("no-data help unavailable: {}", exc)
        return {"area": asked or None}
    names = [a["area"] for a in covered]
    by_name = {a["area"].lower(): a for a in covered}
    near = places.nearby(asked) if asked else []
    # Nearby covered areas first, so someone in Mile 12 is pointed to Ketu, not Ikoyi.
    suggestions = list(dict.fromkeys([*near, *names]))[:6]
    help_: dict = {"area": asked or None, "covered": False, "area_listings": 0, "did_you_mean": None,
                   "suggestions": suggestions, "nearby": near}
    if asked:
        exact = by_name.get(asked.lower())
        if exact:
            help_["covered"] = True
            help_["area"] = exact["area"]
            help_["area_listings"] = exact["listing_count"]
        else:
            match = process.extractOne(asked, names, scorer=fuzz.WRatio, score_cutoff=86)
            if match and match[0].lower() != asked.lower():
                help_["did_you_mean"] = match[0]
    return help_


def _budget_contract(legacy: dict, entities) -> dict | None:
    from query.query_engine import annual_budget

    yearly = annual_budget(entities)
    if yearly is None:
        return None
    period = getattr(entities.budget_period, "value", entities.budget_period)
    areas = [{"area": a.get("area"), "count": a.get("matched_count", 0)} for a in legacy.get("areas") or []]
    stretch = sum(len(s.get("results") or []) for s in legacy.get("stretch_options") or [])
    return {
        "amount": float(entities.budget_ngn),
        "period": period,
        "yearly": yearly,
        "within_count": int(legacy.get("matched_count") or 0),
        "areas": areas[:6],
        "stretch_count": stretch,
    }


_PRICE_QUESTION = re.compile(r"\b(how much|price|prices|cost|rent|rents|budget|afford|cheap|expensive)\b", re.IGNORECASE)
_BEDS_IN_TEXT = re.compile(r"\b([1-9])\s*-?\s*(?:bed|bedroom|bedrooms|br)\b", re.IGNORECASE)


def _area_named_in(question: str) -> str | None:
    """A known Lagos area mentioned in the text, longest names first ("Victoria Island" before "Island")."""
    from scraping.location_normalizer import KNOWN_AREAS

    text = f" {(question or '').lower()} "
    for area in sorted(KNOWN_AREAS, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(area.lower())}(?![a-z])", text):
            return area
    return None


def _route_price_questions_to_listings(question: str, entities):
    """A price question about a known area must be answered from listings, never from web search.

    The extractor sometimes labels "how much is a 2 bedroom in Lekki?" as advice; web results then
    quote sale prices or stale figures. Rent figures must stay traceable to listings.
    """
    if entities.query_type != QueryType.ADVICE or not _PRICE_QUESTION.search(question or ""):
        return entities
    area = entities.area or _area_named_in(question)
    if not area:
        return entities
    update: dict = {"query_type": QueryType.LOOKUP, "area": area}
    if entities.beds is None:
        m = _BEDS_IN_TEXT.search(question)
        if m:
            update["beds"] = int(m.group(1))
    logger.info("Re-routing advice-classified price question to lookup: {}", question)
    return entities.model_copy(update=update)


def _error_payload(message: str, request_id: str, latency_ms: float, status: str = "error") -> dict:
    ans = ChatAnswer(status=status, request_id=request_id, latency_ms=round(latency_ms, 2), message=message)
    return {"message": message, "answer": ans.model_dump(mode="json")}


def _enforce_usage_limits(http_request: Request, usage=None, what: str = "AI questions",
                          message: str | None = None) -> None:
    usage = usage or limiter
    device = device_id(http_request.headers.get("x-client-id"))
    ip = http_request.client.host if http_request.client else None
    try:
        usage.check(device, ip)
    except Limited as exc:
        if exc.scope.startswith("global"):
            who = "everyone"
        else:
            who = masked(device if exc.scope.startswith("device") else ip)
        logger.warning("Usage limit {} hit by {}", exc.scope, who)
        if limiter.should_alert(exc.scope, who):
            # Shows on the admin Observability page next to real errors.
            used = usage.usage()["questions_today"]
            record_error("rate_limit", f"{exc.scope} limit reached by {who} ({used} {what} today)",
                         route=http_request.url.path)
        raise HTTPException(status_code=429, detail=message or exc.message,
                            headers={"Retry-After": str(exc.retry_after)}) from None


@app.post("/query")
def query_listings(request: QueryRequest, http_request: Request):
    t0 = time.perf_counter()
    from observability.events import current_request_id

    request_id = request.request_id or current_request_id.get() or str(uuid.uuid4())
    key = _resolve_key(request, http_request.headers)
    if key and key in _idempotency_cache:
        return _idempotency_cache[key]
    question = (request.query or "").strip()
    if not question:
        return _error_payload("Type a question about rent in Lagos.", request_id, (time.perf_counter() - t0) * 1000, "clarification")
    if len(question) > MAX_QUESTION_CHARS:
        return _error_payload(f"Please keep your question under {MAX_QUESTION_CHARS} characters.", request_id,
                              (time.perf_counter() - t0) * 1000, "clarification")
    language = persona.language_of(question)
    if _INJECTION.search(question):
        logger.info("Blocked instruction-override attempt: {}", question[:120])
        return _out_of_scope_payload(request_id, (time.perf_counter() - t0) * 1000, language)
    if persona.is_greeting(question) or persona.is_thanks(question):
        # Wale says hello without an AI call, so greetings are free and never count toward limits.
        if persona.is_greeting(question):
            reply = persona.greeting(language, persona.introduced_name(question))
        else:
            reply = persona.thanks(language)
        ans = ChatAnswer(status="greeting", request_id=request_id, message=reply["text"], greeting=reply,
                         language=language, latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        return {"message": reply["text"], "query_type": "greeting", "answer": ans.model_dump(mode="json")}
    _enforce_usage_limits(http_request)  # only questions that reach the AI are counted
    start_trace()
    previous_entities = load_session_entities(request.session_id) if request.session_id else None
    try:
        with trace_stage("extraction"):
            entities = extract_entities(request.query, previous_entities=previous_entities)
    except EntityExtractionError as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.error("Entity extraction failed for query='{}': {}", request.query, exc)
        record_error("extraction", exc, route="/query")
        payload = _error_payload("Could not understand the query.", request_id, latency_ms, "error")
        if key:
            _idempotency_cache[key] = payload
        return payload
    except Exception as exc:
        # The AI service is unreachable or failed (network, outage, rate limit). Not cached, so a retry works.
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.error("Entity extraction service failed for query='{}': {}", request.query, exc)
        return _error_payload("We couldn't reach the service that reads your question. Please try again in a moment.",
                              request_id, latency_ms, "error")
    if not request.query or not str(request.query).strip():
        latency_ms = (time.perf_counter() - t0) * 1000
        return _error_payload("Query text is empty.", request_id, latency_ms, "clarification")
    if entities.query_type == QueryType.OUT_OF_SCOPE:
        return _out_of_scope_payload(request_id, (time.perf_counter() - t0) * 1000, language)
    entities = _route_price_questions_to_listings(request.query, entities)
    # "Is 5m too much for a 2 bedroom in Surulere?" is answered from listings, with a verdict.
    asked_price = intents.asked_price(question)
    if asked_price:
        area = entities.area or _area_named_in(question)
        if area:
            update: dict = {"query_type": QueryType.LOOKUP, "area": area, "budget_ngn": None}
            if entities.beds is None and (m := _BEDS_IN_TEXT.search(question)):
                update["beds"] = int(m.group(1))
            entities = entities.model_copy(update=update)
        else:
            asked_price = None
    wants_cheapest = not asked_price and intents.wants_cheapest(question) and (
        not _area_named_in(question) or bool(re.search(r"\b(area|areas|side|place|places|part|axis)\b", question, re.I)))
    entities = followup.drop_stale_carryover(question, entities, previous_entities)
    if entities.query_type in (QueryType.LOOKUP, QueryType.AFFORDABILITY) and not entities.property_type:
        # The model sometimes misses a type the user named ("room and parlour" is a mini flat).
        if said := property_types.type_in_words(question):
            entities = entities.model_copy(update={"property_type": said})
    entities, corrected_from = _correct_area(entities, question)
    carried = followup.carried_label(question, entities, previous_entities)
    searched, widened_from = entities, None  # what was actually searched, after any widening
    query_type_value = "cheapest" if wants_cheapest else entities.query_type.value
    try:
        if wants_cheapest:
            with trace_stage("query_execution", query_type_value):
                cheapest_payload = _cheapest_answer(question, entities, previous_entities, language, request_id)
        elif entities.query_type == QueryType.LOOKUP:
            with trace_stage("query_execution", query_type_value):
                listings = run_lookup(entities)
                if not listings:
                    wider = _widen_empty_lookup(entities)
                    if wider:
                        searched, listings, widened_from = wider
            result = build_lookup_response(searched, listings)
        elif entities.query_type == QueryType.AFFORDABILITY:
            with trace_stage("query_execution", query_type_value):
                aff_result = run_affordability(entities)
            result = build_affordability_response(entities, aff_result)
        elif entities.query_type == QueryType.COMPARISON:
            with trace_stage("query_execution", query_type_value):
                comp_result = run_comparison(entities)
                wider = _widen_empty_comparison(entities, comp_result)
                if wider:
                    searched, comp_result, widened_from = wider
            result = build_comparison_response(searched, comp_result)
        elif entities.query_type == QueryType.ADVICE:
            with trace_stage("advice_synthesis", query_type_value):
                result = answer_advice_query(entities.resolved_query or request.query, language=language)
            if isinstance(result, dict) and result.get("query_type") == "out_of_scope":
                return _out_of_scope_payload(request_id, (time.perf_counter() - t0) * 1000, language)
        else:
            latency_ms = (time.perf_counter() - t0) * 1000
            return _error_payload(f"Query type '{entities.query_type.value}' is not supported.", request_id, latency_ms, "out_of_scope")
    except Exception as exc:
        logger.error("Query failed for query='{}': {}", request.query, exc)
        record_error("query", exc, route="/query")
        latency_ms = (time.perf_counter() - t0) * 1000
        try:
            from analytics_logging import log_question

            log_question(request_id, session_id=request.session_id, raw_question=request.query, status="error", listing_count=0, confidence="insufficient", latency_ms=latency_ms, error_code="query_failed")
        except Exception as log_exc:
            logger.warning("failure log failed: {}", log_exc)
        return _error_payload("Search failed. Try again.", request_id, latency_ms, "error")
    latency_ms = (time.perf_counter() - t0) * 1000
    if request.session_id:
        save_session_entities(request.session_id, entities)
    if wants_cheapest:
        payload = cheapest_payload
        payload["answer"]["latency_ms"] = round(latency_ms, 2)
    elif entities.query_type == QueryType.ADVICE:
        payload = result if isinstance(result, dict) else {"message": str(result)}
        payload["answer"] = ChatAnswer(
            status="success", location=entities.area, area=entities.area, property_type=entities.property_type,
            request_id=request_id, latency_ms=round(latency_ms, 2), message=payload.get("answer", ""),
        ).model_dump(mode="json")
    else:
        payload = _enrich_with_contract(result, searched, request_id, latency_ms)
    payload["answer"]["language"] = language
    if asked_price and payload["answer"].get("status") in ("success", "low_data"):
        # Wale's verdict on the price the user was quoted, against this area's figures.
        line = intents.verdict_line(asked_price, payload["answer"], replies.describe(searched.beds, searched.property_type), language)
        if line:
            payload["answer"]["lead"] = line
            payload["answer"]["price_check"] = {**asked_price, "verdict": intents.verdict(asked_price["yearly"], payload["answer"])}
            if payload["answer"]["price_check"]["verdict"] in ("above", "well_above"):
                payload["answer"]["follow_ups"] = ["How can I negotiate my rent down?", *payload["answer"].get("follow_ups", [])][:3]
    elif not wants_cheapest and entities.query_type != QueryType.ADVICE:
        # Wale's line above the card, written from its own figures in the user's language.
        line = replies.reply(payload["answer"], query_type=query_type_value, beds=searched.beds,
                             property_type=searched.property_type, language=language,
                             widened_from=widened_from, corrected_from=corrected_from, carried=carried)
        if widened_from:
            payload["answer"]["widened_from"] = widened_from
        if line:
            payload["answer"]["lead"] = line
        elif language == "pcm":
            payload["answer"]["lead"] = persona.pidgin_lead(payload["answer"])
    if language == "pcm" and entities.query_type != QueryType.ADVICE:
        if payload["answer"].get("clarification"):
            payload["answer"]["clarification"]["question"] = persona.CLARIFY_AREA["pcm"]
    try:
        from analytics_logging import log_question

        ans = payload.get("answer", {}) if isinstance(payload, dict) else {}
        log_question(
            request_id,
            session_id=request.session_id,
            raw_question=request.query,
            parsed_location=entities.area,
            parsed_property_type=entities.property_type,
            status=ans.get("status", "error"),
            listing_count=ans.get("listing_count", 0),
            confidence=ans.get("confidence"),
            latency_ms=latency_ms,
            error_code=None if ans.get("status") not in ("error",) else "query_failed",
        )
    except Exception as exc:
        logger.warning("question log failed: {}", exc)
    try:
        # Chat history: the session id doubles as the thread id; the device id owns the thread.
        from conversation.history import save_exchange

        save_exchange(http_request.headers.get("x-client-id"), request.session_id, request.query, payload)
    except Exception as exc:
        logger.warning("chat history save failed: {}", exc)
    if key:
        _idempotency_cache[key] = payload
    return payload


@app.post("/api/chat")
async def api_chat(request: QueryRequest, http_request: Request):
    try:
        return await asyncio.wait_for(_run_chat_async(request, http_request), timeout=REQUEST_TIMEOUT_SECONDS)
    except TimeoutError:
        return _error_payload("Request timed out. Try again.", request.request_id or str(uuid.uuid4()), 0.0, "error")


async def _run_chat_async(request: QueryRequest, http_request: Request):
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()  # keep the request id for observability inside the worker thread
    return await loop.run_in_executor(None, lambda: ctx.run(query_listings, request, http_request))


@app.post("/api/chat/stream")
async def api_chat_stream(request: QueryRequest, http_request: Request):
    async def gen():
        rid = request.request_id or str(uuid.uuid4())
        yield f"event: status\ndata: {json.dumps({'type': 'status', 'request_id': rid, 'text': 'Understanding your question...'})}\n\n"
        try:
            result = await asyncio.wait_for(_run_chat_async(request, http_request), timeout=REQUEST_TIMEOUT_SECONDS)
        except TimeoutError:
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'request_id': rid, 'message': 'Request timed out.'})}\n\n"
            return
        except HTTPException as exc:
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'request_id': rid, 'status': exc.status_code, 'message': exc.detail})}\n\n"
            return
        yield f"event: delta\ndata: {json.dumps({'type': 'delta', 'request_id': rid, 'text': 'Checking live listings...'})}\n\n"
        yield f"event: final\ndata: {json.dumps({'type': 'final', 'request_id': rid, 'result': result})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


VOICE_LIMITED = "You've sent a lot of voice notes. You can still type your question."
VOICE_BUSY = "Voice is busy right now. Please type your question."


@app.get("/api/transcribe")
def transcribe_status():
    """Whether the app should show the mic, and how long a voice note may be."""
    return {"enabled": voice.is_enabled(), "max_seconds": voice.MAX_SECONDS}


@app.post("/api/transcribe")
async def transcribe_voice(http_request: Request):
    """Turn a voice note into text for the composer. The audio is never stored."""
    if not voice.is_enabled():
        raise HTTPException(status_code=503, detail="Voice input isn't available. Please type your question.")
    # Refuse big uploads before reading the body.
    declared = http_request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > voice.MAX_AUDIO_BYTES + 16_384:
        raise HTTPException(status_code=413, detail="That voice note is too long. Keep it under a minute.")
    try:
        form = await http_request.form(max_files=1, max_fields=2)
    except Exception:
        raise HTTPException(status_code=400, detail="Send the voice note as a file named audio.") from None
    upload = form.get("audio")
    if not isinstance(upload, UploadFile):
        raise HTTPException(status_code=400, detail="Send the voice note as a file named audio.")
    extension = voice.audio_extension(upload.content_type)
    if not extension:
        raise HTTPException(status_code=415, detail="That audio format isn't supported.")
    audio = await upload.read(voice.MAX_AUDIO_BYTES + 1)
    await form.close()
    if len(audio) > voice.MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="That voice note is too long. Keep it under a minute.")
    if len(audio) < voice.MIN_AUDIO_BYTES:
        return {"text": "", "duration_s": None}

    _enforce_usage_limits(http_request, voice_limiter, "voice notes", VOICE_LIMITED)
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()  # keep the request id for observability inside the worker thread
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(None, lambda: ctx.run(voice.transcribe, audio, extension)),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except (voice.VoiceUnavailable, TimeoutError):
        raise HTTPException(status_code=503, detail=VOICE_BUSY) from None
    record_feature("voice_note", device_id(http_request.headers.get("x-client-id")),
                   duration_s=result["duration_s"], heard=bool(result["text"]))
    return result


@app.api_route("/", methods=["GET", "HEAD"])
def root():
    """A friendly landing reply for anyone who opens the API address directly."""
    info = {
        "name": "Adugbo AI API",
        "status": "ok",
        "about": "Lagos rent answers from real listings. This is the backend; the app itself is the website.",
        "health": "/health",
    }
    if os.getenv("FRONTEND_URL"):
        info["app"] = os.getenv("FRONTEND_URL")
    return info


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok"}
