from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import time
from contextlib import asynccontextmanager
import uuid

from backend.retrieval.semantic import semantic_search
from backend.retrieval.keyword import keyword_search
from backend.retrieval.hybrid import reciprocal_rank_fusion
from backend.retrieval.reranker import rerank
from backend.generation.query_rewriter import rewrite_query, classify_intent, Intent
from backend.generation.prompt import build_prompt, build_conversational_prompt
from backend.generation.generator import stream_answer
from backend.generation.hallucination import add_confidence_note
from backend.config import settings
from backend.logger import logger
from backend.cache_policy import is_answer_cacheable
from backend.generation.scope import is_in_scope, refusal_text
from backend import telemetry
from backend.generation.language_detector import detect_language
from backend.memory.slot_manager import SlotManager
from backend.troubleshooting.troubleshooting_manager import TroubleshootingManager, TroubleshootingState
from backend.troubleshooting.troubleshooting_manager import (
    should_trigger_troubleshooting,
)
# Phase 8 — Multi Query Retrieval: lightweight, dependency-free detector
# that decides whether a user message contains more than one independent
# question. Pure text logic only — it has no knowledge of FAISS, BM25, the
# reranker, or the LLM, so it cannot add meaningful latency and cannot
# affect anything about HOW retrieval itself works.
from backend.multiquery.query_splitter import split_query

@asynccontextmanager
async def lifespan(_app):
    """Fail fast with a clear message instead of failing on the first question."""
    problems = settings.llm_config_problems()
    if problems:
        message = "Invalid LLM configuration: " + "; ".join(problems)
        logger.error(message)
        raise RuntimeError(message)
    logger.info(f"LLM provider: {settings.llm_provider}")
    yield


app = FastAPI(title="Airtel RAG API", lifespan=lifespan)

# Retrieval Cache
answer_query_counts = {}
retrieval_query_counts = {}
retrieval_cache = {}
answer_cache = {}
answer_cache_hits = 0
retrieval_cache_hits = 0
total_requests = 0
scope_refusals = 0
CACHE_PROMOTION_THRESHOLD = 3

# ── Conversation state store (existing) ───────────────────────────────────
#
# Keyed by conversation_id (the frontend reuses its existing per-chat UUID
# for this — see frontend/app.py's st.session_state.current_chat). Holds
# just enough to support continuation/negative_continuation/clarification
# turns: the last answer, rewritten query, service, intent, the actual
# retrieved Document objects, and (new) structured conversation slots.
#
# This is an in-memory dict, consistent with the existing retrieval_cache /
# answer_cache pattern already used elsewhere in this file: it resets on
# server restart, which is an accepted tradeoff already present in this
# codebase's caching design, not a new one introduced here.
conversation_state: dict[str, dict] = {}

# ── Structured conversational memory (NEW) ────────────────────────────────
#
# SlotManager extracts structured facts (service, issue, device, plan,
# troubleshooting steps completed, preferred language) from each user
# message and merges them into conversation_state[conv_id]["slots"].
# It never overwrites a known value with an empty one, and never
# duplicates list-type facts (e.g. troubleshooting steps). See
# slot_manager.py for extraction/merge logic — nothing there was changed.
slot_manager = SlotManager()
troubleshooting_manager = TroubleshootingManager()

# Minimum number of service-filtered reranked docs required before we
# consider the service-scoped retrieval "good enough". If filtering by
# service leaves fewer than this, we fall back to a global (unfiltered)
# retrieval pass. Implements service-first-then-global without touching
# semantic.py / keyword.py, which support the `service` filter but have no
# fallback concept of their own.
MIN_DOCS_FOR_SERVICE_FILTER = 2


class QueryRequest(BaseModel):
    question: str
    service: str | None = None
    history: list[dict] = []
    # Lightweight, optional. If omitted, a random id is generated per
    # request, which simply means no continuation state is available for
    # that turn (safe fallback, behaves like NEW_QUERY for anything that
    # would otherwise need prior context).
    conversation_id: str | None = None


class FeedbackRequest(BaseModel):
    conversation_id: str | None = None
    rating: str                      # "up" or "down"
    question: str | None = None
    answer: str | None = None
    comment: str | None = None


def _run_retrieval(query: str, original_question: str, same_query: bool, service: str | None):
    """
    Runs the existing FAISS + BM25 + RRF + rerank pipeline, unchanged in
    logic, factored out so it can be called twice (service-filtered, then
    global fallback) without duplicating the dual/single retrieval
    branching.
    """
    if same_query:
        logger.info("SINGLE RETRIEVAL MODE")
        sem_results = semantic_search(query, service)
        kw_results = keyword_search(query, service)
        logger.info(f"SEMANTIC={len(sem_results)} BM25={len(kw_results)}")
        fused_docs = reciprocal_rank_fusion(sem_results, kw_results)
    else:
        logger.info(f"DUAL RETRIEVAL | Original='{original_question}' | Rewritten='{query}'")
        sem_original = semantic_search(original_question, service)
        kw_original = keyword_search(original_question, service)
        sem_rewritten = semantic_search(query, service)
        kw_rewritten = keyword_search(query, service)
        logger.info(f"SEMANTIC ORIGINAL={len(sem_original)} SEMANTIC REWRITTEN={len(sem_rewritten)}")
        logger.info(f"BM25 ORIGINAL={len(kw_original)} BM25 REWRITTEN={len(kw_rewritten)}")
        fused_docs = reciprocal_rank_fusion(
            sem_original, sem_rewritten, kw_original, kw_rewritten
        )

    logger.info(f"RRF PRODUCED {len(fused_docs)} DOCS")
    reranked = rerank(query, fused_docs)
    logger.info(f"RERANK COMPLETE | Top Docs={len(reranked)}")
    return reranked


def _resolve_single_query_docs(
    query_text: str,
    history: list[dict],
    service: str | None,
    slots: dict,
) -> tuple[str, list]:
    """
    Phase 8 — Multi Query Retrieval.

    Runs Query Rewrite -> slot-enriched retrieval query -> retrieval cache
    lookup -> (existing, unchanged) FAISS/BM25/RRF/rerank pipeline ->
    service->global fallback -> cache promotion, for exactly ONE query
    string.

    This is the SAME logic that used to live inline in chat_stream's
    "Normal retrieval path" branch, factored out — line for line, log for
    log, cache key for cache key — unchanged, so it can be called:
      - once, with the full user question, for a single-question message
        (byte-identical behavior/logs to before Phase 8), or
      - once per sub-query, for a multi-question message, so each
        sub-query independently goes through Query Rewrite -> Semantic
        Search -> BM25 -> RRF -> CrossEncoder and independently hits/
        misses/promotes the SAME retrieval_cache dict used everywhere
        else in this file.

    Nothing about FAISS, BM25, RRF, the reranker, or the retrieval cache
    itself was changed to support this — this function only decides WHEN
    to call them, same as the code it replaced did.
    """
    global retrieval_cache_hits

    rewritten = rewrite_query(query_text, history)
    same_query = (
        query_text.lower().strip() == rewritten.lower().strip()
    )
    logger.info(
        f"QUERY REWRITTEN | Original='{query_text}' | Rewritten='{rewritten}'"
    )

    # Slot-enriched retrieval query (existing behavior, unchanged).
    # `rewritten` itself is left untouched — it's still what gets returned
    # to the frontend and stored as last_rewritten_query for continuation
    # turns. `retrieval_query` is only used to drive FAISS/BM25 and the
    # retrieval cache key, so a short follow-up like "still not working"
    # retrieves as if the user had said "Airtel Fiber slow internet after
    # router restart".
    retrieval_query = slot_manager.build_retrieval_query(rewritten, slots)
    if retrieval_query != rewritten:
        logger.info(f"RETRIEVAL QUERY ENRICHED WITH SLOTS: '{retrieval_query}'")

    cache_key = f"{service}:{retrieval_query.lower().strip()}"
    retrieval_query_counts[cache_key] = retrieval_query_counts.get(cache_key, 0) + 1
    logger.info(f"RETRIEVAL QUERY COUNT = {retrieval_query_counts[cache_key]}")

    if cache_key in retrieval_cache:
        retrieval_cache_hits += 1
        logger.info(f"RETRIEVAL CACHE HIT | {cache_key}")
        reranked_docs = retrieval_cache[cache_key]
    else:
        logger.info(f"RETRIEVAL CACHE MISS | {cache_key}")

        reranked_docs = _run_retrieval(
            retrieval_query, query_text, same_query, service
        )

        # ── Service -> global fallback ───────────────────────────────
        if service is not None and len(reranked_docs) < MIN_DOCS_FOR_SERVICE_FILTER:
            logger.info(
                f"SERVICE-FILTERED RETRIEVAL ONLY RETURNED {len(reranked_docs)} DOCS "
                f"(< {MIN_DOCS_FOR_SERVICE_FILTER}); FALLING BACK TO GLOBAL SEARCH"
            )
            global_docs = _run_retrieval(
                retrieval_query, query_text, same_query, None
            )
            if len(global_docs) > len(reranked_docs):
                reranked_docs = global_docs
                logger.info(f"GLOBAL FALLBACK USED | {len(reranked_docs)} DOCS")

        logger.info("TOP RETRIEVED DOCS:")
        for i, doc in enumerate(reranked_docs[:5]):
            logger.info(f"{i+1}. {doc.page_content[:200]}")

        if retrieval_query_counts[cache_key] >= CACHE_PROMOTION_THRESHOLD:
            retrieval_cache[cache_key] = reranked_docs
            logger.info(f"PROMOTED TO RETRIEVAL CACHE: {cache_key}")

    return rewritten, reranked_docs


@app.post("/chat/stream")
async def chat_stream(request: QueryRequest):
    logger.info("=" * 60)
    logger.info(f"QUESTION: {request.question}")
    logger.info(f"SERVICE: {request.service}")

    """
    Server-Sent Events endpoint.
    Yields: data: {"token": "..."} and finally
            data: {"sources": [...], "rewritten_query": ..., "service": ...,
                    "intent": ..., "done": true}
    """

    conv_id = request.conversation_id or f"anon-{uuid.uuid4().hex[:8]}"
    prior_state = conversation_state.get(conv_id, {})

    async def event_generator():
        global total_requests, answer_cache_hits, retrieval_cache_hits, scope_refusals

        t_start = time.perf_counter()
        total_requests += 1

        # 1. Memory Setup
        history = request.history[-6:]

        # Service resolution: prefer the explicitly selected service for
        # this turn; if none was sent, fall back to the server-held last
        # known service for this conversation so a selected service is
        # never silently lost mid-conversation.
        service = request.service if request.service is not None else prior_state.get("last_service")

        question_key = f"{service}:{request.question.lower().strip()}"
        answer_query_counts[question_key] = answer_query_counts.get(question_key, 0) + 1
        logger.info(f"QUESTION='{request.question}' SERVICE='{service}' CONV_ID='{conv_id}'")
        logger.info(f"ANSWER QUERY COUNT = {answer_query_counts[question_key]}")

        history_str = "\n".join(
            f"{m.get('role', '')}: {m.get('content', '')}" for m in history
        )
        user_language = detect_language(request.question)
        logger.info(f"LANGUAGE DETECTED: {user_language}")

        def _log_turn(**extra):
            telemetry.log_request({
                "conversation_id": conv_id,
                "question": request.question,
                "language": user_language,
                "service": service,
                "total_ms": round((time.perf_counter() - t_start) * 1000),
                **extra,
            })

        # 2. Intent Classification
        intent = classify_intent(request.question, history)
        logger.info(f"INTENT CLASSIFIED: {intent}")

        # 2b. Slot Manager — structured conversational memory (NEW).
        #
        # Runs for every message regardless of intent (including
        # greeting/closing and answer-cache hits below) so a fact mentioned
        # in passing is never missed. SlotManager.update() merges into a
        # scratch {"slots": ...} dict rather than the real conversation_state
        # entry directly, because conversation_state[conv_id] gets fully
        # rebuilt further down (to match the existing pattern of that code) —
        # `slots` is threaded through explicitly instead so it's never lost.
        _slot_scratch_state = {"slots": dict(prior_state.get("slots", {}))}
        slots = slot_manager.update(_slot_scratch_state, request.question)
        logger.info(f"SLOTS UPDATED: {slots}")
        ts_state = TroubleshootingState.from_dict(
           prior_state.get("troubleshooting")
           )

        # 3. Answer Cache — only consulted for NEW_QUERY. All other intents
        # are inherently turn-specific (a cached answer is by definition a
        # repeat, which continuation/clarification/negative_continuation
        # must never produce; greeting/closing are cheap enough not to need
        # caching at all).
        cacheable = is_answer_cacheable(intent, request.question, history, slot_manager)
        if cacheable and question_key in answer_cache:
            answer_cache_hits += 1
            logger.info(f"ANSWER CACHE HIT | {question_key}")
            cached = answer_cache[question_key]
            # Persist slots/service even on a cache hit — slot memory must
            # not stall just because this exact question was seen before.
            conversation_state[conv_id] = {
             **prior_state,
              "last_service": service,
              "slots": slots,
               "troubleshooting": ts_state.to_dict(),
             }
            yield f"data: {json.dumps({'token': cached['answer']})}\n\n"
            yield f"data: {json.dumps({'sources': cached['sources'], 'rewritten_query': request.question, 'service': service, 'intent': intent, 'done': True})}\n\n"
            _log_turn(intent=intent, cache_hit=True, refused=False)
            return

        reranked_docs = []
        rewritten = request.question
        sources = []
        # Phase 8 — Multi Query Retrieval (NEW). Holds any ADDITIONAL
        # retrieved-document groups beyond `reranked_docs` (the first/
        # primary group), one per extra sub-query detected in a
        # multi-question message. Stays None for every single-question
        # message, which is what makes build_prompt's output identical to
        # before Phase 8 in that case.
        extra_doc_groups = None
        if should_trigger_troubleshooting(intent, ts_state):

          result = troubleshooting_manager.handle_turn(
        ts_state,
        slots,
        request.question,
    )

          conversation_state[conv_id] = {
    **prior_state,
    "last_service": service,
    "slots": slots,
    "troubleshooting": result.state.to_dict(),
}

          payload = {
    "token": result.reply_text
}

          yield f"data: {json.dumps(payload)}\n\n"

          payload = {
    "sources": [],
    "rewritten_query": request.question,
    "service": service,
    "intent": intent,
    "done": True,
}

          yield f"data: {json.dumps(payload)}\n\n"

          return
        # 3b. Scope check (NEW questions only). Out-of-scope questions get a
        # fixed refusal: no retrieval, no LLM answer, nothing for the model to
        # improvise from. Follow-ups reuse earlier docs and are not checked.
        scope_reason = None
        # A short follow-up inside an existing chat ("what are its benefits")
        # has no Airtel vocabulary of its own; the conversation supplies it.
        is_chat_followup = bool(history) and slot_manager.is_follow_up(request.question)
        if intent == Intent.NEW_QUERY and not is_chat_followup:
            in_scope, scope_reason = is_in_scope(request.question)
            logger.info(f"SCOPE CHECK: in_scope={in_scope} reason={scope_reason}")
            if not in_scope:
                scope_refusals += 1
                refusal = refusal_text(user_language)
                yield f"data: {json.dumps({'token': refusal})}\n\n"
                conversation_state[conv_id] = {
                    **prior_state,
                    "last_service": service,
                    "slots": slots,
                    "troubleshooting": ts_state.to_dict(),
                }
                yield f"data: {json.dumps({'sources': [], 'rewritten_query': request.question, 'service': service, 'intent': intent, 'done': True})}\n\n"
                _log_turn(intent=intent, cache_hit=False, refused=True, scope_reason=scope_reason)
                return

        t_retrieval_start = time.perf_counter()
        try:
            if intent in Intent.NO_RETRIEVAL_NEEDED:
                # ── GREETING / CLOSING: no retrieval, no docs at all ─────
                prompt = build_conversational_prompt(intent, request.question, history_str, user_language)
                logger.info(f"CONVERSATIONAL PROMPT BUILT | Intent={intent}")

            else:
                if intent in Intent.CONTEXT_DEPENDENT and prior_state.get("last_docs"):
                    # ── CONTINUATION / NEGATIVE_CONTINUATION / CLARIFICATION
                    # Skip rewrite_query + FAISS/BM25/RRF/rerank entirely.
                    # Reuse the previously retrieved documents (real
                    # Document objects, held server-side) and rewritten
                    # query exactly as they were.
                    rewritten = prior_state.get("last_rewritten_query") or request.question
                    reranked_docs = prior_state["last_docs"]
                    logger.info(
                        f"{intent.upper()} | Reusing {len(reranked_docs)} previously retrieved "
                        f"docs for conv_id='{conv_id}', skipping retrieval"
                    )

                else:
                    if intent in Intent.CONTEXT_DEPENDENT:
                        # Classified as context-dependent but there's no
                        # prior state to reuse (e.g. server restarted, or
                        # this really is the first turn) — fall back to
                        # treating it as a new query.
                        logger.info(
                            f"{intent} classified but no prior_state.last_docs available "
                            f"for conv_id='{conv_id}'; falling back to NEW_QUERY retrieval"
                        )
                        intent = Intent.NEW_QUERY

                    # ── Normal retrieval path (unchanged pipeline) ───────
                    #
                    # Phase 8 — Multi Query Retrieval (NEW):
                    # split_query() detects whether request.question
                    # contains multiple independent questions. For a
                    # single question it returns a ONE-item list containing
                    # the original message untouched, so the loop below
                    # runs exactly once with the exact same input that used
                    # to be hardcoded here — same rewrite call, same cache
                    # key, same logs, same latency as before Phase 8.
                    #
                    # For a multi-question message, each sub-query
                    # independently goes through Query Rewrite -> Semantic
                    # Search -> BM25 -> RRF -> CrossEncoder (via
                    # _resolve_single_query_docs, unchanged pipeline logic)
                    # and independently hits/misses the SAME retrieval
                    # cache used everywhere else in this file.
                    sub_queries = split_query(request.question)

                    if len(sub_queries) > 1:
                        logger.info(f"MULTI QUERY DETECTED: {len(sub_queries)} sub-queries")
                        for i, sub_q in enumerate(sub_queries, 1):
                            logger.info(f"Sub Query {i}: {sub_q}")

                    rewritten_sub_queries = []
                    doc_groups = []
                    for i, sub_query in enumerate(sub_queries, 1):
                        if len(sub_queries) > 1:
                            logger.info(f"Running Retrieval #{i}")
                        sub_rewritten, sub_docs = _resolve_single_query_docs(
                            sub_query, history, service, slots
                        )
                        rewritten_sub_queries.append(sub_rewritten)
                        doc_groups.append(sub_docs)

                    # `rewritten` keeps its original meaning (single string
                    # returned to the frontend / stored for continuation
                    # turns). For a single sub-query this join produces
                    # that exact same string, unchanged. For multiple
                    # sub-queries it's the individual rewritten queries
                    # joined for transparency in the UI/logs.
                    rewritten = " | ".join(rewritten_sub_queries)

                    # `reranked_docs` keeps its original meaning (primary
                    # doc group — used below for hallucination checking).
                    # Any additional groups (multi-question only) are kept
                    # separate and passed into build_prompt so it can
                    # render numbered context blocks without changing
                    # anything about the single-question case.
                    reranked_docs = doc_groups[0]
                    extra_doc_groups = doc_groups[1:] if len(doc_groups) > 1 else None

                    if extra_doc_groups:
                        merged_size = len(reranked_docs) + sum(len(g) for g in extra_doc_groups)
                        logger.info(f"Merged Context Size: {merged_size} documents")

                prompt, sources = build_prompt(
                    question=request.question,
                    docs=reranked_docs,
                    rewritten_query=rewritten,
                    history=history_str,
                    language=user_language,
                    intent=intent,
                    last_answer=prior_state.get("last_answer"),
                    slots=slots,
                    extra_doc_groups=extra_doc_groups,
                )
                total_docs_for_log = len(reranked_docs) + sum(len(g) for g in (extra_doc_groups or []))
                logger.info(f"PROMPT BUILT | Docs={total_docs_for_log} | Intent={intent}")

        except Exception as e:
            logger.exception(f"ERROR DURING RETRIEVAL: {str(e)}")
            raise

        retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000)

        # 4. Stream tokens
        full_answer = ""
        t_first_token_ms = None
        try:
            for token in stream_answer(prompt):
                if t_first_token_ms is None:
                    t_first_token_ms = round((time.perf_counter() - t_start) * 1000)
                full_answer += token
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as e:
            logger.exception(f"ERROR DURING STREAMING: {str(e)}")
            raise

        # 5. Hallucination check — only meaningful when there were docs to
        # ground the answer in. Greeting/closing have no docs and no claims
        # to verify, so skip it for those.
        checked_answer = full_answer
        if intent not in Intent.NO_RETRIEVAL_NEEDED:
            checked_answer = add_confidence_note(full_answer, reranked_docs, user_language)
            if checked_answer != full_answer:
                suffix = checked_answer[len(full_answer):]
                yield f"data: {json.dumps({'token': suffix})}\n\n"

        # 6. Answer cache promotion — NEW_QUERY only (see rationale above).
        if cacheable and answer_query_counts[question_key] >= CACHE_PROMOTION_THRESHOLD:
            answer_cache[question_key] = {
                "answer": checked_answer,
                "sources": sources,
            }
            logger.info(f"PROMOTED TO ANSWER CACHE: {question_key}")

        # 7. Update server-side conversation state.
        # Greeting/closing turns don't overwrite last_docs/last_answer —
        # there's nothing substantive to continue from a "hi" or "bye", so
        # a later continuation should still refer back to the last real
        # Q&A turn rather than an empty greeting exchange. Slots, however,
        # ARE always carried forward/updated in both branches (a fact can
        # be mentioned in a message that's still classified as small talk).
        if intent in Intent.NO_RETRIEVAL_NEEDED:
            conversation_state[conv_id] = {
                **prior_state,
                "last_service": service,
                "slots": slots,
            }
        else:
            conversation_state[conv_id] = {
            **prior_state,
           "last_service": service,
            "slots": slots,
             "troubleshooting": ts_state.to_dict(),
            }

        # 8. Final metadata frame
        yield f"data: {json.dumps({'sources': sources, 'rewritten_query': rewritten, 'service': service, 'intent': intent, 'done': True})}\n\n"
        logger.info("LLM GENERATION COMPLETED")
        _log_turn(
            intent=intent,
            cache_hit=False,
            refused=False,
            scope_reason=scope_reason,
            rewritten_query=rewritten,
            retrieved_questions=[d.metadata.get("question") for d in reranked_docs],
            retrieval_ms=retrieval_ms,
            first_token_ms=t_first_token_ms,
            answer_chars=len(checked_answer),
            grounding_note_added=checked_answer != full_answer,
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health():
    logger.info("HEALTH ENDPOINT HIT")
    return {"status": "ok", "llm_provider": settings.llm_provider}


@app.get("/metrics")
def metrics():
    answer_rate = (answer_cache_hits / total_requests * 100) if total_requests else 0
    retrieval_rate = (retrieval_cache_hits / total_requests * 100) if total_requests else 0

    return {
        "total_requests": total_requests,
        "answer_cache_hits": answer_cache_hits,
        "retrieval_cache_hits": retrieval_cache_hits,
        "answer_cache_hit_rate": round(answer_rate, 2),
        "retrieval_cache_hit_rate": round(retrieval_rate, 2),
        "scope_refusals": scope_refusals,
        "active_conversations": len(conversation_state),
    }


@app.post("/feedback")
def feedback(body: FeedbackRequest):
    """Thumbs up/down from the UI, appended to logs/feedback.jsonl."""
    rating = body.rating.lower()
    if rating not in ("up", "down"):
        return {"ok": False, "error": "rating must be 'up' or 'down'"}
    telemetry.log_feedback(
        {
            "conversation_id": body.conversation_id,
            "rating": rating,
            "question": body.question,
            "answer": body.answer,
            "comment": body.comment,
        }
    )
    return {"ok": True}


if settings.debug_endpoints:

    @app.get("/cache")
    def cache_debug():
        return {
            "answer_cache_size": len(answer_cache),
            "retrieval_cache_size": len(retrieval_cache),
            "answer_query_counts": answer_query_counts,
            "retrieval_query_counts": retrieval_query_counts,
            "answer_keys": list(answer_cache.keys()),
        }

    @app.get("/routes")
    def routes():
        return [str(route) for route in app.routes]
