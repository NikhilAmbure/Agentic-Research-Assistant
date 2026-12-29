import hashlib

from celery import shared_task
from django.conf import settings
from django.core.cache import cache
from django.db.models import F
from langgraph.types import Command

from agent.callbacks import UsageCallback, compute_cost_usd
from agent.service import get_graph, research_status, thread_config

from .models import ResearchRun


def topic_cache_key(topic: str) -> str:
    """Return the deterministic cache key for a normalized topic."""
    normalized = " ".join(topic.lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"topic_report:{digest}"


def _sync_run(thread_id: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
    """Mirror LangGraph checkpoint state and incremental LLM usage into ResearchRun."""
    info = research_status(str(thread_id))
    snap = get_graph().get_state(thread_config(thread_id))
    values = snap.values or {}
    subtasks_count = len(values.get("subtasks") or [])
    delta_cost = compute_cost_usd(prompt_tokens, completion_tokens)

    updates = {
        "prompt_tokens": F("prompt_tokens") + prompt_tokens,
        "completion_tokens": F("completion_tokens") + completion_tokens,
        "estimated_cost_usd": F("estimated_cost_usd") + delta_cost,
    }
    if subtasks_count:
        updates["tavily_searches"] = subtasks_count
    if info:
        updates["status"] = info["status"]
        updates["error"] = info.get("error", "") if info["status"] == "failed" else ""

    ResearchRun.objects.filter(thread_id=thread_id).update(**updates)

    if info and info.get("status") == "approved":
        run = ResearchRun.objects.filter(thread_id=thread_id).first()
        if run is not None:
            cache.set(
                topic_cache_key(run.topic),
                {
                    "report": info.get("report"),
                    "warnings": info.get("warnings", []),
                },
                getattr(settings, "REPORT_CACHE_TTL", 86400),
            )


def _record_failure(thread_id: str, exc: Exception, cb: UsageCallback) -> None:
    """Mark the run failed, keeping the tokens it spent before failing."""
    err_name = type(exc).__name__
    cache.set(f"research_error:{thread_id}", err_name, 3600)
    ResearchRun.objects.filter(thread_id=thread_id).update(
        status="failed",
        error=err_name,
        prompt_tokens=F("prompt_tokens") + cb.prompt_tokens,
        completion_tokens=F("completion_tokens") + cb.completion_tokens,
        estimated_cost_usd=F("estimated_cost_usd")
        + compute_cost_usd(cb.prompt_tokens, cb.completion_tokens),
    )


@shared_task
def run_research(thread_id: str, topic: str):
    cache.delete(f"research_error:{thread_id}")
    cb = UsageCallback()
    try:
        get_graph().invoke({"topic": topic}, thread_config(thread_id, callbacks=[cb]))
    except Exception as exc:
        _record_failure(thread_id, exc, cb)
        raise
    else:
        _sync_run(thread_id, cb.prompt_tokens, cb.completion_tokens)


@shared_task
def resume_research(thread_id: str, action: str, feedback: str = ""):
    cache.delete(f"research_error:{thread_id}")
    cb = UsageCallback()
    try:
        resume = {"action": action, "feedback": feedback}
        get_graph().invoke(Command(resume=resume), thread_config(thread_id, callbacks=[cb]))
    except Exception as exc:
        _record_failure(thread_id, exc, cb)
        raise
    else:
        _sync_run(thread_id, cb.prompt_tokens, cb.completion_tokens)
    finally:
        cache.delete(f"review_lock:{thread_id}")


@shared_task
def retry_research(thread_id: str):
    cache.delete(f"research_error:{thread_id}")
    cb = UsageCallback()
    try:
        snap = get_graph().get_state(thread_config(thread_id))
        values = snap.values or {}
        if not values and not snap.next:
            run = ResearchRun.objects.get(thread_id=thread_id)
            get_graph().invoke({"topic": run.topic}, thread_config(thread_id, callbacks=[cb]))
        else:
            get_graph().invoke(None, thread_config(thread_id, callbacks=[cb]))
    except Exception as exc:
        _record_failure(thread_id, exc, cb)
        raise
    else:
        _sync_run(thread_id, cb.prompt_tokens, cb.completion_tokens)
    finally:
        cache.delete(f"retry_lock:{thread_id}")
