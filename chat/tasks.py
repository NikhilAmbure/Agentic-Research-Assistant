from celery import shared_task
from django.core.cache import cache
from langgraph.types import Command

from agent.service import get_graph, thread_config


@shared_task
def run_research(thread_id: str, topic: str):
    cache.delete(f"research_error:{thread_id}")
    try:
        get_graph().invoke({"topic": topic}, thread_config(thread_id))
    except Exception as exc:
        cache.set(f"research_error:{thread_id}", type(exc).__name__, 3600)
        raise


@shared_task
def resume_research(thread_id: str, action: str, feedback: str = ""):
    cache.delete(f"research_error:{thread_id}")
    try:
        resume = {"action": action, "feedback": feedback}
        get_graph().invoke(Command(resume=resume), thread_config(thread_id))
    except Exception as exc:
        cache.set(f"research_error:{thread_id}", type(exc).__name__, 3600)
        raise
    finally:
        cache.delete(f"review_lock:{thread_id}")