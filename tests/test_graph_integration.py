import importlib
import uuid
from types import SimpleNamespace

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

ag = importlib.import_module("agent.graph")


class FakeMsg:
    def __init__(self, content):
        self.content = content


def _patch_graph_deps(monkeypatch):
    monkeypatch.setattr(
        ag,
        "topic_llm",
        SimpleNamespace(invoke=lambda p: ag.TopicCheck(allowed=True, reason="ok")),
    )

    class FakeMainLLM:
        def with_structured_output(self, schema, **kwargs):
            return SimpleNamespace(
                invoke=lambda p: ag.Plan(subtasks=["Subtask One", "Subtask Two"])
            )

        def batch(self, prompts, config=None):
            return [
                FakeMsg("## Executive Summary\nSummary fact [1]."),
                FakeMsg("## Subtask One\nFirst fact [1]."),
                FakeMsg("## Subtask Two\nSecond fact [2]."),
            ]

        def invoke(self, prompt):
            return FakeMsg("# Revised Report\n\n## Executive Summary\nRevised summary [1].")

    monkeypatch.setattr(ag, "llm", FakeMainLLM())
    monkeypatch.setattr(
        ag,
        "search_web",
        lambda q: [
            {
                "url": f"https://example.com/{q.lower().replace(' ', '-')}",
                "title": q,
                "content": f"Source content for {q}.",
            }
        ],
    )
    monkeypatch.setattr(
        ag,
        "analyst_llm",
        SimpleNamespace(
            batch=lambda prompts, config=None, return_exceptions=False: [
                ag.Analysis(
                    insights=[
                        ag.InsightItem(
                            claim="First claim",
                            source_url="https://example.com/subtask-one",
                        )
                    ]
                ),
                ag.Analysis(
                    insights=[
                        ag.InsightItem(
                            claim="Second claim",
                            source_url="https://example.com/subtask-two",
                        )
                    ]
                ),
            ]
        ),
    )
    monkeypatch.setattr(
        ag,
        "checker_llm",
        SimpleNamespace(
            batch=lambda prompts, config=None, return_exceptions=False: [
                ag.FactCheck(issues=[]) for _ in prompts
            ]
        ),
    )


def test_graph_interrupt_and_approve(monkeypatch):
    _patch_graph_deps(monkeypatch)
    g = ag.build_graph(MemorySaver())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 10}

    out = g.invoke({"topic": "AI agents in software engineering"}, cfg)
    assert "__interrupt__" in out
    payload = out["__interrupt__"][0].value
    assert "## Executive Summary" in payload["draft"]

    final = g.invoke(Command(resume={"action": "approve"}), cfg)
    assert final["approved"] is True
    assert "__interrupt__" not in final


def test_graph_reject_with_feedback_loops_to_gate(monkeypatch):
    _patch_graph_deps(monkeypatch)
    g = ag.build_graph(MemorySaver())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 10}

    out = g.invoke({"topic": "AI agents in software engineering"}, cfg)
    assert "__interrupt__" in out

    second = g.invoke(Command(resume={"action": "reject", "feedback": "Make it concise"}), cfg)
    assert "__interrupt__" in second
    assert "Revised summary [1]." in second["__interrupt__"][0].value["draft"]
    assert second["revisions"] == 2
