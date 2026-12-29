import uuid
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.management import call_command
from django.test import override_settings
from rest_framework.authtoken.models import Token
from rest_framework.test import APIClient

import chat.tasks as tasks
import chat.views as views
from chat.models import ResearchRun

pytestmark = pytest.mark.django_db


def test_start_success_and_short_topic(monkeypatch):
    mock_delay = MagicMock()
    monkeypatch.setattr(views.run_research, "delay", mock_delay)

    client = APIClient()
    resp = client.post("/api/research/", {"topic": "Quantum computing"}, format="json")
    assert resp.status_code == 202
    assert resp.data["status"] == "queued"
    assert ResearchRun.objects.filter(thread_id=resp.data["thread_id"]).exists()
    mock_delay.assert_called_once()

    bad = client.post("/api/research/", {"topic": "AI"}, format="json")
    assert bad.status_code == 400


def test_topic_cache_hit_and_refresh_bypass(monkeypatch):
    mock_delay = MagicMock()
    monkeypatch.setattr(views.run_research, "delay", mock_delay)

    cache.set(
        tasks.topic_cache_key("AI   Agents"),
        {"report": "# Cached Report", "warnings": []},
        3600,
    )

    client = APIClient()
    hit = client.post("/api/research/", {"topic": "ai agents"}, format="json")
    assert hit.status_code == 200
    assert hit.data["from_cache"] is True
    assert hit.data["report"] == "# Cached Report"
    mock_delay.assert_not_called()

    bypass = client.post(
        "/api/research/", {"topic": "ai agents", "refresh": True}, format="json"
    )
    assert bypass.status_code == 202
    mock_delay.assert_called_once()


def test_review_validations_and_lock(monkeypatch):
    mock_delay = MagicMock()
    monkeypatch.setattr(views.resume_research, "delay", mock_delay)
    tid = str(uuid.uuid4())
    client = APIClient()

    # Unknown thread
    monkeypatch.setattr(views, "research_status", lambda t: None)
    assert client.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json").status_code == 404

    # Reject without feedback
    assert client.post(f"/api/research/{tid}/review/", {"action": "reject"}, format="json").status_code == 400

    # Not awaiting review
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "running", "step": ["writer"]})
    assert client.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json").status_code == 409

    # Awaiting review, lock acquired then held
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "awaiting_review", "draft": "D"})
    ok = client.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json")
    assert ok.status_code == 202
    assert mock_delay.call_count == 1

    # Second call while lock is held -> 409
    locked = client.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json")
    assert locked.status_code == 409


def test_throttles_anon_and_user(monkeypatch):
    monkeypatch.setattr(views.run_research, "delay", MagicMock())
    monkeypatch.setattr(views.ResearchStartAnonThrottle, "rate", "2/hour", raising=False)
    monkeypatch.setattr(views.ResearchStartUserThrottle, "rate", "2/hour", raising=False)

    anon = APIClient()
    assert anon.post("/api/research/", {"topic": "Topic one 123"}, format="json").status_code == 202
    assert anon.post("/api/research/", {"topic": "Topic two 123"}, format="json").status_code == 202
    assert anon.post("/api/research/", {"topic": "Topic three 123"}, format="json").status_code == 429

    User = get_user_model()
    user = User.objects.create_user(username="throttled_user")
    token = Token.objects.create(user=user)
    authed = APIClient()
    authed.credentials(HTTP_AUTHORIZATION=f"Token {token.key}")
    assert authed.post("/api/research/", {"topic": "User topic 1"}, format="json").status_code == 202
    assert authed.post("/api/research/", {"topic": "User topic 2"}, format="json").status_code == 202
    assert authed.post("/api/research/", {"topic": "User topic 3"}, format="json").status_code == 429


def test_require_auth_ownership_and_list_endpoint(monkeypatch):
    monkeypatch.setattr(views.run_research, "delay", MagicMock())
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "queued"})

    # With REQUIRE_AUTH=False, list endpoint returns 404
    anon = APIClient()
    assert anon.get("/api/research/").status_code == 404

    User = get_user_model()
    u1 = User.objects.create_user(username="alice")
    u2 = User.objects.create_user(username="bob")
    t1 = Token.objects.create(user=u1)
    t2 = Token.objects.create(user=u2)

    with override_settings(REQUIRE_AUTH=True):
        # Unauthenticated rejected
        assert anon.post("/api/research/", {"topic": "AI research"}, format="json").status_code == 401
        assert anon.get("/api/research/").status_code == 401

        c1 = APIClient()
        c1.credentials(HTTP_AUTHORIZATION=f"Token {t1.key}")
        c2 = APIClient()
        c2.credentials(HTTP_AUTHORIZATION=f"Token {t2.key}")

        r1 = c1.post("/api/research/", {"topic": "Alice topic"}, format="json")
        assert r1.status_code == 202
        tid = r1.data["thread_id"]

        # Owner can list and read
        lst = c1.get("/api/research/")
        assert lst.status_code == 200
        assert len(lst.data) == 1
        assert lst.data[0]["thread_id"] == tid
        assert c1.get(f"/api/research/{tid}/").status_code == 200

        # Another user gets 404
        assert c2.get(f"/api/research/{tid}/").status_code == 404
        assert c2.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json").status_code == 404
        assert c2.post(f"/api/research/{tid}/retry/", format="json").status_code == 404
        assert c2.get("/api/research/").data == []


def test_retry_endpoint_and_task(monkeypatch):
    mock_delay = MagicMock()
    monkeypatch.setattr(views.retry_research, "delay", mock_delay)

    tid = uuid.uuid4()
    run = ResearchRun.objects.create(thread_id=tid, topic="Retryable topic", status="running")
    client = APIClient()

    # Non-failed run -> 409
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "running", "step": ["writer"]})
    assert client.post(f"/api/research/{tid}/retry/").status_code == 409

    # Failed run -> 202
    run.status = "failed"
    run.error = "TimeoutError"
    run.save()
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "failed", "error": "TimeoutError"})
    ok = client.post(f"/api/research/{tid}/retry/")
    assert ok.status_code == 202
    mock_delay.assert_called_once_with(str(tid))

    # Test retry_research task: no checkpoint -> restarts with stored topic
    invoked = []
    fake_graph = SimpleNamespace(
        get_state=lambda cfg: SimpleNamespace(values={}, next=()),
        invoke=lambda inp, cfg: invoked.append(inp),
    )
    monkeypatch.setattr(tasks, "get_graph", lambda: fake_graph)
    monkeypatch.setattr(tasks, "_sync_run", lambda *a, **kw: None)
    tasks.retry_research(str(tid))
    assert invoked == [{"topic": "Retryable topic"}]

    # Checkpoint exists -> invokes with None
    invoked.clear()
    fake_graph.get_state = lambda cfg: SimpleNamespace(values={"topic": "Retryable topic"}, next=("writer",))
    tasks.retry_research(str(tid))
    assert invoked == [None]


def test_issue_token_command():
    out = StringIO()
    call_command("issue_token", "cli_user", stdout=out)
    key = out.getvalue().strip()
    assert len(key) >= 20
    token = Token.objects.get(key=key)
    assert token.user.username == "cli_user"


def test_demo_page_renders():
    client = APIClient()
    resp = client.get("/demo/")
    assert resp.status_code == 200
    assert b"Agentic Research Assistant" in resp.content


def test_failed_run_stays_failed_and_retryable_after_error_cache_expires(monkeypatch):
    mock_delay = MagicMock()
    monkeypatch.setattr(views.retry_research, "delay", mock_delay)
    # What the checkpoint looks like once the cached error is gone.
    monkeypatch.setattr(views, "research_status", lambda t: {"status": "running", "step": ["writer"]})

    tid = uuid.uuid4()
    ResearchRun.objects.create(
        thread_id=tid, topic="Some topic", status="failed", error="TimeoutError"
    )
    client = APIClient()

    detail = client.get(f"/api/research/{tid}/")
    assert detail.data["status"] == "failed"
    assert detail.data["error"] == "TimeoutError"
    review = client.post(f"/api/research/{tid}/review/", {"action": "approve"}, format="json")
    assert review.status_code == 409

    assert client.post(f"/api/research/{tid}/retry/").status_code == 202
    mock_delay.assert_called_once_with(str(tid))
    # Once retried, the live checkpoint status is reported again.
    assert client.get(f"/api/research/{tid}/").data["status"] == "running"


def test_cached_run_keeps_report_after_cache_expires(monkeypatch):
    monkeypatch.setattr(views.run_research, "delay", MagicMock())
    cache.set(
        tasks.topic_cache_key("ai agents"), {"report": "# Cached", "warnings": ["w1"]}, 3600
    )
    client = APIClient()
    tid = client.post("/api/research/", {"topic": "ai agents"}, format="json").data["thread_id"]

    cache.clear()
    detail = client.get(f"/api/research/{tid}/")
    assert detail.data["report"] == "# Cached"
    assert detail.data["warnings"] == ["w1"]


@pytest.mark.parametrize(
    "run_task",
    [
        lambda tid: tasks.run_research(tid, "Some topic"),
        lambda tid: tasks.resume_research(tid, "approve"),
        lambda tid: tasks.retry_research(tid),
    ],
)
def test_failed_tasks_record_usage(monkeypatch, run_task):
    tid = uuid.uuid4()
    ResearchRun.objects.create(thread_id=tid, topic="Some topic", prompt_tokens=100)

    def fail_after_spending(_input, cfg):
        cfg["callbacks"][0].prompt_tokens = 5000
        cfg["callbacks"][0].completion_tokens = 1000
        raise RuntimeError("boom")

    fake_graph = SimpleNamespace(
        get_state=lambda cfg: SimpleNamespace(values={}, next=()), invoke=fail_after_spending
    )
    monkeypatch.setattr(tasks, "get_graph", lambda: fake_graph)
    with pytest.raises(RuntimeError):
        run_task(str(tid))

    run = ResearchRun.objects.get(thread_id=tid)
    assert (run.status, run.error) == ("failed", "RuntimeError")
    assert (run.prompt_tokens, run.completion_tokens) == (5100, 1000)
    assert run.estimated_cost_usd == tasks.compute_cost_usd(5000, 1000)


def test_demo_page_sanitizes_rendered_markdown():
    html = APIClient().get("/demo/").content.decode()
    assert "purify.min.js" in html
    # marked output may only reach the page through the sanitizer.
    assert html.count("marked.parse(") == html.count("DOMPurify.sanitize(marked.parse(") == 1
