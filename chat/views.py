import uuid

from django.conf import settings
from django.core.cache import cache
from django.shortcuts import render
from rest_framework.permissions import BasePermission
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle, UserRateThrottle
from rest_framework.views import APIView

from agent.service import research_status

from .models import ResearchRun
from .serializers import ReviewSerializer, StartSerializer
from .tasks import resume_research, retry_research, run_research, topic_cache_key


def _run_status(thread_id: str, run: ResearchRun | None) -> dict | None:
    """Status of a run, trusting a failure recorded in the database.

    The cached error expires, and the checkpoint of a run that failed partway
    is indistinguishable from one still running.
    """
    if run is not None and run.status == "failed":
        return {"status": "failed", "error": run.error}
    return research_status(thread_id)


class OptionalAuthPermission(BasePermission):
    """Require authentication only when settings.REQUIRE_AUTH is True."""

    def has_permission(self, request, view):
        if not settings.REQUIRE_AUTH:
            return True
        return bool(request.user and request.user.is_authenticated)


class ResearchStartAnonThrottle(AnonRateThrottle):
    scope = "research_start"


class ResearchStartUserThrottle(UserRateThrottle):
    scope = "research_start_user"

    def get_cache_key(self, request, view):
        if not request.user or not request.user.is_authenticated:
            return None
        return super().get_cache_key(request, view)


class ResearchStartView(APIView):
    permission_classes = [OptionalAuthPermission]

    def get_throttles(self):
        if self.request.method == "POST":
            return [ResearchStartAnonThrottle(), ResearchStartUserThrottle()]
        return []

    def get(self, request):
        if not settings.REQUIRE_AUTH:
            return Response({"detail": "Not found"}, status=404)
        runs = ResearchRun.objects.filter(owner=request.user).order_by("-created_at")
        data = [
            {
                "thread_id": str(r.thread_id),
                "topic": r.topic,
                "status": r.status,
                "created_at": r.created_at.isoformat(),
                "from_cache": r.from_cache,
                "usage": r.usage_dict(),
            }
            for r in runs
        ]
        return Response(data)

    def post(self, request):
        s = StartSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        topic = s.validated_data["topic"]
        refresh = s.validated_data.get("refresh", False)
        owner = request.user if settings.REQUIRE_AUTH else None
        thread_id = str(uuid.uuid4())

        cached = None if refresh else cache.get(topic_cache_key(topic))
        if cached is not None:
            ResearchRun.objects.create(
                thread_id=thread_id,
                owner=owner,
                topic=topic,
                status="approved",
                from_cache=True,
                report=cached.get("report") or "",
                warnings=cached.get("warnings", []),
            )
            return Response(
                {
                    "thread_id": thread_id,
                    "status": "approved",
                    "from_cache": True,
                    "report": cached.get("report"),
                    "warnings": cached.get("warnings", []),
                },
                status=200,
            )

        ResearchRun.objects.create(
            thread_id=thread_id,
            owner=owner,
            topic=topic,
            status="queued",
        )
        cache.set(f"research:{thread_id}", 1, 3600)
        run_research.delay(thread_id, topic)
        return Response({"thread_id": thread_id, "status": "queued"}, status=202)


class ResearchDetailView(APIView):
    permission_classes = [OptionalAuthPermission]

    def get(self, request, thread_id):
        qs = ResearchRun.objects.filter(thread_id=thread_id)
        if settings.REQUIRE_AUTH:
            run = qs.filter(owner=request.user).first()
            if run is None:
                return Response({"detail": "Unknown thread_id"}, status=404)
        else:
            run = qs.first()

        if run and run.from_cache:
            return Response(
                {
                    "thread_id": str(thread_id),
                    "status": "approved",
                    "from_cache": True,
                    "report": run.report,
                    "warnings": run.warnings,
                    "usage": run.usage_dict(),
                }
            )

        info = _run_status(str(thread_id), run)
        if info is None:
            return Response({"detail": "Unknown thread_id"}, status=404)

        if run is not None:
            info["usage"] = run.usage_dict()
        return Response({"thread_id": str(thread_id), **info})


class ResearchReviewView(APIView):
    permission_classes = [OptionalAuthPermission]

    def post(self, request, thread_id):
        qs = ResearchRun.objects.filter(thread_id=thread_id)
        if settings.REQUIRE_AUTH:
            qs = qs.filter(owner=request.user)
        run = qs.first()
        if settings.REQUIRE_AUTH and run is None:
            return Response({"detail": "Unknown thread_id"}, status=404)

        s = ReviewSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        info = _run_status(str(thread_id), run)
        if info is None:
            return Response({"detail": "Unknown thread_id"}, status=404)
        if info["status"] != "awaiting_review":
            return Response({"detail": "Not awaiting review", "status": info["status"]}, status=409)
        if not cache.add(f"review_lock:{thread_id}", 1, 300):
            return Response({"detail": "Review already in progress"}, status=409)
        resume_research.delay(
            str(thread_id), s.validated_data["action"], s.validated_data.get("feedback", "")
        )
        return Response({"thread_id": str(thread_id), "status": "running"}, status=202)


class ResearchRetryView(APIView):
    permission_classes = [OptionalAuthPermission]

    def post(self, request, thread_id):
        qs = ResearchRun.objects.filter(thread_id=thread_id)
        if settings.REQUIRE_AUTH:
            qs = qs.filter(owner=request.user)
        run = qs.first()
        if run is None:
            return Response({"detail": "Unknown thread_id"}, status=404)

        info = _run_status(str(thread_id), run)
        effective_status = info["status"] if info else run.status
        if effective_status != "failed":
            return Response(
                {"detail": "Run is not failed", "status": effective_status}, status=409
            )

        if not cache.add(f"retry_lock:{thread_id}", 1, 300):
            return Response({"detail": "Retry already in progress"}, status=409)

        cache.delete(f"research_error:{thread_id}")
        run.error = ""
        run.status = "running"
        run.save(update_fields=["error", "status", "updated_at"])
        retry_research.delay(str(thread_id))
        return Response({"thread_id": str(thread_id), "status": "running"}, status=202)


def demo_view(request):
    return render(request, "chat/demo.html")
