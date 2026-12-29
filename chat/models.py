from decimal import Decimal

from django.conf import settings
from django.db import models


class ResearchRun(models.Model):
    thread_id = models.UUIDField(unique=True)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="research_runs",
    )
    topic = models.CharField(max_length=300)
    status = models.CharField(max_length=32, default="queued")
    error = models.CharField(max_length=128, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    prompt_tokens = models.PositiveIntegerField(default=0)
    completion_tokens = models.PositiveIntegerField(default=0)
    estimated_cost_usd = models.DecimalField(
        max_digits=12, decimal_places=6, default=Decimal("0.000000")
    )
    tavily_searches = models.PositiveIntegerField(default=0)
    from_cache = models.BooleanField(default=False)
    # Snapshot for cache hits, which have no checkpoint of their own to read from.
    report = models.TextField(blank=True, default="")
    warnings = models.JSONField(blank=True, default=list)

    class Meta:
        ordering = ["-created_at"]

    def usage_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "estimated_cost_usd": str(self.estimated_cost_usd),
            "tavily_searches": self.tavily_searches,
        }

    def __str__(self) -> str:
        return f"{self.thread_id} ({self.status})"
