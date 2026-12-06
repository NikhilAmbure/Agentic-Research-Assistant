import os
import threading
from decimal import Decimal

from langchain_core.callbacks import BaseCallbackHandler


class UsageCallback(BaseCallbackHandler):
    """Thread-safe callback handler that sums input and output tokens across LLM calls."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        in_tok = 0
        out_tok = 0
        generations = getattr(response, "generations", None) or []
        for gen_list in generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg is not None else None
                if isinstance(meta, dict):
                    in_tok += int(meta.get("input_tokens") or 0)
                    out_tok += int(meta.get("output_tokens") or 0)
        if in_tok == 0 and out_tok == 0:
            llm_output = getattr(response, "llm_output", None) or {}
            if isinstance(llm_output, dict):
                usage = llm_output.get("token_usage") or {}
                if isinstance(usage, dict):
                    in_tok += int(usage.get("prompt_tokens") or 0)
                    out_tok += int(usage.get("completion_tokens") or 0)
        if in_tok or out_tok:
            with self._lock:
                self.prompt_tokens += in_tok
                self.completion_tokens += out_tok


def compute_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_mtok: str | float | Decimal | None = None,
    output_usd_per_mtok: str | float | Decimal | None = None,
) -> Decimal:
    """Compute estimated USD cost from token counts and per-1M-token rates."""
    in_rate = Decimal(str(input_usd_per_mtok if input_usd_per_mtok is not None else os.getenv("OPENAI_INPUT_USD_PER_MTOK", "0.15")))
    out_rate = Decimal(str(output_usd_per_mtok if output_usd_per_mtok is not None else os.getenv("OPENAI_OUTPUT_USD_PER_MTOK", "0.60")))
    million = Decimal("1000000")
    cost = (Decimal(prompt_tokens) * in_rate + Decimal(completion_tokens) * out_rate) / million
    return cost.quantize(Decimal("0.000001"))
