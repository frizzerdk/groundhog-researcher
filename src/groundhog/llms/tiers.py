"""Named LLM tiers. A component asks for a tier; whoever builds the run maps
tiers to LLMs. A tier with no LLM of its own falls back to `default`.
"""

from __future__ import annotations

from groundhog.base.agent import LLM, LLMResult

TIERS = ("max", "high", "default", "budget", "cheap")


class Tiers(LLM):
    name = "tiers"

    def __init__(self, default: LLM, **tiers: LLM):
        unknown = set(tiers) - set(TIERS)
        if unknown:
            raise ValueError(f"unknown tiers {sorted(unknown)}; tiers are {TIERS}")
        self.tiers = {"default": default, **tiers}

    def get(self, tier: str = "default") -> LLM:
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}; tiers are {TIERS}")
        return self.tiers.get(tier) or self.tiers["default"]

    def complete(self, prompt: str, system: str = "") -> LLMResult:
        return self.tiers["default"].complete(prompt, system)
