"""Configuration, tournament constants, and model ensemble profiles (Dec 2026)."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Verified live Dec 24, 2026 via MetaculusClient (forecasting-tools==0.3.8)
# NOTE: MetaculusClient.CURRENT_AI_COMPETITION_ID still points to Fall 2026 (33121) in 0.3.8,
# so we pin Spring 2027 explicitly here.
FE_SPRING_2027_ID: int = 33232  # slug: "spring-futureeval-2027" (opens Mon Jan 25, 2027)
MINIBENCH_ID: str = "minibench"  # bi-weekly ~$1k tournament (active continuously)
BOT_TESTING_AREA_ID: str = "bot-testing-area"  # ID 32977 safe smoke-test tournament

TOURNAMENT_MAP: dict[str, list[int | str]] = {
    "minibench": [MINIBENCH_ID],
    "spring_2027": [FE_SPRING_2027_ID],
    "both": [MINIBENCH_ID, FE_SPRING_2027_ID],
    "test_questions": [BOT_TESTING_AREA_ID],
}


@dataclass(frozen=True)
class ModelProfile:
    """Heterogeneous model stack routed through OpenRouter (LiteLLM format)."""

    name: str
    forecasters: tuple[str, ...]
    researcher: str
    parser: str
    summarizer: str
    binary_extremize_alpha: float
    description: str


# Live Dec 2026 OpenRouter model strings verified in Metaculus/forecasting-tools run_bots.py.
# All routes support OPENROUTER_API_KEY (including Metaculus donated OpenRouter credits for
# OpenAI / Anthropic / Google models).
PROFILES: dict[str, ModelProfile] = {
    "free": ModelProfile(
        name="free",
        forecasters=(
            "openrouter/nvidia/nemotron-3.5-super-vl:free",
            "openrouter/particle-ai/particle-1:free",
            "openrouter/recursive/flint-v1.1:free",
        ),
        researcher="free_rss",
        parser="openrouter/nvidia/nemotron-3.5-lightning:free",
        summarizer="openrouter/nvidia/nemotron-3.5-lightning:free",
        binary_extremize_alpha=0.90,
        description="$0 FREE 3-family ensemble (Nemotron 3.5 Super + Particle-1 + Flint 1.1) + keyless Google News RSS (~12-16 Qs/day on OpenRouter free tier).",
    ),
    "budget": ModelProfile(
        name="budget",
        forecasters=(
            "openrouter/google/gemini-3.8-flash",
            "openrouter/anthropic/claude-haiku-5.5",
            "openrouter/deepseek/deepseek-v4-flash-0731",
        ),
        researcher="openrouter/perplexity/sonar-pro",
        parser="openrouter/anthropic/claude-haiku-5.5",
        summarizer="openrouter/anthropic/claude-haiku-5.5",
        binary_extremize_alpha=0.92,
        description="Ultra-low-cost 3-family ensemble (~$0.01-0.03/Q) for testing & early MiniBench.",
    ),
    "balanced": ModelProfile(
        name="balanced",
        forecasters=(
            "openrouter/anthropic/claude-opus-5.5",
            "openrouter/google/gemini-4-neon",
            "openrouter/openai/gpt-6-sol",
        ),
        researcher="openrouter/perplexity/sonar-pro",
        parser="openrouter/anthropic/claude-haiku-5.5",
        summarizer="openrouter/anthropic/claude-haiku-5.5",
        binary_extremize_alpha=0.95,
        description="3-family frontier ensemble (Anthropic + Google + OpenAI); strong Top-5% MiniBench contender.",
    ),
    "frontier": ModelProfile(
        name="frontier",
        forecasters=(
            "openrouter/anthropic/claude-opus-5.5",
            "openrouter/google/gemini-4-neon",
            "openrouter/openai/gpt-6-sol",
            "openrouter/x-ai/grok-4.7",
        ),
        researcher="openrouter/openai/gpt-5.2:online",
        parser="openrouter/anthropic/claude-haiku-5.5",
        summarizer="openrouter/anthropic/claude-haiku-5.5",
        binary_extremize_alpha=1.0,
        description="4-family flagship ensemble for $50k Spring 2027 FutureEval.",
    ),
}


def get_profile(name: str | None = None) -> ModelProfile:
    key = (name or os.getenv("BOT_PROFILE", "balanced")).strip().lower()
    if key not in PROFILES:
        valid = ", ".join(PROFILES.keys())
        raise ValueError(f"Unknown BOT_PROFILE={key!r}. Valid options: {valid}")
    return PROFILES[key]


def get_binary_alpha(profile: ModelProfile) -> float:
    raw = os.getenv("BINARY_EXTREMIZE_ALPHA")
    if not raw:
        return profile.binary_extremize_alpha
    val = float(raw)
    if not (0.5 <= val <= 1.5):
        raise ValueError(f"BINARY_EXTREMIZE_ALPHA must be in [0.5, 1.5], got {val}")
    return val


def get_max_concurrency() -> int:
    raw = os.getenv("MAX_CONCURRENT_QUESTIONS", "2")
    return max(1, min(6, int(raw)))
