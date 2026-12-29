"""Resilient multi-source research engine (AskNews + OpenRouter Search + Exa fallback)."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from forecasting_tools import AskNewsSearcher, ExaSearcher, GeneralLlm, MetaculusQuestion

logger = logging.getLogger(__name__)


async def gather_research(
    question: MetaculusQuestion,
    *,
    researcher_model: str,
) -> str:
    """Gather up-to-date, cited research using the best available configured search backends.

    Priority stack (combines multiple complementary signals when keys are present):
    1. AskNews (free 4-mo Pro via metaculus@asknews.app on Jan 1-14, 2027) -> breaking news + historical context
    2. ExaSearcher (if EXA_API_KEY set) -> deep technical/primary-source web pages
    3. Web-search LLM via OpenRouter (`perplexity/sonar-pro` or `openai/gpt-5.2:online`) -> synthesized live brief
    """
    sections: list[str] = []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 1. AskNews (supports both 2026+ ASKNEWS_API_KEY and legacy ASKNEWS_CLIENT_ID + ASKNEWS_SECRET)
    has_asknews = bool(
        os.getenv("ASKNEWS_API_KEY")
        or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
    )
    if has_asknews:
        try:
            searcher = AskNewsSearcher()
            news_text = await searcher.get_formatted_news_async(question.question_text)
            if news_text and news_text.strip():
                sections.append(f"## AskNews Recent & Historical News\n{news_text.strip()}")
        except Exception as exc:
            logger.warning("AskNews lookup failed for %s: %s", question.page_url, exc)

    # 2. Exa Search (optional)
    if os.getenv("EXA_API_KEY"):
        try:
            exa = ExaSearcher(num_results=6)
            exa_text = await exa.get_formatted_search_results(question.question_text)
            if exa_text and exa_text.strip():
                sections.append(f"## Exa Primary Web Sources\n{exa_text.strip()}")
        except Exception as exc:
            logger.warning("Exa lookup failed for %s: %s", question.page_url, exc)

    # 3. Online Web-Search LLM Synthesis (OpenRouter Perplexity Sonar / GPT-5.2:online / direct Perplexity)
    if os.getenv("OPENROUTER_API_KEY") or os.getenv("PERPLEXITY_API_KEY"):
        try:
            model_name = (
                "perplexity/sonar-pro"
                if (os.getenv("PERPLEXITY_API_KEY") and not os.getenv("OPENROUTER_API_KEY"))
                else researcher_model
            )
            llm = GeneralLlm(model=model_name, temperature=0.1, allowed_tries=2, timeout=90)
            query_prompt = f"""You are a concise, factual forecasting research assistant. Today is {today} (UTC).
Do NOT predict the final answer; provide verified facts only.

Question: {question.question_text}
Resolution criteria summary: {(question.resolution_criteria or "")[:1200]}

Return a structured brief (max 500 words) with dated citations [S1], [S2]... covering:
1. Latest verified status / numbers as of {today}
2. Historical base rate or prior precedent for this exact type of event
3. Upcoming scheduled milestones, rulings, releases, or deadlines before resolution
4. Existing public consensus / prediction-market / analyst estimates (if any)
5. Key arguments both FOR and AGAINST the outcome
"""
            web_brief = await llm.invoke(query_prompt)
            if web_brief and web_brief.strip():
                sections.append(f"## Live Web Research Brief ({model_name})\n{web_brief.strip()}")
        except Exception as exc:
            logger.warning("Online LLM research failed for %s: %s", question.page_url, exc)

    if not sections:
        return (
            "No external search provider succeeded (configure ASKNEWS_API_KEY, "
            "OPENROUTER_API_KEY, EXA_API_KEY, or PERPLEXITY_API_KEY). Rely strictly on "
            "question background, resolution criteria, and historical base rates."
        )

    return "\n\n---\n\n".join(sections)
