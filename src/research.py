"""Resilient multi-source research engine (AskNews + Google News RSS + OpenRouter Search + Exa)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import requests
from forecasting_tools import AskNewsSearcher, ExaSearcher, GeneralLlm, MetaculusQuestion

logger = logging.getLogger(__name__)


def _clean_search_query(question_text: str) -> str:
    """Turn a verbose forecasting question into a sharp news query."""
    q = re.sub(r"[^\w\s\-$.%]", " ", question_text)
    stop = {
        "will", "the", "be", "of", "in", "on", "at", "to", "for", "by", "before",
        "after", "during", "between", "and", "or", "a", "an", "is", "are", "this",
        "that", "what", "which", "how", "many", "much", "least", "more", "than",
    }
    words = [w for w in q.split() if w.lower() not in stop and len(w) > 1]
    return " ".join(words[:10]) or question_text[:80]


def parse_google_news_rss(xml_text: str, *, max_items: int = 8) -> list[str]:
    """Parse Google News RSS XML into compact dated citations [S1], [S2]..."""
    root = ET.fromstring(xml_text)
    lines: list[str] = []
    for idx, item in enumerate(root.findall(".//item")[:max_items], start=1):
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None else ""
        if title:
            meta = " | ".join(x for x in (pub_date, source) if x)
            lines.append(f"[S{idx}] {title}" + (f" ({meta})" if meta else ""))
    return lines


def _fetch_google_news_rss_sync(question_text: str, max_items: int = 8) -> str:
    query = _clean_search_query(question_text)
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
    resp.raise_for_status()
    items = parse_google_news_rss(resp.text, max_items=max_items)
    if not items:
        return ""
    return f"Query: `{query}`\n" + "\n".join(items)


async def gather_research(
    question: MetaculusQuestion,
    *,
    researcher_model: str,
) -> str:
    """Gather up-to-date, cited research using the best available configured search backends.

    Priority stack:
    1. AskNews (free 4-mo Pro via metaculus@asknews.app on Jan 1-14, 2027) -> breaking news + historical context
    2. ExaSearcher (if EXA_API_KEY set) -> deep primary-source web pages
    3. Free Keyless Google News RSS (always used in `free` profile / `free_rss`, or as fallback)
    4. Paid Web-Search LLM via OpenRouter (`perplexity/sonar-pro` / `gpt-5.2:online`) when not in `free_rss` mode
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
            exa_text = await exa.invoke(question.question_text)
            if exa_text and str(exa_text).strip():
                sections.append(f"## Exa Primary Web Sources\n{str(exa_text).strip()}")
        except Exception as exc:
            logger.warning("Exa lookup failed for %s: %s", question.page_url, exc)

    # 3. Free Keyless Google News RSS (zero API key, zero OpenRouter credit usage!)
    if researcher_model == "free_rss" or not sections:
        try:
            rss_brief = await asyncio.to_thread(_fetch_google_news_rss_sync, question.question_text, 8)
            if rss_brief:
                sections.append(f"## Live Google News Headlines (as of {today} UTC)\n{rss_brief}")
        except Exception as exc:
            logger.warning("Google News RSS lookup failed for %s: %s", question.page_url, exc)

    # 4. Online Web-Search LLM Synthesis (skipped in `free_rss` mode so $0 free tier never hits 402!)
    if researcher_model != "free_rss" and (os.getenv("OPENROUTER_API_KEY") or os.getenv("PERPLEXITY_API_KEY")):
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
