"""CLI entrypoint for Metaculus FutureEval Superforecaster Bot (MiniBench & Spring 2027)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

from src.config import TOURNAMENT_MAP, get_profile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("metaculus_bot")


def check_environment(require_metaculus_token: bool = True) -> list[str]:
    """Validate required API keys before making network calls."""
    issues: list[str] = []
    if require_metaculus_token and not os.getenv("METACULUS_TOKEN"):
        issues.append("Missing METACULUS_TOKEN (create your primary bot at metaculus.com/accounts/settings/bots/).")
    if not any(
        os.getenv(k)
        for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")
    ):
        issues.append("Missing LLM key: set OPENROUTER_API_KEY (recommended for multi-model ensemble).")
    return issues


async def run_cli(args: argparse.Namespace) -> int:
    load_dotenv()
    profile = get_profile(args.profile)

    if args.check_env:
        issues = check_environment(require_metaculus_token=not args.dry_run)
        print(f"Profile: {profile.name} — {profile.description}")
        print(f"Forecasters ({len(profile.forecasters)}): {', '.join(profile.forecasters)}")
        print(f"Researcher: {profile.researcher} | Parser: {profile.parser}")
        print(f"AskNews configured: {bool(os.getenv('ASKNEWS_API_KEY') or os.getenv('ASKNEWS_CLIENT_ID'))}")
        print(f"Target tournaments for --mode {args.mode}: {TOURNAMENT_MAP[args.mode]}")
        if issues:
            print("\nEnvironment warnings:")
            for item in issues:
                print(f"  - {item}")
            return 1
        print("\nEnvironment OK! Ready to run.")
        return 0

    issues = check_environment(require_metaculus_token=not args.dry_run)
    if issues:
        for item in issues:
            logger.error(item)
        return 1

    # Lazy import forecasting_tools only when executing live runs (avoids nest_asyncio issues on --check-env)
    from forecasting_tools import BinaryQuestion, MetaculusClient

    from src.bot import SuperforecasterEnsembleBot

    if args.local_smoke:
        sample_q = BinaryQuestion(
            question_text="Will the Federal Reserve cut the federal funds target rate by at least 25 bps before April 1, 2027?",
            page_url="https://www.metaculus.com/questions/local-smoke-test/",
            id_of_post=0,
            id_of_question=0,
            background_info="Local offline-Metaculus smoke test verifying live OpenRouter search + multi-model ensemble + calibration.",
            resolution_criteria="Resolves Yes if the FOMC lowers the federal funds target range by >=25 bps on or before March 31, 2027.",
            fine_print="",
        )
        bot = SuperforecasterEnsembleBot(
            profile=profile,
            publish_reports_to_metaculus=False,
            folder_to_save_reports_to=None,
            log_jsonl_path=None,
            metaculus_client=MetaculusClient(token=os.getenv("METACULUS_TOKEN") or "dummy"),
        )
        logger.info("Running --local-smoke (OpenRouter research + %d-model ensemble, no Metaculus network call)...", len(profile.forecasters))
        research = await bot.run_research(sample_q)
        pred = await bot._run_forecast_on_binary(sample_q, research)
        print(f"\n=== LOCAL SMOKE RESULT ===\nFinal calibrated probability: {pred.prediction_value * 100:.1f}%\n")
        print(pred.reasoning[:1200])
        return 0

    publish = (not args.dry_run) and (args.mode != "test_questions")
    client = MetaculusClient()
    bot = SuperforecasterEnsembleBot(
        profile=profile,
        publish_reports_to_metaculus=publish,
        skip_previously_forecasted_questions=not args.re_forecast,
        metaculus_client=client,
    )

    tournaments = TOURNAMENT_MAP[args.mode]
    logger.info(
        "Starting bot | mode=%s | profile=%s | publish=%s | tournaments=%s",
        args.mode,
        profile.name,
        publish,
        tournaments,
    )

    all_reports = []
    for tid in tournaments:
        if args.max_questions > 0:
            questions = client.get_all_open_questions_from_tournament(tid)
            if not args.re_forecast:
                questions = [q for q in questions if not q.already_forecasted]
            questions = questions[: args.max_questions]
            logger.info("Tournament %s -> running on %d question(s) (capped).", tid, len(questions))
            if not questions:
                continue
            reports = await bot.forecast_questions(questions, return_exceptions=True)
        else:
            reports = await bot.forecast_on_tournament(tid, return_exceptions=True)
        all_reports.extend(reports)

    if all_reports:
        SuperforecasterEnsembleBot.log_report_summary(all_reports, raise_errors=False)
    else:
        logger.info("No new open unforecasted questions found across %s.", tournaments)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Metaculus FutureEval Superforecaster Ensemble Bot")
    p.add_argument(
        "--mode",
        choices=list(TOURNAMENT_MAP.keys()),
        default="minibench",
        help="Target tournament: minibench ($1k bi-weekly), spring_2027 ($50k, ID 33232), both, or test_questions.",
    )
    p.add_argument(
        "--profile",
        choices=["free", "budget", "balanced", "frontier"],
        default=None,
        help="Override BOT_PROFILE env var.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full research + forecasting locally WITHOUT publishing to Metaculus.",
    )
    p.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Limit number of questions per tournament (0 = all open unforecasted questions).",
    )
    p.add_argument(
        "--re-forecast",
        action="store_true",
        help="Also re-forecast already-forecasted questions (leave OFF for FutureEval/MiniBench rules!).",
    )
    p.add_argument(
        "--check-env",
        action="store_true",
        help="Validate configuration & API keys without making LLM or Metaculus API calls.",
    )
    p.add_argument(
        "--local-smoke",
        action="store_true",
        help="Test live OpenRouter research + ensemble on a sample question without querying Metaculus API.",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
