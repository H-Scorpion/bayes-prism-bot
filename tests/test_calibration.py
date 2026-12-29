"""Unit tests for calibration math, numeric sanitization, prompts, and CLI."""

from __future__ import annotations

import math

import pytest

from src.calibration import (
    aggregate_binary_probabilities,
    aggregate_multiple_choice,
    aggregate_numeric_percentiles,
    sanitize_percentiles,
)
from src.config import FE_SPRING_2027_ID, MINIBENCH_ID, TOURNAMENT_MAP, get_profile
from src.prompts import build_binary_prompt, build_multiple_choice_prompt, build_numeric_prompt


def test_binary_log_odds_symmetry_and_clamping() -> None:
    # Symmetric probabilities around 0.5 pool to exactly 0.5
    assert aggregate_binary_probabilities([0.2, 0.8], alpha=1.0) == pytest.approx(0.5, abs=1e-4)
    # Overconfident inputs are clamped to [0.01, 0.99]
    assert aggregate_binary_probabilities([0.9999, 0.9995, 1.0], alpha=1.2) == 0.99
    assert aggregate_binary_probabilities([0.0, 0.0001, 0.001], alpha=1.2) == 0.01


def test_binary_shrinkage_vs_extremizing_and_trimming() -> None:
    # alpha < 1.0 shrinks toward 0.5; alpha > 1.0 extremizes away from 0.5
    p_shrink = aggregate_binary_probabilities([0.8, 0.8, 0.8], alpha=0.85)
    p_raw = aggregate_binary_probabilities([0.8, 0.8, 0.8], alpha=1.0)
    p_ext = aggregate_binary_probabilities([0.8, 0.8, 0.8], alpha=1.15)
    assert 0.5 < p_shrink < p_raw < p_ext < 0.99

    # Trimming with >= 4 models removes single extreme hallucinated outlier
    p_trimmed = aggregate_binary_probabilities([0.01, 0.70, 0.72, 0.74], alpha=1.0, trim_outliers=True)
    assert 0.70 <= p_trimmed <= 0.73

    # Auto-detects 0-100 percentage scale
    assert aggregate_binary_probabilities([65, 75], alpha=1.0) == pytest.approx(
        aggregate_binary_probabilities([0.65, 0.75], alpha=1.0), abs=1e-4
    )


def test_multiple_choice_blending_and_exact_sum() -> None:
    opts = ["Alpha", "Beta", "Gamma"]
    runs = [
        {"Alpha": 0.60, "Beta": 0.30, "Gamma": 0.10},
        {"alpha": 0.50, "beta": 0.45, "gamma": 0.05},  # tests case-insensitive recovery
        {"Alpha": 0.70, "Beta": 0.25, "Gamma": 0.00},  # tests zero flooring
    ]
    agg = aggregate_multiple_choice(runs, opts, geometric_weight=0.5)
    assert list(agg.keys()) == opts
    assert sum(agg.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(v >= 0.005 for v in agg.values())
    assert agg["Alpha"] > agg["Beta"] > agg["Gamma"]


def test_numeric_sanitization_monotonicity_closed_bounds_and_log_scale() -> None:
    # Out-of-order, percentage-scaled (0-100), non-monotonic, and out-of-bounds values
    messy = [(90, 500.0), (10, -20.0), (50, 80.0), (20, 95.0), (80, 60.0)]
    clean = sanitize_percentiles(
        messy,
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
    )
    pcts = [p for p, _ in clean]
    vals = [v for _, v in clean]
    assert all(0.0 < p < 1.0 for p in pcts)
    assert all(pcts[i] < pcts[i + 1] for i in range(len(pcts) - 1))
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    assert vals[0] > 0.0 and vals[-1] < 100.0

    # Log-scale protection: every value must remain strictly > zero_point
    log_clean = sanitize_percentiles(
        [(0.1, -5.0), (0.5, 10.0), (0.9, 100.0)],
        lower_bound=1.0,
        upper_bound=1000.0,
        open_lower_bound=True,
        open_upper_bound=True,
        zero_point=0.0,
    )
    assert all(v > 0.0 for _, v in log_clean)


def test_numeric_multi_model_aggregation() -> None:
    r1 = [(0.1, 10.0), (0.5, 20.0), (0.9, 30.0)]
    r2 = [(0.1, 12.0), (0.5, 22.0), (0.9, 34.0)]
    r3 = [(0.1, 11.0), (0.5, 21.0), (0.9, 32.0)]
    agg = aggregate_numeric_percentiles(
        [r1, r2, r3],
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
    )
    assert len(agg) == 9
    median_entry = dict(agg)[0.5]
    assert median_entry == pytest.approx(21.0, abs=1e-3)
    vals = [v for _, v in agg]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def test_config_and_prompts() -> None:
    assert FE_SPRING_2027_ID == 33232
    assert MINIBENCH_ID == "minibench"
    assert TOURNAMENT_MAP["spring_2027"] == [33232]

    prof = get_profile("balanced")
    assert len(prof.forecasters) >= 3

    bp = build_binary_prompt(
        question_text="Will X happen?",
        background_info="bg",
        resolution_criteria="rc",
        fine_print="",
        research="res",
    )
    assert "Probability: XX.X%" in bp

    mp = build_multiple_choice_prompt(
        question_text="Which?",
        options=["A", "B"],
        background_info="",
        resolution_criteria="",
        fine_print="",
        research="",
    )
    assert "- A" in mp and "- B" in mp

    np_prompt = build_numeric_prompt(
        question_text="How much?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        unit_of_measure="USD",
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=True,
        zero_point=None,
        research="",
    )
    assert "Percentile 50:" in np_prompt
    assert math.isfinite(0.5)


def test_forecasting_tools_sdk_validators_and_bot_init() -> None:
    from forecasting_tools import (
        MetaculusClient,
        NumericDistribution,
        Percentile,
        PredictedOption,
        PredictedOptionList,
        TemplateBot,
    )
    from src.bot import SuperforecasterEnsembleBot

    assert issubclass(SuperforecasterEnsembleBot, TemplateBot)
    assert MetaculusClient.FE_SPRING_2027_ID == 33232

    mc_dict = aggregate_multiple_choice(
        [{"Yes A": 0.65, "Yes B": 0.35}, {"yes a": 0.55, "yes b": 0.45}],
        ["Yes A", "Yes B"],
    )
    pol = PredictedOptionList(
        predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in mc_dict.items()]
    )
    assert sum(o.probability for o in pol.predicted_options) == pytest.approx(1.0, abs=1e-5)

    clean_p = sanitize_percentiles(
        [(5, 10), (50, 50), (95, 90)],
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
    )
    dist = NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=v) for p, v in clean_p],
        open_lower_bound=False,
        open_upper_bound=False,
        lower_bound=0.0,
        upper_bound=100.0,
        zero_point=None,
    )
    cdf = dist.get_cdf()
    assert len(cdf) == 201 and cdf[0].percentile == 0.0 and cdf[-1].percentile == 1.0

    bot = SuperforecasterEnsembleBot(
        profile=get_profile("balanced"),
        publish_reports_to_metaculus=False,
        metaculus_client=MetaculusClient(token="dummy-token-for-unit-test"),
    )
    assert len(bot._ensemble_llms) == 3

    free_bot = SuperforecasterEnsembleBot(
        profile=get_profile("free"),
        publish_reports_to_metaculus=False,
        metaculus_client=MetaculusClient(token="dummy-token-for-unit-test"),
    )
    assert len(free_bot._ensemble_llms) == 3
    assert free_bot.profile.researcher == "free_rss"
    parsed_mc = SuperforecasterEnsembleBot._extract_mc_regex(
        "Analysis...\nYes A: 62.5%\nYes B: 37.5%\n",
        ["Yes A", "Yes B"],
    )
    assert parsed_mc is not None and parsed_mc["Yes A"] == pytest.approx(0.625, abs=1e-4)

    from src.research import parse_google_news_rss

    sample_rss = """<rss><channel><item><title>Fed holds rates</title><pubDate>Tue, 30 Dec 2026</pubDate><source>Reuters</source></item></channel></rss>"""
    items = parse_google_news_rss(sample_rss)
    assert len(items) == 1 and "[S1] Fed holds rates" in items[0]


