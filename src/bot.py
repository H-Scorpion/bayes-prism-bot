"""Calibrated Multi-Model Superforecaster Bot subclassing `forecasting_tools.TemplateBot`."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionTypes,
    ReasonedPrediction,
    TemplateBot,
    structure_output,
)

from src.calibration import (
    aggregate_binary_probabilities,
    aggregate_multiple_choice,
    aggregate_numeric_percentiles,
    sanitize_percentiles,
)
from src.config import ModelProfile, get_binary_alpha, get_max_concurrency
from src.prompts import (
    build_binary_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
)
from src.research import gather_research

logger = logging.getLogger(__name__)

_BINARY_REGEX = re.compile(r"Probability\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.IGNORECASE)
_PERCENTILE_REGEX = re.compile(
    r"Percentile\s+([0-9]+(?:\.[0-9]+)?)\s*:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
    re.IGNORECASE,
)


def _make_llm(model_name: str, *, temperature: float | None = 0.3) -> GeneralLlm:
    """Instantiate GeneralLlm cleanly while respecting Dec 2026 provider quirks.

    GPT-6 and Claude 5.6 / Fable 5.2 reject explicit temperature parameters on direct endpoints;
    OpenRouter accepts omitted temperature cleanly as well.
    """
    lower = model_name.lower()
    if any(tag in lower for tag in ("gpt-6", "claude-opus-5-6", "claude-sonnet-5-6", "fable-5-2")):
        temperature = None
    return GeneralLlm(model=model_name, temperature=temperature, allowed_tries=3, timeout=120)


class SuperforecasterEnsembleBot(TemplateBot):
    """Heterogeneous multi-family LLM ensemble with log-odds calibration & JSONL audit logs.

    Subclasses `TemplateBot` (`SpringTemplateBot2027`) so DateQuestion and ConditionalQuestion
    support works automatically out of the box, while replacing Binary, Multiple Choice, Numeric,
    Research, and Aggregation with our calibrated Superforecaster pipeline.
    """

    def __init__(
        self,
        *,
        profile: ModelProfile,
        publish_reports_to_metaculus: bool = False,
        skip_previously_forecasted_questions: bool = True,
        folder_to_save_reports_to: str | None = "reports",
        log_jsonl_path: str | None = "logs/forecasts.jsonl",
        metaculus_client: MetaculusClient | None = None,
    ) -> None:
        self.profile = profile
        self.binary_alpha = get_binary_alpha(profile)
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path else None
        self._ensemble_llms: list[tuple[str, GeneralLlm]] = [
            (name, _make_llm(name, temperature=0.3)) for name in profile.forecasters
        ]
        self._parser_llm = _make_llm(profile.parser, temperature=0.0)
        self._question_sem = asyncio.Semaphore(get_max_concurrency())

        researcher_llm = (
            self._parser_llm
            if profile.researcher == "free_rss"
            else _make_llm(profile.researcher, temperature=0.1)
        )
        llms: dict[str, str | GeneralLlm | None] = {
            "default": self._ensemble_llms[0][1],
            "summarizer": _make_llm(profile.summarizer, temperature=0.2),
            "researcher": researcher_llm,
            "parser": self._parser_llm,
        }

        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=1,  # Ensemble runs inside each _run_forecast_on_* call
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=publish_reports_to_metaculus,
            folder_to_save_reports_to=folder_to_save_reports_to,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            llms=llms,
            enable_summarize_research=False,
            metaculus_client=metaculus_client or MetaculusClient(),
        )

    def _record_audit(self, record: dict[str, Any]) -> None:
        if not self.log_jsonl_path:
            return
        self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ts_utc": datetime.now(timezone.utc).isoformat(), "profile": self.profile.name, **record}
        with self.log_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._question_sem:
            return await gather_research(question, researcher_model=self.profile.researcher)

    async def _invoke_ensemble(self, prompt: str) -> list[tuple[str, str]]:
        """Query all configured forecaster families in parallel; tolerate single-model outages."""
        async def _call(name: str, llm: GeneralLlm) -> tuple[str, str] | None:
            try:
                text = await llm.invoke(prompt)
                return (name, text)
            except Exception as exc:
                logger.warning("Forecaster %s failed: %s", name, exc)
                return None

        results = await asyncio.gather(*[_call(n, llm) for n, llm in self._ensemble_llms])
        good = [r for r in results if r is not None]
        if not good:
            raise RuntimeError("All ensemble forecaster models failed for prompt.")
        return good

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        async with self._question_sem:
            prompt = build_binary_prompt(
                question_text=question.question_text,
                background_info=question.background_info or "",
                resolution_criteria=question.resolution_criteria or "",
                fine_print=question.fine_print or "",
                research=research,
            )
            outputs = await self._invoke_ensemble(prompt)

            individual_probs: list[float] = []
            reasoning_parts: list[str] = []

            for model_name, raw_text in outputs:
                p = await self._extract_binary_probability(raw_text)
                if p is not None:
                    individual_probs.append(p)
                    reasoning_parts.append(f"### Model `{model_name}` -> **{p * 100:.1f}%**\n{raw_text.strip()}")
                else:
                    logger.warning("Failed to parse binary prob from %s", model_name)

            if not individual_probs:
                raise ValueError(f"Could not extract any valid binary probability for {question.page_url}")

            final_p = aggregate_binary_probabilities(
                individual_probs,
                alpha=self.binary_alpha,
            )

            summary = (
                f"# Binary Ensemble Forecast: {final_p * 100:.1f}%\n"
                f"- Profile: `{self.profile.name}` | Log-odds alpha: `{self.binary_alpha}`\n"
                f"- Individual models: {', '.join(f'{p*100:.1f}%' for p in individual_probs)}\n\n"
                + "\n\n---\n\n".join(reasoning_parts)
            )
            self._record_audit(
                {
                    "question_type": "binary",
                    "url": question.page_url,
                    "question_id": question.id_of_question,
                    "individual": individual_probs,
                    "final": final_p,
                }
            )
            return ReasonedPrediction(prediction_value=final_p, reasoning=summary)

    async def _extract_binary_probability(self, text: str) -> float | None:
        matches = _BINARY_REGEX.findall(text)
        if matches:
            val = float(matches[-1])
            if 0.0 <= val <= 100.0:
                return val / 100.0
        # Fallback to structured parser LLM
        try:
            parsed = await structure_output(
                text_to_structure=text,
                output_type=float,
                model=self._parser_llm,
                additional_instructions=(
                    "Extract the final forecast probability as a decimal between 0.0 and 1.0 "
                    "(e.g., 37.5% -> 0.375)."
                ),
            )
            val = float(parsed)
            return val / 100.0 if val > 1.0 else val
        except Exception:
            return None

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        async with self._question_sem:
            prompt = build_multiple_choice_prompt(
                question_text=question.question_text,
                options=question.options,
                background_info=question.background_info or "",
                resolution_criteria=question.resolution_criteria or "",
                fine_print=question.fine_print or "",
                research=research,
            )
            outputs = await self._invoke_ensemble(prompt)

            parsed_dicts: list[dict[str, float]] = []
            reasoning_parts: list[str] = []

            for model_name, raw_text in outputs:
                d = self._extract_mc_regex(raw_text, question.options)
                if d is None:
                    try:
                        parsed: PredictedOptionList = await structure_output(
                            text_to_structure=raw_text,
                            output_type=PredictedOptionList,
                            model=self._parser_llm,
                            additional_instructions=(
                                f"Use ONLY these exact option names verbatim: {question.options}. "
                                "Probabilities must be decimals in [0, 1] summing to 1.0."
                            ),
                        )
                        d = parsed.to_dict()
                    except Exception as exc:
                        logger.warning("Failed to parse MC options from %s: %s", model_name, exc)
                if d:
                    parsed_dicts.append(d)
                    reasoning_parts.append(f"### Model `{model_name}` -> `{d}`\n{raw_text.strip()}")

            if not parsed_dicts:
                raise ValueError(f"Could not extract any valid MC forecast for {question.page_url}")

            final_map = aggregate_multiple_choice(
                parsed_dicts,
                question.options,
                geometric_weight=0.5,
            )
            final_obj = PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=opt, probability=prob)
                    for opt, prob in final_map.items()
                ]
            )

            summary = (
                f"# Multiple-Choice Ensemble Forecast\n"
                f"- Profile: `{self.profile.name}` | Aggregated: `{final_map}`\n\n"
                + "\n\n---\n\n".join(reasoning_parts)
            )
            self._record_audit(
                {
                    "question_type": "multiple_choice",
                    "url": question.page_url,
                    "question_id": question.id_of_question,
                    "individual": parsed_dicts,
                    "final": final_map,
                }
            )
            return ReasonedPrediction(prediction_value=final_obj, reasoning=summary)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        async with self._question_sem:
            prompt = build_numeric_prompt(
                question_text=question.question_text,
                background_info=question.background_info or "",
                resolution_criteria=question.resolution_criteria or "",
                fine_print=question.fine_print or "",
                unit_of_measure=question.unit_of_measure or "",
                lower_bound=question.lower_bound,
                upper_bound=question.upper_bound,
                open_lower_bound=question.open_lower_bound,
                open_upper_bound=question.open_upper_bound,
                zero_point=question.zero_point,
                research=research,
            )
            outputs = await self._invoke_ensemble(prompt)

            run_percentiles: list[list[tuple[float, float]]] = []
            reasoning_parts: list[str] = []

            for model_name, raw_text in outputs:
                pairs = await self._extract_percentiles(raw_text)
                if len(pairs) >= 2:
                    clean = sanitize_percentiles(
                        pairs,
                        lower_bound=question.lower_bound,
                        upper_bound=question.upper_bound,
                        open_lower_bound=question.open_lower_bound,
                        open_upper_bound=question.open_upper_bound,
                        zero_point=question.zero_point,
                    )
                    run_percentiles.append(clean)
                    reasoning_parts.append(f"### Model `{model_name}`\n{raw_text.strip()}")

            if not run_percentiles:
                raise ValueError(f"Could not extract any valid numeric percentiles for {question.page_url}")

            agg_pairs = aggregate_numeric_percentiles(
                run_percentiles,
                lower_bound=question.lower_bound,
                upper_bound=question.upper_bound,
                open_lower_bound=question.open_lower_bound,
                open_upper_bound=question.open_upper_bound,
                zero_point=question.zero_point,
            )
            pct_objs = [Percentile(percentile=p, value=v) for p, v in agg_pairs]
            dist = NumericDistribution.from_question(pct_objs, question)

            summary = (
                f"# Numeric Ensemble Forecast\n"
                f"- Profile: `{self.profile.name}` | Percentiles: `{[(round(p, 2), round(v, 4)) for p, v in agg_pairs]}`\n\n"
                + "\n\n---\n\n".join(reasoning_parts)
            )
            self._record_audit(
                {
                    "question_type": "numeric",
                    "url": question.page_url,
                    "question_id": question.id_of_question,
                    "final_percentiles": agg_pairs,
                }
            )
            return ReasonedPrediction(prediction_value=dist, reasoning=summary)

    @staticmethod
    def _extract_mc_regex(text: str, options: list[str]) -> dict[str, float] | None:
        """Zero-LLM-call regex extractor for `Option_Name: XX.X%` lines (saves free-tier quota)."""
        found: dict[str, float] = {}
        for opt in options:
            pat = re.compile(
                rf"(?:^|[\n\-*•]\s*){re.escape(opt)}\s*[:\-]\s*([0-9]+(?:\.[0-9]+)?)\s*%",
                re.IGNORECASE | re.MULTILINE,
            )
            matches = pat.findall(text)
            if matches:
                found[opt] = float(matches[-1]) / 100.0
        if len(found) == len(options) and 0.85 <= sum(found.values()) <= 1.15:
            total = sum(found.values())
            return {k: v / total for k, v in found.items()}
        return None

    async def _extract_percentiles(self, text: str) -> list[tuple[float, float]]:
        matches = _PERCENTILE_REGEX.findall(text)
        if len(matches) >= 3:
            return [(float(p), float(v)) for p, v in matches]
        try:
            parsed: list[Percentile] = await structure_output(
                text_to_structure=text,
                output_type=list[Percentile],
                model=self._parser_llm,
                additional_instructions=(
                    "Extract declared percentiles where `percentile` is in (0, 1) (e.g. 50th -> 0.50) "
                    "and `value` is a numeric float."
                ),
            )
            return [(item.percentile, item.value) for item in parsed]
        except Exception:
            return []

    async def _aggregate_predictions(
        self, predictions: list[PredictionTypes], question: MetaculusQuestion
    ) -> PredictionTypes:
        """Override default aggregation if multiple research reports are enabled."""
        if isinstance(question, BinaryQuestion):
            float_preds = [float(p) for p in predictions if isinstance(p, (int, float))]
            if float_preds:
                return aggregate_binary_probabilities(
                    float_preds,
                    alpha=self.binary_alpha,
                )
        return await super()._aggregate_predictions(predictions, question)
