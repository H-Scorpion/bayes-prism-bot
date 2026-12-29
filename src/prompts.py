"""Tetlock Superforecasting structured prompts for Binary, Multiple Choice, and Numeric/Discrete questions."""

from __future__ import annotations

from datetime import datetime, timezone


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def build_binary_prompt(
    *,
    question_text: str,
    background_info: str,
    resolution_criteria: str,
    fine_print: str,
    research: str,
) -> str:
    return f"""You are a calibrated superforecaster competing in the Metaculus FutureEval Tournament (scored by Spot Peer Log Score).
Today's UTC date is {_today_utc()}.

### Question
{question_text}

### Background
{background_info or "N/A"}

### Resolution Criteria
{resolution_criteria or "N/A"}

### Fine Print
{fine_print or "N/A"}

### Up-to-Date Research Brief
{research or "No external research retrieved."}

### Superforecasting Protocol (Follow Strictly)
1. **Resolution Trap Check:** Verify exact resolution source, deadline timezone, edge cases, and whether the event could already be resolved or effectively locked in.
2. **Outside View (Base Rate):** Establish the historical reference class frequency BEFORE incorporating recent headlines.
3. **Inside View (Bayesian Update):** Weigh concrete, dated evidence from the research brief. Ignore hype; prioritize primary data, official schedules, and reference market odds if available.
4. **Steelman the Opposite Side:** Explicitly write the strongest 2-sentence argument for why your initial lean could be wrong.
5. **Log-Score Calibration Guard:** Remember that predicting 99% and being wrong destroys your seasonal score. Reserve <3% or >97% strictly for near-mathematical certainties.

End your response with an exact final line in this format:
Probability: XX.X%
"""


def build_multiple_choice_prompt(
    *,
    question_text: str,
    options: list[str],
    background_info: str,
    resolution_criteria: str,
    fine_print: str,
    research: str,
) -> str:
    options_block = "\n".join(f"- {opt}" for opt in options)
    return f"""You are a calibrated superforecaster competing in the Metaculus FutureEval Tournament (scored by Spot Peer Log Score).
Today's UTC date is {_today_utc()}.

### Question
{question_text}

### Official Options (MUST match spelling & capitalization verbatim)
{options_block}

### Background
{background_info or "N/A"}

### Resolution Criteria
{resolution_criteria or "N/A"}

### Fine Print
{fine_print or "N/A"}

### Up-to-Date Research Brief
{research or "No external research retrieved."}

### Superforecasting Protocol
1. Check resolution criteria and tie-breaking / "Other" option rules carefully.
2. Assign an Outside View base rate across all {len(options)} mutually exclusive options.
3. Update using dated evidence from the research brief and steelman the top runner-up option.
4. Never assign 0.0% to any live option (use at least 0.5%–1% for unlikely tail outcomes).
5. Ensure probabilities across ALL {len(options)} options sum to exactly 100.0%.

End your response with a clean list using the EXACT option names:
Option_Name: XX.X%
"""


def build_numeric_prompt(
    *,
    question_text: str,
    background_info: str,
    resolution_criteria: str,
    fine_print: str,
    unit_of_measure: str,
    lower_bound: float,
    upper_bound: float,
    open_lower_bound: bool,
    open_upper_bound: bool,
    zero_point: float | None,
    research: str,
) -> str:
    lower_note = (
        f"Lower bound is {lower_bound} (OPEN — outcomes below {lower_bound} are possible)."
        if open_lower_bound
        else f"Lower bound is {lower_bound} (CLOSED — outcomes CANNOT be below {lower_bound})."
    )
    upper_note = (
        f"Upper bound is {upper_bound} (OPEN — outcomes above {upper_bound} are possible)."
        if open_upper_bound
        else f"Upper bound is {upper_bound} (CLOSED — outcomes CANNOT exceed {upper_bound})."
    )
    scale_note = (
        f"Question uses LOG scaling with zero_point={zero_point}; all percentiles MUST be strictly > {zero_point}."
        if zero_point is not None
        else "Question uses linear scaling."
    )

    return f"""You are a calibrated superforecaster competing in the Metaculus FutureEval Tournament (scored by Spot Peer Log Score).
Today's UTC date is {_today_utc()}.

### Question
{question_text}

### Units & Scale Constraints
- Unit of measure: {unit_of_measure or "See resolution criteria (double-check scaling: %, thousands, millions, etc.!)"}
- {lower_note}
- {upper_note}
- {scale_note}

### Background
{background_info or "N/A"}

### Resolution Criteria
{resolution_criteria or "N/A"}

### Fine Print
{fine_print or "N/A"}

### Up-to-Date Research Brief
{research or "No external research retrieved."}

### Superforecasting Protocol
1. **Unit Verification:** Confirm the exact numeric unit (e.g., 4.2 vs 0.042 for percentages; millions vs billions).
2. **Anchor & Historical Volatility:** Identify the latest official reading and typical historical drift/variance over the remaining time horizon.
3. **Widen Your Tails:** LLMs systematically make 10th–90th percentile intervals too narrow, causing severe log-score penalties. Explicitly consider tail scenarios (macro shocks, revisions, sudden stalls) when setting P05, P10, P90, and P95.
4. Values MUST be strictly increasing from Percentile 5 to Percentile 95.

End your response with EXACTLY these 9 lines (plain numbers only, no commas or units after the colon):
Percentile 5: <number>
Percentile 10: <number>
Percentile 20: <number>
Percentile 40: <number>
Percentile 50: <number>
Percentile 60: <number>
Percentile 80: <number>
Percentile 90: <number>
Percentile 95: <number>
"""
