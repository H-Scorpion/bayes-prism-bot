"""Mathematical calibration & ensemble aggregation optimized for Metaculus Spot Peer Score.

Spot Peer Score is a strictly proper log-based score where:
- Catastrophic overconfidence (e.g. predicting 0.999 when outcome is False) incurs severe penalty.
- Pooling diverse models in log-odds space (trimmed mean / geometric blend) beats simple averages.
- Strict Metaculus SDK validators require clean bounds, monotonic percentiles, and exact option keys.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

# Safe default probability floors/ceilings protecting log-loss Peer Score
BINARY_MIN_PROB: float = 0.01
BINARY_MAX_PROB: float = 0.99
MC_MIN_PROB: float = 0.005

# Standard quantile grid requested from LLMs (strictly in (0, 1))
DEFAULT_PERCENTILE_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95)


def _logit(p: float) -> float:
    p_clamped = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p_clamped / (1.0 - p_clamped))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def aggregate_binary_probabilities(
    probs: Sequence[float],
    *,
    alpha: float = 0.95,
    min_prob: float = BINARY_MIN_PROB,
    max_prob: float = BINARY_MAX_PROB,
    trim_outliers: bool = True,
) -> float:
    """Pool ensemble binary forecasts in log-odds space with optional outlier trimming & calibration.

    Args:
        probs: Individual model probabilities in [0, 1] (or [0, 100] auto-detected if > 1).
        alpha: Log-odds scaling factor.
               < 1.0 shrinks slightly toward 0.50 (protects against correlated LLM overconfidence).
               > 1.0 extremizes slightly (useful when ensemble models are genuinely independent).
        min_prob: Floor to prevent log-loss blowups.
        max_prob: Ceiling to prevent log-loss blowups.
        trim_outliers: When >= 4 forecasts exist, drop single highest & lowest log-odds before averaging.
    """
    if not probs:
        raise ValueError("Cannot aggregate an empty list of binary probabilities.")

    normalized: list[float] = []
    for raw in probs:
        p = float(raw)
        if not math.isfinite(p):
            continue
        if p > 1.0 and p <= 100.0:
            p = p / 100.0
        p = min(max(p, 0.001), 0.999)
        normalized.append(p)

    if not normalized:
        raise ValueError("No finite binary probabilities provided.")

    logits = sorted(_logit(p) for p in normalized)
    if trim_outliers and len(logits) >= 4:
        logits = logits[1:-1]

    mean_logit = sum(logits) / len(logits)
    calibrated_p = _sigmoid(alpha * mean_logit)
    return round(min(max(calibrated_p, min_prob), max_prob), 4)


def aggregate_multiple_choice(
    option_dicts: Sequence[dict[str, float]],
    expected_options: Sequence[str],
    *,
    geometric_weight: float = 0.5,
    min_prob: float = MC_MIN_PROB,
) -> dict[str, float]:
    """Blend multiple-choice forecasts using a tempered geometric + linear pool.

    Guarantees:
    - Exact key alignment with `expected_options`.
    - Every option >= `min_prob` (capped safely if many options exist).
    - Exact sum == 1.0 within float tolerance (passes `PredictedOptionList` strict validator).
    """
    if not expected_options:
        raise ValueError("expected_options must be non-empty.")
    if not option_dicts:
        uniform = 1.0 / len(expected_options)
        return {opt: uniform for opt in expected_options}

    n_opts = len(expected_options)
    safe_floor = min(min_prob, 0.5 / n_opts)
    w_geo = min(max(geometric_weight, 0.0), 1.0)

    # Clean each model's distribution first
    cleaned_runs: list[dict[str, float]] = []
    for run in option_dicts:
        # Case-insensitive fallback lookup while preserving exact official option_name
        lower_map = {k.strip().lower(): float(v) for k, v in run.items() if math.isfinite(float(v))}
        vals: list[float] = []
        for opt in expected_options:
            raw = run.get(opt, lower_map.get(opt.strip().lower(), 0.0))
            v = float(raw)
            if v < 0:
                v = 0.0
            vals.append(v)
        total = sum(vals)
        if total <= 0:
            vals = [1.0 / n_opts] * n_opts
        else:
            vals = [v / total for v in vals]
        # Floor each run gently before log/geometric pooling
        vals = [max(v, 1e-4) for v in vals]
        s = sum(vals)
        cleaned_runs.append({opt: v / s for opt, v in zip(expected_options, vals)})

    blended: list[float] = []
    for opt in expected_options:
        col = [r[opt] for r in cleaned_runs]
        lin_mean = sum(col) / len(col)
        geo_mean = math.exp(sum(math.log(max(x, 1e-6)) for x in col) / len(col))
        blended.append(w_geo * geo_mean + (1.0 - w_geo) * lin_mean)

    # Normalize & enforce safe_floor while preserving exact sum = 1.0
    total = sum(blended)
    probs = [x / total for x in blended]

    # Reserve floor mass across all options, distribute remaining mass proportionally
    rem_mass = 1.0 - safe_floor * n_opts
    probs = [safe_floor + rem_mass * p for p in probs]

    # Final exact normalization rounded cleanly to 6 decimals
    rounded = [round(p, 6) for p in probs]
    drift = round(1.0 - sum(rounded), 6)
    max_idx = max(range(n_opts), key=lambda i: rounded[i])
    rounded[max_idx] = round(rounded[max_idx] + drift, 6)

    return {opt: val for opt, val in zip(expected_options, rounded)}


def sanitize_percentiles(
    pairs: Iterable[tuple[float, float]],
    *,
    lower_bound: float,
    upper_bound: float,
    open_lower_bound: bool,
    open_upper_bound: bool,
    zero_point: float | None = None,
) -> list[tuple[float, float]]:
    """Repair raw LLM (percentile, value) pairs so `NumericDistribution.from_question` never fails.

    Handles:
    - Percentiles mistakenly given in [0, 100] instead of [0, 1]
    - Duplicate or unsorted percentile keys
    - Non-monotonic values (enforces strictly non-decreasing via isotonic-like forward pass + tiny jitter)
    - Closed bounds violations (clamps inside [lower_bound, upper_bound] with small interior margin)
    - Log-scale questions where `zero_point` requires every value > zero_point
    """
    span = max(abs(upper_bound - lower_bound), 1e-9)
    raw_list: list[tuple[float, float]] = []

    for pct_raw, val_raw in pairs:
        p = float(pct_raw)
        v = float(val_raw)
        if not (math.isfinite(p) and math.isfinite(v)):
            continue
        if p > 1.0 and p <= 100.0:
            p = p / 100.0
        if p <= 0.001 or p >= 0.999:
            p = min(max(p, 0.005), 0.995)
        raw_list.append((p, v))

    if len(raw_list) < 2:
        # Fallback wide prior across question bounds
        raw_list = [
            (0.10, lower_bound + 0.15 * span),
            (0.25, lower_bound + 0.30 * span),
            (0.50, lower_bound + 0.50 * span),
            (0.75, lower_bound + 0.70 * span),
            (0.90, lower_bound + 0.85 * span),
        ]

    # Sort by percentile and deduplicate close percentile keys
    raw_list.sort(key=lambda x: x[0])
    deduped: list[tuple[float, float]] = []
    for p, v in raw_list:
        if deduped and abs(p - deduped[-1][0]) < 1e-3:
            # Average duplicate percentile estimates
            prev_p, prev_v = deduped[-1]
            deduped[-1] = (prev_p, 0.5 * (prev_v + v))
        else:
            deduped.append((p, v))

    # Bound clamping & log-scale zero_point protection
    eps_bound = span * 1e-4
    min_allowed = lower_bound + eps_bound if not open_lower_bound else lower_bound - 1.5 * span
    max_allowed = upper_bound - eps_bound if not open_upper_bound else upper_bound + 1.5 * span
    if zero_point is not None:
        min_allowed = max(min_allowed, zero_point + max(abs(lower_bound - zero_point) * 1e-3, 1e-9))

    clamped = [(p, min(max(v, min_allowed), max_allowed)) for p, v in deduped]

    # Enforce strict monotonicity in values (prevent zero-width / inverted quantiles)
    # Using Pool Adjacent Violators (PAV) average for any inversions, then tiny spread
    pcts = [p for p, _ in clamped]
    vals = [v for _, v in clamped]
    vals = _pav_monotonic(vals)

    # Guarantee slight strictly increasing step if completely flat
    min_step = max(span * 1e-5, 1e-9)
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + min_step

    # Re-clamp upper end gently if nudged past closed upper bound
    if not open_upper_bound and vals[-1] > upper_bound - eps_bound:
        vals[-1] = upper_bound - eps_bound
        for i in range(len(vals) - 2, -1, -1):
            if vals[i] >= vals[i + 1]:
                vals[i] = max(min_allowed, vals[i + 1] - min_step)

    return list(zip(pcts, vals))


def _pav_monotonic(values: Sequence[float]) -> list[float]:
    """Pool Adjacent Violators algorithm for non-decreasing isotonic regression."""
    blocks: list[list[float]] = []  # each item: [sum, count]
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    out: list[float] = []
    for total, count in blocks:
        mean = total / count
        out.extend([mean] * int(count))
    return out


def aggregate_numeric_percentiles(
    runs: Sequence[Sequence[tuple[float, float]]],
    *,
    lower_bound: float,
    upper_bound: float,
    open_lower_bound: bool,
    open_upper_bound: bool,
    zero_point: float | None = None,
    grid: Sequence[float] = DEFAULT_PERCENTILE_GRID,
) -> list[tuple[float, float]]:
    """Interpolate each model's quantile forecast onto a common grid and take pointwise median."""
    if not runs:
        return sanitize_percentiles(
            [],
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            open_lower_bound=open_lower_bound,
            open_upper_bound=open_upper_bound,
            zero_point=zero_point,
        )

    interpolated_matrix: list[np.ndarray] = []
    grid_arr = np.asarray(grid, dtype=float)

    for run in runs:
        clean = sanitize_percentiles(
            run,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            open_lower_bound=open_lower_bound,
            open_upper_bound=open_upper_bound,
            zero_point=zero_point,
        )
        xp = np.asarray([p for p, _ in clean], dtype=float)
        fp = np.asarray([v for _, v in clean], dtype=float)
        if zero_point is not None:
            # Interpolate in log-shifted space for log-scaled questions
            shifted = np.maximum(fp - zero_point, 1e-12)
            interp_log = np.interp(grid_arr, xp, np.log(shifted))
            interp_vals = zero_point + np.exp(interp_log)
        else:
            interp_vals = np.interp(grid_arr, xp, fp)
        interpolated_matrix.append(interp_vals)

    median_vals = np.median(np.vstack(interpolated_matrix), axis=0)
    combined = [(float(p), float(v)) for p, v in zip(grid_arr, median_vals)]

    return sanitize_percentiles(
        combined,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        zero_point=zero_point,
    )
