"""
Reject inference adjustments for score-rejected (repesca) applications.

When the risk model is trained only on booked applications, predictions for
score-rejected bins suffer from selection bias.  This module provides per-bin
acceptance-rate corrections that uplift the predicted risk for rejected
populations.

Supported methods:
- ``"none"``      – no adjustment (default, preserves current behavior)
- ``"parceling"`` – per-bin risk multiplier based on acceptance rate
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from src.core.console import warn_once
from src.core.constants import RejectReason, StatusName

#: Lower clamp on the effective acceptance rate, shared by the runtime parceling
#: uplift AND the RI-optimizer's calibration target (#58). Both must clamp at the
#: SAME floor: the optimizer scores candidate uplifts against ``booked_risk /
#: acc**gamma`` and the runtime applies ``(1/acc)**factor`` — if the optimizer
#: floored at 0.05 while the runtime floored at 0.01, bins with effective
#: acceptance in (0.01, 0.05) — the deepest-reject bins RI exists for — were
#: calibrated against a rate up to 5x the one actually applied. 0.01 matches the
#: anchor's own floor (``max(..., 0.01)`` below), so the effective rate never
#: sits below it by construction except for well-observed sub-1%-acceptance bins.
MIN_EFFECTIVE_ACCEPTANCE_RATE = 0.01

_INCLUDE_ALL_REJECTIONS_DEPRECATION_WARNED = False


def _warn_include_all_rejections_deprecated() -> None:
    """Warn once that include_all_rejections is deprecated and ignored."""
    global _INCLUDE_ALL_REJECTIONS_DEPRECATION_WARNED
    if not _INCLUDE_ALL_REJECTIONS_DEPRECATION_WARNED:
        logger.warning(
            "reject_include_all_rejections / include_all_rejections is deprecated and ignored: "
            "reject inference always uses score-only acceptance rates because the swap-in "
            "(repesca) population consists solely of score-rejected accounts. Including "
            "08-other rejections in the denominator biased inferred risk upward."
        )
        _INCLUDE_ALL_REJECTIONS_DEPRECATION_WARNED = True


def compute_acceptance_rates(
    data_demand: pd.DataFrame,
    variables: list[str],
    *,
    bayesian_smoothing: bool = False,
    bayesian_prior_strength: float = 10.0,
    include_all_rejections: bool = False,
    recent_months: int | None = None,
    decay_half_life_months: float | None = None,
    date_col: str = "mis_date",
) -> pd.DataFrame:
    """Compute per-bin acceptance rates from the demand population.

    For each unique combination of *variables* bins, the acceptance rate is
    defined as::

        acceptance_rate = n_booked / (n_booked + n_rejected)

    Only ``09-score`` rejections are counted.  ``08-other`` rejections are not
    candidates for cutoff changes — the swap-in (repesca) population consists
    solely of score-rejected accounts — so they must not enter the
    acceptance-rate denominator (doing so biases the inferred risk upward).

    Parameters
    ----------
    data_demand:
        Full demand DataFrame containing both booked and rejected records.
        Must have columns ``status_name``, ``reject_reason``, and the columns
        listed in *variables*.
    variables:
        The two binning variable names (e.g. ``["sc_octroi_new_clus", "new_efx_clus"]``).
    bayesian_smoothing:
        If True, apply Beta-Binomial posterior smoothing to acceptance rates.
        Without time-decay the prior strength is auto-tuned via an empirical-Bayes
        random-effects estimator over the integer bin counts. Under time-decay
        (*decay_half_life_months* set) the posterior is computed on the Kish effective
        sample size ``n_eff = (Σw)² / Σw²`` using the configured *bayesian_prior_strength*
        directly — the empirical-Bayes auto-tuning is skipped, because the moment
        estimator is only valid on integer Binomial counts, not on float effective counts.
    bayesian_prior_strength:
        Strength of the Beta prior (higher = more shrinkage toward global rate). Used as a
        baseline blended with the empirical estimate on the count path, and used directly
        (no blend) on the decay path.
    include_all_rejections:
        Deprecated and ignored.  Reject inference always uses score-only
        acceptance rates because the swap-in (repesca) population consists
        solely of score-rejected accounts.  Passing ``True`` logs a one-time
        deprecation warning and otherwise has no effect.
    recent_months:
        If set (and *decay_half_life_months* is None), restrict the demand
        population to the most recent N months before computing acceptance
        rates.  Uses a hard date filter — counts remain integer.
    decay_half_life_months:
        If set, apply exponential time-decay weights to demand records.
        More recent records contribute more to bin-level acceptance rates.
        Takes precedence over *recent_months* when both are provided.
        Counts become float "effective counts".
    date_col:
        Name of the date column used for temporal filtering/weighting.

    Returns
    -------
    DataFrame with columns ``[*variables, "n_booked", "n_score_rejected", "acceptance_rate"]``.
    ``"n_score_rejected"`` always counts ``09-score`` rejections only.
    When *bayesian_smoothing* is True, also includes ``"smoothed_acceptance_rate"``.
    """
    if "status_name" not in data_demand.columns:
        raise ValueError("data_demand must contain 'status_name' column for reject inference.")

    # Time-awareness: either filter to a recent window or apply exponential
    # time-decay weights (based on `date_col`).
    # - recent_months (and no decay) uses a hard filter (counts-based).
    # - decay_half_life_months applies exponential weights (float "effective counts").
    if recent_months is not None or decay_half_life_months is not None:
        if date_col not in data_demand.columns:
            logger.warning(
                f"Reject inference acceptance-rate time-awareness requested but '{date_col}' column is missing; "
                "falling back to unweighted acceptance rates."
            )
            recent_months = None
            decay_half_life_months = None
        else:
            # Normalize dates for robust comparisons; drop rows with unparseable dates in weighting path.
            data_demand = data_demand.copy()
            data_demand[date_col] = pd.to_datetime(data_demand[date_col], errors="coerce")
            n_invalid_dates = int(data_demand[date_col].isna().sum())
            if n_invalid_dates > 0 and decay_half_life_months is not None:
                share = 100.0 * n_invalid_dates / max(len(data_demand), 1)
                logger.warning(
                    f"Reject inference decay mode: {n_invalid_dates:,} row(s) ({share:.2f}%) have invalid '{date_col}' "
                    "and will receive zero weight."
                )
            max_date = data_demand[date_col].max()
            if pd.isna(max_date):
                logger.warning(
                    f"Reject inference acceptance-rate time-awareness could not parse '{date_col}'; "
                    "falling back to unweighted acceptance rates."
                )
                recent_months = None
                decay_half_life_months = None
            else:
                # Hard recent window (counts remain integer-like)
                if recent_months is not None and decay_half_life_months is None:
                    cutoff = max_date - pd.DateOffset(months=int(recent_months))
                    data_demand = data_demand.loc[data_demand[date_col] >= cutoff]

    if include_all_rejections:
        _warn_include_all_rejections_deprecated()

    booked = data_demand[data_demand["status_name"] == StatusName.BOOKED.value]
    # Score-only: 08-other rejections are not swap-in candidates and must not
    # enter the acceptance-rate denominator (see include_all_rejections deprecation).
    rejected = data_demand[
        (data_demand["status_name"] == StatusName.REJECTED.value)
        & (data_demand["reject_reason"] == RejectReason.SCORE.value)
    ]

    if decay_half_life_months is not None:
        # Exponential decay weights anchored at the maximum date in the (possibly filtered) dataset.
        # age_months ~ days/30.437. Effective counts are floats.
        data_tmp = data_demand[[*variables, "status_name", date_col]].copy()
        max_date = pd.to_datetime(data_tmp[date_col], errors="coerce").max()
        if pd.isna(max_date):
            # Should already be handled above, but keep it safe.
            logger.warning(
                f"Reject inference decay weights could not compute max date from '{date_col}'; "
                "falling back to unweighted acceptance rates."
            )
            decay_half_life_months = None
            # The counts-based `else` branch below is NOT reached (the outer `if decay is
            # not None` was True when evaluated), so compute the unweighted aggregates here —
            # otherwise `n_booked`/`n_rejected` stay undefined and the merge below NameErrors.
            n_booked = booked.groupby(variables).size().reset_index(name="n_booked")
            n_rejected = rejected.groupby(variables).size().reset_index(name="n_score_rejected")
            n_booked_raw = n_booked.rename(columns={"n_booked": "n_booked_raw"})
            n_rejected_raw = n_rejected.rename(columns={"n_score_rejected": "n_score_rejected_raw"})
        else:
            age_days = (max_date - pd.to_datetime(data_tmp[date_col], errors="coerce")).dt.total_seconds() / (3600 * 24)
            age_months = age_days / 30.437
            weights = np.power(2.0, -age_months.to_numpy(dtype=float) / float(decay_half_life_months))
            data_tmp["__w"] = weights

            booked_w = data_demand.loc[data_demand["status_name"] == StatusName.BOOKED.value, variables].copy()
            booked_w["__w"] = data_tmp.loc[data_demand["status_name"] == StatusName.BOOKED.value, "__w"].to_numpy()
            booked_w["__w2"] = booked_w["__w"] ** 2
            n_booked = booked_w.groupby(variables)["__w"].sum().reset_index(name="n_booked")
            n_booked_raw = booked_w.groupby(variables).size().reset_index(name="n_booked_raw")
            # Σw² per bin → needed for the Kish effective sample size used by Bayesian smoothing.
            sumw2_booked = booked_w.groupby(variables)["__w2"].sum().reset_index(name="__sumw2_booked")

            rej_mask = (data_demand["status_name"] == StatusName.REJECTED.value) & (
                data_demand["reject_reason"] == RejectReason.SCORE.value
            )
            rejected_w = data_demand.loc[rej_mask, variables].copy()
            rejected_w["__w"] = data_tmp.loc[rej_mask, "__w"].to_numpy()
            rejected_w["__w2"] = rejected_w["__w"] ** 2
            n_rejected = rejected_w.groupby(variables)["__w"].sum().reset_index(name="n_score_rejected")
            n_rejected_raw = rejected_w.groupby(variables).size().reset_index(name="n_score_rejected_raw")
            sumw2_rej = rejected_w.groupby(variables)["__w2"].sum().reset_index(name="__sumw2_rej")
    else:
        # Counts-based acceptance rates (original behavior)
        n_booked = booked.groupby(variables).size().reset_index(name="n_booked")
        n_rejected = rejected.groupby(variables).size().reset_index(name="n_score_rejected")
        n_booked_raw = n_booked.rename(columns={"n_booked": "n_booked_raw"})
        n_rejected_raw = n_rejected.rename(columns={"n_score_rejected": "n_score_rejected_raw"})

    # Save original dtypes of merge-key columns before outer merge (NaN introduction can
    # upcast int → float; we restore after fillna to keep downstream joins stable).
    var_dtypes = {v: n_booked[v].dtype for v in variables}
    rates = n_booked.merge(n_rejected, on=variables, how="outer").fillna(0)
    rates = (
        rates.merge(n_booked_raw, on=variables, how="left").merge(n_rejected_raw, on=variables, how="left").fillna(0)
    )
    for v, dt in var_dtypes.items():
        if rates[v].dtype != dt:
            rates[v] = rates[v].astype(dt)
    if decay_half_life_months is None:
        # Keep types stable for non-decay mode (tests rely on exact ints).
        rates["n_booked"] = rates["n_booked"].astype(int)
        rates["n_score_rejected"] = rates["n_score_rejected"].astype(int)
    rates["n_booked_raw"] = rates["n_booked_raw"].astype(int)
    rates["n_score_rejected_raw"] = rates["n_score_rejected_raw"].astype(int)

    total = rates["n_booked"] + rates["n_score_rejected"]
    rates["acceptance_rate"] = (rates["n_booked"] / total).where(total > 0, 0.0)

    # Effective sample size for the per-bin acceptance proportion. Under time-decay the
    # per-bin "total" is Σw (float effective counts), which understates the information
    # content of a weighted proportion. The correct value is the Kish effective sample
    # size n_eff = (Σw)² / Σw², bounded by Σw ≤ n_eff ≤ n_raw. Used only by Bayesian
    # smoothing below; kept as a local Series (the public schema is unchanged).
    if decay_half_life_months is not None:
        rates = rates.merge(sumw2_booked, on=variables, how="left").merge(sumw2_rej, on=variables, how="left").fillna(0)
        # Derive Σw and Σw² from the merged frame so n_eff aligns with `rates` by
        # construction — independent of merge row order (don't reuse the pre-merge `total`).
        sumw = rates["n_booked"] + rates["n_score_rejected"]
        sumw2_total = rates["__sumw2_booked"] + rates["__sumw2_rej"]
        n_eff = ((sumw**2) / sumw2_total).where(sumw2_total > 0, 0.0)
        rates = rates.drop(columns=["__sumw2_booked", "__sumw2_rej"])
    else:
        n_eff = total

    # Bayesian smoothing: Beta-Binomial posterior.
    #
    # The empirical-Bayes prior auto-tuning below estimates the shrinkage strength
    # from cross-bin variability using a method-of-moments random-effects model. That
    # estimator assumes integer Binomial counts: it is only statistically valid on the
    # unweighted count path. Under time-decay the per-bin evidence is Σw (float
    # effective counts), so:
    #   - we compute the posterior on the Kish effective sample size n_eff (above),
    #     not on Σw, to avoid systematically over-shrinking toward the global rate; and
    #   - we use the analyst-configured `bayesian_prior_strength` directly rather than
    #     auto-tuning a prior from a handful of weighted bins (where the moment
    #     estimator is unsound).
    # This deliberate asymmetry keeps the count path bit-identical while making the
    # decay path defensible under independent model validation.
    if bayesian_smoothing:
        # Zero-guarded denominator. The old max(total.sum(), 1) clamped the total to >= 1, which
        # is fine for integer counts but WRONG under time-decay where `total` is Σw (float
        # effective weight): when Σw < 1 (heavily-decayed / sparse bins) the clamp understated
        # global_rate. Divide by the true Σw; fall back to 0 only when there is no weight at all.
        _denom = float(total.sum())
        global_rate = float(rates["n_booked"].sum() / _denom) if _denom > 0 else 0.0
        if decay_half_life_months is None:
            # Empirical-Bayes adjustment (integer-count path only):
            # The configured `bayesian_prior_strength` is treated as a baseline
            # shrinkage (equivalent sample size). We estimate an additional
            # empirical shrinkage level from cross-bin variability, and blend the
            # two to reduce staleness across time/segments.
            #
            # This is intentionally conservative and bounded to keep downstream
            # behavior stable.
            effective_prior_strength = float(bayesian_prior_strength)
            p = float(global_rate)
            if 0.0 < p < 1.0:
                bins_for_emp = rates.loc[total > 0, "acceptance_rate"]
                n_i = total.loc[total > 0].astype(float).to_numpy()
                if len(bins_for_emp) >= 2 and np.all(n_i > 0):
                    sample_var = float(bins_for_emp.var(ddof=1))
                    # Average within-bin (binomial) variance of the acceptance-rate estimator
                    # Var(p_hat_i | p) ~ p(1-p)/n_i.
                    within_var_mean = float((p * (1 - p) / n_i).mean())
                    between_var = sample_var - within_var_mean
                    if np.isfinite(between_var) and between_var <= 0:
                        logger.warning(
                            f"Bayesian smoothing: between-bin variance is non-positive "
                            f"({between_var:.6f}), data may not support random-effects model. "
                            f"Using configured prior_strength={bayesian_prior_strength:.1f}."
                        )
                    if np.isfinite(between_var) and between_var > 0:
                        empirical_strength = (p * (1 - p) / between_var) - 1.0
                        if np.isfinite(empirical_strength) and empirical_strength > 0:
                            # Conservative blend keeps configured strength relevant while adapting.
                            effective_prior_strength = 0.5 * float(bayesian_prior_strength) + 0.5 * float(
                                empirical_strength
                            )
        else:
            # Decay path: no auto-tune — use the configured prior strength directly.
            effective_prior_strength = float(bayesian_prior_strength)

        effective_prior_strength = float(np.clip(effective_prior_strength, 0.5, 1000.0))
        # Unbiased Beta prior: mean alpha/(alpha+beta) == global_rate by construction, so
        # smoothing shrinks toward the true global acceptance rate. The old per-component
        # max(., 0.5) floors were applied ASYMMETRICALLY: when global_rate was near 0 (or 1)
        # they raised the smaller component to 0.5, pulling the prior mean toward 0.5 — e.g. a
        # deep-reject global_rate=0.016 became a prior mean of 0.025 (+55%), inflating inferred
        # acceptance in exactly the riskiest bins (anti-conservative). Keep the configured
        # strength (already clipped); clip only global_rate away from exact 0/1 to avoid a
        # degenerate zero component.
        gr = float(np.clip(global_rate, 1e-6, 1.0 - 1e-6))
        alpha = effective_prior_strength * gr
        beta = effective_prior_strength * (1.0 - gr)
        if decay_half_life_months is None:
            # Literal count-based posterior (kept bit-identical for regression tests).
            rates["smoothed_acceptance_rate"] = (rates["n_booked"] + alpha) / (total + alpha + beta)
        else:
            # Weighted posterior on the Kish effective sample size.
            rates["smoothed_acceptance_rate"] = (rates["acceptance_rate"] * n_eff + alpha) / (n_eff + alpha + beta)
        logger.debug(
            f"Bayesian smoothing applied | decay={'on' if decay_half_life_months is not None else 'off'} | "
            f"auto_tune={'off' if decay_half_life_months is not None else 'on'} | "
            f"prior_strength(cfg)={bayesian_prior_strength:.3f} | "
            f"prior_strength(eff)={effective_prior_strength:.3f} | global_rate={global_rate:.3f} | "
            f"alpha={alpha:.2f}, beta={beta:.2f}"
        )

        # Prior-dominance diagnostic (reject Bayesian prior sensitivity). The smoothed rate is a
        # weighted average of the bin's own rate (weight = evidence) and the global prior mean
        # (weight = effective_prior_strength K): prior weight = K/(evidence + K). When that weight is
        # large for most bins, the acceptance rates — and thus the swap-in reject multipliers and
        # cutoffs — are driven by the global prior, not the bin data, so results become sensitive to
        # `reject_bayesian_prior_strength`. Log-only; tells the analyst which regime a segment is in.
        evidence = np.asarray(n_eff if decay_half_life_months is not None else total, dtype=float)
        prior_weight = effective_prior_strength / (evidence + effective_prior_strength)
        prior_weight = prior_weight[np.isfinite(prior_weight)]
        if prior_weight.size:
            med_pw = float(np.median(prior_weight))
            frac_dom = float(np.mean(prior_weight > 0.5))
            med_ev = float(np.median(evidence[np.isfinite(evidence)])) if np.isfinite(evidence).any() else float("nan")
            msg = (
                f"Bayesian smoothing prior influence | median prior weight K/(n_eff+K)={med_pw:.2f} "
                f"(K={effective_prior_strength:.1f}, median n_eff={med_ev:.1f}) | "
                f"{frac_dom:.0%} of bins prior-dominated (>0.5)"
            )
            if med_pw > 0.5:
                logger.warning(
                    msg + " — PRIOR-DOMINATED: smoothed acceptance rates (→ reject multipliers/cutoffs) "
                    "are driven more by the global prior than by bin data; results are sensitive to "
                    "reject_bayesian_prior_strength (lower it or add data)."
                )
            else:
                logger.debug(msg)

    # Non-score (08-other) rejections are excluded from the denominator by design
    # (they are not swap-in candidates).  Surface their share so sparse or skewed
    # bins can be assessed — but stabilize via Bayesian smoothing / min-obs, not by
    # polluting the rate with rejections that can never be swapped in.
    n_other_rejected = len(
        data_demand[
            (data_demand["status_name"] == StatusName.REJECTED.value)
            & (data_demand["reject_reason"] != RejectReason.SCORE.value)
        ]
    )
    n_total_rejected = len(data_demand[data_demand["status_name"] == StatusName.REJECTED.value])
    n_total_demand = len(data_demand)
    if n_other_rejected > 0:
        other_pct = n_other_rejected / n_total_demand * 100
        other_of_rejected_pct = n_other_rejected / max(n_total_rejected, 1) * 100
        # By design, so INFO: one line with the share. The advice for a large share is the same
        # for every segment and period of a run, so it is a warning once.
        logger.info(
            f"Acceptance rates exclude {n_other_rejected:,} non-score rejections "
            f"({other_pct:.1f}% of demand, {other_of_rejected_pct:.1f}% of all rejections) "
            f"by design (not swap-in candidates)."
        )
        if other_pct > 10.0:
            warn_once(
                "non-score-rejections-over-10pct",
                f"Non-score rejections are {other_pct:.0f}% of demand (over 10%) and are excluded from the "
                "acceptance rates by design. If bin-level rates look noisy, rely on Bayesian smoothing / "
                "min-obs rather than including them. Said once; each segment's share is at INFO in its log.",
            )

    logger.debug(
        f"Acceptance rates computed for {len(rates)} bins | "
        f"mean={rates['acceptance_rate'].mean():.3f} | "
        f"min={rates['acceptance_rate'].min():.3f} | "
        f"max={rates['acceptance_rate'].max():.3f}"
    )

    return rates


def compute_ri_confidence(
    acceptance_rates: pd.DataFrame,
    variables: list[str],
    *,
    scale: float = 50.0,
) -> pd.DataFrame:
    """Compute per-bin confidence scores for reject inference adjustments.

    Confidence is based on the total number of observations (booked + score-rejected)
    in each bin::

        confidence = 1 - exp(-n_total / scale)

    Parameters
    ----------
    acceptance_rates:
        Output of :func:`compute_acceptance_rates`.
    variables:
        Binning variable names.
    scale:
        Controls the rate of confidence growth. Higher = more observations needed
        for high confidence.

    Returns
    -------
    DataFrame with columns ``[*variables, "ri_confidence", "ri_bin_count"]``.
    Also includes:
    - ``ri_bin_count_effective``: float effective count (time-decay aware)
    - ``ri_bin_count_raw``: integer raw count
    """
    n_total_effective = (acceptance_rates["n_booked"] + acceptance_rates["n_score_rejected"]).astype(float)
    if {"n_booked_raw", "n_score_rejected_raw"}.issubset(acceptance_rates.columns):
        n_total_raw = (acceptance_rates["n_booked_raw"] + acceptance_rates["n_score_rejected_raw"]).astype(int)
    else:
        n_total_raw = np.round(n_total_effective).astype(int)

    confidence = 1.0 - np.exp(-n_total_effective / scale)

    return pd.DataFrame(
        {
            **{v: acceptance_rates[v] for v in variables},
            "ri_confidence": confidence,
            # Backward-compatible primary count column remains integer raw counts.
            "ri_bin_count": n_total_raw,
            # Additional explicit columns to avoid ambiguity in decay mode.
            "ri_bin_count_effective": n_total_effective,
            "ri_bin_count_raw": n_total_raw,
        }
    )


def _shrink_acceptance_rate(
    target: pd.DataFrame,
    acceptance_rates: pd.DataFrame,
    variables: list[str],
    rate_col: str,
    *,
    anchor_percentile: float = 0.10,
    confidence_scale: float = 10.0,
) -> tuple[pd.Series, float, int]:
    """Confidence-weighted shrinkage of per-bin acceptance rates toward a conservative anchor.

    Cells with little or no demand carry the highest selection-bias uncertainty, so their
    acceptance rate is shrunk toward a conservative *low* anchor (low acceptance ⇒ high reject
    multiplier) rather than trusted at face value or filled with the (anti-conservative) median::

        rate_eff = conf · bin_rate + (1 − conf) · anchor
        conf     = 1 − exp(−(n_booked + n_score_rejected) / confidence_scale)
        anchor   = max(low-percentile of observed rates, 0.01)   # fixed 0.05 if none observed

    No-demand cells (absent from *acceptance_rates*) get ``conf = 0`` ⇒ ``rate_eff = anchor``.
    Well-observed cells get ``conf ≈ 1`` ⇒ ``rate_eff ≈ bin_rate`` (near-unchanged). This is a
    deliberate risk-pessimism prior — the anchor is a *low* percentile, not the global mean.

    Shared by :func:`apply_parceling_adjustment` (runtime) and the RI optimizer's calibration
    objective so both score sparse cells on the same rate definition.

    Parameters
    ----------
    target:
        Frame whose rows (keyed by *variables*) need an effective acceptance rate.
    acceptance_rates:
        Output of :func:`compute_acceptance_rates`; supplies the observed ``rate_col`` and the
        ``n_booked`` / ``n_score_rejected`` counts used for confidence and the anchor.
    rate_col:
        ``"smoothed_acceptance_rate"`` when Bayesian smoothing is on, else ``"acceptance_rate"``.
    anchor_percentile:
        Percentile of observed rates used as the conservative anchor (lower = more conservative).
    confidence_scale:
        Count scale in ``conf = 1 − exp(−n / scale)``; smaller = trust counts faster, so only
        genuinely sparse cells shrink.

    Returns
    -------
    ``(rate_eff, anchor, n_no_demand)`` — ``rate_eff`` is a Series aligned to *target*'s index,
    ``anchor`` the conservative anchor used, ``n_no_demand`` the count of zero-demand target cells.
    """
    if len(acceptance_rates) and {"n_booked", "n_score_rejected"}.issubset(acceptance_rates.columns):
        counts = (acceptance_rates["n_booked"] + acceptance_rates["n_score_rejected"]).to_numpy(dtype=float)
    else:
        # No counts available (e.g. hand-built rates): treat every observed bin as fully confident.
        counts = np.full(len(acceptance_rates), np.inf)

    # Conservative anchor: a low percentile of rates on cells with real demand. Robust to a single
    # all-rejected bin (unlike min); adapts across segments (unlike a magic constant).
    observed = acceptance_rates[rate_col].to_numpy(dtype=float)[counts > 0] if len(acceptance_rates) else np.array([])
    observed = observed[np.isfinite(observed)]
    anchor = (
        max(float(np.quantile(observed, anchor_percentile)), MIN_EFFECTIVE_ACCEPTANCE_RATE) if observed.size else 0.05
    )

    conf_tbl = acceptance_rates[variables].copy()
    conf_tbl["__n"] = counts
    conf_tbl["__rate"] = acceptance_rates[rate_col].to_numpy(dtype=float)
    merged = target[variables].merge(conf_tbl, on=variables, how="left")

    n = merged["__n"].fillna(0.0).to_numpy(dtype=float)
    bin_rate = merged["__rate"].fillna(anchor).to_numpy(dtype=float)
    # conf = 1 - exp(-n/scale); n=inf (no counts) ⇒ conf=1 (use bin_rate); n=0 ⇒ conf=0 (use anchor).
    conf = 1.0 - np.exp(-n / float(confidence_scale))
    rate_eff = conf * bin_rate + (1.0 - conf) * anchor
    n_no_demand = int((n <= 0).sum())
    return pd.Series(rate_eff, index=target.index), anchor, n_no_demand


def _enforce_multiplier_monotonicity(
    result: pd.DataFrame,
    variables: list[str],
    inv_vars: list[str] | None = None,
    *,
    weight_col: str | None = None,
    max_iterations: int = 1000,
    tol: float = 1e-9,
    quiet: bool = False,
) -> pd.DataFrame:
    """Weighted least-squares projection of ORIGINAL multipliers on the cell order.

    Axis-wise projections followed by irreversible block pooling can produce a
    feasible but non-optimal fit (F11). Solve the full convex quadratic problem
    directly, with the same per-cell evidence weights used in parceling.
    """
    if result.empty or "reject_risk_multiplier" not in result.columns:
        return result
    n_violations = _fix_partial_order_violations(
        result, variables, set(inv_vars or []), weight_col=weight_col, tol=tol, max_iterations=max_iterations
    )
    if n_violations:
        log_fn = logger.debug if quiet else logger.info
        log_fn(f"Isotonic least-squares projection corrected {n_violations} violated order pairs.")
    return result


# Largest distance from the true optimum accepted for ANY cell when SLSQP does not report
# success, in the scaled problem (multipliers mapped to [0, 1]): 0.5% of the multiplier range,
# i.e. under 0.02 for multipliers in [1, 4.5]. The bound is a worst case (it charges the whole
# residual to the lowest-evidence cell). Measured on synthetic 20x10x2 grids with heavy-tailed
# evidence, status-8 stops gave 2e-5 to 7e-4 and runs SLSQP reports as converged up to 2e-4, so
# this leaves ~7x headroom against a spurious refusal on another BLAS (audit 2026-11-27 A19).
_KKT_CELL_TOL = 5e-3
_KKT_ACTIVE_TOL = 1e-7


def _optimality_error_bound(x: np.ndarray, gradient: np.ndarray, A: np.ndarray, w: np.ndarray) -> float:
    """Upper bound on ``max_i |x_i - x*_i|`` for ``min sum(w (x - y)**2) s.t. A x >= 0, 0 <= x <= 1``.

    At the minimizer ``x*`` the gradient is a non-negative combination of the active constraint
    normals (KKT). The best such combination at a feasible *x* is a non-negative least-squares
    problem; what it cannot explain is the stationarity residual ``r``. The objective is strongly
    convex with Hessian ``2 diag(w)``, so ``sum(w (x - x*)**2) <= sum(r**2 / (4 w))`` and every
    cell is within ``sqrt(sum(r**2 / (4 w)) / min(w))`` of the optimum. The bound is weight-aware
    on purpose: a plain residual norm lets a low-evidence cell sit far from its optimum, because
    its gradient is tiny. Returns ``inf`` when the multipliers cannot be computed.
    """
    from scipy.optimize import nnls

    columns = [A[A @ x <= _KKT_ACTIVE_TOL].T]
    at_lower, at_upper = x <= _KKT_ACTIVE_TOL, x >= 1.0 - _KKT_ACTIVE_TOL
    identity = np.eye(len(x))
    if at_lower.any():
        columns.append(identity[:, at_lower])
    if at_upper.any():
        columns.append(-identity[:, at_upper])
    basis = np.hstack(columns)
    residual = gradient
    if basis.shape[1] > 0:
        try:
            multipliers, _ = nnls(basis, gradient, maxiter=20 * basis.shape[1])
        except RuntimeError:
            return float("inf")
        residual = gradient - basis @ multipliers
    return float(np.sqrt(np.sum(residual**2 / (4.0 * w)) / w.min()))


def _fix_partial_order_violations(
    result: pd.DataFrame,
    variables: list[str],
    inv_set: set[str],
    *,
    weight_col: str | None = None,
    tol: float = 1e-9,
    max_iterations: int = 1000,
) -> int:
    """Minimize sum(w * (fitted - original)**2) over the full cell partial order.

    Constraints use the transitive reduction of coordinate-wise domination;
    they are equivalent to all comparable pairs, including diagonal relations
    across gaps in sparse grids. Canonical coordinate order makes solver inputs
    independent of DataFrame row order. No heuristic fit is used as target data.

    Returns the number of initially violated order pairs, or zero for a no-op.
    Failure to converge or satisfy the order raises rather than silently using
    a different estimator. Equal/invalid total evidence falls back to unit
    weights as before; individual zero weights retain the existing tiny floor.
    """
    from scipy.optimize import LinearConstraint, minimize

    n = len(result)
    if n < 2:
        return 0
    values = result["reject_risk_multiplier"].to_numpy(dtype=float)
    coords = result[variables].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(coords).all():
        raise ValueError("Isotonic regression requires finite coordinates and multipliers")
    weights = np.ones(n)
    if weight_col is not None and weight_col in result.columns:
        supplied = result[weight_col].to_numpy(dtype=float)
        if np.isfinite(supplied).all() and supplied.sum() > 0:
            weights = np.maximum(supplied, 1e-9)

    oriented = coords * np.array([-1 if v in inv_set else 1 for v in variables])
    order = np.lexsort(tuple(oriented[:, d] for d in reversed(range(len(variables)))))
    oriented, values, weights = oriented[order], values[order], weights[order]
    dominates = np.all(oriented[:, None, :] >= oriented[None, :, :], axis=2)
    dominates &= np.any(oriented[:, None, :] > oriented[None, :, :], axis=2)
    n_violations = int(np.count_nonzero(dominates & (values[:, None] < values[None, :] - tol)))
    if n_violations == 0:
        return 0

    # In this topological order, maximal predecessors are visited first. Once
    # i -> j is kept, every predecessor of j is implied and can be removed.
    edges = []
    for i in range(n):
        candidates = dominates[i].copy()
        for j in np.flatnonzero(candidates)[::-1]:
            if candidates[j]:
                edges.append((i, j))
                candidates[dominates[j]] = False
    A = np.zeros((len(edges), n))
    for row, (i, j) in enumerate(edges):
        A[row, i], A[row, j] = 1.0, -1.0

    # Scaling leaves the minimizer unchanged and improves numerical conditioning.
    low, high = float(values.min()), float(values.max())
    scale = high - low
    y = (values - low) / scale
    w = weights / weights.mean()
    solved = minimize(
        fun=lambda x: float(np.dot(w, (x - y) ** 2)),
        jac=lambda x: 2.0 * w * (x - y),
        x0=np.full(n, np.average(y, weights=w)),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[LinearConstraint(A, 0.0, np.inf)],
        options={"ftol": 1e-12, "maxiter": max_iterations},
    )
    fitted = low + scale * solved.x
    finite = bool(np.isfinite(fitted).all())
    violation = np.max(np.where(dominates, fitted[None, :] - fitted[:, None], 0.0)) if finite else np.inf
    optimal = bool(solved.success)
    detail = ""
    if not optimal and finite and violation <= tol:
        # SLSQP routinely stops AT the optimum with status 8 ("positive directional derivative
        # for linesearch") when ftol=1e-12 cannot be met numerically. The problem is convex, so
        # what matters is how far the point can be from the minimizer, not the reported status:
        # accept it when every cell is provably within _KKT_CELL_TOL of the optimum.
        error_bound = _optimality_error_bound(solved.x, 2.0 * w * (solved.x - y), A, w)
        optimal = error_bound <= _KKT_CELL_TOL
        detail = f"; distance to the optimum not certified (per-cell bound {error_bound:.3g} of the range)"
        if optimal:
            logger.debug(
                f"Isotonic projection: SLSQP status {solved.status} ({solved.message}); every cell is "
                f"within {error_bound:.3g} of the multiplier range of the optimum; accepted."
            )
    if not optimal or not finite or violation > tol:
        raise RuntimeError(
            f"Isotonic least-squares projection failed: {solved.message}; max order violation={violation:.3g}{detail}"
        )
    # Exact-feasibility snap: SLSQP satisfies the order constraints only to within its
    # own tolerance, and the residual's SIGN is platform-dependent (macOS vs Linux BLAS
    # — caught by CI). Downstream consumers compare multipliers exactly, so project the
    # ≤ tol residuals onto the order: one forward pass suffices because ascending
    # canonical lexsort places every dominated cell before its dominator, and each
    # value moves at most `tol` (the raise above already excluded larger violations).
    for i in range(n):
        dom = dominates[i]
        if dom.any():
            floor_v = fitted[dom].max()
            if fitted[i] < floor_v:
                fitted[i] = floor_v
    restored = np.empty(n)
    restored[order] = fitted
    result["reject_risk_multiplier"] = restored
    return n_violations


def apply_parceling_adjustment(
    repesca_summary: pd.DataFrame,
    acceptance_rates: pd.DataFrame,
    variables: list[str],
    *,
    reject_uplift_factor: float = 1.5,
    max_risk_multiplier: float = 3.0,
    method: Literal["linear", "power", "sigmoid"] = "linear",
    enforce_monotonicity: bool = False,
    inv_vars: list[str] | None = None,
    apply_h3_multiplier: bool = False,
    apply_hri_multiplier: bool = False,
    no_demand_anchor_percentile: float = 0.10,
    confidence_scale: float = 10.0,
    quiet: bool = False,
) -> pd.DataFrame:
    """Apply per-bin risk uplift to repesca summary based on acceptance rates.

    Three methods are available:

    - ``"linear"`` (default): ``multiplier = 1 + factor * (1 - acceptance_rate)``
    - ``"power"``: ``multiplier = (1 / acceptance_rate) ^ factor``.  This is
      grounded in the assumption that rejected applicants are drawn from the
      riskier tail, so risk scales as a power of the inverse acceptance rate.
      It produces a non-linear curve that grows faster at low acceptance rates.
    - ``"sigmoid"``: ``multiplier = 1 + factor / (1 + exp(steepness * (rate - midpoint)))``
      Produces a smooth S-curve: gentle at extremes, steep transition around 50%
      acceptance.

    Only ``todu_30ever_h6`` is adjusted (revenue columns are left unchanged
    because ``oa_amt`` is observable for rejected records).

    Parameters
    ----------
    repesca_summary:
        Aggregated repesca DataFrame with at least columns
        ``[*variables, "todu_30ever_h6"]``.
    acceptance_rates:
        Output of :func:`compute_acceptance_rates`.
    variables:
        Binning variable names.
    reject_uplift_factor:
        Scaling coefficient.  For ``"linear"``: additive slope on reject ratio.
        For ``"power"``: exponent on inverse acceptance rate.
        For ``"sigmoid"``: max uplift magnitude.
    max_risk_multiplier:
        Upper cap for the per-bin multiplier.
    method:
        ``"linear"``, ``"power"``, or ``"sigmoid"`` (see above).
    enforce_monotonicity:
        If True, apply isotonic regression to ensure multipliers are
        non-decreasing along each variable axis.
    no_demand_anchor_percentile:
        Percentile of observed acceptance rates used as the conservative anchor that
        no/low-demand bins are shrunk toward (lower ⇒ more conservative). See
        :func:`_shrink_acceptance_rate`.
    confidence_scale:
        Count scale in ``conf = 1 − exp(−n / scale)``; smaller ⇒ confidence saturates
        faster, so only genuinely sparse bins shrink toward the anchor.

    Notes
    -----
    Before applying the chosen method, each bin's acceptance rate is replaced by a
    confidence-weighted blend toward a conservative low anchor (see
    :func:`_shrink_acceptance_rate`): no-demand bins (the highest selection-bias
    uncertainty) collapse to the anchor → high uplift, while well-observed bins are
    left essentially unchanged. When Bayesian smoothing is on this composes with the
    smoothed rate (smoothing pulls toward the global rate, this toward the low anchor).

    Returns
    -------
    Copy of *repesca_summary* with ``todu_30ever_h6`` adjusted in place.
    Auxiliary columns ``acceptance_rate``, ``ri_effective_acceptance_rate`` (the shrunk
    rate actually used) and ``reject_risk_multiplier`` are included for diagnostics but
    should be dropped before downstream merges.
    """
    # Use smoothed rates if available (from Bayesian smoothing)
    rate_col = (
        "smoothed_acceptance_rate" if "smoothed_acceptance_rate" in acceptance_rates.columns else "acceptance_rate"
    )
    merge_cols = variables + ["acceptance_rate"]
    if "smoothed_acceptance_rate" in acceptance_rates.columns:
        merge_cols = merge_cols + ["smoothed_acceptance_rate"]

    result = repesca_summary.merge(
        acceptance_rates[merge_cols],
        on=variables,
        how="left",
    )

    # Per-cell evidence (demand count) for the monotone projection: a bin's multiplier is only as
    # reliable as the demand backing its acceptance rate. Merge it so the isotonic/PAVA pooling is
    # exposure-weighted (a 5-loan bin no longer counts 1:1 with a 50k-loan bin). Floored at 1 so a
    # no-demand bin still has minimal, non-degenerate weight; internal column, dropped before return.
    if {"n_booked", "n_score_rejected"}.issubset(acceptance_rates.columns):
        ev = acceptance_rates[variables].copy()
        ev["_ri_evidence"] = (
            (acceptance_rates["n_booked"] + acceptance_rates["n_score_rejected"]).to_numpy(dtype=float).clip(min=1.0)
        )
        result = result.merge(ev, on=variables, how="left")
        result["_ri_evidence"] = result["_ri_evidence"].fillna(1.0)
    else:
        result["_ri_evidence"] = 1.0

    # No-demand / low-demand bins carry the highest selection-bias uncertainty. Instead of the
    # (anti-conservative) median observed rate, shrink every bin's rate toward a conservative LOW
    # anchor by confidence: no-demand → anchor (high uplift), well-observed → ~unchanged. This also
    # de-trusts sparse-but-nonzero bins (audit #37/#81). See _shrink_acceptance_rate.
    effective_rate, anchor, n_no_demand = _shrink_acceptance_rate(
        result,
        acceptance_rates,
        variables,
        rate_col,
        anchor_percentile=no_demand_anchor_percentile,
        confidence_scale=confidence_scale,
    )
    if n_no_demand > 0 and not quiet:
        logger.warning(
            f"Parceling: {n_no_demand} repesca bin(s) have no demand data; "
            f"shrinking toward conservative anchor={anchor:.3f} (confidence-weighted)."
        )
    # Persisted diagnostics: keep the observed acceptance_rate (anchor-filled so no NaN) for the
    # extremes log below; expose the shrunk rate actually used as ri_effective_acceptance_rate.
    result["acceptance_rate"] = result["acceptance_rate"].fillna(anchor)
    if rate_col == "smoothed_acceptance_rate" and "smoothed_acceptance_rate" in result.columns:
        result["smoothed_acceptance_rate"] = result["smoothed_acceptance_rate"].fillna(anchor)
    result["ri_effective_acceptance_rate"] = effective_rate.to_numpy()

    if method == "power":
        # Power-law: multiplier = (1 / acceptance_rate) ^ factor
        # Clamp acceptance_rate away from 0 to avoid infinity (#58: the SAME
        # floor the optimizer's calibration target uses).
        safe_rate = effective_rate.clip(lower=MIN_EFFECTIVE_ACCEPTANCE_RATE)
        raw_multiplier = (1.0 / safe_rate) ** reject_uplift_factor
    elif method == "sigmoid":
        # Sigmoid: multiplier = 1 + max_uplift / (1 + exp(steepness * (rate - midpoint)))
        steepness = 10.0
        midpoint = 0.5
        raw_multiplier = 1.0 + reject_uplift_factor / (1.0 + np.exp(steepness * (effective_rate - midpoint)))
    else:
        # Linear: multiplier = 1 + factor * reject_ratio
        reject_ratio = 1.0 - effective_rate
        raw_multiplier = 1.0 + reject_uplift_factor * reject_ratio

    result["reject_risk_multiplier"] = raw_multiplier.clip(lower=1.0, upper=max_risk_multiplier)

    # Log bins with extreme acceptance rates
    if not quiet:
        n_zero = int((effective_rate <= MIN_EFFECTIVE_ACCEPTANCE_RATE).sum())
        n_full = int((effective_rate >= 0.99).sum())
        if n_zero > 0 or n_full > 0:
            logger.debug(
                f"Acceptance rate extremes: {n_zero} bin(s) at ≤1% (all rejected), "
                f"{n_full} bin(s) at ≥99% (all accepted)"
            )

    # Enforce monotonicity if requested. Clip FIRST, then enforce (audit #17): a uniform clip is
    # order-preserving, and pooled means of in-range values stay in range, so the monotone projection
    # is the final word and the output is provably both monotone and within [1, max_risk_multiplier].
    if enforce_monotonicity:
        result["reject_risk_multiplier"] = result["reject_risk_multiplier"].clip(lower=1.0, upper=max_risk_multiplier)
        result = _enforce_multiplier_monotonicity(
            result, variables, inv_vars=inv_vars, weight_col="_ri_evidence", quiet=quiet
        )

    result = result.drop(columns=["_ri_evidence"], errors="ignore")

    # Warn about bins with extreme adjustments or very few observations
    extreme_bins = (result["reject_risk_multiplier"] >= max_risk_multiplier * 0.9).sum()
    if extreme_bins > 0:
        logger.debug(
            f"Reject inference ({method}): {extreme_bins}/{len(result)} bins have multipliers "
            f"near or at the cap ({max_risk_multiplier:.1f}x). Consider reviewing reject_uplift_factor."
        )

    result["todu_30ever_h6"] = result["todu_30ever_h6"] * result["reject_risk_multiplier"]

    # HRI numerator: uplifted ONLY when HRI is the optimization target
    # (risk_indicator='hri_h6' → apply_hri_multiplier=True, threaded from
    # run_optimization_pipeline). Display-only runs keep realized HRI honest.
    if "h_num_h6" in result.columns:
        if apply_hri_multiplier:
            result["h_num_h6"] = result["h_num_h6"] * result["reject_risk_multiplier"]
        else:
            logger.debug("Reject inference: HRI numerator NOT uplifted (HRI is display-only in this run).")

    # Optionally apply the same uplift to H3 risk numerator.
    # When True: preserves the observed H6/H3 ratio for downstream H3→H6
    # extrapolation when that ratio is stable.
    # When False (default): keeps H3 original so extrapolation uses unscaled H3
    # — useful when the H6/H3 ratio differs between booked and rejected
    # populations (e.g., cohort maturity or selection effects).
    if "todu_30ever_h3" in result.columns:
        if apply_h3_multiplier:
            result["todu_30ever_h3"] = result["todu_30ever_h3"] * result["reject_risk_multiplier"]
        else:
            logger.debug(
                "Reject inference: H3 multiplier NOT applied (apply_h3_multiplier=False). "
                "H3 risk numerator preserved for unbiased H3→H6 extrapolation."
            )

    adjusted_bins = (result["reject_risk_multiplier"] > 1.0).sum()
    if adjusted_bins > 0:
        logger.debug(
            f"Reject inference (parceling): adjusted {adjusted_bins}/{len(result)} bins | "
            f"avg multiplier={result['reject_risk_multiplier'].mean():.3f} | "
            f"max multiplier={result['reject_risk_multiplier'].max():.3f}"
        )

    return result


def apply_reject_inference(
    repesca_summary: pd.DataFrame,
    data_demand: pd.DataFrame,
    variables: list[str],
    method: Literal["none", "parceling"] = "none",
    *,
    reject_uplift_factor: float = 1.5,
    max_risk_multiplier: float = 3.0,
    parceling_method: Literal["linear", "power", "sigmoid"] = "linear",
    bayesian_smoothing: bool = False,
    bayesian_prior_strength: float = 10.0,
    enforce_monotonicity: bool = False,
    inv_vars: list[str] | None = None,
    include_all_rejections: bool = False,
    apply_h3_multiplier: bool = False,
    apply_hri_multiplier: bool = False,
    acceptance_recent_months: int | None = None,
    acceptance_decay_half_life_months: float | None = None,
    acceptance_date_col: str = "mis_date",
    no_demand_anchor_percentile: float = 0.10,
    confidence_scale: float = 10.0,
) -> pd.DataFrame:
    """Dispatcher: apply reject-inference adjustment to repesca risk predictions.

    Parameters
    ----------
    repesca_summary:
        Aggregated repesca DataFrame (output of ``calculate_risk_values``).
    data_demand:
        Full demand population (booked + rejected).
    variables:
        Binning variable names.
    method:
        ``"none"`` returns *repesca_summary* unchanged.
        ``"parceling"`` applies per-bin acceptance-rate correction.
    reject_uplift_factor:
        Passed to :func:`apply_parceling_adjustment`.
    max_risk_multiplier:
        Passed to :func:`apply_parceling_adjustment`.
    parceling_method:
        ``"linear"``, ``"power"``, or ``"sigmoid"``, passed to :func:`apply_parceling_adjustment`.
    bayesian_smoothing:
        If True, apply Beta-Binomial posterior smoothing to acceptance rates.
    bayesian_prior_strength:
        Strength of the Beta prior for Bayesian smoothing.
    enforce_monotonicity:
        If True, enforce monotonicity on multipliers via isotonic regression.
    inv_vars:
        Variables whose higher bin values indicate lower risk. Used to set
        isotonic regression direction when *enforce_monotonicity* is True.
    include_all_rejections:
        If True, include all rejections in acceptance rate denominator.
    apply_h3_multiplier:
        If True, apply the reject risk multiplier to the H3 numerator as well
        as H6, preserving the observed H6/H3 ratio when that is stable.  Default
        False: H3 numerator is left unchanged so H3→H6 extrapolation uses
        unscaled H3 (see ``reject_apply_h3_multiplier`` in config).
    no_demand_anchor_percentile:
        Percentile of observed acceptance rates used as the conservative anchor for
        no/low-demand bins (lower = more conservative).  See :func:`_shrink_acceptance_rate`.
    confidence_scale:
        Count scale controlling how fast confidence saturates; smaller means only genuinely
        sparse bins shrink toward the anchor.  Also used for the ``ri_confidence`` diagnostic.

    Returns
    -------
    Adjusted (or unchanged) repesca summary DataFrame.

    Raises
    ------
    ValueError
        If *method* is not a recognized value.
    """
    if method == "none":
        return repesca_summary

    if method == "parceling":
        acceptance_rates = compute_acceptance_rates(
            data_demand,
            variables,
            bayesian_smoothing=bayesian_smoothing,
            bayesian_prior_strength=bayesian_prior_strength,
            include_all_rejections=include_all_rejections,
            recent_months=acceptance_recent_months,
            decay_half_life_months=acceptance_decay_half_life_months,
            date_col=acceptance_date_col,
        )

        result = apply_parceling_adjustment(
            repesca_summary,
            acceptance_rates,
            variables,
            reject_uplift_factor=reject_uplift_factor,
            max_risk_multiplier=max_risk_multiplier,
            method=parceling_method,
            enforce_monotonicity=enforce_monotonicity,
            inv_vars=inv_vars,
            apply_h3_multiplier=apply_h3_multiplier,
            apply_hri_multiplier=apply_hri_multiplier,
            no_demand_anchor_percentile=no_demand_anchor_percentile,
            confidence_scale=confidence_scale,
        )

        # Merge per-bin confidence scores (same scale as the shrinkage above, for consistency)
        confidence = compute_ri_confidence(acceptance_rates, variables, scale=confidence_scale)
        result = result.merge(confidence, on=variables, how="left")
        result["ri_confidence"] = result["ri_confidence"].fillna(0.0)
        result["ri_bin_count"] = result["ri_bin_count"].fillna(0).astype(int)
        result["ri_bin_count_raw"] = result["ri_bin_count_raw"].fillna(0).astype(int)
        result["ri_bin_count_effective"] = result["ri_bin_count_effective"].fillna(0.0).astype(float)

        return result

    raise ValueError(f"Unknown reject inference method: {method!r}. Supported methods: 'none', 'parceling'.")
