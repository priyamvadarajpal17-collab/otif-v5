from __future__ import annotations

import pandas as pd


CONVERSION_LOSS_RATE = 0.21
PENALTY_RATE = 0.05


def add_order_impacts(active: pd.DataFrame) -> pd.DataFrame:
    impacted = active.copy()
    impacted["expected_risky_quantity"] = (
        impacted["overall_risk"] * impacted["ordered_quantity"]
    )
    impacted["estimated_lost_revenue"] = (
        impacted["value_at_risk"] * CONVERSION_LOSS_RATE
    )
    impacted["penalty_exposure"] = (
        impacted["value_at_risk"] * PENALTY_RATE
    )
    impacted["lead_time_days"] = impacted["hours_to_promise"] / 24
    return impacted


def build_order_narrative(
    order: pd.Series,
    recommended_action: str,
) -> str:
    if order["current_time_failure_confirmed"]:
        risk_summary = (
            f"**1. Risk summary —** {order['order_id']} has a confirmed current "
            f"Time Failure; Full-delivery risk remains "
            f"{order['model_full_probability']:.0%}. Recovery intervention is "
            f"required. The dominant attributed pathway is "
            f"{order['dominant_attributed_pathway']}."
        )
    else:
        risk_summary = (
            f"**1. Risk summary —** {order['order_id']} has "
            f"{order['model_time_probability']:.0%} time-failure risk, "
            f"{order['model_full_probability']:.0%} full-failure risk, and "
            f"{order['model_overall_probability']:.0%} calibrated overall OTIF "
            f"risk. The dominant attributed pathway is "
            f"{order['dominant_attributed_pathway']}."
        )
    impact = (
        f"**2. Business impact —** Probability-weighted value at risk is "
        f"${order['value_at_risk']:,.0f}. If unresolved, estimated lost revenue "
        f"is ${order['estimated_lost_revenue']:,.0f} using the disclosed "
        f"{CONVERSION_LOSS_RATE:.0%} conversion-loss assumption; contractual "
        f"penalty exposure is ${order['penalty_exposure']:,.0f} using the "
        f"{PENALTY_RATE:.0%} pilot assumption. SKU criticality impact is omitted "
        "because no criticality tier exists in the supplied data."
    )
    if order["lead_time_days"] >= 0:
        timing = (
            f"**3. Lead-time framing —** The current scoring run identifies this "
            f"risk {order['lead_time_days']:.1f} days before the promise deadline."
        )
    else:
        timing = (
            f"**3. Lead-time framing —** The promise deadline passed "
            f"{abs(order['lead_time_days']) * 24:.1f} hours ago; this is an "
            "active service failure rather than advance warning."
        )
    confidence = (
        f"**4. Confidence caveat —** Evidence coverage is "
        f"{order['evidence_coverage']:.0%}, weighted historical support is "
        f"{order['historical_support']:.1f}, and pathway confidence is "
        f"{order['pathway_confidence']}. "
        + (
            "XGBoost and Bayesian estimates materially disagree, so the "
            "assessment is intentionally marked down."
            if order["model_disagreement"]
            else "XGBoost and Bayesian estimates do not materially disagree."
        )
    )
    action = f"**5. Recommended action —** {recommended_action}"
    return "\n\n".join([risk_summary, impact, timing, confidence, action])
