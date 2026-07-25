from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd


CAUSES = [
    "vendor",
    "inventory",
    "dc",
    "transport",
    "customer",
]
CAUSE_DISPLAY = {
    "vendor": "Vendor / Procurement",
    "inventory": "Inventory Availability",
    "dc": "DC / Warehouse",
    "transport": "Transportation / Carrier",
    "customer": "Customer Delivery",
}
EVIDENCE_BY_CAUSE = {
    "vendor": [
        "inbound_supply_state",
        "inbound_timeliness_state",
        "vendor_reliability_state",
    ],
    "inventory": [
        "allocation_state",
        "sku_shortage_history_state",
        "demand_pressure_state",
    ],
    "dc": [
        "dc_capacity_state",
        "dc_backlog_state",
        "readiness_state",
    ],
    "transport": [
        "pickup_execution_state",
        "transit_pressure_state",
        "lane_reliability_state",
    ],
    "customer": [
        "customer_delay_history_state",
        "customer_refusal_history_state",
        "current_customer_exception_state",
    ],
}
SUBCAUSES = {
    "vendor_late_delivery": ("Vendor late delivery", "vendor"),
    "vendor_short_delivery": ("Vendor short delivery", "vendor"),
    "vendor_quality_rejection": ("Vendor quality rejection", "vendor"),
    "procurement_timing_gap": ("Procurement timing gap", "vendor"),
    "insufficient_inventory_allocation": (
        "Insufficient inventory allocation",
        "inventory",
    ),
    "warehouse_processing_delay": ("Warehouse processing delay", "dc"),
    "picking_packing_error": ("Picking / packing error", "dc"),
    "dc_capacity_overload": ("DC capacity overload", "dc"),
    "carrier_pickup_delay": ("Carrier pickup delay", "transport"),
    "in_transit_delay": ("In-transit delay", "transport"),
    "transit_damage_or_loss": ("Transit damage or loss", "transport"),
    "customer_caused_delivery_delay": (
        "Customer-caused delivery delay",
        "customer",
    ),
    "customer_refusal_partial_acceptance": (
        "Customer refusal / partial acceptance",
        "customer",
    ),
}
SMOOTHING_STRENGTH = 10


def _quantile(series: pd.Series, value: float, fallback: float) -> float:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(clean.quantile(value)) if not clean.empty else fallback


def fit_evidence_thresholds(features: pd.DataFrame) -> dict[str, float]:
    vendor_risk = (
        features["weighted_vendor_late_rate_90d"]
        + (1 - features["weighted_vendor_fill_rate_90d"])
        + (1 - features["weighted_vendor_acceptance_rate_90d"])
    )
    shortage_history = features[
        ["sku_underallocation_rate_90d", "sku_dc_underallocation_rate_90d"]
    ].max(axis=1)
    customer_delay = (
        features["customer_reschedule_rate_90d"]
        + features["customer_unavailable_or_access_rate_90d"]
    )
    return {
        "vendor_risk_high": _quantile(vendor_risk, 0.75, 0.5),
        "shortage_history_high": _quantile(shortage_history, 0.75, 0.3),
        "demand_velocity_high": _quantile(
            features["sku_demand_velocity_30d"], 0.75, 1.0
        ),
        "lane_reliability_weak": _quantile(
            features["lane_on_time_rate_90d"], 0.25, 0.7
        ),
        "customer_delay_high": _quantile(customer_delay, 0.75, 0.1),
        "customer_refusal_high": _quantile(
            features["customer_refusal_rate_90d"], 0.75, 0.05
        ),
    }


def _lifecycle_states(
    features: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.Series:
    if "snapshot_stage" in context:
        return (
            context["snapshot_stage"]
            .replace(
                {
                    "ORDER_CONFIRMATION": "ORDER_CONFIRMATION",
                    "PRE_SHIPMENT_24H": "PRE_SHIPMENT",
                    "PLANNED_SHIP_CHECKPOINT": "WAREHOUSE_CHECKPOINT",
                    "DISPATCH": "DISPATCH",
                    "IN_TRANSIT_24H_TO_PROMISE": "IN_TRANSIT",
                }
            )
            .fillna("ORDER_CONFIRMATION")
        )
    return pd.Series(
        np.select(
            [
                features["ship_event_observed"].eq(1),
                features["ready_event_observed"].eq(1)
                & features["hours_to_planned_ship"].le(0),
                features["order_age_hours"].le(12),
            ],
            ["IN_TRANSIT", "WAREHOUSE_CHECKPOINT", "ORDER_CONFIRMATION"],
            default="PRE_SHIPMENT",
        ),
        index=features.index,
    )


def discretize_evidence(
    features: pd.DataFrame,
    context: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    evidence = pd.DataFrame(index=features.index)
    evidence["lifecycle_stage"] = _lifecycle_states(features, context)

    coverage = features["inbound_coverage_ratio_before_ship"]
    evidence["inbound_supply_state"] = np.select(
        [coverage.isna(), coverage.ge(1)],
        ["UNKNOWN", "ADEQUATE"],
        default="INADEQUATE",
    )
    overdue = features["overdue_inbound_ratio"]
    slack = features["earliest_inbound_slack_days"]
    evidence["inbound_timeliness_state"] = np.select(
        [overdue.isna() & slack.isna(), overdue.gt(0) | slack.lt(0)],
        ["UNKNOWN", "AT_RISK"],
        default="ON_TIME",
    )
    vendor_risk = (
        features["weighted_vendor_late_rate_90d"]
        + (1 - features["weighted_vendor_fill_rate_90d"])
        + (1 - features["weighted_vendor_acceptance_rate_90d"])
    )
    evidence["vendor_reliability_state"] = np.select(
        [vendor_risk.isna(), vendor_risk.ge(thresholds["vendor_risk_high"])],
        ["INSUFFICIENT_HISTORY", "WEAK"],
        default="HEALTHY",
    )

    allocation = features["allocation_ratio"]
    evidence["allocation_state"] = np.select(
        [allocation.ge(1), allocation.ge(0.8)],
        ["FULL", "PARTIAL"],
        default="SEVERE_SHORTAGE",
    )
    shortage_history = features[
        ["sku_underallocation_rate_90d", "sku_dc_underallocation_rate_90d"]
    ].max(axis=1)
    evidence["sku_shortage_history_state"] = np.where(
        shortage_history.ge(thresholds["shortage_history_high"]), "HIGH", "LOW"
    )
    acceleration = features["sku_demand_acceleration_7d_vs_30d"]
    velocity = features["sku_demand_velocity_30d"]
    evidence["demand_pressure_state"] = np.select(
        [acceleration.isna() & velocity.isna(), acceleration.gt(1.2) | velocity.gt(
            thresholds["demand_velocity_high"]
        )],
        ["UNKNOWN", "HIGH"],
        default="NORMAL",
    )

    capacity = features[
        ["scheduled_workload_ratio_ship_day", "due_next_24h_capacity_ratio"]
    ].max(axis=1)
    evidence["dc_capacity_state"] = np.select(
        [capacity.gt(1), capacity.ge(0.8)],
        ["OVERLOADED", "HIGH"],
        default="NORMAL",
    )
    backlog = features["overdue_backlog_ratio_asof"]
    evidence["dc_backlog_state"] = np.select(
        [backlog.gt(1), backlog.ge(0.5)],
        ["OVERLOADED", "HIGH"],
        default="NORMAL",
    )
    ready_timing = features["ready_vs_plan_hours"]
    evidence["readiness_state"] = np.select(
        [
            features["ready_event_observed"].eq(0),
            ready_timing.le(0),
        ],
        ["NOT_YET_OBSERVABLE", "READY_ON_TIME"],
        default="READY_LATE",
    )

    ship_timing = features["ship_vs_plan_hours"]
    evidence["pickup_execution_state"] = np.select(
        [features["ship_event_observed"].eq(0), ship_timing.le(0)],
        ["NOT_YET_OBSERVABLE", "ON_TIME"],
        default="LATE",
    )
    transit = features["transit_slack_consumed_ratio"]
    evidence["transit_pressure_state"] = np.select(
        [transit.isna(), transit.gt(1), transit.ge(0.7)],
        ["NOT_YET_OBSERVABLE", "BREACHED", "TIGHT"],
        default="SAFE",
    )
    lane = features["lane_on_time_rate_90d"]
    evidence["lane_reliability_state"] = np.select(
        [lane.isna(), lane.lt(thresholds["lane_reliability_weak"])],
        ["INSUFFICIENT_HISTORY", "WEAK"],
        default="HEALTHY",
    )

    customer_delay = (
        features["customer_reschedule_rate_90d"]
        + features["customer_unavailable_or_access_rate_90d"]
    )
    evidence["customer_delay_history_state"] = np.where(
        customer_delay.ge(thresholds["customer_delay_high"]), "HIGH", "LOW"
    )
    evidence["customer_refusal_history_state"] = np.where(
        features["customer_refusal_rate_90d"].ge(
            thresholds["customer_refusal_high"]
        ),
        "HIGH",
        "LOW",
    )
    exception = context.get(
        "delivery_exception_code_asof",
        pd.Series(pd.NA, index=features.index),
    )
    evidence["current_customer_exception_state"] = np.select(
        [
            exception.isna(),
            exception.isin(
                {
                    "CUSTOMER_UNAVAILABLE",
                    "CUSTOMER_RESCHEDULED",
                    "APPOINTMENT_OR_ACCESS_ISSUE",
                    "DELIVERY_REFUSED",
                }
            ),
            exception.eq("NONE"),
        ],
        ["NOT_YET_OBSERVABLE", "CUSTOMER_EXCEPTION", "NONE_OBSERVED"],
        default="OTHER_EXCEPTION",
    )
    return evidence


def _weighted_probability(
    frame: pd.DataFrame,
    target: str,
    weight: str,
) -> tuple[float, float]:
    support = float(frame[weight].sum())
    positives = float((frame[target] * frame[weight]).sum())
    return positives, support


def train_bayesian_network(
    features: pd.DataFrame,
    context: pd.DataFrame,
    labels: pd.DataFrame,
    weights: pd.Series,
) -> dict:
    thresholds = fit_evidence_thresholds(features)
    evidence = discretize_evidence(features, context, thresholds)
    training = pd.concat(
        [evidence, labels, weights.rename("snapshot_weight")], axis=1
    )
    cause_training = training[training["rca_unresolved"].eq(0)]

    cause_cpts = {}
    stage_cpts = {}
    cause_priors = {}
    for cause in CAUSES:
        target = f"{cause}_cause"
        positives, support = _weighted_probability(
            cause_training, target, "snapshot_weight"
        )
        prior = positives / support
        cause_priors[cause] = prior
        parents = ["lifecycle_stage", *EVIDENCE_BY_CAUSE[cause]]
        exact = {}
        for state, group in cause_training.groupby(parents):
            positive, state_support = _weighted_probability(
                group, target, "snapshot_weight"
            )
            exact[state] = {
                "probability": (
                    positive + SMOOTHING_STRENGTH * prior
                )
                / (state_support + SMOOTHING_STRENGTH),
                "support": state_support,
            }
        cause_cpts[cause] = exact
        stage = {}
        for state, group in cause_training.groupby("lifecycle_stage"):
            positive, state_support = _weighted_probability(
                group, target, "snapshot_weight"
            )
            stage[state] = {
                "probability": (
                    positive + SMOOTHING_STRENGTH * prior
                )
                / (state_support + SMOOTHING_STRENGTH),
                "support": state_support,
            }
        stage_cpts[cause] = stage

    subcause_cpts = {}
    subcause_stage_cpts = {}
    subcause_priors = {}
    subcause_probable_thresholds = {}
    for subcause, (_, cause) in SUBCAUSES.items():
        positives, support = _weighted_probability(
            cause_training, subcause, "snapshot_weight"
        )
        prior = positives / support
        subcause_priors[subcause] = prior
        parents = ["lifecycle_stage", *EVIDENCE_BY_CAUSE[cause]]
        exact = {}
        for state, group in cause_training.groupby(parents):
            positive, state_support = _weighted_probability(
                group, subcause, "snapshot_weight"
            )
            exact[state] = {
                "probability": (
                    positive + SMOOTHING_STRENGTH * prior
                )
                / (state_support + SMOOTHING_STRENGTH),
                "support": state_support,
            }
        subcause_cpts[subcause] = exact
        stage = {}
        for state, group in cause_training.groupby("lifecycle_stage"):
            positive, state_support = _weighted_probability(
                group, subcause, "snapshot_weight"
            )
            stage[state] = {
                "probability": (
                    positive + SMOOTHING_STRENGTH * prior
                )
                / (state_support + SMOOTHING_STRENGTH),
                "support": state_support,
            }
        subcause_stage_cpts[subcause] = stage
        subcause_probable_thresholds[subcause] = max(
            prior,
            float(
                np.quantile(
                    [entry["probability"] for entry in exact.values()],
                    0.75,
                )
            ),
        )

    outcome_training = cause_training.copy()
    outcome_priors = {}
    outcome_cpts = {"time_failure": {}, "full_failure": {}}
    for outcome in outcome_cpts:
        positive, support = _weighted_probability(
            outcome_training, outcome, "snapshot_weight"
        )
        prior = positive / support
        outcome_priors[outcome] = prior
        for state, group in outcome_training.groupby(
            [f"{cause}_cause" for cause in CAUSES]
        ):
            state = tuple(int(value) for value in state)
            positive, state_support = _weighted_probability(
                group, outcome, "snapshot_weight"
            )
            outcome_cpts[outcome][state] = {
                "probability": (
                    positive + SMOOTHING_STRENGTH * prior
                )
                / (state_support + SMOOTHING_STRENGTH),
                "support": state_support,
            }

    return {
        "thresholds": thresholds,
        "cause_cpts": cause_cpts,
        "stage_cpts": stage_cpts,
        "cause_priors": cause_priors,
        "subcause_cpts": subcause_cpts,
        "subcause_stage_cpts": subcause_stage_cpts,
        "subcause_priors": subcause_priors,
        "subcause_probable_thresholds": subcause_probable_thresholds,
        "outcome_cpts": outcome_cpts,
        "outcome_priors": outcome_priors,
    }


def _cause_probability(
    model: dict,
    cause: str,
    row: pd.Series,
) -> tuple[float, float]:
    exact_key = (
        row["lifecycle_stage"],
        *(row[column] for column in EVIDENCE_BY_CAUSE[cause]),
    )
    exact = model["cause_cpts"][cause].get(exact_key)
    if exact is not None:
        return exact["probability"], exact["support"]
    stage = model["stage_cpts"][cause].get(row["lifecycle_stage"])
    if stage is not None:
        return stage["probability"], stage["support"]
    return model["cause_priors"][cause], 0.0


def _subcause_probability(
    model: dict,
    subcause: str,
    cause: str,
    row: pd.Series,
) -> tuple[float, float]:
    exact_key = (
        row["lifecycle_stage"],
        *(row[column] for column in EVIDENCE_BY_CAUSE[cause]),
    )
    exact = model["subcause_cpts"][subcause].get(exact_key)
    if exact is not None:
        return exact["probability"], exact["support"]
    stage = model["subcause_stage_cpts"][subcause].get(
        row["lifecycle_stage"]
    )
    if stage is not None:
        return stage["probability"], stage["support"]
    return model["subcause_priors"][subcause], 0.0


def score_bayesian_network(
    model: dict,
    features: pd.DataFrame,
    context: pd.DataFrame,
    xgb_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    evidence = discretize_evidence(features, context, model["thresholds"])
    output_rows = []
    unavailable_states = {
        "UNKNOWN",
        "NOT_YET_OBSERVABLE",
        "INSUFFICIENT_HISTORY",
    }
    for index, row in evidence.iterrows():
        probabilities = {}
        supports = []
        confirmed = []
        supporting = []
        cause_support = {}
        for cause in CAUSES:
            _, support = _cause_probability(model, cause, row)
            cause_support[cause] = support
            supports.append(support)

        feature_row = features.loc[index]
        context_row = context.loc[index]
        exception = context_row.get("delivery_exception_code_asof")
        allocated = context_row.get("allocated_quantity", np.nan)
        ordered = context_row.get("ordered_quantity", np.nan)
        shipped = context_row.get("shipped_quantity_asof", np.nan)
        confirmed_subcauses = set()
        if (
            feature_row["no_inbound_before_ship_flag"] == 1
            and feature_row["allocation_ratio"] < 1
        ):
            confirmed_subcauses.add("procurement_timing_gap")
        if feature_row["allocation_ratio"] < 1:
            confirmed_subcauses.add("insufficient_inventory_allocation")
        if (
            feature_row["allocation_ratio"] >= 1
            and row["readiness_state"] == "READY_LATE"
        ):
            confirmed_subcauses.add("warehouse_processing_delay")
        if (
            pd.notna(shipped)
            and pd.notna(allocated)
            and pd.notna(ordered)
            and allocated >= ordered
            and shipped < allocated
        ):
            confirmed_subcauses.add("picking_packing_error")
        if (
            row["dc_capacity_state"] == "OVERLOADED"
            and (
                row["readiness_state"] == "READY_LATE"
                or row["pickup_execution_state"] == "LATE"
            )
        ):
            confirmed_subcauses.add("dc_capacity_overload")
        if (
            row["readiness_state"] == "READY_ON_TIME"
            and row["pickup_execution_state"] == "LATE"
        ):
            confirmed_subcauses.add("carrier_pickup_delay")
        if (
            feature_row["hours_to_promise_end"] < 0
            and feature_row["ship_vs_plan_hours"] <= 0
            and exception
            in {"CARRIER_DELAY", "VEHICLE_BREAKDOWN", "OTHER_TRANSIT_ISSUE"}
        ):
            confirmed_subcauses.add("in_transit_delay")
        if exception == "DAMAGED_OR_LOST_IN_TRANSIT":
            confirmed_subcauses.add("transit_damage_or_loss")
        if (
            feature_row["hours_to_promise_end"] < 0
            and exception
            in {
                "CUSTOMER_UNAVAILABLE",
                "CUSTOMER_RESCHEDULED",
                "APPOINTMENT_OR_ACCESS_ISSUE",
            }
        ):
            confirmed_subcauses.add("customer_caused_delivery_delay")
        if exception == "DELIVERY_REFUSED":
            confirmed_subcauses.add(
                "customer_refusal_partial_acceptance"
            )

        if row["inbound_timeliness_state"] == "AT_RISK":
            supporting.append("Relevant inbound supply is overdue or lacks slack")
        if row["vendor_reliability_state"] == "WEAK":
            supporting.append("Vendor reliability history is weak")
        if row["sku_shortage_history_state"] == "HIGH":
            supporting.append("SKU shortage history is elevated")
        if row["demand_pressure_state"] == "HIGH":
            supporting.append("SKU demand pressure is high")
        if row["dc_backlog_state"] in {"HIGH", "OVERLOADED"}:
            supporting.append("DC overdue backlog is elevated")
        if row["lane_reliability_state"] == "WEAK":
            supporting.append("Carrier-lane history is weak")
        if row["customer_delay_history_state"] == "HIGH":
            supporting.append("Customer delay history is elevated")

        subcause_probabilities = {}
        subcause_bayesian_probabilities = {}
        subcause_supports = {}
        subcause_statuses = {}
        for subcause, (display, cause) in SUBCAUSES.items():
            probability, subcause_support = _subcause_probability(
                model, subcause, cause, row
            )
            subcause_bayesian_probabilities[subcause] = probability
            subcause_supports[subcause] = subcause_support
            if subcause in confirmed_subcauses:
                probability = 1.0
                status = "Confirmed"
                confirmed.append(f"{display}: Confirmed")
            elif probability >= model["subcause_probable_thresholds"][subcause]:
                status = "Probable"
            else:
                status = "Unresolved"
            subcause_probabilities[subcause] = probability
            subcause_statuses[subcause] = status

        for cause in CAUSES:
            branch_subcauses = [
                subcause
                for subcause, (_, branch) in SUBCAUSES.items()
                if branch == cause
            ]
            probabilities[cause] = 1 - np.prod(
                [
                    1 - subcause_probabilities[subcause]
                    for subcause in branch_subcauses
                ]
            )

        outcome_probabilities = {}
        for outcome in ("time_failure", "full_failure"):
            probability = 0.0
            for combination in product((0, 1), repeat=5):
                combination_probability = 1.0
                for cause, state in zip(CAUSES, combination):
                    cause_probability = probabilities[cause]
                    combination_probability *= (
                        cause_probability if state else 1 - cause_probability
                    )
                cpt_entry = model["outcome_cpts"][outcome].get(combination)
                outcome_probability = (
                    cpt_entry["probability"]
                    if cpt_entry is not None
                    else model["outcome_priors"][outcome]
                )
                probability += combination_probability * outcome_probability
            outcome_probabilities[outcome] = probability

        evidence_values = [
            row[column]
            for columns in EVIDENCE_BY_CAUSE.values()
            for column in columns
        ]
        coverage = sum(
            value not in unavailable_states for value in evidence_values
        ) / len(evidence_values)
        historical_support = min(supports) if supports else 0.0
        disagreement = False
        if xgb_scores is not None:
            xgb_row = xgb_scores.loc[index]
            disagreement = (
                abs(xgb_row["time_risk"] - outcome_probabilities["time_failure"])
                > 0.35
                or abs(
                    xgb_row["full_risk"]
                    - outcome_probabilities["full_failure"]
                )
                > 0.35
            )
        if (
            confirmed
            and coverage >= 0.60
            and historical_support >= 30
            and not disagreement
        ):
            confidence = "High"
        elif coverage >= 0.40 and historical_support >= 10 and not disagreement:
            confidence = "Medium"
        else:
            confidence = "Low"
        ranked = sorted(
            probabilities, key=probabilities.get, reverse=True
        )
        pathway_confidences = {}
        for cause in CAUSES:
            cause_evidence = [
                row[column] for column in EVIDENCE_BY_CAUSE[cause]
            ]
            cause_coverage = sum(
                value not in unavailable_states for value in cause_evidence
            ) / len(cause_evidence)
            cause_confirmed = any(
                subcause in confirmed_subcauses
                for subcause, (_, branch) in SUBCAUSES.items()
                if branch == cause
            )
            if (
                cause_confirmed
                and cause_coverage >= 2 / 3
                and cause_support[cause] >= 30
            ):
                cause_confidence = "High"
            elif (
                probabilities[cause] >= 0.5
                and cause_coverage >= 2 / 3
                and cause_support[cause] >= 10
                and not disagreement
            ):
                cause_confidence = "Medium"
            else:
                cause_confidence = "Low"
            pathway_confidences[cause] = cause_confidence
        ranked_subcauses = sorted(
            subcause_probabilities,
            key=subcause_probabilities.get,
            reverse=True,
        )
        output_rows.append(
            {
                **{
                    f"{cause}_pathway_probability": probabilities[cause]
                    for cause in CAUSES
                },
                "bn_time_risk": outcome_probabilities["time_failure"],
                "bn_full_risk": outcome_probabilities["full_failure"],
                "top_probable_pathways": " · ".join(
                    CAUSE_DISPLAY[cause] for cause in ranked[:3]
                ),
                "confirmed_rule_evidence": (
                    " · ".join(confirmed) if confirmed else "None"
                ),
                "supporting_evidence": (
                    " · ".join(supporting) if supporting else "None"
                ),
                "top_probable_subcauses": " · ".join(
                    SUBCAUSES[subcause][0]
                    for subcause in ranked_subcauses[:5]
                ),
                **{
                    f"{subcause}_probability": probability
                    for subcause, probability in subcause_probabilities.items()
                },
                **{
                    f"{subcause}_bayesian_probability": probability
                    for subcause, probability in subcause_bayesian_probabilities.items()
                },
                **{
                    f"{subcause}_historical_support": support
                    for subcause, support in subcause_supports.items()
                },
                **{
                    f"{subcause}_status": status
                    for subcause, status in subcause_statuses.items()
                },
                **{
                    f"{cause}_pathway_confidence": confidence
                    for cause, confidence in pathway_confidences.items()
                },
                "evidence_coverage": coverage,
                "historical_support": historical_support,
                "pathway_confidence": confidence,
                "model_disagreement": disagreement,
            }
        )
    return pd.DataFrame(output_rows, index=features.index)
