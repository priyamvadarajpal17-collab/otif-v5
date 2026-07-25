from __future__ import annotations

from math import factorial
from typing import Callable

import numpy as np
import pandas as pd


PATHWAYS = ["vendor", "inventory", "dc", "transport", "customer"]
PATHWAY_DISPLAY = {
    "vendor": "Vendor / Procurement",
    "inventory": "Inventory Availability",
    "dc": "DC / Warehouse",
    "transport": "Transportation / Carrier",
    "customer": "Customer Delivery",
}
PATHWAY_FEATURES = {
    "vendor": [
        "inbound_coverage_ratio_before_ship",
        "no_inbound_before_ship_flag",
        "overdue_inbound_ratio",
        "earliest_inbound_slack_days",
        "relevant_vendor_count",
        "top_vendor_dependency_share",
        "weighted_vendor_late_rate_90d",
        "weighted_vendor_fill_rate_90d",
        "weighted_vendor_acceptance_rate_90d",
        "weighted_vendor_lead_time_cv_90d",
        "dominant_vendor_region_issue_rate_90d",
    ],
    "inventory": [
        "allocation_ratio",
        "sku_underallocation_rate_90d",
        "sku_dc_underallocation_rate_90d",
        "sku_full_failure_rate_90d",
        "sku_demand_velocity_30d",
        "sku_demand_acceleration_7d_vs_30d",
        "sku_top_vendor_share_180d",
    ],
    "dc": [
        "ready_event_observed",
        "ready_vs_plan_hours",
        "scheduled_workload_ratio_ship_day",
        "overdue_backlog_ratio_asof",
        "due_next_24h_capacity_ratio",
        "dc_processing_delay_rate_90d",
        "dc_avg_ready_delay_hours_90d",
        "dc_picking_packing_error_rate_90d",
        "dc_overload_day_rate_30d",
    ],
    "transport": [
        "ship_event_observed",
        "ship_vs_plan_hours",
        "transit_slack_consumed_ratio",
        "carrier_pickup_delay_rate_90d",
        "carrier_in_transit_delay_rate_90d",
        "lane_on_time_rate_90d",
        "carrier_damage_loss_rate_90d",
    ],
    "customer": [
        "customer_reschedule_rate_90d",
        "customer_unavailable_or_access_rate_90d",
        "customer_refusal_rate_90d",
    ],
}
EXPLICIT_HEALTHY_VALUES = {
    "no_inbound_before_ship_flag": 0.0,
    "overdue_inbound_ratio": 0.0,
    "allocation_ratio": 1.0,
}
EVENT_DEPENDENT_FEATURES = {
    "ready_event_observed",
    "ready_vs_plan_hours",
    "ship_event_observed",
    "ship_vs_plan_hours",
    "transit_slack_consumed_ratio",
}


def fit_healthy_references(
    model_frame: pd.DataFrame,
    success_mask: pd.Series,
) -> dict[str, dict[str, float]]:
    successful = model_frame.loc[success_mask].copy()
    references = {}
    global_medians = successful.median(numeric_only=True)
    for stage, stage_frame in successful.groupby("lifecycle_stage_asof"):
        stage_medians = stage_frame.median(numeric_only=True)
        references[stage] = {}
        for feature in {
            feature
            for features in PATHWAY_FEATURES.values()
            for feature in features
        }:
            if feature in EXPLICIT_HEALTHY_VALUES:
                value = EXPLICIT_HEALTHY_VALUES[feature]
            else:
                value = stage_medians.get(feature, np.nan)
                if (
                    pd.isna(value)
                    and feature not in EVENT_DEPENDENT_FEATURES
                ):
                    value = global_medians.get(feature, np.nan)
            if feature == "inbound_coverage_ratio_before_ship" and pd.notna(value):
                value = max(float(value), 1.0)
            references[stage][feature] = value
    return references


def _healthy_counterfactual(
    model_frame: pd.DataFrame,
    current_pathways: set[str],
    references: dict[str, dict[str, float]],
) -> pd.DataFrame:
    counterfactual = model_frame.copy()
    healthy_pathways = set(PATHWAYS) - current_pathways
    for pathway in healthy_pathways:
        for feature in PATHWAY_FEATURES[pathway]:
            for stage, row_index in model_frame.groupby(
                "lifecycle_stage_asof"
            ).groups.items():
                reference = references.get(stage, {}).get(feature, np.nan)
                counterfactual.loc[row_index, feature] = reference
    return counterfactual


def make_pathways_healthy(
    model_frame: pd.DataFrame,
    pathways_to_make_healthy: set[str],
    references: dict[str, dict[str, float]],
) -> pd.DataFrame:
    current_pathways = set(PATHWAYS) - pathways_to_make_healthy
    return _healthy_counterfactual(
        model_frame,
        current_pathways,
        references,
    )


def calculate_pathway_shapley(
    model_frame: pd.DataFrame,
    current_scores: pd.DataFrame,
    references: dict[str, dict[str, float]],
    score_function: Callable[[pd.DataFrame], dict[str, np.ndarray]],
) -> pd.DataFrame:
    scenario_scores = {}
    for mask in range(1 << len(PATHWAYS)):
        current_pathways = {
            pathway
            for position, pathway in enumerate(PATHWAYS)
            if mask & (1 << position)
        }
        scenario_scores[mask] = score_function(
            _healthy_counterfactual(
                model_frame,
                current_pathways,
                references,
            )
        )

    outputs = pd.DataFrame(index=model_frame.index)
    target_columns = {
        "time": "time_risk",
        "full": "full_risk",
        "overall": "overall_risk",
    }
    player_count = len(PATHWAYS)
    for target, current_column in target_columns.items():
        contributions = {}
        for position, pathway in enumerate(PATHWAYS):
            contribution = np.zeros(len(model_frame), dtype=float)
            pathway_bit = 1 << position
            for mask in range(1 << player_count):
                if mask & pathway_bit:
                    continue
                coalition_size = bin(mask).count("1")
                weight = (
                    factorial(coalition_size)
                    * factorial(player_count - coalition_size - 1)
                    / factorial(player_count)
                )
                contribution += weight * (
                    scenario_scores[mask | pathway_bit][target]
                    - scenario_scores[mask][target]
                )
            contributions[pathway] = contribution
            outputs[f"{target}_{pathway}_risk_contribution"] = contribution

        contribution_sum = sum(contributions.values())
        healthy_baseline = scenario_scores[0][target]
        model_current = scenario_scores[(1 << player_count) - 1][target]
        deterministic_residual = (
            current_scores[current_column].to_numpy() - model_current
        )
        outputs[f"{target}_baseline_unexplained_risk"] = healthy_baseline
        outputs[f"{target}_deterministic_override_residual"] = (
            deterministic_residual
        )
        positive = {
            pathway: np.clip(contribution, 0, None)
            for pathway, contribution in contributions.items()
        }
        positive_total = sum(positive.values())
        for pathway in PATHWAYS:
            outputs[f"{target}_{pathway}_attribution_share"] = np.divide(
                positive[pathway],
                positive_total,
                out=np.zeros_like(positive[pathway]),
                where=positive_total > 0,
            )
        reconstructed = (
            healthy_baseline
            + contribution_sum
            + deterministic_residual
        )
        outputs[f"{target}_reconciliation_error"] = (
            current_scores[current_column].to_numpy() - reconstructed
        )

    overall_contribution_columns = [
        f"overall_{pathway}_risk_contribution" for pathway in PATHWAYS
    ]
    outputs["dominant_attributed_pathway"] = (
        outputs[overall_contribution_columns]
        .clip(lower=0)
        .idxmax(axis=1)
        .str.replace("overall_", "", regex=False)
        .str.replace("_risk_contribution", "", regex=False)
        .map(PATHWAY_DISPLAY)
    )
    return outputs
