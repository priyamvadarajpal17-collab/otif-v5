from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import DMatrix, XGBClassifier

from bayesian_model import score_bayesian_network, train_bayesian_network
from feature_engineering import HISTORY_FEATURES, build_history_features
from pathway_shapley import (
    calculate_pathway_shapley,
    fit_healthy_references,
    make_pathways_healthy,
)
from rca_engine import RCA_CAUSES, derive_closed_order_rca


MODEL_VERSION = "otif-demo-2026-07-v1"
NUMERIC_FEATURES = [
    "order_age_hours",
    "hours_to_planned_ship",
    "hours_to_promise_end",
    "promise_window_width_hours",
    "planned_transport_buffer_hours",
    "log_ordered_quantity",
    "order_line_count",
    "allocation_ratio",
    "ready_event_observed",
    "ship_event_observed",
    "ready_vs_plan_hours",
    "ship_vs_plan_hours",
    *HISTORY_FEATURES,
]
CATEGORICAL_FEATURES = [
    "lifecycle_stage_asof",
    "sku_category",
    "uom",
]
FEATURE_NAMES = {
    "order_age_hours": "Order age",
    "hours_to_planned_ship": "Time to planned ship",
    "hours_to_promise_end": "Time to promise deadline",
    "promise_window_width_hours": "Promise window width",
    "planned_transport_buffer_hours": "Planned transport buffer",
    "log_ordered_quantity": "Order quantity",
    "order_line_count": "Order line count",
    "allocation_ratio": "Allocation coverage",
    "ready_event_observed": "Ready event observed",
    "ship_event_observed": "Shipment event observed",
    "ready_vs_plan_hours": "Ready timing versus plan",
    "ship_vs_plan_hours": "Shipment timing versus plan",
}


def _feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].fillna("UNKNOWN").astype(str)
    return pd.get_dummies(features, columns=CATEGORICAL_FEATURES, dtype=float)


def _classifier() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )


def _calibrated_probabilities(
    model: XGBClassifier,
    calibrator: LogisticRegression,
    features: pd.DataFrame,
) -> np.ndarray:
    raw = model.predict_proba(features)[:, 1]
    return calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]


def _recall_first_threshold(
    labels: pd.Series,
    probabilities: np.ndarray,
    weights: pd.Series,
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        labels,
        probabilities,
        sample_weight=weights,
    )
    beta_squared = 4
    f2 = (1 + beta_squared) * precision[:-1] * recall[:-1] / (
        beta_squared * precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(f2))])


def _evaluation_metrics(
    labels: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    weights: pd.Series,
) -> dict[str, float]:
    predictions = probabilities >= threshold
    return {
        "roc_auc": roc_auc_score(labels, probabilities, sample_weight=weights),
        "pr_auc": average_precision_score(
            labels, probabilities, sample_weight=weights
        ),
        "precision": precision_score(
            labels, predictions, sample_weight=weights, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, sample_weight=weights, zero_division=0
        ),
        "brier": brier_score_loss(
            labels, probabilities, sample_weight=weights
        ),
        "log_loss": log_loss(labels, probabilities, sample_weight=weights),
    }


def _metric_display_name(name: str) -> str:
    return {
        "roc_auc": "ROC AUC",
        "pr_auc": "PR AUC",
        "precision": "Precision",
        "recall": "Recall",
        "brier": "Brier",
        "log_loss": "Log Loss",
    }[name]


def _top_decile_capture(
    labels: pd.Series,
    probabilities: pd.Series,
    weights: pd.Series,
) -> float:
    count = max(1, int(np.ceil(len(probabilities) * 0.10)))
    top_index = probabilities.nlargest(count).index
    total_positives = float((labels * weights).sum())
    if total_positives == 0:
        return 0.0
    return float((labels.loc[top_index] * weights.loc[top_index]).sum()) / total_positives


def _calibration_bins(
    node: str,
    labels: pd.Series,
    probabilities: pd.Series,
    weights: pd.Series,
) -> list[dict]:
    bins = pd.qcut(probabilities, q=10, duplicates="drop")
    frame = pd.DataFrame(
        {
            "label": labels,
            "probability": probabilities,
            "weight": weights,
            "bin": bins,
        }
    ).dropna(subset=["bin"])
    rows = []
    for _, group in frame.groupby("bin", observed=True):
        support = group["weight"].sum()
        rows.append(
            {
                "Node": node,
                "Mean predicted": float(
                    (group["probability"] * group["weight"]).sum() / support
                ),
                "Observed rate": float(
                    (group["label"] * group["weight"]).sum() / support
                ),
                "Weighted support": float(support),
            }
        )
    return rows


def _threshold_capacity_table(
    labels: pd.Series,
    probabilities: pd.Series,
    order_dates: pd.Series,
    learned_threshold: float,
) -> pd.DataFrame:
    span_days = max(
        1,
        int((order_dates.max() - order_dates.min()).days) + 1,
    )
    rows = []
    for label, threshold in [
        ("Model-selected", learned_threshold),
        ("35%", 0.35),
        ("50%", 0.50),
        ("70%", 0.70),
        ("90%", 0.90),
    ]:
        predictions = probabilities >= threshold
        alert_count = int(predictions.sum())
        rows.append(
            {
                "Threshold option": label,
                "Threshold": threshold,
                "Recall": recall_score(
                    labels, predictions, zero_division=0
                ),
                "Precision": precision_score(
                    labels, predictions, zero_division=0
                ),
                "Test alerts": alert_count,
                "Alert share": alert_count / len(labels),
                "Alerts / day": alert_count / span_days,
            }
        )
    return pd.DataFrame(rows)


def _active_scoring_frame(
    active: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    ready_observed = active["ready_to_ship_datetime"].notna() & (
        active["ready_to_ship_datetime"] <= as_of
    )
    ship_observed = active["actual_ship_datetime"].notna() & (
        active["actual_ship_datetime"] <= as_of
    )
    lifecycle = np.select(
        [ship_observed, ready_observed, active["allocated_quantity"].gt(0)],
        ["Shipped", "Ready to Ship", "Allocated"],
        default="Open",
    )
    ready_asof = active["ready_to_ship_datetime"].where(ready_observed)
    ship_asof = active["actual_ship_datetime"].where(ship_observed)
    ordered = active["ordered_quantity"].replace(0, pd.NA)

    return pd.DataFrame(
        {
            "order_age_hours": (
                as_of - active["order_datetime"]
            ).dt.total_seconds()
            / 3600,
            "hours_to_planned_ship": (
                active["planned_ship_datetime"] - as_of
            ).dt.total_seconds()
            / 3600,
            "hours_to_promise_end": (
                active["promised_window_end"] - as_of
            ).dt.total_seconds()
            / 3600,
            "promise_window_width_hours": (
                active["promised_window_end"] - active["promised_window_start"]
            ).dt.total_seconds()
            / 3600,
            "planned_transport_buffer_hours": (
                active["promised_window_end"] - active["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "log_ordered_quantity": np.log1p(active["ordered_quantity"]),
            "order_line_count": active.groupby("order_id")[
                "order_line_id"
            ].transform("nunique"),
            "allocation_ratio": active["allocated_quantity"] / ordered,
            "ready_event_observed": ready_observed.astype(int),
            "ship_event_observed": ship_observed.astype(int),
            "ready_vs_plan_hours": (
                ready_asof - active["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "ship_vs_plan_hours": (
                ship_asof - active["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "lifecycle_stage_asof": lifecycle,
            "sku_category": active["category"],
            "uom": active["uom"],
        },
        index=active.index,
    )


def _snapshot_scoring_frame(snapshots: pd.DataFrame) -> pd.DataFrame:
    as_of = snapshots["as_of_datetime"]
    ready_observed = snapshots["ready_to_ship_datetime_asof"].notna() & (
        snapshots["ready_to_ship_datetime_asof"] <= as_of
    )
    ship_observed = snapshots["actual_ship_datetime_asof"].notna() & (
        snapshots["actual_ship_datetime_asof"] <= as_of
    )
    ready_asof = snapshots["ready_to_ship_datetime_asof"].where(ready_observed)
    ship_asof = snapshots["actual_ship_datetime_asof"].where(ship_observed)
    lifecycle = np.select(
        [ship_observed, ready_observed, snapshots["allocated_quantity"].gt(0)],
        ["Shipped", "Ready to Ship", "Allocated"],
        default="Open",
    )
    line_counts = (
        snapshots[["order_id", "order_line_id"]]
        .drop_duplicates()
        .groupby("order_id")["order_line_id"]
        .nunique()
    )
    ordered = snapshots["ordered_quantity"].replace(0, pd.NA)

    return pd.DataFrame(
        {
            "order_age_hours": (
                as_of - snapshots["order_datetime"]
            ).dt.total_seconds()
            / 3600,
            "hours_to_planned_ship": (
                snapshots["planned_ship_datetime"] - as_of
            ).dt.total_seconds()
            / 3600,
            "hours_to_promise_end": (
                snapshots["promised_window_end"] - as_of
            ).dt.total_seconds()
            / 3600,
            "promise_window_width_hours": (
                snapshots["promised_window_end"]
                - snapshots["promised_window_start"]
            ).dt.total_seconds()
            / 3600,
            "planned_transport_buffer_hours": (
                snapshots["promised_window_end"]
                - snapshots["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "log_ordered_quantity": np.log1p(snapshots["ordered_quantity"]),
            "order_line_count": snapshots["order_id"].map(line_counts),
            "allocation_ratio": snapshots["allocated_quantity"] / ordered,
            "ready_event_observed": ready_observed.astype(int),
            "ship_event_observed": ship_observed.astype(int),
            "ready_vs_plan_hours": (
                ready_asof - snapshots["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "ship_vs_plan_hours": (
                ship_asof - snapshots["planned_ship_datetime"]
            ).dt.total_seconds()
            / 3600,
            "lifecycle_stage_asof": lifecycle,
            "sku_category": snapshots["category"],
            "uom": snapshots["uom"],
        },
        index=snapshots.index,
    )


def _active_context_frame(
    active: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    ship_observed = active["actual_ship_datetime"].notna() & (
        active["actual_ship_datetime"] <= as_of
    )
    ordered = active["ordered_quantity"].replace(0, pd.NA)
    return pd.DataFrame(
        {
            "as_of_datetime": as_of,
            "sku_id": active["sku_id"],
            "dc_id": active["dc_id"],
            "customer_id": active["customer_id"],
            "destination_pincode": active["destination_pincode"],
            "planned_ship_datetime": active["planned_ship_datetime"],
            "promised_window_end": active["promised_window_end"],
            "allocation_ratio": active["allocated_quantity"] / ordered,
            "actual_ship_datetime_asof": active["actual_ship_datetime"].where(
                ship_observed
            ),
            "carrier_id_asof": active["carrier_id"].where(ship_observed),
            "delivery_exception_code_asof": active[
                "delivery_exception_code"
            ],
            "ordered_quantity": active["ordered_quantity"],
            "allocated_quantity": active["allocated_quantity"],
            "shipped_quantity_asof": active["shipped_quantity"].where(
                ship_observed
            ),
        },
        index=active.index,
    )


def _snapshot_context_frame(snapshots: pd.DataFrame) -> pd.DataFrame:
    ordered = snapshots["ordered_quantity"].replace(0, pd.NA)
    return pd.DataFrame(
        {
            "as_of_datetime": snapshots["as_of_datetime"],
            "sku_id": snapshots["sku_id"],
            "dc_id": snapshots["dc_id"],
            "customer_id": snapshots["customer_id"],
            "destination_pincode": snapshots["destination_pincode"],
            "planned_ship_datetime": snapshots["planned_ship_datetime"],
            "promised_window_end": snapshots["promised_window_end"],
            "allocation_ratio": snapshots["allocated_quantity"] / ordered,
            "actual_ship_datetime_asof": snapshots["actual_ship_datetime_asof"],
            "carrier_id_asof": snapshots["carrier_id_asof"],
            "delivery_exception_code_asof": snapshots[
                "delivery_exception_code_asof"
            ],
            "snapshot_stage": snapshots["snapshot_stage"],
            "ordered_quantity": snapshots["ordered_quantity"],
            "allocated_quantity": snapshots["allocated_quantity"],
            "shipped_quantity_asof": snapshots["shipped_quantity_asof"],
        },
        index=snapshots.index,
    )


def _history_features(
    context: pd.DataFrame,
    sources: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    return build_history_features(
        context,
        sources["orders"],
        sources["purchase_orders"],
        sources["vendors"],
        sources["distribution_centers"],
    )


def _friendly_feature_name(name: str) -> str:
    if name in FEATURE_NAMES:
        return FEATURE_NAMES[name]
    prefixes = {
        "lifecycle_stage_asof_": "Lifecycle: ",
        "sku_category_": "SKU category: ",
        "uom_": "Unit of measure: ",
    }
    for prefix, label in prefixes.items():
        if name.startswith(prefix):
            return f"{label}{name.removeprefix(prefix)}"
    return name.replace("_", " ").title()


def _top_shap_features(
    model: XGBClassifier,
    features: pd.DataFrame,
    limit: int = 4,
) -> list[str]:
    contributions = model.get_booster().predict(
        DMatrix(features),
        pred_contribs=True,
    )[:, :-1]
    names = np.array(
        [_friendly_feature_name(name) for name in features.columns]
    )
    summaries = []
    for row in contributions:
        positive = np.where(row > 0)[0]
        candidates = positive if len(positive) else np.arange(len(row))
        ranked = candidates[np.argsort(np.abs(row[candidates]))[::-1]][:limit]
        summaries.append(" · ".join(names[ranked]))
    return summaries


def train_risk_models(data_dir: Path) -> dict:
    snapshots = pd.read_excel(
        data_dir / "historical_order_snapshots.xlsx",
        sheet_name="historical_snapshots",
        skiprows=3,
    )
    skus = pd.read_excel(data_dir / "sku_master.xlsx")
    orders = pd.read_excel(data_dir / "orders_shipment.xlsx")
    purchase_orders = pd.read_excel(data_dir / "vendor_po_data.xlsx")
    vendors = pd.read_excel(data_dir / "vendors_master.xlsx")
    distribution_centers = pd.read_excel(data_dir / "dc_master.xlsx")
    snapshots = snapshots.merge(skus[["sku_id", "category", "uom"]], on="sku_id")
    for column in [
        "as_of_datetime",
        "order_datetime",
        "promised_window_start",
        "promised_window_end",
        "planned_ship_datetime",
        "ready_to_ship_datetime_asof",
        "actual_ship_datetime_asof",
    ]:
        snapshots[column] = pd.to_datetime(snapshots[column])
    for column in [
        "order_datetime",
        "promised_window_start",
        "promised_window_end",
        "planned_ship_datetime",
        "ready_to_ship_datetime",
        "actual_ship_datetime",
        "actual_delivery_datetime",
    ]:
        orders[column] = pd.to_datetime(orders[column])
    for column in [
        "po_raised_date",
        "promised_delivery_date",
        "actual_delivery_date",
    ]:
        purchase_orders[column] = pd.to_datetime(purchase_orders[column])
    sources = {
        "orders": orders,
        "purchase_orders": purchase_orders,
        "vendors": vendors,
        "distribution_centers": distribution_centers,
    }
    model_frame = pd.concat(
        [
            _snapshot_scoring_frame(snapshots),
            _history_features(_snapshot_context_frame(snapshots), sources),
        ],
        axis=1,
    )
    features = _feature_frame(model_frame)

    order_dates = (
        snapshots[["order_id", "order_datetime"]]
        .drop_duplicates("order_id")
        .sort_values("order_datetime")
    )
    train_end = int(len(order_dates) * 0.70)
    calibration_end = int(len(order_dates) * 0.85)
    train_orders = set(order_dates.iloc[:train_end]["order_id"])
    calibration_orders = set(
        order_dates.iloc[train_end:calibration_end]["order_id"]
    )
    train_mask = snapshots["order_id"].isin(train_orders)
    calibration_mask = snapshots["order_id"].isin(calibration_orders)
    test_mask = ~(train_mask | calibration_mask)
    feature_bounds = {
        feature: (
            model_frame.loc[train_mask, feature].quantile(0.01),
            model_frame.loc[train_mask, feature].quantile(0.99),
        )
        for feature in NUMERIC_FEATURES
    }

    rca = derive_closed_order_rca(
        orders,
        purchase_orders,
        distribution_centers,
    ).set_index("order_line_id")
    snapshot_rca = snapshots["order_line_id"].map(rca.to_dict("index"))
    rca_rows = pd.DataFrame(snapshot_rca.tolist(), index=snapshots.index)
    bayesian_labels = pd.DataFrame(
        {
            "vendor_cause": rca_rows[
                [
                    "vendor_late_delivery",
                    "vendor_short_delivery",
                    "vendor_quality_rejection",
                    "procurement_timing_gap",
                ]
            ].max(axis=1),
            "inventory_cause": rca_rows[
                "insufficient_inventory_allocation"
            ],
            "dc_cause": rca_rows[
                [
                    "warehouse_processing_delay",
                    "picking_packing_error",
                    "dc_capacity_overload",
                ]
            ].max(axis=1),
            "transport_cause": rca_rows[
                [
                    "carrier_pickup_delay",
                    "in_transit_delay",
                    "transit_damage_or_loss",
                ]
            ].max(axis=1),
            "customer_cause": rca_rows[
                [
                    "customer_caused_delivery_delay",
                    "customer_refusal_partial_acceptance",
                ]
            ].max(axis=1),
            "time_failure": snapshots["time_failure"],
            "full_failure": snapshots["full_failure"],
            "rca_unresolved": rca_rows["rca_unresolved"],
            **{
                cause: rca_rows[cause]
                for cause in RCA_CAUSES
            },
        },
        index=snapshots.index,
    )
    bayesian_context = _snapshot_context_frame(snapshots)
    bayesian_network = train_bayesian_network(
        model_frame.loc[train_mask],
        bayesian_context.loc[train_mask],
        bayesian_labels.loc[train_mask],
        snapshots.loc[train_mask, "snapshot_weight"],
    )

    models = {}
    calibrators = {}
    thresholds = {}
    metrics = {}
    validation_rows = []
    test_predictions = {}
    snapshots["overall_failure"] = (
        snapshots["time_failure"].eq(1) | snapshots["full_failure"].eq(1)
    ).astype(int)
    healthy_references = fit_healthy_references(
        model_frame.loc[train_mask],
        snapshots.loc[train_mask, "overall_failure"].eq(0),
    )
    explanation_benchmarks = (
        model_frame.loc[
            train_mask
            & snapshots["overall_failure"].eq(0)
        ]
        .groupby("lifecycle_stage_asof")
        .median(numeric_only=True)
        .to_dict(orient="index")
    )
    for target in ("time_failure", "full_failure", "overall_failure"):
        model = _classifier()
        model.fit(
            features.loc[train_mask],
            snapshots.loc[train_mask, target],
            sample_weight=snapshots.loc[train_mask, "snapshot_weight"],
        )
        calibration_raw = model.predict_proba(features.loc[calibration_mask])[:, 1]
        calibrator = LogisticRegression(random_state=42)
        calibrator.fit(
            calibration_raw.reshape(-1, 1),
            snapshots.loc[calibration_mask, target],
            sample_weight=snapshots.loc[calibration_mask, "snapshot_weight"],
        )
        calibration_probabilities = calibrator.predict_proba(
            calibration_raw.reshape(-1, 1)
        )[:, 1]
        threshold = _recall_first_threshold(
            snapshots.loc[calibration_mask, target],
            calibration_probabilities,
            snapshots.loc[calibration_mask, "snapshot_weight"],
        )
        test_probabilities = _calibrated_probabilities(
            model,
            calibrator,
            features.loc[test_mask],
        )
        test_predictions[target] = test_probabilities
        target_metrics = _evaluation_metrics(
            snapshots.loc[test_mask, target],
            test_probabilities,
            threshold,
            snapshots.loc[test_mask, "snapshot_weight"],
        )
        metrics.update(
            {
                f"{target}_{name}": value
                for name, value in target_metrics.items()
            }
        )
        metrics[f"{target}_threshold"] = threshold
        validation_rows.append(
            {
                "Outcome": target.replace("_", " ").title(),
                "Stage": "All stages",
                "Threshold": threshold,
                **{
                    _metric_display_name(name): value
                    for name, value in target_metrics.items()
                },
            }
        )
        for stage in sorted(snapshots.loc[test_mask, "snapshot_stage"].unique()):
            stage_mask = test_mask & snapshots["snapshot_stage"].eq(stage)
            stage_labels = snapshots.loc[stage_mask, target]
            if stage_labels.nunique() < 2:
                continue
            stage_probabilities = _calibrated_probabilities(
                model,
                calibrator,
                features.loc[stage_mask],
            )
            stage_metrics = _evaluation_metrics(
                stage_labels,
                stage_probabilities,
                threshold,
                snapshots.loc[stage_mask, "snapshot_weight"],
            )
            validation_rows.append(
                {
                    "Outcome": target.replace("_", " ").title(),
                    "Stage": stage.replace("_", " ").title(),
                    "Threshold": threshold,
                    **{
                        _metric_display_name(name): value
                        for name, value in stage_metrics.items()
                    },
                }
            )
        models[target] = model
        calibrators[target] = calibrator
        thresholds[target] = threshold

    xgb_test_scores = pd.DataFrame(
        {
            "time_risk": test_predictions["time_failure"],
            "full_risk": test_predictions["full_failure"],
        },
        index=snapshots.index[test_mask],
    )
    bayesian_test_scores = score_bayesian_network(
        bayesian_network,
        model_frame.loc[test_mask],
        bayesian_context.loc[test_mask],
        xgb_test_scores,
    )
    bayesian_validation_rows = []
    bayesian_calibration_rows = []
    node_mapping = {
        "Vendor / Procurement Cause": (
            "vendor_cause",
            "vendor_pathway_probability",
            True,
        ),
        "Inventory Availability Cause": (
            "inventory_cause",
            "inventory_pathway_probability",
            True,
        ),
        "DC / Warehouse Cause": (
            "dc_cause",
            "dc_pathway_probability",
            True,
        ),
        "Transportation / Carrier Cause": (
            "transport_cause",
            "transport_pathway_probability",
            True,
        ),
        "Customer Delivery Cause": (
            "customer_cause",
            "customer_pathway_probability",
            True,
        ),
        "Bayesian Time Failure": (
            "time_failure",
            "bn_time_risk",
            False,
        ),
        "Bayesian Full Failure": (
            "full_failure",
            "bn_full_risk",
            False,
        ),
    }
    for node, (label_column, probability_column, exclude_unresolved) in node_mapping.items():
        evaluation_mask = test_mask.copy()
        if exclude_unresolved:
            evaluation_mask &= bayesian_labels["rca_unresolved"].eq(0)
        evaluation_index = snapshots.index[evaluation_mask]
        labels = bayesian_labels.loc[evaluation_index, label_column]
        probabilities = bayesian_test_scores.loc[
            evaluation_index, probability_column
        ]
        weights = snapshots.loc[evaluation_index, "snapshot_weight"]
        node_metrics = _evaluation_metrics(
            labels,
            probabilities.to_numpy(),
            0.5,
            weights,
        )
        bayesian_validation_rows.append(
            {
                "Node": node,
                "Stage": "All stages",
                **{
                    _metric_display_name(name): value
                    for name, value in node_metrics.items()
                },
                "Top-decile capture": _top_decile_capture(
                    labels, probabilities, weights
                ),
            }
        )
        bayesian_calibration_rows.extend(
            _calibration_bins(node, labels, probabilities, weights)
        )
        for stage in sorted(snapshots.loc[evaluation_index, "snapshot_stage"].unique()):
            stage_index = evaluation_index[
                snapshots.loc[evaluation_index, "snapshot_stage"].eq(stage)
            ]
            stage_labels = bayesian_labels.loc[stage_index, label_column]
            if stage_labels.nunique() < 2:
                continue
            stage_probabilities = bayesian_test_scores.loc[
                stage_index, probability_column
            ]
            stage_weights = snapshots.loc[stage_index, "snapshot_weight"]
            stage_metrics = _evaluation_metrics(
                stage_labels,
                stage_probabilities.to_numpy(),
                0.5,
                stage_weights,
            )
            bayesian_validation_rows.append(
                {
                    "Node": node,
                    "Stage": stage.replace("_", " ").title(),
                    **{
                        _metric_display_name(name): value
                        for name, value in stage_metrics.items()
                    },
                    "Top-decile capture": _top_decile_capture(
                        stage_labels, stage_probabilities, stage_weights
                    ),
                }
            )
    bayesian_disagreement_rate = float(
        (
            bayesian_test_scores["model_disagreement"]
            * snapshots.loc[test_mask, "snapshot_weight"]
        ).sum()
        / snapshots.loc[test_mask, "snapshot_weight"].sum()
    )
    test_index = snapshots.index[test_mask]
    latest_test_index = (
        snapshots.loc[test_index]
        .sort_values("as_of_datetime")
        .groupby("order_id")
        .tail(1)
        .index
    )
    overall_test_probabilities = pd.Series(
        test_predictions["overall_failure"],
        index=test_index,
    ).loc[latest_test_index]
    threshold_capacity = _threshold_capacity_table(
        snapshots.loc[latest_test_index, "overall_failure"],
        overall_test_probabilities,
        snapshots.loc[latest_test_index, "order_datetime"],
        thresholds["overall_failure"],
    )
    confusion_rows = []
    for target in ("time_failure", "full_failure", "overall_failure"):
        probabilities = pd.Series(
            test_predictions[target],
            index=test_index,
        ).loc[latest_test_index]
        labels = snapshots.loc[latest_test_index, target].astype(int)
        predictions = probabilities.ge(thresholds[target])
        confusion_rows.append(
            {
                "Outcome": target.replace("_", " ").title(),
                "True positive": int((predictions & labels.eq(1)).sum()),
                "False positive": int((predictions & labels.eq(0)).sum()),
                "True negative": int((~predictions & labels.eq(0)).sum()),
                "False negative": int((~predictions & labels.eq(1)).sum()),
                "Threshold": thresholds[target],
                "Test orders": len(labels),
                "Positive class share": labels.mean(),
            }
        )
    confusion_matrices = pd.DataFrame(confusion_rows)

    drift_rows = []
    for feature in NUMERIC_FEATURES:
        train_values = model_frame.loc[train_mask, feature].dropna()
        test_values = model_frame.loc[test_mask, feature].dropna()
        train_std = train_values.std()
        standardized_shift = (
            abs(test_values.mean() - train_values.mean()) / train_std
            if pd.notna(train_std) and train_std > 0
            else 0
        )
        drift_rows.append(
            {
                "Feature": _friendly_feature_name(feature),
                "Training mean": train_values.mean(),
                "Test mean": test_values.mean(),
                "Standardized shift": standardized_shift,
                "Status": (
                    "Review"
                    if standardized_shift >= 0.50
                    else (
                        "Watch"
                        if standardized_shift >= 0.25
                        else "Stable"
                    )
                ),
            }
        )
    feature_drift = pd.DataFrame(drift_rows).sort_values(
        "Standardized shift",
        ascending=False,
    )

    historical_trajectories = snapshots[
        [
            "order_id",
            "order_line_id",
            "snapshot_id",
            "snapshot_stage",
            "as_of_datetime",
            "promised_window_end",
            "time_failure",
            "full_failure",
        ]
    ].copy()
    for target, output in {
        "time_failure": "time_probability",
        "full_failure": "full_probability",
        "overall_failure": "overall_probability",
    }.items():
        historical_trajectories[output] = _calibrated_probabilities(
            models[target],
            calibrators[target],
            features,
        )

    return {
        "models": models,
        "calibrators": calibrators,
        "thresholds": thresholds,
        "metrics": metrics,
        "validation": pd.DataFrame(validation_rows),
        "bayesian_validation": pd.DataFrame(bayesian_validation_rows),
        "bayesian_calibration": pd.DataFrame(bayesian_calibration_rows),
        "bayesian_disagreement_rate": bayesian_disagreement_rate,
        "threshold_capacity": threshold_capacity,
        "confusion_matrices": confusion_matrices,
        "feature_drift": feature_drift,
        "historical_trajectories": historical_trajectories,
        "feature_columns": features.columns.tolist(),
        "training_snapshots": int(train_mask.sum()),
        "calibration_snapshots": int(calibration_mask.sum()),
        "test_snapshots": int(test_mask.sum()),
        "model_feature_count": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "source_feature_coverage": model_frame[
            [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
        ]
        .notna()
        .mean()
        .to_dict(),
        "feature_bounds": feature_bounds,
        "bayesian_network": bayesian_network,
        "healthy_references": healthy_references,
        "explanation_benchmarks": explanation_benchmarks,
        "sources": sources,
        "model_version": MODEL_VERSION,
        "model_fit_timestamp": pd.Timestamp.now(tz="UTC"),
    }


def score_active_orders(
    active: pd.DataFrame,
    model_bundle: dict,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    active_context = _active_context_frame(active, as_of)
    model_frame = pd.concat(
        [
            _active_scoring_frame(active, as_of),
            _history_features(
                active_context,
                model_bundle["sources"],
            ),
        ],
        axis=1,
    )
    features = _feature_frame(model_frame).reindex(
        columns=model_bundle["feature_columns"],
        fill_value=0,
    )

    scored = active.copy()
    ood_flags = pd.DataFrame(False, index=model_frame.index, columns=NUMERIC_FEATURES)
    for feature, (lower, upper) in model_bundle["feature_bounds"].items():
        if pd.notna(lower) and pd.notna(upper):
            ood_flags[feature] = model_frame[feature].lt(lower) | model_frame[
                feature
            ].gt(upper)
    scored["out_of_distribution_feature_count"] = ood_flags.sum(axis=1)
    scored["out_of_distribution_features"] = ood_flags.apply(
        lambda row: " · ".join(
            _friendly_feature_name(feature)
            for feature in row.index[row]
        )
        or "None",
        axis=1,
    )
    for target, output in {
        "time_failure": "time_risk",
        "full_failure": "full_risk",
        "overall_failure": "overall_risk",
    }.items():
        scored[output] = _calibrated_probabilities(
            model_bundle["models"][target],
            model_bundle["calibrators"][target],
            features,
        )
    scored["model_time_probability"] = scored["time_risk"]
    scored["model_full_probability"] = scored["full_risk"]
    scored["model_overall_probability"] = scored["overall_risk"]
    scored["current_time_failure_confirmed"] = model_frame[
        "hours_to_promise_end"
    ].lt(0)
    scored.loc[model_frame["hours_to_promise_end"] < 0, "time_risk"] = 1.0
    scored.loc[model_frame["hours_to_promise_end"] < 0, "overall_risk"] = 1.0
    scored["time_alert"] = (
        scored["time_risk"] >= model_bundle["thresholds"]["time_failure"]
    )
    scored["full_alert"] = (
        scored["full_risk"] >= model_bundle["thresholds"]["full_failure"]
    )
    scored["overall_alert"] = (
        scored["overall_risk"] >= model_bundle["thresholds"]["overall_failure"]
    )
    scored["priority_risk"] = scored["overall_risk"]
    scored["risk_tier"] = np.select(
        [
            scored[["time_alert", "full_alert", "overall_alert"]].any(axis=1),
            scored["overall_risk"] >= 0.4,
        ],
        ["High", "Medium"],
        default="Low",
    )
    scored["value_at_risk"] = scored["overall_risk"] * scored["order_value"]
    scored["top_shap_time_features"] = _top_shap_features(
        model_bundle["models"]["time_failure"],
        features,
    )
    scored["top_shap_full_features"] = _top_shap_features(
        model_bundle["models"]["full_failure"],
        features,
    )
    scored["model_version"] = model_bundle["model_version"]
    scored["scoring_datetime"] = as_of
    for column in [
        "scheduled_workload_ratio_ship_day",
        "overdue_backlog_ratio_asof",
        "due_next_24h_capacity_ratio",
        "lane_on_time_rate_90d",
    ]:
        scored[column] = model_frame[column]
    def score_counterfactual(
        counterfactual_frame: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        counterfactual_features = _feature_frame(counterfactual_frame).reindex(
            columns=model_bundle["feature_columns"],
            fill_value=0,
        )
        return {
            target: _calibrated_probabilities(
                model_bundle["models"][f"{target}_failure"],
                model_bundle["calibrators"][f"{target}_failure"],
                counterfactual_features,
            )
            for target in ("time", "full", "overall")
        }

    pathway_attribution = calculate_pathway_shapley(
        model_frame,
        scored[["time_risk", "full_risk", "overall_risk"]],
        model_bundle["healthy_references"],
        score_counterfactual,
    )
    scored = scored.join(pathway_attribution)
    bayesian_scores = score_bayesian_network(
        model_bundle["bayesian_network"],
        model_frame,
        active_context,
        scored[["time_risk", "full_risk"]],
    )
    scored = scored.join(bayesian_scores)
    scored["attribution_confidence"] = "Medium"
    scored.loc[
        scored["model_disagreement"]
        | scored["pathway_confidence"].eq("Low")
        | scored["out_of_distribution_feature_count"].ge(3),
        "attribution_confidence",
    ] = "Low"
    scored.loc[
        scored["pathway_confidence"].eq("High")
        & scored["out_of_distribution_feature_count"].eq(0)
        & ~scored["model_disagreement"],
        "attribution_confidence",
    ] = "High"
    return scored


def explain_active_order(
    order: pd.DataFrame,
    model_bundle: dict,
    as_of: pd.Timestamp,
    target: str,
) -> pd.DataFrame:
    model_frame = pd.concat(
        [
            _active_scoring_frame(order, as_of),
            _history_features(
                _active_context_frame(order, as_of),
                model_bundle["sources"],
            ),
        ],
        axis=1,
    )
    features = _feature_frame(model_frame).reindex(
        columns=model_bundle["feature_columns"],
        fill_value=0,
    )
    contributions = model_bundle["models"][target].get_booster().predict(
        DMatrix(features),
        pred_contribs=True,
    )[0][:-1]
    positive = np.where(contributions > 0)[0]
    negative = np.where(contributions < 0)[0]
    selected = list(
        positive[np.argsort(contributions[positive])[::-1]][:4]
    ) + list(
        negative[np.argsort(contributions[negative])][:2]
    )
    stage = model_frame.iloc[0]["lifecycle_stage_asof"]
    benchmarks = model_bundle["explanation_benchmarks"].get(stage, {})
    rows = []
    for position in selected:
        encoded_name = model_bundle["feature_columns"][position]
        source_name = (
            encoded_name if encoded_name in model_frame.columns else None
        )
        if source_name:
            actual_value = model_frame.iloc[0][source_name]
            benchmark = benchmarks.get(source_name, np.nan)
        else:
            actual_value = features.iloc[0][encoded_name]
            benchmark = np.nan
        rows.append(
            {
                "Factor": _friendly_feature_name(encoded_name),
                "Actual value": actual_value,
                "Healthy benchmark": benchmark,
                "Direction": (
                    "Risk driver"
                    if contributions[position] > 0
                    else "Protective"
                ),
                "Model impact": contributions[position],
            }
        )
    return pd.DataFrame(rows)


def estimate_post_action_risk(
    order: pd.DataFrame,
    model_bundle: dict,
    as_of: pd.Timestamp,
    pathway: str,
) -> float:
    active_context = _active_context_frame(order, as_of)
    model_frame = pd.concat(
        [
            _active_scoring_frame(order, as_of),
            _history_features(active_context, model_bundle["sources"]),
        ],
        axis=1,
    )
    counterfactual = make_pathways_healthy(
        model_frame,
        {pathway},
        model_bundle["healthy_references"],
    )
    features = _feature_frame(counterfactual).reindex(
        columns=model_bundle["feature_columns"],
        fill_value=0,
    )
    return float(
        _calibrated_probabilities(
            model_bundle["models"]["overall_failure"],
            model_bundle["calibrators"]["overall_failure"],
            features,
        )[0]
    )
