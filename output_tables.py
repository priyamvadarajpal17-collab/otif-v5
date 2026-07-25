from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PATHWAY_COLUMNS = {
    "vendor_attributed_exposure": "Vendor / Procurement attributed exposure",
    "inventory_attributed_exposure": "Inventory Availability attributed exposure",
    "dc_attributed_exposure": "DC / Warehouse attributed exposure",
    "transport_attributed_exposure": "Transportation / Carrier attributed exposure",
    "customer_attributed_exposure": "Customer Delivery attributed exposure",
}


def build_open_order_predictions(active: pd.DataFrame) -> pd.DataFrame:
    baseline_share = np.divide(
        active["overall_baseline_unexplained_risk"],
        active["overall_risk"],
        out=np.zeros(len(active), dtype=float),
        where=active["overall_risk"].to_numpy() > 0,
    )
    predictions = pd.DataFrame(
        {
            "order_id": active["order_id"],
            "order_line_id": active["order_line_id"],
            "snapshot_datetime": active["scoring_datetime"],
            "lifecycle_stage": active["order_status"],
            "xgb_time_probability": active["model_time_probability"],
            "xgb_full_probability": active["model_full_probability"],
            "calibrated_otif_probability": active[
                "model_overall_probability"
            ],
            "current_time_failure_confirmed": active[
                "current_time_failure_confirmed"
            ],
            "current_otif_exposure": active["overall_risk"],
            "bn_vendor_probability": active["vendor_pathway_probability"],
            "bn_inventory_probability": active[
                "inventory_pathway_probability"
            ],
            "bn_dc_probability": active["dc_pathway_probability"],
            "bn_transport_probability": active[
                "transport_pathway_probability"
            ],
            "bn_customer_probability": active[
                "customer_pathway_probability"
            ],
            "bn_time_probability": active["bn_time_risk"],
            "bn_full_probability": active["bn_full_risk"],
            "vendor_attribution_share": active[
                "overall_vendor_attribution_share"
            ],
            "inventory_attribution_share": active[
                "overall_inventory_attribution_share"
            ],
            "dc_attribution_share": active["overall_dc_attribution_share"],
            "transport_attribution_share": active[
                "overall_transport_attribution_share"
            ],
            "customer_attribution_share": active[
                "overall_customer_attribution_share"
            ],
            "baseline_unexplained_share": baseline_share,
            "deterministic_override_share": np.divide(
                active["overall_deterministic_override_residual"],
                active["overall_risk"],
                out=np.zeros(len(active), dtype=float),
                where=active["overall_risk"].to_numpy() > 0,
            ),
            "top_shap_time_features": active["top_shap_time_features"],
            "top_shap_full_features": active["top_shap_full_features"],
            "confirmed_rules": active["confirmed_rule_evidence"],
            "supporting_evidence": active["supporting_evidence"],
            "evidence_coverage": active["evidence_coverage"],
            "historical_support": active["historical_support"],
            "model_disagreement_flag": active["model_disagreement"],
            "overall_confidence": active["pathway_confidence"],
            "attribution_confidence": active["attribution_confidence"],
            "out_of_distribution_feature_count": active[
                "out_of_distribution_feature_count"
            ],
            "out_of_distribution_features": active[
                "out_of_distribution_features"
            ],
            "model_version": active["model_version"],
            "expected_risky_quantity": active["expected_risky_quantity"],
            "estimated_lost_revenue": active["estimated_lost_revenue"],
            "penalty_exposure": active["penalty_exposure"],
            "lead_time_days": active["lead_time_days"],
        }
    )
    return predictions


def _standard_entity_table(
    frame: pd.DataFrame,
    entity_type: str,
    entity_id: pd.Series,
    scoring_datetime: pd.Timestamp,
) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "entity_type": entity_type,
            "entity_id": entity_id,
            "scoring_datetime": scoring_datetime,
            "open_line_count": frame["Open lines"],
            "high_risk_line_count": frame["High-risk lines"],
            "average_line_risk": frame["Average risk"],
            "maximum_line_risk": frame["Maximum risk"],
            "expected_risky_lines": frame["Expected risky lines"],
            "expected_risky_quantity": frame["Expected risky quantity"],
            "value_at_risk": frame["Value at risk"],
            **{
                output: frame[source]
                for output, source in PATHWAY_COLUMNS.items()
            },
            "dominant_pathway": frame["Dominant attributed pathway"],
            "confidence": frame["Confidence"],
        }
    )
    return result


def build_entity_risk_scores(
    rollups: dict[str, pd.DataFrame],
    scoring_datetime: pd.Timestamp,
) -> pd.DataFrame:
    tables = [
        _standard_entity_table(
            rollups["order"],
            "order",
            rollups["order"]["order_id"],
            scoring_datetime,
        ),
        _standard_entity_table(
            rollups["sku"],
            "sku",
            rollups["sku"]["sku_id"],
            scoring_datetime,
        ),
        _standard_entity_table(
            rollups["dc"],
            "dc",
            rollups["dc"]["dc_id"],
            scoring_datetime,
        ),
        _standard_entity_table(
            rollups["lane"],
            "lane",
            (
                rollups["lane"]["dc_id"].astype(str)
                + "|"
                + rollups["lane"]["carrier_id"].astype(str)
                + "|"
                + rollups["lane"]["destination_pincode"].astype(str)
            ),
            scoring_datetime,
        ),
        _standard_entity_table(
            rollups["customer"],
            "customer",
            rollups["customer"]["customer_id"],
            scoring_datetime,
        ),
    ]
    tables[3]["expected_risky_lines"] = rollups["lane"][
        "Expected transport late lines"
    ].to_numpy()
    vendor = rollups["vendor"]
    tables.append(
        pd.DataFrame(
            {
                "entity_type": "vendor",
                "entity_id": vendor["vendor_id"],
                "scoring_datetime": scoring_datetime,
                "open_line_count": vendor["Linked lines"],
                "high_risk_line_count": vendor["High-risk lines"],
                "average_line_risk": vendor["Average contribution"],
                "maximum_line_risk": vendor["Maximum contribution"],
                "expected_risky_lines": vendor[
                    "Vendor attributed exposure"
                ],
                "expected_risky_quantity": np.nan,
                "value_at_risk": vendor["Vendor value at risk"],
                "vendor_attributed_exposure": vendor[
                    "Vendor attributed exposure"
                ],
                "inventory_attributed_exposure": 0.0,
                "dc_attributed_exposure": 0.0,
                "transport_attributed_exposure": 0.0,
                "customer_attributed_exposure": 0.0,
                "dominant_pathway": "Vendor / Procurement",
                "confidence": vendor["Confidence"],
            }
        )
    )
    return pd.concat(tables, ignore_index=True)


def persist_output_tables(
    active: pd.DataFrame,
    rollups: dict[str, pd.DataFrame],
    output_dir: Path,
    scoring_datetime: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = build_open_order_predictions(active)
    entity_scores = build_entity_risk_scores(rollups, scoring_datetime)
    entity_scores["model_version"] = active["model_version"].iloc[0]
    output_dir.mkdir(exist_ok=True)
    predictions.to_csv(output_dir / "open_order_predictions.csv", index=False)
    entity_scores.to_csv(output_dir / "entity_risk_scores.csv", index=False)
    return predictions, entity_scores
