from __future__ import annotations

import numpy as np
import pandas as pd


PATHWAYS = {
    "Vendor / Procurement": "overall_vendor_risk_contribution",
    "Inventory Availability": "overall_inventory_risk_contribution",
    "DC / Warehouse": "overall_dc_risk_contribution",
    "Transportation / Carrier": "overall_transport_risk_contribution",
    "Customer Delivery": "overall_customer_risk_contribution",
}


def _base_summary(group: pd.DataFrame) -> dict:
    pathway_exposure = {
        name: float(group[column].clip(lower=0).sum())
        for name, column in PATHWAYS.items()
    }
    return {
        "Open lines": group["order_line_id"].nunique(),
        "High-risk lines": group["overall_alert"].sum(),
        "Expected risky lines": group["overall_risk"].sum(),
        "Expected risky quantity": (
            group["overall_risk"] * group["ordered_quantity"]
        ).sum(),
        "Value at risk": group["value_at_risk"].sum(),
        "Time value at risk": (group["time_risk"] * group["order_value"]).sum(),
        "Full value at risk": (group["full_risk"] * group["order_value"]).sum(),
        "Average risk": group["overall_risk"].mean(),
        "Maximum risk": group["overall_risk"].max(),
        "Alert share": group["overall_alert"].mean(),
        "Confidence": group["pathway_confidence"].mode().iloc[0],
        "Baseline / unexplained exposure": group[
            "overall_baseline_unexplained_risk"
        ].sum(),
        "Deterministic override exposure": group[
            "overall_deterministic_override_residual"
        ].sum(),
        "Dominant attributed pathway": max(
            pathway_exposure, key=pathway_exposure.get
        ),
        **{
            f"{name} attributed exposure": value
            for name, value in pathway_exposure.items()
        },
    }


def _group_rollup(
    active: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    rows = []
    for key, group in active.groupby(group_columns, dropna=False):
        key_values = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(group_columns, key_values)),
                **_base_summary(group),
            }
        )
    return pd.DataFrame(rows)


def _vendor_rollup(
    active: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    vendors: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    lines = active.reset_index(drop=True).reset_index(names="__line_id")
    candidates = lines[
        [
            "__line_id",
            "sku_id",
            "dc_id",
            "planned_ship_datetime",
            "overall_risk",
            "time_risk",
            "full_risk",
            "overall_vendor_risk_contribution",
            "time_vendor_risk_contribution",
            "full_vendor_risk_contribution",
            "order_value",
            "overall_alert",
            "pathway_confidence",
        ]
    ].merge(
        purchase_orders[purchase_orders["po_status"].ne("Cancelled")],
        on=["sku_id", "dc_id"],
        how="left",
    )
    candidates = candidates[
        (candidates["po_raised_date"] <= as_of)
        & (
            candidates["promised_delivery_date"]
            <= candidates["planned_ship_datetime"]
        )
    ].copy()
    delivered_asof = candidates["actual_delivery_date"].notna() & (
        candidates["actual_delivery_date"] <= as_of
    )
    candidates["relevant_quantity"] = np.where(
        delivered_asof,
        (
            candidates["promised_quantity"] - candidates["accepted_quantity"]
        ).clip(lower=0),
        candidates["promised_quantity"],
    )
    candidates = candidates[candidates["relevant_quantity"] > 0]
    dependency = candidates.groupby(["__line_id", "vendor_id"], as_index=False)[
        "relevant_quantity"
    ].sum()
    dependency["dependency_share"] = dependency["relevant_quantity"] / dependency.groupby(
        "__line_id"
    )["relevant_quantity"].transform("sum")
    exposure = dependency.merge(
        lines[
            [
                "__line_id",
                "overall_risk",
                "time_risk",
                "full_risk",
                "overall_vendor_risk_contribution",
                "time_vendor_risk_contribution",
                "full_vendor_risk_contribution",
                "order_value",
                "overall_alert",
                "pathway_confidence",
            ]
        ],
        on="__line_id",
    )
    exposure["vendor_exposure"] = (
        exposure["overall_vendor_risk_contribution"].clip(lower=0)
        * exposure["dependency_share"]
    )
    exposure["vendor_value_at_risk"] = (
        exposure["vendor_exposure"] * exposure["order_value"]
    )
    exposure["vendor_time_exposure"] = (
        exposure["time_vendor_risk_contribution"].clip(lower=0)
        * exposure["dependency_share"]
    )
    exposure["vendor_full_exposure"] = (
        exposure["full_vendor_risk_contribution"].clip(lower=0)
        * exposure["dependency_share"]
    )
    rollup = (
        exposure.groupby("vendor_id", as_index=False)
        .agg(
            **{
                "Linked lines": ("__line_id", "nunique"),
                "Vendor attributed exposure": ("vendor_exposure", "sum"),
                "Vendor value at risk": ("vendor_value_at_risk", "sum"),
                "Time-risk exposure": ("vendor_time_exposure", "sum"),
                "Full-risk exposure": ("vendor_full_exposure", "sum"),
                "Average contribution": ("vendor_exposure", "mean"),
                "Maximum contribution": ("vendor_exposure", "max"),
                "Alert share": ("overall_alert", "mean"),
                "High-risk lines": ("overall_alert", "sum"),
            }
        )
        .merge(vendors, on="vendor_id", how="left")
    )
    confidence = exposure.groupby("vendor_id")["pathway_confidence"].agg(
        lambda values: values.mode().iloc[0]
    )
    rollup["Confidence"] = rollup["vendor_id"].map(confidence)
    return rollup.sort_values(
        ["Vendor attributed exposure", "Vendor value at risk"],
        ascending=False,
    )


def build_entity_rollups(
    active: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    vendors: pd.DataFrame,
    as_of: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    order = _group_rollup(active, ["order_id"]).sort_values(
        ["Maximum risk", "Value at risk", "High-risk lines"],
        ascending=False,
    )
    sku = _group_rollup(
        active,
        ["sku_id", "sku_name", "category"],
    ).sort_values(
        ["Expected risky quantity", "Value at risk"],
        ascending=False,
    )
    dc = _group_rollup(active, ["dc_id", "dc_name"])
    dc["DC attributed exposure"] = (
        dc["DC / Warehouse attributed exposure"]
    )
    dc_operations = active.assign(
        overloaded=active[
            ["scheduled_workload_ratio_ship_day", "due_next_24h_capacity_ratio"]
        ]
        .max(axis=1)
        .gt(1),
        backlog_exposure=active["overall_risk"]
        * active["overdue_backlog_ratio_asof"],
    ).groupby(["dc_id", "dc_name"], as_index=False).agg(
        **{
            "Overloaded open lines": ("overloaded", "sum"),
            "Backlog exposure": ("backlog_exposure", "sum"),
        }
    )
    dc = dc.merge(dc_operations, on=["dc_id", "dc_name"])
    dc = dc.sort_values(
        ["DC attributed exposure", "Value at risk"],
        ascending=False,
    )
    customer = _group_rollup(active, ["customer_id"])
    customer["Customer-caused exposure"] = customer[
        "Customer Delivery attributed exposure"
    ]
    customer = customer.sort_values(
        ["Value at risk", "Customer-caused exposure"],
        ascending=False,
    )

    lane_source = active[active["carrier_id"].notna()].copy()
    lane = _group_rollup(
        lane_source,
        ["dc_id", "carrier_id", "destination_pincode"],
    )
    lane_time_exposure = (
        lane_source.assign(
            transport_time_exposure=lane_source[
                "time_transport_risk_contribution"
            ].clip(lower=0)
        )
        .groupby(
            ["dc_id", "carrier_id", "destination_pincode"]
        )["transport_time_exposure"]
        .sum()
    )
    lane["Expected transport late lines"] = (
        lane_time_exposure.reindex(
            pd.MultiIndex.from_frame(
                lane[["dc_id", "carrier_id", "destination_pincode"]]
            )
        ).to_numpy()
    )
    lane["Shipped open lines"] = (
        lane_source["order_status"]
        .eq("Shipped")
        .groupby(
            [
                lane_source["dc_id"],
                lane_source["carrier_id"],
                lane_source["destination_pincode"],
            ]
        )
        .sum()
        .reindex(
            pd.MultiIndex.from_frame(
                lane[["dc_id", "carrier_id", "destination_pincode"]]
            )
        )
        .to_numpy()
    )
    lane["Historical lane on-time rate"] = (
        lane_source.groupby(["dc_id", "carrier_id", "destination_pincode"])[
            "lane_on_time_rate_90d"
        ]
        .mean()
        .reindex(
            pd.MultiIndex.from_frame(
                lane[["dc_id", "carrier_id", "destination_pincode"]]
            )
        )
        .to_numpy()
    )
    lane = lane.sort_values(
        ["Expected transport late lines", "Value at risk"],
        ascending=False,
    )
    carrier_source = active[active["carrier_id"].notna()].copy()
    carrier = _group_rollup(carrier_source, ["carrier_id"])
    carrier_source["transport_late_exposure"] = carrier_source[
        "time_transport_risk_contribution"
    ].clip(lower=0)
    subcause_total = carrier_source[
        [
            "carrier_pickup_delay_probability",
            "in_transit_delay_probability",
            "transit_damage_or_loss_probability",
        ]
    ].sum(axis=1).replace(0, np.nan)
    for source, output in [
        ("carrier_pickup_delay_probability", "Pickup-delay exposure"),
        ("in_transit_delay_probability", "In-transit-delay exposure"),
        ("transit_damage_or_loss_probability", "Damage / loss exposure"),
    ]:
        carrier_source[output] = (
            carrier_source["transport_late_exposure"]
            * carrier_source[source]
            / subcause_total
        ).fillna(0)
    carrier_context = (
        carrier_source.groupby("carrier_id", as_index=False)
        .agg(
            **{
                "Expected transport late lines": (
                    "transport_late_exposure",
                    "sum",
                ),
                "Pickup-delay exposure": ("Pickup-delay exposure", "sum"),
                "In-transit-delay exposure": (
                    "In-transit-delay exposure",
                    "sum",
                ),
                "Damage / loss exposure": ("Damage / loss exposure", "sum"),
                "Linked lanes": ("lane", "nunique"),
            }
        )
    )
    carrier = carrier.merge(carrier_context, on="carrier_id")
    carrier_issue_columns = [
        "Pickup-delay exposure",
        "In-transit-delay exposure",
        "Damage / loss exposure",
    ]
    carrier["Dominant issue"] = (
        carrier[carrier_issue_columns]
        .idxmax(axis=1)
        .str.replace(" exposure", "", regex=False)
    )
    carrier["Recommended response"] = carrier["Dominant issue"].map(
        {
            "Pickup-delay": "Secure pickup slot or alternate carrier",
            "In-transit-delay": "Confirm ETA and intervene on route",
            "Damage / loss": "Escalate carrier claim and protect replacement",
        }
    )
    carrier = carrier.sort_values(
        ["Expected transport late lines", "Time value at risk"],
        ascending=False,
    )
    vendor = _vendor_rollup(active, purchase_orders, vendors, as_of)
    return {
        "order": order,
        "sku": sku,
        "vendor": vendor,
        "dc": dc,
        "lane": lane,
        "carrier": carrier,
        "customer": customer,
    }
