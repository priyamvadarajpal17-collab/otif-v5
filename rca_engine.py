from __future__ import annotations

import pandas as pd


RCA_CAUSES = {
    "vendor_late_delivery": "Vendor late delivery",
    "vendor_short_delivery": "Vendor short delivery",
    "vendor_quality_rejection": "Vendor quality rejection",
    "procurement_timing_gap": "Procurement timing gap",
    "insufficient_inventory_allocation": "Insufficient inventory allocation",
    "warehouse_processing_delay": "Warehouse processing delay",
    "picking_packing_error": "Picking / packing error",
    "dc_capacity_overload": "DC capacity overload",
    "carrier_pickup_delay": "Carrier pickup delay",
    "in_transit_delay": "In-transit delay",
    "transit_damage_or_loss": "Transit damage or loss",
    "customer_caused_delivery_delay": "Customer-caused delivery delay",
    "customer_refusal_partial_acceptance": "Customer refusal / partial acceptance",
}
CAUSE_CATEGORIES = {
    "vendor_late_delivery": "Vendor / Procurement",
    "vendor_short_delivery": "Vendor / Procurement",
    "vendor_quality_rejection": "Vendor / Procurement",
    "procurement_timing_gap": "Vendor / Procurement",
    "insufficient_inventory_allocation": "Inventory Availability",
    "warehouse_processing_delay": "DC / Warehouse",
    "picking_packing_error": "DC / Warehouse",
    "dc_capacity_overload": "DC / Warehouse",
    "carrier_pickup_delay": "Transportation / Carrier",
    "in_transit_delay": "Transportation / Carrier",
    "transit_damage_or_loss": "Transportation / Carrier",
    "customer_caused_delivery_delay": "Customer Delivery",
    "customer_refusal_partial_acceptance": "Customer Delivery",
}
CARRIER_EXCEPTION_CODES = {
    "CARRIER_DELAY",
    "VEHICLE_BREAKDOWN",
    "OTHER_TRANSIT_ISSUE",
}
CUSTOMER_DELAY_CODES = {
    "CUSTOMER_UNAVAILABLE",
    "CUSTOMER_RESCHEDULED",
    "APPOINTMENT_OR_ACCESS_ISSUE",
}


def derive_closed_order_rca(
    orders: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    distribution_centers: pd.DataFrame,
) -> pd.DataFrame:
    closed = orders[orders["order_status"].eq("Delivered")].copy()
    closed["time_failure"] = (
        closed["actual_delivery_datetime"] > closed["promised_window_end"]
    )
    closed["full_failure"] = (
        closed["delivered_quantity"] < closed["ordered_quantity"]
    )
    closed["affected"] = closed["time_failure"] | closed["full_failure"]
    closed["underallocated"] = (
        closed["allocated_quantity"] < closed["ordered_quantity"]
    )
    closed["shipped_late"] = (
        closed["actual_ship_datetime"] > closed["planned_ship_datetime"]
    )
    closed["shipped_short"] = (
        closed["shipped_quantity"] < closed["ordered_quantity"]
    )

    result = closed[
        ["order_line_id", "time_failure", "full_failure"]
    ].set_index("order_line_id")
    for cause in RCA_CAUSES:
        result[cause] = 0

    candidates = closed[
        [
            "order_line_id",
            "sku_id",
            "dc_id",
            "planned_ship_datetime",
            "actual_ship_datetime",
            "affected",
            "underallocated",
            "shipped_late",
            "shipped_short",
        ]
    ].merge(
        purchase_orders[purchase_orders["po_status"].ne("Cancelled")],
        on=["sku_id", "dc_id"],
        how="left",
    )
    candidates = candidates[
        candidates["promised_delivery_date"]
        <= candidates["planned_ship_datetime"]
    ]
    relevant_po = (
        candidates.sort_values(
            ["order_line_id", "promised_delivery_date", "po_raised_date"]
        )
        .drop_duplicates("order_line_id", keep="last")
        .set_index("order_line_id")
    )
    relevant_po["customer_impact"] = relevant_po["affected"] & (
        relevant_po[
            ["underallocated", "shipped_late", "shipped_short"]
        ].any(axis=1)
    )

    vendor_rules = {
        "vendor_late_delivery": relevant_po["customer_impact"]
        & (
            (relevant_po["actual_delivery_date"] > relevant_po["planned_ship_datetime"])
            | relevant_po["po_status"].eq("Open")
        ),
        "vendor_short_delivery": relevant_po["customer_impact"]
        & relevant_po["actual_delivery_date"].notna()
        & (
            relevant_po["actual_quantity_delivered"]
            < relevant_po["promised_quantity"]
        ),
        "vendor_quality_rejection": relevant_po["customer_impact"]
        & relevant_po["actual_delivery_date"].notna()
        & (
            relevant_po["accepted_quantity"]
            < relevant_po["actual_quantity_delivered"]
        ),
    }
    for cause, fired in vendor_rules.items():
        result.loc[result.index.intersection(relevant_po.index[fired]), cause] = 1

    result["matched_po_id"] = relevant_po["po_id"].reindex(result.index)
    has_relevant_po = result.index.isin(relevant_po.index)
    result["procurement_timing_gap"] = (
        closed.set_index("order_line_id")["affected"] & ~has_relevant_po
    ).astype(int)

    indexed = closed.set_index("order_line_id")
    result["insufficient_inventory_allocation"] = (
        indexed["affected"] & indexed["underallocated"]
    ).astype(int)
    result["warehouse_processing_delay"] = (
        indexed["time_failure"]
        & indexed["allocated_quantity"].ge(indexed["ordered_quantity"])
        & indexed["ready_to_ship_datetime"].gt(indexed["planned_ship_datetime"])
    ).astype(int)
    result["picking_packing_error"] = (
        indexed["full_failure"]
        & indexed["allocated_quantity"].ge(indexed["ordered_quantity"])
        & indexed["shipped_quantity"].lt(indexed["allocated_quantity"])
    ).astype(int)

    workload = (
        orders.assign(
            planned_ship_day=orders["planned_ship_datetime"].dt.normalize()
        )
        .groupby(["dc_id", "planned_ship_day"])
        .size()
        .rename("scheduled_workload")
    )
    dc_context = (
        closed.assign(
            planned_ship_day=closed["planned_ship_datetime"].dt.normalize()
        )
        .join(workload, on=["dc_id", "planned_ship_day"])
        .merge(
            distribution_centers[["dc_id", "daily_order_line_capacity"]],
            on="dc_id",
            how="left",
        )
        .set_index("order_line_id")
    )
    result["dc_capacity_overload"] = (
        dc_context["time_failure"]
        & dc_context["scheduled_workload"].gt(
            dc_context["daily_order_line_capacity"]
        )
        & (
            dc_context["ready_to_ship_datetime"].gt(
                dc_context["planned_ship_datetime"]
            )
            | dc_context["actual_ship_datetime"].gt(
                dc_context["planned_ship_datetime"]
            )
        )
    ).astype(int)
    result["carrier_pickup_delay"] = (
        indexed["time_failure"]
        & indexed["ready_to_ship_datetime"].le(indexed["planned_ship_datetime"])
        & indexed["actual_ship_datetime"].gt(indexed["planned_ship_datetime"])
    ).astype(int)
    result["in_transit_delay"] = (
        indexed["time_failure"]
        & indexed["actual_ship_datetime"].le(indexed["planned_ship_datetime"])
        & indexed["delivery_exception_code"].isin(CARRIER_EXCEPTION_CODES)
    ).astype(int)
    result["transit_damage_or_loss"] = (
        indexed["full_failure"]
        & indexed["delivered_quantity"].lt(indexed["shipped_quantity"])
        & indexed["delivery_exception_code"].eq("DAMAGED_OR_LOST_IN_TRANSIT")
    ).astype(int)
    result["customer_caused_delivery_delay"] = (
        indexed["time_failure"]
        & indexed["delivery_exception_code"].isin(CUSTOMER_DELAY_CODES)
    ).astype(int)
    result["customer_refusal_partial_acceptance"] = (
        indexed["full_failure"]
        & indexed["delivered_quantity"].lt(indexed["shipped_quantity"])
        & indexed["delivery_exception_code"].eq("DELIVERY_REFUSED")
    ).astype(int)

    result["cause_count"] = result[list(RCA_CAUSES)].sum(axis=1)
    result["rca_unresolved"] = (
        (result["time_failure"] | result["full_failure"])
        & result["cause_count"].eq(0)
    ).astype(int)

    def ordered_causes(row: pd.Series) -> list[str]:
        return [RCA_CAUSES[cause] for cause in RCA_CAUSES if row[cause] == 1]

    causes = result.apply(ordered_causes, axis=1)
    result["primary_cause"] = causes.map(
        lambda values: values[0] if values else "Unresolved"
    )
    result["secondary_causes"] = causes.map(
        lambda values: " · ".join(values[1:]) if len(values) > 1 else "None"
    )
    display_to_column = {display: column for column, display in RCA_CAUSES.items()}
    result["primary_category"] = result["primary_cause"].map(
        lambda cause: CAUSE_CATEGORIES.get(display_to_column.get(cause), "Unresolved")
    )
    result.loc[
        ~(result["time_failure"] | result["full_failure"]),
        ["primary_cause", "primary_category"],
    ] = ["No OTIF failure", "No OTIF failure"]
    result.loc[
        ~(result["time_failure"] | result["full_failure"]),
        "secondary_causes",
    ] = "None"
    vendor_fired = result[
        [
            "vendor_late_delivery",
            "vendor_short_delivery",
            "vendor_quality_rejection",
        ]
    ].any(axis=1)
    result.loc[~vendor_fired, "matched_po_id"] = pd.NA

    return result.reset_index()
