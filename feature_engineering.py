from __future__ import annotations

import numpy as np
import pandas as pd


HISTORY_FEATURES = [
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
    "sku_underallocation_rate_90d",
    "sku_dc_underallocation_rate_90d",
    "sku_full_failure_rate_90d",
    "sku_demand_velocity_30d",
    "sku_demand_acceleration_7d_vs_30d",
    "sku_top_vendor_share_180d",
    "scheduled_workload_ratio_ship_day",
    "overdue_backlog_ratio_asof",
    "due_next_24h_capacity_ratio",
    "dc_processing_delay_rate_90d",
    "dc_avg_ready_delay_hours_90d",
    "dc_picking_packing_error_rate_90d",
    "dc_overload_day_rate_30d",
    "transit_slack_consumed_ratio",
    "carrier_pickup_delay_rate_90d",
    "carrier_in_transit_delay_rate_90d",
    "lane_on_time_rate_90d",
    "carrier_damage_loss_rate_90d",
    "customer_reschedule_rate_90d",
    "customer_unavailable_or_access_rate_90d",
    "customer_refusal_rate_90d",
]
CUSTOMER_CODES = {
    "CUSTOMER_UNAVAILABLE",
    "CUSTOMER_RESCHEDULED",
    "APPOINTMENT_OR_ACCESS_ISSUE",
}
CARRIER_CODES = {"CARRIER_DELAY", "VEHICLE_BREAKDOWN", "OTHER_TRANSIT_ISSUE"}
SMOOTHING_STRENGTH = 10


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0, np.nan))


def _smoothed_rate(
    event_sum: pd.Series,
    count: pd.Series,
    global_rate: float,
) -> pd.Series:
    return (event_sum + SMOOTHING_STRENGTH * global_rate) / (
        count + SMOOTHING_STRENGTH
    )


def _rolling_aggregates(
    queries: pd.DataFrame,
    references: pd.DataFrame,
    keys: list[str],
    reference_time: str,
    value_columns: list[str],
    days: int,
) -> pd.DataFrame:
    result = pd.DataFrame(index=queries.index)
    result["count"] = 0.0
    for column in value_columns:
        result[f"{column}_sum"] = 0.0

    query = queries[[*keys, "as_of_datetime"]].copy()
    reference = references[[*keys, reference_time, *value_columns]].dropna(
        subset=[reference_time]
    ).copy()
    for key in keys:
        query[key] = query[key].fillna("__MISSING__").astype(str)
        reference[key] = reference[key].fillna("__MISSING__").astype(str)

    reference_groups = {
        (group_key[0] if len(keys) == 1 and isinstance(group_key, tuple) else group_key):
        group.sort_values(reference_time)
        for group_key, group in reference.groupby(keys, sort=False)
    }
    window = np.timedelta64(days, "D")
    for group_key, query_index in query.groupby(keys, sort=False).groups.items():
        lookup_key = (
            group_key[0]
            if len(keys) == 1 and isinstance(group_key, tuple)
            else group_key
        )
        history = reference_groups.get(lookup_key)
        if history is None:
            continue
        query_times = query.loc[query_index, "as_of_datetime"].to_numpy(
            dtype="datetime64[ns]"
        )
        history_times = history[reference_time].to_numpy(dtype="datetime64[ns]")
        right = np.searchsorted(history_times, query_times, side="left")
        left = np.searchsorted(history_times, query_times - window, side="left")
        result.loc[query_index, "count"] = right - left
        for column in value_columns:
            values = history[column].fillna(0).to_numpy(dtype=float)
            cumulative = np.concatenate(([0.0], np.cumsum(values)))
            result.loc[query_index, f"{column}_sum"] = (
                cumulative[right] - cumulative[left]
            )
    return result


def _interval_workload(
    base: pd.DataFrame,
    orders: pd.DataFrame,
    capacities: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    backlog = pd.Series(0.0, index=base.index)
    due_next = pd.Series(0.0, index=base.index)
    for dc_id, query_index in base.groupby("dc_id").groups.items():
        dc_orders = orders[orders["dc_id"].eq(dc_id)].sort_values(
            "planned_ship_datetime"
        )
        planned = dc_orders["planned_ship_datetime"].to_numpy(dtype="datetime64[ns]")
        ordered_at = dc_orders["order_datetime"].to_numpy(dtype="datetime64[ns]")
        shipped_at = dc_orders["actual_ship_datetime"].to_numpy(dtype="datetime64[ns]")
        query_times = base.loc[query_index, "as_of_datetime"].to_numpy(
            dtype="datetime64[ns]"
        )
        for row_index, query_time in zip(query_index, query_times):
            known = ordered_at <= query_time
            not_shipped = np.isnat(shipped_at) | (shipped_at > query_time)
            backlog.loc[row_index] = np.sum(
                known & (planned < query_time) & not_shipped
            )
            due_next.loc[row_index] = np.sum(
                known
                & (planned >= query_time)
                & (planned <= query_time + np.timedelta64(24, "h"))
                & not_shipped
            )
    capacity = base["dc_id"].map(capacities)
    return _safe_divide(backlog, capacity), _safe_divide(due_next, capacity)


def _vendor_features(
    base: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    vendors: pd.DataFrame,
) -> pd.DataFrame:
    output = pd.DataFrame(index=base.index)
    query = base.reset_index(names="__row_id")
    po = purchase_orders[purchase_orders["po_status"].ne("Cancelled")].copy()
    candidates = query[
        [
            "__row_id",
            "sku_id",
            "dc_id",
            "as_of_datetime",
            "planned_ship_datetime",
            "allocation_ratio",
        ]
    ].merge(po, on=["sku_id", "dc_id"], how="left")
    candidates = candidates[
        candidates["po_raised_date"] <= candidates["as_of_datetime"]
    ].copy()
    delivered_asof = (
        candidates["actual_delivery_date"].notna()
        & (candidates["actual_delivery_date"] <= candidates["as_of_datetime"])
    )
    candidates["remaining_quantity"] = np.where(
        delivered_asof,
        (
            candidates["promised_quantity"] - candidates["accepted_quantity"]
        ).clip(lower=0),
        candidates["promised_quantity"],
    )
    candidates["supports_ship"] = (
        candidates["promised_delivery_date"]
        <= candidates["planned_ship_datetime"]
    )
    remaining = candidates[candidates["remaining_quantity"] > 0].copy()
    capable = remaining[remaining["supports_ship"]].copy()

    demand_candidates = query[
        [
            "__row_id",
            "sku_id",
            "dc_id",
            "as_of_datetime",
            "planned_ship_datetime",
        ]
    ].merge(
        base.attrs["orders"][
            [
                "sku_id",
                "dc_id",
                "order_datetime",
                "planned_ship_datetime",
                "actual_ship_datetime",
                "ordered_quantity",
            ]
        ],
        on=["sku_id", "dc_id"],
        suffixes=("_line", "_demand"),
    )
    demand_candidates = demand_candidates[
        (demand_candidates["order_datetime"] <= demand_candidates["as_of_datetime"])
        & (
            demand_candidates["planned_ship_datetime_demand"]
            <= demand_candidates["planned_ship_datetime_line"]
        )
        & (
            demand_candidates["actual_ship_datetime"].isna()
            | (
                demand_candidates["actual_ship_datetime"]
                > demand_candidates["as_of_datetime"]
            )
        )
    ]
    demand = demand_candidates.groupby("__row_id")["ordered_quantity"].sum()
    inbound = capable.groupby("__row_id")["remaining_quantity"].sum()
    total_remaining = remaining.groupby("__row_id")["remaining_quantity"].sum()
    overdue_remaining = remaining[
        remaining["promised_delivery_date"] < remaining["as_of_datetime"]
    ].groupby("__row_id")["remaining_quantity"].sum()
    earliest = remaining.groupby("__row_id")["promised_delivery_date"].min()

    output["inbound_coverage_ratio_before_ship"] = _safe_divide(
        inbound.reindex(output.index, fill_value=0),
        demand.reindex(output.index),
    )
    output["no_inbound_before_ship_flag"] = (
        base["allocation_ratio"].lt(1)
        & inbound.reindex(output.index, fill_value=0).eq(0)
    ).astype(int)
    output["overdue_inbound_ratio"] = _safe_divide(
        overdue_remaining.reindex(output.index, fill_value=0),
        total_remaining.reindex(output.index),
    )
    output["earliest_inbound_slack_days"] = (
        base["planned_ship_datetime"] - earliest.reindex(output.index)
    ).dt.total_seconds() / 86400

    vendor_quantity = remaining.groupby(["__row_id", "vendor_id"])[
        "remaining_quantity"
    ].sum()
    vendor_total = vendor_quantity.groupby(level=0).sum()
    vendor_share = vendor_quantity.div(vendor_total, level=0)
    output["relevant_vendor_count"] = vendor_share.groupby(level=0).size().reindex(
        output.index, fill_value=0
    )
    output["top_vendor_dependency_share"] = vendor_share.groupby(level=0).max().reindex(
        output.index
    )

    po_history = po[po["actual_delivery_date"].notna()].copy()
    po_history["late"] = (
        po_history["actual_delivery_date"] > po_history["promised_delivery_date"]
    ).astype(int)
    po_history["lead_days"] = (
        po_history["actual_delivery_date"] - po_history["po_raised_date"]
    ).dt.total_seconds() / 86400
    po_history["lead_days_sq"] = po_history["lead_days"] ** 2
    vendor_queries = remaining[
        ["__row_id", "vendor_id", "as_of_datetime"]
    ].drop_duplicates()
    vendor_stats = _rolling_aggregates(
        vendor_queries,
        po_history,
        ["vendor_id"],
        "actual_delivery_date",
        [
            "late",
            "promised_quantity",
            "actual_quantity_delivered",
            "accepted_quantity",
            "lead_days",
            "lead_days_sq",
        ],
        90,
    )
    vendor_queries = vendor_queries.join(vendor_stats)
    global_late = po_history["late"].mean()
    global_fill = (
        po_history["actual_quantity_delivered"].sum()
        / po_history["promised_quantity"].sum()
    )
    global_acceptance = (
        po_history["accepted_quantity"].sum()
        / po_history["actual_quantity_delivered"].sum()
    )
    vendor_queries["late_rate"] = _smoothed_rate(
        vendor_queries["late_sum"], vendor_queries["count"], global_late
    )
    raw_fill = _safe_divide(
        vendor_queries["actual_quantity_delivered_sum"],
        vendor_queries["promised_quantity_sum"],
    ).fillna(global_fill)
    raw_acceptance = _safe_divide(
        vendor_queries["accepted_quantity_sum"],
        vendor_queries["actual_quantity_delivered_sum"],
    ).fillna(global_acceptance)
    history_weight = vendor_queries["count"] / (
        vendor_queries["count"] + SMOOTHING_STRENGTH
    )
    vendor_queries["fill_rate"] = (
        history_weight * raw_fill + (1 - history_weight) * global_fill
    )
    vendor_queries["acceptance_rate"] = (
        history_weight * raw_acceptance
        + (1 - history_weight) * global_acceptance
    )
    lead_mean = _safe_divide(
        vendor_queries["lead_days_sum"], vendor_queries["count"]
    )
    lead_variance = (
        _safe_divide(vendor_queries["lead_days_sq_sum"], vendor_queries["count"])
        - lead_mean**2
    ).clip(lower=0)
    global_cv = po_history["lead_days"].std() / po_history["lead_days"].mean()
    vendor_queries["lead_cv"] = (
        np.sqrt(lead_variance) / lead_mean.replace(0, np.nan)
    ).where(vendor_queries["count"] >= 5, global_cv)

    weighted = (
        vendor_share.rename("dependency_share")
        .reset_index()
        .merge(vendor_queries, on=["__row_id", "vendor_id"])
    )
    for source, target in {
        "late_rate": "weighted_vendor_late_rate_90d",
        "fill_rate": "weighted_vendor_fill_rate_90d",
        "acceptance_rate": "weighted_vendor_acceptance_rate_90d",
        "lead_cv": "weighted_vendor_lead_time_cv_90d",
    }.items():
        output[target] = (
            (weighted[source] * weighted["dependency_share"])
            .groupby(weighted["__row_id"])
            .sum()
            .reindex(output.index)
        )

    dominant = (
        vendor_share.rename("share")
        .reset_index()
        .sort_values(["__row_id", "share"])
        .drop_duplicates("__row_id", keep="last")
        .merge(vendors[["vendor_id", "vendor_region"]], on="vendor_id", how="left")
        .merge(
            query[["__row_id", "as_of_datetime"]],
            on="__row_id",
            how="left",
        )
    )
    region_history = po_history.merge(
        vendors[["vendor_id", "vendor_region"]], on="vendor_id", how="left"
    )
    region_history["issue"] = (
        region_history["late"].eq(1)
        | (
            region_history["actual_quantity_delivered"]
            < region_history["promised_quantity"]
        )
        | (
            region_history["accepted_quantity"]
            < region_history["actual_quantity_delivered"]
        )
    ).astype(int)
    region_stats = _rolling_aggregates(
        dominant,
        region_history,
        ["vendor_region"],
        "actual_delivery_date",
        ["issue"],
        90,
    )
    dominant["region_issue_rate"] = _smoothed_rate(
        region_stats["issue_sum"],
        region_stats["count"],
        region_history["issue"].mean(),
    )
    output["dominant_vendor_region_issue_rate_90d"] = dominant.set_index(
        "__row_id"
    )["region_issue_rate"].reindex(output.index)
    return output


def _sku_features(
    base: pd.DataFrame,
    orders: pd.DataFrame,
    purchase_orders: pd.DataFrame,
) -> pd.DataFrame:
    output = pd.DataFrame(index=base.index)
    completed = orders[orders["order_status"].eq("Delivered")].copy()
    completed["underallocated"] = (
        completed["allocated_quantity"] < completed["ordered_quantity"]
    ).astype(int)
    completed["full_failure"] = (
        completed["delivered_quantity"] < completed["ordered_quantity"]
    ).astype(int)
    sku_stats = _rolling_aggregates(
        base,
        completed,
        ["sku_id"],
        "actual_delivery_datetime",
        ["underallocated", "full_failure"],
        90,
    )
    sku_dc_stats = _rolling_aggregates(
        base,
        completed,
        ["sku_id", "dc_id"],
        "actual_delivery_datetime",
        ["underallocated"],
        90,
    )
    output["sku_underallocation_rate_90d"] = _smoothed_rate(
        sku_stats["underallocated_sum"],
        sku_stats["count"],
        completed["underallocated"].mean(),
    )
    output["sku_dc_underallocation_rate_90d"] = _smoothed_rate(
        sku_dc_stats["underallocated_sum"],
        sku_dc_stats["count"],
        completed["underallocated"].mean(),
    )
    output["sku_full_failure_rate_90d"] = _smoothed_rate(
        sku_stats["full_failure_sum"],
        sku_stats["count"],
        completed["full_failure"].mean(),
    )

    demand_reference = orders[["sku_id", "order_datetime", "ordered_quantity"]]
    demand_30 = _rolling_aggregates(
        base,
        demand_reference,
        ["sku_id"],
        "order_datetime",
        ["ordered_quantity"],
        30,
    )
    demand_7 = _rolling_aggregates(
        base,
        demand_reference,
        ["sku_id"],
        "order_datetime",
        ["ordered_quantity"],
        7,
    )
    output["sku_demand_velocity_30d"] = demand_30["ordered_quantity_sum"] / 30
    output["sku_demand_acceleration_7d_vs_30d"] = _safe_divide(
        demand_7["ordered_quantity_sum"] / 7,
        output["sku_demand_velocity_30d"],
    )

    query = base.reset_index(names="__row_id")
    concentration = query[["__row_id", "sku_id", "as_of_datetime"]].merge(
        purchase_orders[
            ["sku_id", "vendor_id", "po_raised_date", "promised_quantity"]
        ],
        on="sku_id",
        how="left",
    )
    concentration = concentration[
        (concentration["po_raised_date"] < concentration["as_of_datetime"])
        & (
            concentration["po_raised_date"]
            >= concentration["as_of_datetime"] - pd.Timedelta(days=180)
        )
    ]
    vendor_quantity = concentration.groupby(["__row_id", "vendor_id"])[
        "promised_quantity"
    ].sum()
    output["sku_top_vendor_share_180d"] = (
        vendor_quantity.groupby(level=0).max()
        / vendor_quantity.groupby(level=0).sum()
    ).reindex(output.index)
    return output


def _dc_features(
    base: pd.DataFrame,
    orders: pd.DataFrame,
    distribution_centers: pd.DataFrame,
) -> pd.DataFrame:
    output = pd.DataFrame(index=base.index)
    capacity = distribution_centers.set_index("dc_id")[
        "daily_order_line_capacity"
    ]
    query = base.reset_index(names="__row_id").assign(
        planned_ship_day=lambda frame: frame["planned_ship_datetime"].dt.normalize()
    )
    scheduled = orders.assign(
        planned_ship_day=orders["planned_ship_datetime"].dt.normalize()
    )[["dc_id", "planned_ship_day", "order_datetime", "order_line_id"]]
    scheduled = query[
        ["__row_id", "dc_id", "planned_ship_day", "as_of_datetime"]
    ].merge(scheduled, on=["dc_id", "planned_ship_day"], how="left")
    scheduled = scheduled[
        scheduled["order_datetime"] <= scheduled["as_of_datetime"]
    ]
    scheduled_count = scheduled.groupby("__row_id")["order_line_id"].nunique()
    output["scheduled_workload_ratio_ship_day"] = _safe_divide(
        scheduled_count.reindex(output.index, fill_value=0),
        base["dc_id"].map(capacity),
    )
    (
        output["overdue_backlog_ratio_asof"],
        output["due_next_24h_capacity_ratio"],
    ) = _interval_workload(base, orders, capacity)

    completed = orders[orders["order_status"].eq("Delivered")].copy()
    completed["fully_allocated"] = (
        completed["allocated_quantity"] >= completed["ordered_quantity"]
    )
    completed["processing_delay"] = (
        completed["ready_to_ship_datetime"] > completed["planned_ship_datetime"]
    ).astype(int)
    completed["ready_delay_hours"] = (
        (
            completed["ready_to_ship_datetime"]
            - completed["planned_ship_datetime"]
        ).dt.total_seconds()
        / 3600
    ).clip(lower=0)
    completed["picking_error"] = (
        completed["shipped_quantity"] < completed["allocated_quantity"]
    ).astype(int)
    eligible = completed[completed["fully_allocated"]]
    stats = _rolling_aggregates(
        base,
        eligible,
        ["dc_id"],
        "actual_delivery_datetime",
        ["processing_delay", "ready_delay_hours", "picking_error"],
        90,
    )
    output["dc_processing_delay_rate_90d"] = _smoothed_rate(
        stats["processing_delay_sum"],
        stats["count"],
        eligible["processing_delay"].mean(),
    )
    output["dc_avg_ready_delay_hours_90d"] = _safe_divide(
        stats["ready_delay_hours_sum"], stats["count"]
    ).fillna(eligible["ready_delay_hours"].mean())
    output["dc_picking_packing_error_rate_90d"] = _smoothed_rate(
        stats["picking_error_sum"],
        stats["count"],
        eligible["picking_error"].mean(),
    )

    daily = (
        orders.assign(day=orders["planned_ship_datetime"].dt.normalize())
        .groupby(["dc_id", "day"])
        .size()
        .rename("scheduled_lines")
        .reset_index()
    )
    daily["overload"] = (
        daily["scheduled_lines"] > daily["dc_id"].map(capacity)
    ).astype(int)
    overload = _rolling_aggregates(
        base,
        daily,
        ["dc_id"],
        "day",
        ["overload"],
        30,
    )
    output["dc_overload_day_rate_30d"] = overload["overload_sum"] / 30
    return output


def _transport_customer_features(
    base: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    output = pd.DataFrame(index=base.index)
    shipped = base["actual_ship_datetime_asof"].notna()
    output["transit_slack_consumed_ratio"] = np.nan
    output.loc[shipped, "transit_slack_consumed_ratio"] = _safe_divide(
        (
            base.loc[shipped, "as_of_datetime"]
            - base.loc[shipped, "actual_ship_datetime_asof"]
        ).dt.total_seconds(),
        (
            base.loc[shipped, "promised_window_end"]
            - base.loc[shipped, "actual_ship_datetime_asof"]
        ).dt.total_seconds(),
    )

    completed = orders[orders["order_status"].eq("Delivered")].copy()
    completed["carrier_id_asof"] = completed["carrier_id"]
    completed["pickup_eligible"] = (
        completed["ready_to_ship_datetime"] <= completed["planned_ship_datetime"]
    )
    completed["pickup_delay"] = (
        completed["actual_ship_datetime"] > completed["planned_ship_datetime"]
    ).astype(int)
    completed["departed_on_time"] = (
        completed["actual_ship_datetime"] <= completed["planned_ship_datetime"]
    )
    completed["carrier_delay"] = (
        (completed["actual_delivery_datetime"] > completed["promised_window_end"])
        & completed["delivery_exception_code"].isin(CARRIER_CODES)
    ).astype(int)
    completed["on_time"] = (
        completed["actual_delivery_datetime"] <= completed["promised_window_end"]
    ).astype(int)
    completed["damage_loss"] = (
        (completed["delivered_quantity"] < completed["shipped_quantity"])
        & completed["delivery_exception_code"].eq("DAMAGED_OR_LOST_IN_TRANSIT")
    ).astype(int)

    pickup = _rolling_aggregates(
        base,
        completed[completed["pickup_eligible"]],
        ["carrier_id_asof"],
        "actual_delivery_datetime",
        ["pickup_delay"],
        90,
    )
    clean_departures = completed[
        completed["departed_on_time"]
        & ~completed["delivery_exception_code"].isin(CUSTOMER_CODES)
    ]
    transit = _rolling_aggregates(
        base,
        clean_departures,
        ["carrier_id_asof"],
        "actual_delivery_datetime",
        ["carrier_delay"],
        90,
    )
    lane = _rolling_aggregates(
        base,
        completed[~completed["delivery_exception_code"].isin(CUSTOMER_CODES)],
        ["dc_id", "carrier_id_asof", "destination_pincode"],
        "actual_delivery_datetime",
        ["on_time"],
        90,
    )
    damage = _rolling_aggregates(
        base,
        completed,
        ["carrier_id_asof"],
        "actual_delivery_datetime",
        ["damage_loss"],
        90,
    )
    output["carrier_pickup_delay_rate_90d"] = _smoothed_rate(
        pickup["pickup_delay_sum"],
        pickup["count"],
        completed.loc[completed["pickup_eligible"], "pickup_delay"].mean(),
    )
    output["carrier_in_transit_delay_rate_90d"] = _smoothed_rate(
        transit["carrier_delay_sum"],
        transit["count"],
        clean_departures["carrier_delay"].mean(),
    )
    output["lane_on_time_rate_90d"] = _smoothed_rate(
        lane["on_time_sum"],
        lane["count"],
        completed["on_time"].mean(),
    )
    output["carrier_damage_loss_rate_90d"] = _smoothed_rate(
        damage["damage_loss_sum"],
        damage["count"],
        completed["damage_loss"].mean(),
    )

    completed["rescheduled"] = completed["delivery_exception_code"].eq(
        "CUSTOMER_RESCHEDULED"
    ).astype(int)
    completed["unavailable_access"] = completed["delivery_exception_code"].isin(
        {"CUSTOMER_UNAVAILABLE", "APPOINTMENT_OR_ACCESS_ISSUE"}
    ).astype(int)
    completed["refused"] = completed["delivery_exception_code"].eq(
        "DELIVERY_REFUSED"
    ).astype(int)
    customer = _rolling_aggregates(
        base,
        completed,
        ["customer_id"],
        "actual_delivery_datetime",
        ["rescheduled", "unavailable_access", "refused"],
        90,
    )
    for source, target in {
        "rescheduled": "customer_reschedule_rate_90d",
        "unavailable_access": "customer_unavailable_or_access_rate_90d",
        "refused": "customer_refusal_rate_90d",
    }.items():
        output[target] = _smoothed_rate(
            customer[f"{source}_sum"],
            customer["count"],
            completed[source].mean(),
        )
    return output


def build_history_features(
    base: pd.DataFrame,
    orders: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    vendors: pd.DataFrame,
    distribution_centers: pd.DataFrame,
) -> pd.DataFrame:
    working = base.copy()
    working.attrs["orders"] = orders
    families = [
        _vendor_features(working, purchase_orders, vendors),
        _sku_features(working, orders, purchase_orders),
        _dc_features(working, orders, distribution_centers),
        _transport_customer_features(working, orders),
    ]
    features = pd.concat(families, axis=1).reindex(columns=HISTORY_FEATURES)
    return features.replace([np.inf, -np.inf], np.nan)
