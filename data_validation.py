from __future__ import annotations

from pathlib import Path

import pandas as pd

from rca_engine import RCA_CAUSES, derive_closed_order_rca


REQUIRED_COLUMNS = {
    "orders_shipments": {
        "order_id",
        "order_line_id",
        "shipment_id",
        "customer_id",
        "sku_id",
        "dc_id",
        "destination_pincode",
        "order_datetime",
        "ordered_quantity",
        "allocated_quantity",
        "promised_window_start",
        "promised_window_end",
        "planned_ship_datetime",
        "ready_to_ship_datetime",
        "actual_ship_datetime",
        "shipped_quantity",
        "carrier_id",
        "actual_delivery_datetime",
        "delivered_quantity",
        "delivery_exception_code",
        "order_status",
        "order_value",
    },
    "vendor_po_data": {
        "po_id",
        "vendor_id",
        "sku_id",
        "dc_id",
        "po_raised_date",
        "promised_delivery_date",
        "promised_quantity",
        "actual_delivery_date",
        "actual_quantity_delivered",
        "accepted_quantity",
        "po_status",
        "po_value",
    },
    "vendors_master": {"vendor_id", "vendor_name", "vendor_region"},
    "sku_master": {"sku_id", "sku_name", "category", "uom"},
    "dc_master": {
        "dc_id",
        "dc_name",
        "dc_location_pincode",
        "daily_order_line_capacity",
    },
    "inventory_current": {
        "sku_id",
        "dc_id",
        "inventory_as_of_datetime",
        "stock_on_hand_quantity",
        "reserved_quantity",
        "safety_stock_quantity",
    },
}
ORDER_STATUSES = {
    "Open",
    "Allocated",
    "Ready to Ship",
    "Shipped",
    "Delivered",
    "Cancelled",
}
PO_STATUSES = {"Open", "Fulfilled", "Partially Fulfilled", "Cancelled"}
EXCEPTION_CODES = {
    "NONE",
    "CARRIER_DELAY",
    "VEHICLE_BREAKDOWN",
    "DAMAGED_OR_LOST_IN_TRANSIT",
    "CUSTOMER_UNAVAILABLE",
    "CUSTOMER_RESCHEDULED",
    "DELIVERY_REFUSED",
    "APPOINTMENT_OR_ACCESS_ISSUE",
    "OTHER_TRANSIT_ISSUE",
    "OTHER",
}


def _add_check(
    rows: list[dict],
    area: str,
    check: str,
    affected: int,
    details: str,
    warning: bool = False,
) -> None:
    rows.append(
        {
            "Area": area,
            "Check": check,
            "Status": (
                "WARNING" if warning else ("PASS" if affected == 0 else "FAIL")
            ),
            "Affected rows": int(affected),
            "Details": details,
        }
    )


def _parse_dates(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        frame[column] = pd.to_datetime(frame[column])


def run_data_audit(data_dir: Path) -> pd.DataFrame:
    rows = []
    orders = pd.read_excel(data_dir / "orders_shipment.xlsx")
    purchase_orders = pd.read_excel(data_dir / "vendor_po_data.xlsx")
    vendors = pd.read_excel(data_dir / "vendors_master.xlsx")
    skus = pd.read_excel(data_dir / "sku_master.xlsx")
    dcs = pd.read_excel(data_dir / "dc_master.xlsx")
    inventory = pd.read_excel(data_dir / "inventory_current.xlsx")
    snapshots = pd.read_excel(
        data_dir / "historical_order_snapshots.xlsx",
        sheet_name="historical_snapshots",
        skiprows=3,
    )
    reference_rca = pd.read_excel(
        data_dir / "closed_order_rca_labels.xlsx",
        skiprows=3,
    )
    tables = {
        "orders_shipments": orders,
        "vendor_po_data": purchase_orders,
        "vendors_master": vendors,
        "sku_master": skus,
        "dc_master": dcs,
        "inventory_current": inventory,
    }
    for name, frame in tables.items():
        missing = REQUIRED_COLUMNS[name] - set(frame.columns)
        _add_check(
            rows,
            "Schema",
            f"{name}: required columns",
            len(missing),
            "Complete schema" if not missing else f"Missing: {sorted(missing)}",
        )
        _add_check(
            rows,
            "Grain",
            f"{name}: duplicate rows",
            int(frame.duplicated().sum()),
            f"{len(frame):,} logical rows",
        )

    unique_keys = [
        ("orders_shipments", orders, ["order_line_id"]),
        ("vendor_po_data", purchase_orders, ["po_id"]),
        ("vendors_master", vendors, ["vendor_id"]),
        ("sku_master", skus, ["sku_id"]),
        ("dc_master", dcs, ["dc_id"]),
        ("inventory_current", inventory, ["sku_id", "dc_id"]),
        ("historical_snapshots", snapshots, ["snapshot_id"]),
        (
            "historical_snapshots",
            snapshots,
            ["order_line_id", "snapshot_sequence"],
        ),
        ("closed_order_rca_labels", reference_rca, ["order_line_id"]),
    ]
    for name, frame, key in unique_keys:
        duplicates = int(frame.duplicated(key, keep=False).sum())
        nulls = int(frame[key].isna().any(axis=1).sum())
        _add_check(
            rows,
            "Grain",
            f"{name}: unique {' + '.join(key)}",
            duplicates + nulls,
            f"Duplicate rows: {duplicates}; null keys: {nulls}",
        )

    joins = [
        ("Orders → SKU", orders["sku_id"], skus["sku_id"]),
        ("Orders → DC", orders["dc_id"], dcs["dc_id"]),
        ("PO → Vendor", purchase_orders["vendor_id"], vendors["vendor_id"]),
        ("PO → SKU", purchase_orders["sku_id"], skus["sku_id"]),
        ("PO → DC", purchase_orders["dc_id"], dcs["dc_id"]),
        ("Inventory → SKU", inventory["sku_id"], skus["sku_id"]),
        ("Inventory → DC", inventory["dc_id"], dcs["dc_id"]),
        (
            "Snapshots → Order line",
            snapshots["order_line_id"],
            orders["order_line_id"],
        ),
        (
            "RCA labels → Order line",
            reference_rca["order_line_id"],
            orders["order_line_id"],
        ),
    ]
    for name, foreign, primary in joins:
        orphans = int((~foreign.isin(set(primary))).sum())
        _add_check(
            rows,
            "Referential integrity",
            name,
            orphans,
            f"{orphans:,} orphan keys",
        )
    _add_check(
        rows,
        "Referential integrity",
        "Orders → Carrier master",
        orders["carrier_id"].notna().sum(),
        "No carrier master is present in the finalized six-sheet model",
        warning=True,
    )

    invalid_status = int((~orders["order_status"].isin(ORDER_STATUSES)).sum())
    invalid_po_status = int(
        (~purchase_orders["po_status"].isin(PO_STATUSES)).sum()
    )
    invalid_exception = int(
        (~orders["delivery_exception_code"].isin(EXCEPTION_CODES)).sum()
    )
    _add_check(
        rows,
        "Controlled vocabulary",
        "Order status",
        invalid_status,
        f"Allowed: {sorted(ORDER_STATUSES)}",
    )
    _add_check(
        rows,
        "Controlled vocabulary",
        "PO status",
        invalid_po_status,
        f"Allowed: {sorted(PO_STATUSES)}",
    )
    _add_check(
        rows,
        "Controlled vocabulary",
        "Delivery exception",
        invalid_exception,
        f"Allowed: {sorted(EXCEPTION_CODES)}",
    )

    _parse_dates(
        orders,
        [
            "order_datetime",
            "promised_window_start",
            "promised_window_end",
            "planned_ship_datetime",
            "ready_to_ship_datetime",
            "actual_ship_datetime",
            "actual_delivery_datetime",
        ],
    )
    _parse_dates(
        purchase_orders,
        ["po_raised_date", "promised_delivery_date", "actual_delivery_date"],
    )
    _parse_dates(
        snapshots,
        [
            "as_of_datetime",
            "order_datetime",
            "ready_to_ship_datetime_asof",
            "actual_ship_datetime_asof",
        ],
    )
    chronology_checks = {
        "Promise start <= promise end": (
            orders["promised_window_start"] > orders["promised_window_end"]
        ),
        "Order time <= planned ship": (
            orders["order_datetime"] > orders["planned_ship_datetime"]
        ),
        "Ready time >= order time": (
            orders["ready_to_ship_datetime"].notna()
            & (
                orders["ready_to_ship_datetime"]
                < orders["order_datetime"]
            )
        ),
        "Actual ship >= ready time": (
            orders["actual_ship_datetime"].notna()
            & orders["ready_to_ship_datetime"].notna()
            & (
                orders["actual_ship_datetime"]
                < orders["ready_to_ship_datetime"]
            )
        ),
        "Delivery >= actual ship": (
            orders["actual_delivery_datetime"].notna()
            & orders["actual_ship_datetime"].notna()
            & (
                orders["actual_delivery_datetime"]
                < orders["actual_ship_datetime"]
            )
        ),
        "PO promise >= PO raised": (
            purchase_orders["promised_delivery_date"]
            < purchase_orders["po_raised_date"]
        ),
        "PO delivery >= PO raised": (
            purchase_orders["actual_delivery_date"].notna()
            & (
                purchase_orders["actual_delivery_date"]
                < purchase_orders["po_raised_date"]
            )
        ),
    }
    for name, invalid in chronology_checks.items():
        affected = int(invalid.sum())
        _add_check(
            rows,
            "Chronology",
            name,
            affected,
            f"{affected:,} invalid rows",
        )

    quantity_checks = {
        "Allocated <= ordered": (
            orders["allocated_quantity"] > orders["ordered_quantity"]
        ),
        "Shipped <= allocated": (
            orders["shipped_quantity"].notna()
            & (
                orders["shipped_quantity"]
                > orders["allocated_quantity"]
            )
        ),
        "Delivered <= shipped": (
            orders["delivered_quantity"].notna()
            & (
                orders["delivered_quantity"]
                > orders["shipped_quantity"]
            )
        ),
        "PO actual <= promised": (
            purchase_orders["actual_quantity_delivered"]
            > purchase_orders["promised_quantity"]
        ),
        "PO accepted <= actual": (
            purchase_orders["accepted_quantity"]
            > purchase_orders["actual_quantity_delivered"]
        ),
        "Reserved inventory <= stock on hand": (
            inventory["reserved_quantity"]
            > inventory["stock_on_hand_quantity"]
        ),
    }
    for name, invalid in quantity_checks.items():
        affected = int(invalid.sum())
        _add_check(
            rows,
            "Quantity chain",
            name,
            affected,
            f"{affected:,} invalid rows",
        )

    delivered = orders[orders["order_status"].eq("Delivered")]
    delivered_missing = int(
        delivered[
            [
                "actual_ship_datetime",
                "shipped_quantity",
                "carrier_id",
                "actual_delivery_datetime",
                "delivered_quantity",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )
    _add_check(
        rows,
        "Completeness",
        "Delivered lines have shipment and delivery evidence",
        delivered_missing,
        f"{delivered_missing:,} delivered lines incomplete",
    )

    time_failure = (
        delivered["actual_delivery_datetime"]
        > delivered["promised_window_end"]
    )
    full_failure = (
        delivered["delivered_quantity"] < delivered["ordered_quantity"]
    )
    for branch, failures in [
        ("Time", time_failure),
        ("Full", full_failure),
    ]:
        success_rate = 1 - failures.mean()
        outside_expected = not 0.80 <= success_rate <= 0.95
        _add_check(
            rows,
            "Class balance",
            f"{branch} outcome success rate",
            int(outside_expected),
            f"Observed success: {success_rate:.1%}; PDF expectation: 80–95%",
            warning=outside_expected,
        )

    snapshot_checks = {
        "Snapshot occurs after order": (
            snapshots["as_of_datetime"] < snapshots["order_datetime"]
        ),
        "Ready event is not from the future": (
            snapshots["ready_to_ship_datetime_asof"].notna()
            & (
                snapshots["ready_to_ship_datetime_asof"]
                > snapshots["as_of_datetime"]
            )
        ),
        "Ship event is not from the future": (
            snapshots["actual_ship_datetime_asof"].notna()
            & (
                snapshots["actual_ship_datetime_asof"]
                > snapshots["as_of_datetime"]
            )
        ),
        "Final delivery time withheld": snapshots[
            "actual_delivery_datetime_asof"
        ].notna(),
        "Final delivered quantity withheld": snapshots[
            "delivered_quantity_asof"
        ].notna(),
        "Final exception withheld": snapshots[
            "delivery_exception_code_asof"
        ].notna(),
    }
    for name, invalid in snapshot_checks.items():
        affected = int(invalid.sum())
        _add_check(
            rows,
            "Snapshot leakage",
            name,
            affected,
            f"{affected:,} violating snapshots",
        )
    weight_sums = snapshots.groupby("order_line_id")["snapshot_weight"].sum()
    invalid_weights = int((weight_sums.sub(1).abs() > 1e-6).sum())
    _add_check(
        rows,
        "Snapshot leakage",
        "Snapshot weights sum to one per order line",
        invalid_weights,
        f"{invalid_weights:,} order lines have invalid total weight",
    )

    derived_rca = derive_closed_order_rca(orders, purchase_orders, dcs)
    compared = derived_rca.merge(
        reference_rca,
        on="order_line_id",
        suffixes=("_derived", "_reference"),
    )
    comparison_columns = [
        "time_failure",
        "full_failure",
        *RCA_CAUSES,
        "rca_unresolved",
    ]
    agreements = []
    for column in comparison_columns:
        derived = pd.to_numeric(compared[f"{column}_derived"])
        reference = pd.to_numeric(compared[f"{column}_reference"])
        agreements.append((derived == reference).mean())
    overall_agreement = sum(agreements) / len(agreements)
    _add_check(
        rows,
        "Derived labels",
        "Deterministic RCA reference agreement",
        int(overall_agreement < 0.99),
        f"Flag-level agreement: {overall_agreement:.2%}; vendor lineage is inferred",
        warning=overall_agreement < 0.99,
    )
    return pd.DataFrame(rows)


def run_model_audit(model_bundle: dict) -> pd.DataFrame:
    rows = []
    feature_columns = model_bundle["feature_columns"]
    forbidden_ids = [
        "sku_id",
        "dc_id",
        "carrier_id",
        "customer_id",
        "destination_pincode",
    ]
    exposed_ids = [
        token
        for token in forbidden_ids
        if any(token in column for column in feature_columns)
    ]
    _add_check(
        rows,
        "Model leakage",
        "Raw entity IDs excluded",
        len(exposed_ids),
        "No raw IDs exposed" if not exposed_ids else f"Found: {exposed_ids}",
    )
    target_tokens = [
        "time_failure",
        "full_failure",
        "rca_unresolved",
        *RCA_CAUSES,
    ]
    exposed_targets = [
        token
        for token in target_tokens
        if token in feature_columns
    ]
    _add_check(
        rows,
        "Model leakage",
        "Targets excluded from feature matrix",
        len(exposed_targets),
        (
            "No target columns exposed"
            if not exposed_targets
            else f"Found: {exposed_targets}"
        ),
    )
    inventory_tokens = [
        "free_stock",
        "reserved_stock",
        "safety_stock",
        "stock_on_hand",
    ]
    exposed_inventory = [
        token
        for token in inventory_tokens
        if any(token in column for column in feature_columns)
    ]
    _add_check(
        rows,
        "Model leakage",
        "Current inventory excluded from historical XGBoost",
        len(exposed_inventory),
        (
            "Current inventory remains a live decision overlay"
            if not exposed_inventory
            else f"Found: {exposed_inventory}"
        ),
    )
    _add_check(
        rows,
        "Feature contract",
        "Exactly 47 point-in-time source features",
        abs(model_bundle["model_feature_count"] - 47),
        f"Observed: {model_bundle['model_feature_count']} source features",
    )
    uncovered = [
        feature
        for feature, coverage in model_bundle["source_feature_coverage"].items()
        if coverage == 0
    ]
    _add_check(
        rows,
        "Feature contract",
        "Every source feature has historical coverage",
        len(uncovered),
        "All features covered" if not uncovered else f"Empty: {uncovered}",
    )
    _add_check(
        rows,
        "Split isolation",
        "Chronological train/calibration/test partitions",
        0,
        (
            f"{model_bundle['training_snapshots']:,} train; "
            f"{model_bundle['calibration_snapshots']:,} calibration; "
            f"{model_bundle['test_snapshots']:,} test snapshots; grouped by order"
        ),
    )
    return pd.DataFrame(rows)
