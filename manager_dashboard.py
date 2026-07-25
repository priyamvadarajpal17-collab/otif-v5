from __future__ import annotations

from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from action_engine import (
    action_pathway,
    build_action_package,
    load_decision_ledger,
    record_decision,
)
from data_validation import run_model_audit
from order_narrative import (
    CONVERSION_LOSS_RATE,
    PENALTY_RATE,
    add_order_impacts,
)
from rca_engine import RCA_CAUSES, derive_closed_order_rca
from risk_model import (
    estimate_post_action_risk,
    explain_active_order,
    score_active_orders,
    train_risk_models,
)
from rollups import build_entity_rollups


ACTIVE_STATUSES = ["Open", "Allocated", "Ready to Ship", "Shipped"]
PATHWAY_COLOURS = {
    "Vendor / Procurement": "#6F42C1",
    "Inventory Availability": "#159A9C",
    "DC / Warehouse": "#D99A17",
    "Transportation / Carrier": "#3B82F6",
    "Customer Delivery": "#D95D9E",
    "Baseline / Unexplained": "#8A8A8A",
}


@st.cache_data
def load_manager_data(data_dir: Path) -> tuple:
    orders = pd.read_excel(data_dir / "orders_shipment.xlsx")
    inventory = pd.read_excel(data_dir / "inventory_current.xlsx")
    skus = pd.read_excel(data_dir / "sku_master.xlsx")
    dcs = pd.read_excel(data_dir / "dc_master.xlsx")
    purchase_orders = pd.read_excel(data_dir / "vendor_po_data.xlsx")
    vendors = pd.read_excel(data_dir / "vendors_master.xlsx")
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
    inventory["inventory_as_of_datetime"] = pd.to_datetime(
        inventory["inventory_as_of_datetime"]
    )
    rca = derive_closed_order_rca(orders, purchase_orders, dcs)
    orders = orders.merge(skus, on="sku_id", how="left").merge(
        dcs[["dc_id", "dc_name"]], on="dc_id", how="left"
    )
    inventory = (
        inventory.merge(skus, on="sku_id", how="left")
        .merge(dcs[["dc_id", "dc_name"]], on="dc_id", how="left")
        .assign(
            free_stock=lambda frame: (
                frame["stock_on_hand_quantity"] - frame["reserved_quantity"]
            )
        )
    )
    return orders, inventory, skus, dcs, purchase_orders, vendors, rca


@st.cache_resource
def load_manager_models(data_dir: Path) -> dict:
    return train_risk_models(data_dir)


def compact_currency(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.0f}K"
    return f"${value:,.0f}"


def manager_css() -> str:
    return """
    <style>
    :root {
        --purple: #5A2A82; --purple-dark: #321543; --lavender: #F2EDF6;
        --grey-050: #FAFAFA; --grey-100: #F3F3F3; --grey-300: #D5D5D5;
        --grey-600: #666666; --black: #111111; --white: #FFFFFF;
    }
    .stApp {background: var(--white); color: var(--black);}
    .stApp p, .stApp li, .stApp label, .stApp small,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {color: var(--black) !important;}
    [data-testid="stSidebar"] {background: var(--grey-050);
        border-right: 1px solid var(--grey-300);}
    [data-testid="stHeader"] {background: rgba(255,255,255,.96);}
    h1 {color: var(--purple-dark); font-size: 2rem !important;}
    h2, h3 {color: var(--black);}
    [data-testid="stMetric"] {background: var(--grey-100);
        border: 0; border-radius: 18px; padding: 1rem 1.15rem;
        min-height: 118px;}
    [data-testid="stMetricLabel"] {color: var(--grey-600);}
    [data-testid="stMetricValue"] {color: var(--black);}
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: break-word !important;
        line-height: 1.1 !important;
    }
    [data-testid="stTabs"] button {color: var(--grey-600);
        font-size: 1.05rem; font-weight: 600;}
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--purple-dark); border-bottom-color: var(--purple);}
    .stButton>button, .stDownloadButton>button,
    [data-testid="stFormSubmitButton"]>button {background: var(--purple);
        color: white; border: 1px solid var(--purple); border-radius: 12px;}
    .stButton>button *, .stDownloadButton>button *,
    [data-testid="stFormSubmitButton"]>button * {color: white !important;}
    [data-testid="stDataFrame"], [data-testid="stExpander"] {
        border: 1px solid var(--grey-300); border-radius: 14px;}
    [data-testid="stAlert"] {background: var(--lavender);
        color: var(--black); border: 1px solid #B9A1CC;}
    div[data-baseweb="select"]>div, .stTextInput input,
    .stTextArea textarea, .stNumberInput input {
        background: white; color: black; border-color: var(--grey-300);}
    [role="option"], [role="listbox"] {background: white; color: black !important;}
    .manager-note {color: var(--grey-600); font-size: .92rem;}
    .pill {display:inline-block; background:#EEE8F5; color:#321543;
        padding:.25rem .65rem; border-radius:999px; margin-right:.35rem;
        font-weight:600; font-size:.85rem;}
    .action-card {background:#F4F1F8; border-left:5px solid var(--purple);
        border-radius:14px; padding:1.1rem 1.25rem;}
    [data-testid="stTable"] table {table-layout: fixed; width: 100%;}
    [data-testid="stTable"] th, [data-testid="stTable"] td {
        white-space: normal !important; overflow: visible !important;
        text-overflow: clip !important; word-break: break-word !important;
        vertical-align: top; font-size: .86rem;
    }
    .card-grid {display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
        gap:1rem; margin:.75rem 0 1.25rem;}
    .card-grid.three {grid-template-columns:repeat(3,minmax(0,1fr));}
    .wrap-card {background:#F3F3F3; border-radius:24px; padding:1.2rem 1.35rem;
        min-height:112px; overflow:visible;}
    .wrap-card .label {color:#666; font-size:1rem; margin-bottom:.4rem;}
    .wrap-card .value {color:#111; font-size:1.75rem; line-height:1.15;
        font-weight:600; white-space:normal; word-break:break-word;}
    .pathway-row {margin:.85rem 0;}
    .pathway-label {display:flex; justify-content:space-between; gap:1rem;
        font-size:1.05rem; color:#111; margin-bottom:.35rem;}
    .pathway-track {height:13px; background:#E5E5E5; border-radius:999px;
        overflow:hidden;}
    .pathway-fill {height:100%; border-radius:999px;}
    .driver-row {display:grid; grid-template-columns:minmax(220px,1.5fr)
        minmax(180px,1fr) 70px; align-items:center; gap:1rem; margin:.85rem 0;}
    .driver-label {font-size:1rem; line-height:1.25; color:#111;
        white-space:normal; word-break:break-word;}
    .driver-track {height:16px; background:#E5E5E5; border-radius:999px;
        position:relative; overflow:hidden;}
    .driver-fill-positive {height:100%; background:#D2643E; border-radius:999px;
        margin-left:auto;}
    .driver-fill-negative {height:100%; background:#188A45; border-radius:999px;}
    .driver-value {font-size:1rem; font-weight:650; color:#111; text-align:right;}
    .risk-stack {height:30px; display:flex; overflow:hidden; border-radius:999px;
        background:#E5E5E5; margin:1rem 0;}
    .risk-segment {height:100%; min-width:0;}
    .risk-legend {display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
        gap:.65rem 1.5rem; margin:.75rem 0 1rem;}
    .risk-legend-item {display:flex; align-items:center; gap:.6rem;
        color:#111; font-size:1rem; white-space:normal;}
    .risk-dot {width:14px; height:14px; border-radius:50%; flex:0 0 14px;}
    @media (max-width: 900px) {
        .card-grid {grid-template-columns:1fr;}
        .card-grid.three {grid-template-columns:1fr;}
        .driver-row {grid-template-columns:1fr;}
        .driver-value {text-align:left;}
    }
    </style>
    """


def wrapping_cards(
    cards: list[tuple[str, str]],
    columns: int = 2,
) -> str:
    content = "".join(
        (
            '<div class="wrap-card">'
            f'<div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>'
            "</div>"
        )
        for label, value in cards
    )
    grid_class = "card-grid three" if columns == 3 else "card-grid"
    return f'<div class="{grid_class}">{content}</div>'


def pathway_progress_html(pathways: pd.Series) -> str:
    rows = []
    for label, probability in pathways.items():
        colour = PATHWAY_COLOURS.get(label, "#5A2A82")
        rows.append(
            '<div class="pathway-row">'
            '<div class="pathway-label">'
            f"<span>{escape(label)}</span><strong>{probability:.0%}</strong>"
            "</div>"
            '<div class="pathway-track">'
            f'<div class="pathway-fill" style="width:{probability * 100:.1f}%;'
            f'background:{colour};"></div></div></div>'
        )
    return "".join(rows)


def shap_drivers_html(explanation: pd.DataFrame) -> str:
    risk_drivers = explanation[
        explanation["Direction"].eq("Risk driver")
    ].head(3)
    protective = explanation[
        explanation["Direction"].eq("Protective")
    ].head(1)
    drivers = pd.concat([risk_drivers, protective], ignore_index=True)
    max_impact = max(drivers["Model impact"].abs().max(), 1e-9)
    rows = []
    for _, row in drivers.iterrows():
        impact = float(row["Model impact"])
        width = min(abs(impact) / max_impact * 100, 100)
        positive = impact >= 0
        css_class = (
            "driver-fill-positive" if positive else "driver-fill-negative"
        )
        value = f"{impact:+.2f}"
        rows.append(
            '<div class="driver-row">'
            f'<div class="driver-label">{escape(str(row["Factor"]))}</div>'
            '<div class="driver-track">'
            f'<div class="{css_class}" style="width:{width:.1f}%;"></div>'
            "</div>"
            f'<div class="driver-value">{value}</div>'
            "</div>"
        )
    return "".join(rows)


def attribution_stack_html(order: pd.Series) -> str:
    baseline = max(
        float(order["overall_baseline_unexplained_risk"])
        + float(order["overall_deterministic_override_residual"]),
        0,
    )
    total = max(float(order["overall_risk"]), 1e-9)
    explainable = max(total - baseline, 0)
    components = [
        (
            "Vendor / Procurement",
            explainable * float(order["overall_vendor_attribution_share"]),
        ),
        (
            "Inventory",
            explainable * float(order["overall_inventory_attribution_share"]),
        ),
        (
            "DC / Warehouse",
            explainable * float(order["overall_dc_attribution_share"]),
        ),
        (
            "Transportation",
            explainable * float(order["overall_transport_attribution_share"]),
        ),
        (
            "Customer",
            explainable * float(order["overall_customer_attribution_share"]),
        ),
        ("Baseline / Unexplained", baseline),
    ]
    colours = {
        "Vendor / Procurement": "#6F42C1",
        "Inventory": "#43A65A",
        "DC / Warehouse": "#EF7D32",
        "Transportation": "#F5BF3F",
        "Customer": "#8651E6",
        "Baseline / Unexplained": "#DE746C",
    }
    segments = "".join(
        (
            '<div class="risk-segment" '
            f'style="width:{max(value, 0) / total * 100:.2f}%;'
            f'background:{colours[label]};"></div>'
        )
        for label, value in components
    )
    legend = "".join(
        (
            '<div class="risk-legend-item">'
            f'<span class="risk-dot" style="background:{colours[label]};"></span>'
            f"<span>{escape(label)} <strong>{value * 100:.1f}</strong></span>"
            "</div>"
        )
        for label, value in components
    )
    return (
        f'<div class="risk-stack">{segments}</div>'
        f'<div class="risk-legend">{legend}</div>'
        f'<div class="manager-note">Risk contributions reconcile to '
        f'{total:.0%} Overall OTIF risk.</div>'
    )


def apply_global_scope(
    orders: pd.DataFrame,
    active: pd.DataFrame,
    delivered: pd.DataFrame,
    search: str,
    dc_id: str | None,
    horizon: str,
    as_of: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if dc_id:
        active = active[active["dc_id"].eq(dc_id)]
        delivered = delivered[delivered["dc_id"].eq(dc_id)]
    horizon_days = {
        "Next 24 hours": 1,
        "Next 3 days": 3,
        "Next 7 days": 7,
        "Next 30 days": 30,
    }.get(horizon)
    if horizon_days:
        active = active[
            active["promised_window_end"]
            <= as_of + pd.Timedelta(days=horizon_days)
        ]
        delivered = delivered[
            delivered["actual_delivery_datetime"]
            >= delivered["actual_delivery_datetime"].max()
            - pd.Timedelta(days=horizon_days)
        ]
    if search:
        columns = [
            "order_id",
            "order_line_id",
            "sku_id",
            "sku_name",
            "dc_id",
            "dc_name",
            "customer_id",
            "carrier_id",
            "destination_pincode",
        ]
        active_text = active[columns].fillna("").astype(str).agg(" ".join, axis=1)
        delivered_text = (
            delivered[columns].fillna("").astype(str).agg(" ".join, axis=1)
        )
        active = active[active_text.str.contains(search, case=False, regex=False)]
        delivered = delivered[
            delivered_text.str.contains(search, case=False, regex=False)
        ]
    return active, delivered


def prepare_manager_portfolio(data_dir: Path) -> dict:
    (
        orders,
        inventory,
        _,
        dcs,
        purchase_orders,
        vendors,
        rca,
    ) = load_manager_data(data_dir)
    models = load_manager_models(data_dir)
    as_of = inventory["inventory_as_of_datetime"].max()
    active = orders[orders["order_status"].isin(ACTIVE_STATUSES)].copy()
    active["hours_to_promise"] = (
        active["promised_window_end"] - as_of
    ).dt.total_seconds() / 3600
    active["quantity_gap"] = (
        active["ordered_quantity"] - active["allocated_quantity"]
    ).clip(lower=0)
    active = score_active_orders(active, models, as_of).merge(
        inventory[
            [
                "sku_id",
                "dc_id",
                "free_stock",
                "safety_stock_quantity",
                "stock_on_hand_quantity",
                "reserved_quantity",
            ]
        ],
        on=["sku_id", "dc_id"],
        how="left",
    )
    active["below_safety_stock"] = (
        active["free_stock"] <= active["safety_stock_quantity"]
    )
    contested = (
        active[
            active["quantity_gap"].gt(0)
            & active["free_stock"].notna()
        ]
        .groupby(["sku_id", "dc_id"], as_index=False)
        .agg(
            competing_orders=("order_id", "nunique"),
            unallocated_demand=("quantity_gap", "sum"),
            free_stock=("free_stock", "first"),
        )
    )
    contested = contested[
        contested["competing_orders"].ge(2)
        & contested["unallocated_demand"].gt(contested["free_stock"])
    ]
    active = active.merge(
        contested[
            [
                "sku_id",
                "dc_id",
                "competing_orders",
                "unallocated_demand",
            ]
        ],
        on=["sku_id", "dc_id"],
        how="left",
    )
    active["resource_contested"] = active["competing_orders"].notna()
    active = add_order_impacts(active)
    active["recoverability_status"] = "Monitor"
    active.loc[active["overall_risk"].ge(.50), "recoverability_status"] = "Prevent"
    active.loc[
        active["hours_to_promise"].lt(0)
        | (
            active["planned_ship_datetime"].lt(as_of)
            & active["actual_ship_datetime"].isna()
        ),
        "recoverability_status",
    ] = "Recover"
    active["risk_tier"] = pd.cut(
        active["model_overall_probability"],
        bins=[-0.001, .40, .70, .90, 1.001],
        labels=["Low", "Medium", "High", "Critical"],
    )
    active["lane"] = (
        active["dc_id"].astype(str)
        + " · "
        + active["carrier_id"].fillna("Unassigned").astype(str)
        + " · "
        + active["destination_pincode"].astype(str)
    )
    active["top_probable_sub_root_cause"] = active[
        "top_probable_subcauses"
    ].str.split(" · ").str[0]
    delivered = orders[orders["order_status"].eq("Delivered")].copy()
    delivered["time_failure"] = (
        delivered["actual_delivery_datetime"] > delivered["promised_window_end"]
    )
    delivered["full_failure"] = (
        delivered["delivered_quantity"] < delivered["ordered_quantity"]
    )
    delivered["otif_success"] = ~(
        delivered["time_failure"] | delivered["full_failure"]
    )
    delivered = delivered.merge(
        rca[
            [
                "order_line_id",
                *RCA_CAUSES,
                "rca_unresolved",
                "primary_category",
                "primary_cause",
                "secondary_causes",
                "matched_po_id",
                "cause_count",
            ]
        ],
        on="order_line_id",
        how="left",
    )
    return {
        "orders": orders,
        "inventory": inventory,
        "dcs": dcs,
        "purchase_orders": purchase_orders,
        "vendors": vendors,
        "models": models,
        "as_of": as_of,
        "active": active,
        "delivered": delivered,
    }


def render_executive(
    active: pd.DataFrame,
    delivered: pd.DataFrame,
    models: dict,
    as_of: pd.Timestamp,
) -> None:
    st.subheader("Executive overview")
    otif = delivered["otif_success"].mean() if not delivered.empty else 0
    prevent = active[active["recoverability_status"].eq("Prevent")]
    recover = active[active["recoverability_status"].eq("Recover")]
    top_issue = (
        active["dominant_attributed_pathway"].mode().iloc[0]
        if not active.empty
        else "No current exposure"
    )
    cards = st.columns(3)
    cards[0].metric("Realized OTIF", f"{otif:.1%}")
    cards[1].metric(
        "Pre-breach orders at risk",
        f"{prevent['order_id'].nunique():,}",
        delta=f"{compact_currency(prevent['value_at_risk'].sum())} value at risk",
        delta_color="off",
    )
    cards[2].metric(
        "Already breached",
        f"{recover['order_id'].nunique():,}",
        delta="Recovery queue",
        delta_color="off",
    )
    cards = st.columns(3)
    cards[0].metric(
        "Expected risky quantity",
        f"{active['expected_risky_quantity'].sum():,.0f}",
        delta="Units",
        delta_color="off",
    )
    cards[1].metric(
        "Portfolio value at risk",
        compact_currency(active["value_at_risk"].sum()),
        delta=(
            f"{compact_currency(active['estimated_lost_revenue'].sum())} "
            "expected lost revenue"
        ),
        delta_color="off",
    )
    cards[2].metric(
        "Top operational issue",
        top_issue,
        delta="Dominant attributed pathway",
        delta_color="off",
    )

    trend, exposure = st.columns(2)
    with trend:
        st.markdown("**OTIF trend · Last 8 weeks**")
        weekly = delivered.copy()
        weekly["Week"] = weekly["actual_delivery_datetime"].dt.to_period("W").apply(
            lambda period: period.start_time
        )
        weekly = (
            weekly.groupby("Week")["otif_success"].mean().tail(8)
        )
        st.line_chart(weekly)
    with exposure:
        st.markdown("**Future exposure by pathway**")
        pathway = pd.Series(
            {
                "Vendor / Procurement": active[
                    "overall_vendor_risk_contribution"
                ].clip(lower=0).sum(),
                "Inventory": active[
                    "overall_inventory_risk_contribution"
                ].clip(lower=0).sum(),
                "DC / Warehouse": active[
                    "overall_dc_risk_contribution"
                ].clip(lower=0).sum(),
                "Transportation": active[
                    "overall_transport_risk_contribution"
                ].clip(lower=0).sum(),
                "Customer": active[
                    "overall_customer_risk_contribution"
                ].clip(lower=0).sum(),
            }
        ).sort_values()
        st.bar_chart(pathway, horizontal=True)

    st.markdown("**Top actions requiring attention today**")
    action_rows = []
    candidates = prevent.sort_values(
        ["value_at_risk", "model_overall_probability"],
        ascending=False,
    ).head(3)
    for _, order in candidates.iterrows():
        package = build_action_package(order, None, as_of).iloc[0]
        action_rows.append(
            {
                "Order": order["order_id"],
                "Recommended action": package["Recommended action"],
                "Owner": package["Action owner"],
                "Decision deadline": package["Decision deadline"],
                "Value exposed": compact_currency(order["value_at_risk"]),
            }
        )
    st.table(
        pd.DataFrame(action_rows).assign(
            **{
                "Decision deadline": lambda frame: pd.to_datetime(
                    frame["Decision deadline"]
                ).dt.strftime("%d %b, %H:%M")
            }
        ),
    )


def render_diagnose(
    delivered: pd.DataFrame,
    models: dict,
) -> None:
    st.subheader("Diagnose past failures")
    failure_type = st.selectbox(
        "Failure type",
        ["All failure types", "Late only", "Short only", "Late and short"],
    )
    scoped = delivered.copy()
    if failure_type == "Late only":
        scoped = scoped[scoped["time_failure"] & ~scoped["full_failure"]]
    elif failure_type == "Short only":
        scoped = scoped[~scoped["time_failure"] & scoped["full_failure"]]
    elif failure_type == "Late and short":
        scoped = scoped[scoped["time_failure"] & scoped["full_failure"]]
    metrics = st.columns(5)
    metrics[0].metric("OTIF success", f"{delivered['otif_success'].mean():.1%}")
    metrics[1].metric(
        "Late only",
        f"{(delivered['time_failure'] & ~delivered['full_failure']).sum():,}",
    )
    metrics[2].metric(
        "Short only",
        f"{(~delivered['time_failure'] & delivered['full_failure']).sum():,}",
    )
    metrics[3].metric(
        "Late + short",
        f"{(delivered['time_failure'] & delivered['full_failure']).sum():,}",
    )
    metrics[4].metric(
        "Missed-order value",
        compact_currency(delivered.loc[~delivered["otif_success"], "order_value"].sum()),
    )
    trend, pareto = st.columns(2)
    with trend:
        weekly = delivered.copy()
        weekly["Week"] = weekly["actual_delivery_datetime"].dt.to_period("W").apply(
            lambda period: period.start_time
        )
        st.markdown("**Historical OTIF trend**")
        st.line_chart(weekly.groupby("Week")["otif_success"].mean())
    with pareto:
        st.markdown("**Root-cause Pareto**")
        counts = (
            delivered[list(RCA_CAUSES)]
            .sum()
            .rename(index=RCA_CAUSES)
            .nlargest(8)
            .sort_values()
        )
        st.bar_chart(counts, horizontal=True)

    failed = delivered[~delivered["otif_success"]]
    hotspots = []
    for kind, column in [
        ("Vendor PO", "matched_po_id"),
        ("DC", "dc_id"),
        ("SKU", "sku_id"),
        ("Customer", "customer_id"),
        ("Carrier", "carrier_id"),
    ]:
        top = failed[column].dropna().value_counts().head(3)
        hotspots.extend(
            {
                "Entity type": kind,
                "Entity": entity,
                "Historical failed orders": count,
            }
            for entity, count in top.items()
        )
    st.markdown("**Repeated historical hotspots**")
    st.dataframe(pd.DataFrame(hotspots), hide_index=True, width="stretch")

    options = scoped.sort_values(
        ["cause_count", "order_value"],
        ascending=False,
    )["order_id"].tolist()
    if not options:
        st.info("No delivered orders match the selected failure type.")
        return
    selected_id = st.selectbox("Search delivered Order ID", options)
    selected = scoped[scoped["order_id"].eq(selected_id)].iloc[0]
    delay = max(
        (
            selected["actual_delivery_datetime"]
            - selected["promised_window_end"]
        ).total_seconds()
        / 3600,
        0,
    )
    short = max(selected["ordered_quantity"] - selected["delivered_quantity"], 0)
    outcome = (
        "Late and short"
        if delay > 0 and short > 0
        else ("Late" if delay > 0 else "Short")
    )
    cards = st.columns(4)
    cards[0].metric("OTIF outcome", outcome)
    cards[1].metric("Delay", f"{delay:.0f}h")
    cards[2].metric("Quantity short", f"{short:.0f}")
    cards[3].metric("Order value affected", compact_currency(selected["order_value"]))
    contributing = [
        display
        for key, display in RCA_CAUSES.items()
        if selected.get(key, 0) == 1 and display != selected["primary_cause"]
    ]
    st.markdown("**Root-cause diagnosis**")
    st.markdown(
        f"""
        <div class="action-card">
        <span class="manager-note">Originating cause</span><br>
        <strong>{selected['primary_cause']}</strong><br><br>
        <span class="manager-note">Contributing causes</span><br>
        {' · '.join(contributing) if contributing else 'None identified'}<br><br>
        <span class="manager-note">Value impact</span><br>
        {compact_currency(selected['order_value'] * CONVERSION_LOSS_RATE)} estimated
        lost revenue · {compact_currency(selected['order_value'] * PENALTY_RATE)}
        penalty exposure
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Observed event chronology**")
    chronology = pd.DataFrame(
        [
            {
                "Event": "Order received",
                "Timestamp": selected["order_datetime"],
                "Interpretation": "Demand entered network",
            },
            {
                "Event": "Order ready",
                "Timestamp": selected["ready_to_ship_datetime"],
                "Interpretation": (
                    "Ready after plan"
                    if selected["ready_to_ship_datetime"]
                    > selected["planned_ship_datetime"]
                    else "Ready on time"
                ),
            },
            {
                "Event": "Shipment dispatched",
                "Timestamp": selected["actual_ship_datetime"],
                "Interpretation": "DC-to-carrier handoff",
            },
            {
                "Event": "Customer delivery",
                "Timestamp": selected["actual_delivery_datetime"],
                "Interpretation": outcome,
            },
        ]
    ).sort_values("Timestamp")
    st.dataframe(
        chronology,
        hide_index=True,
        width="stretch",
        column_config={
            "Timestamp": st.column_config.DatetimeColumn(
                format="DD MMM YYYY, HH:mm"
            )
        },
    )
    with st.expander("View evidence and calculation logic"):
        st.write(
            f"Responsible function: **{selected['primary_category']}**"
        )
        st.write(
            f"Ordered → allocated → shipped → delivered: "
            f"**{selected['ordered_quantity']:.0f} → "
            f"{selected['allocated_quantity']:.0f} → "
            f"{selected['shipped_quantity']:.0f} → "
            f"{selected['delivered_quantity']:.0f}**"
        )
        st.write(
            f"Delivery exception: **{selected['delivery_exception_code']}**"
        )
        st.write(
            "Cause occurrences are non-exclusive; every applicable deterministic "
            "rule runs independently."
        )


def diverging_shap_chart(explanation: pd.DataFrame) -> alt.Chart:
    chart_data = explanation.head(4).copy()
    chart_data["Colour"] = chart_data["Direction"].map(
        {"Risk driver": "Risk increasing", "Protective": "Protective"}
    )
    return (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusEnd=5)
        .encode(
            x=alt.X("Model impact:Q", title="Model impact"),
            y=alt.Y("Factor:N", sort="-x", title=None),
            color=alt.Color(
                "Colour:N",
                scale=alt.Scale(
                    domain=["Risk increasing", "Protective"],
                    range=["#D45B32", "#168A45"],
                ),
                legend=None,
            ),
            tooltip=[
                "Factor",
                "Actual value",
                "Healthy benchmark",
                "Model impact",
            ],
        )
        .properties(height=160)
    )


def attribution_chart(order: pd.Series) -> alt.Chart:
    data = pd.DataFrame(
        {
            "Pathway": [
                "Vendor / Procurement",
                "Inventory",
                "DC / Warehouse",
                "Transportation",
                "Customer",
                "Baseline / Unexplained",
            ],
            "Risk points": [
                max(order["overall_vendor_risk_contribution"], 0),
                max(order["overall_inventory_risk_contribution"], 0),
                max(order["overall_dc_risk_contribution"], 0),
                max(order["overall_transport_risk_contribution"], 0),
                max(order["overall_customer_risk_contribution"], 0),
                max(
                    order["overall_baseline_unexplained_risk"]
                    + order["overall_deterministic_override_residual"],
                    0,
                ),
            ],
        }
    )
    data["Group"] = "Overall OTIF risk"
    return (
        alt.Chart(data)
        .mark_bar(cornerRadius=6)
        .encode(
            x=alt.X("Risk points:Q", stack="zero", axis=None),
            y=alt.Y("Group:N", axis=None),
            color=alt.Color(
                "Pathway:N",
                scale=alt.Scale(
                    domain=list(PATHWAY_COLOURS),
                    range=list(PATHWAY_COLOURS.values()),
                ),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=["Pathway", alt.Tooltip("Risk points:Q", format=".1%")],
        )
        .properties(height=90)
    )


def entity_manager_table(
    rollups: dict[str, pd.DataFrame],
    entity_type: str,
) -> tuple[pd.DataFrame, str, str, str]:
    if entity_type == "Vendors":
        source = rollups["vendor"].copy()
        table = pd.DataFrame(
            {
                "Entity": source["vendor_id"] + " · " + source["vendor_name"],
                "At-risk orders": source["Linked lines"],
                "Risky quantity": source["Vendor attributed exposure"],
                "Value at risk": source["Vendor value at risk"],
                "Risk intensity": source["Average contribution"],
                "Dominant issue": "Vendor / Procurement",
                "Recommended response": "Expedite or escalate open POs",
            }
        )
        return table, "Vendor attributed exposure", "Vendor value at risk", "Vendor"
    if entity_type == "Distribution centres":
        source = rollups["dc"].copy()
        table = pd.DataFrame(
            {
                "Entity": source["dc_id"] + " · " + source["dc_name"],
                "At-risk orders": source["High-risk lines"],
                "Risky quantity": source["Expected risky quantity"],
                "Value at risk": source["Value at risk"],
                "Risk intensity": source["Average risk"],
                "Dominant issue": "DC capacity / backlog",
                "Recommended response": "Prioritize wave or rebalance capacity",
            }
        )
        return table, "DC attributed exposure", "Value at risk", "DC"
    if entity_type == "Lanes":
        source = rollups["lane"].copy()
        table = pd.DataFrame(
            {
                "Entity": (
                    source["dc_id"]
                    + " · "
                    + source["carrier_id"]
                    + " · "
                    + source["destination_pincode"].astype(str)
                ),
                "At-risk orders": source["Open lines"],
                "Risky quantity": source["Expected transport late lines"],
                "Value at risk": source["Time value at risk"],
                "Risk intensity": source["Average risk"],
                "Dominant issue": "Transportation delay",
                "Recommended response": "Intervene on carrier or route",
            }
        )
        return table, "Expected transport late lines", "Time value at risk", "Lane"
    if entity_type == "SKUs":
        source = rollups["sku"].copy()
        table = pd.DataFrame(
            {
                "Entity": source["sku_id"] + " · " + source["sku_name"],
                "At-risk orders": source["High-risk lines"],
                "Risky quantity": source["Expected risky quantity"],
                "Value at risk": source["Value at risk"],
                "Risk intensity": source["Average risk"],
                "Dominant issue": source["Dominant attributed pathway"],
                "Recommended response": "Reallocate stock or alternate source",
            }
        )
        return table, "Expected risky quantity", "Value at risk", "SKU"
    if entity_type == "Customers":
        source = rollups["customer"].copy()
        table = pd.DataFrame(
            {
                "Entity": source["customer_id"],
                "At-risk orders": source["High-risk lines"],
                "Risky quantity": source["Expected risky quantity"],
                "Value at risk": source["Value at risk"],
                "Risk intensity": source["Average risk"],
                "Dominant issue": source["Dominant attributed pathway"],
                "Recommended response": "Protect exposed orders; confirm appointment",
            }
        )
        return table, "Expected risky lines", "Value at risk", "Customer"
    source = rollups["carrier"].copy()
    table = pd.DataFrame(
        {
            "Entity": source["carrier_id"],
            "At-risk orders": source["High-risk lines"],
            "Risky quantity": source["Expected transport late lines"],
            "Value at risk": source["Time value at risk"],
            "Risk intensity": source["Average risk"],
            "Dominant issue": source["Dominant issue"],
            "Recommended response": source["Recommended response"],
        }
    )
    return table, "Expected transport late lines", "Time value at risk", "Carrier"


def render_prevent(
    active: pd.DataFrame,
    models: dict,
    purchase_orders: pd.DataFrame,
    vendors: pd.DataFrame,
    as_of: pd.Timestamp,
    output_dir: Path,
) -> None:
    st.subheader("Prevent future failures")
    order_tab, entity_tab = st.tabs(["At-risk orders", "At-risk entities"])
    rollups = build_entity_rollups(active, purchase_orders, vendors, as_of)
    with order_tab:
        control_a, control_b = st.columns([3, 1])
        with control_a:
            queue = st.radio(
                "Queue",
                ["Prevent", "Recover", "Monitor"],
                horizontal=True,
            )
        with control_b:
            top_n = st.selectbox("Show", [5, 10, 20], index=0)
        scoped = active[active["recoverability_status"].eq(queue)].copy()
        scoped = scoped.assign(
            rank_score=scoped["model_overall_probability"]
            * scoped["value_at_risk"]
        ).nlargest(top_n, "rank_score")
        st.markdown(f"**{len(active[active['recoverability_status'].eq(queue)])} qualifying orders · Showing Top {len(scoped)}**")
        if scoped.empty:
            st.info("No orders currently qualify for this queue.")
            return
        actions = {}
        rows = []
        for _, order in scoped.iterrows():
            package = build_action_package(order, None, as_of).iloc[0]
            actions[order["order_id"]] = package
            rows.append(
                {
                    "Order": f"{order['order_id']} · {queue}",
                    "Promise remaining": (
                        f"{order['hours_to_promise']:.1f}h"
                        if order["hours_to_promise"] >= 0
                        else f"{order['hours_to_promise']:.1f}h"
                    ),
                    "OTIF risk": (
                        "Confirmed"
                        if order["current_time_failure_confirmed"]
                        else f"{order['model_overall_probability']:.0%}"
                    ),
                    "Value at risk": compact_currency(order["value_at_risk"]),
                    "Main issue": order["top_probable_subcauses"].split(" · ")[0],
                    "Recommended action": package["Recommended action"],
                    "Owner": package["Action owner"],
                }
            )
        st.table(pd.DataFrame(rows))
        selected_id = st.selectbox("Select order for decision cockpit", scoped["order_id"])
        selected_frame = scoped[scoped["order_id"].eq(selected_id)]
        order = selected_frame.iloc[0]
        pathway = action_pathway(order)
        post_risk = (
            None
            if order["current_time_failure_confirmed"]
            else estimate_post_action_risk(
                selected_frame,
                models,
                as_of,
                pathway,
            )
        )
        action = build_action_package(order, post_risk, as_of).iloc[0]
        st.markdown(f"### {order['order_id']} · Decision cockpit")
        st.caption(
            f"{order['recoverability_status']} · "
            f"{order['hours_to_promise']:.1f} hours remaining · "
            f"{order['risk_tier']}"
        )
        st.markdown(
            wrapping_cards(
                [
                    (
                        "Time risk",
                        (
                            "Confirmed"
                            if order["current_time_failure_confirmed"]
                            else f"{order['model_time_probability']:.0%}"
                        ),
                    ),
                    ("Full risk", f"{order['model_full_probability']:.0%}"),
                    (
                        "Overall OTIF risk",
                        (
                            "Confirmed"
                            if order["current_time_failure_confirmed"]
                            else f"{order['model_overall_probability']:.0%}"
                        ),
                    ),
                    (
                        "Risky quantity",
                        f"{order['expected_risky_quantity']:.0f}",
                    ),
                    ("Value at risk", compact_currency(order["value_at_risk"])),
                    (
                        "Confidence",
                        f"{order['pathway_confidence']} confidence",
                    ),
                ]
            ),
            unsafe_allow_html=True,
        )
        pathway_columns = {
            "Vendor / Procurement": "vendor_pathway_probability",
            "Inventory Availability": "inventory_pathway_probability",
            "DC / Warehouse": "dc_pathway_probability",
            "Transportation": "transport_pathway_probability",
            "Customer Delivery": "customer_pathway_probability",
        }
        likely = pd.Series(
            {label: order[column] for label, column in pathway_columns.items()}
        ).nlargest(2)
        st.markdown("**What is likely causing the risk?**")
        st.markdown(pathway_progress_html(likely), unsafe_allow_html=True)
        st.caption(
            "Top sub-causes: "
            + " · ".join(order["top_probable_subcauses"].split(" · ")[:3])
        )
        with st.expander("View all pathway evidence"):
            all_pathways = pd.DataFrame(
                {
                    "Pathway": list(pathway_columns),
                    "Likelihood": [
                        order[column] for column in pathway_columns.values()
                    ],
                }
            )
            st.dataframe(all_pathways, hide_index=True, width="stretch")
        st.markdown("**Why was this order flagged?**")
        explanation = explain_active_order(
            selected_frame,
            models,
            as_of,
            "time_failure",
        )
        st.markdown(shap_drivers_html(explanation), unsafe_allow_html=True)
        st.caption(
            "Prediction drivers explain model behaviour; they are not proof of causality."
        )
        st.markdown("**Where does the risk come from?**")
        st.markdown(
            attribution_stack_html(order),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="action-card">
            <span class="manager-note">Recommended action</span><br>
            <strong>{action['Recommended action']}</strong><br><br>
            Owner: {action['Action owner']} · Decision by
            {pd.Timestamp(action['Decision deadline']):%d %b, %H:%M} ·
            Feasibility: {action['Feasibility']}<br><br>
            <span class="manager-note">Expected effect</span><br>
            {action['Current model risk']:.0%} →
            {action['Expected post-action risk']:.0%}
            ({action['Expected risk reduction']:.0%} reduction) ·
            {compact_currency(action['Expected value protected'])} expected value protected
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(action["Estimate label"])
        decision_buttons = st.columns(4)
        decisions = [
            ("Approve", "Approved"),
            ("Modify", "Modified"),
            ("Defer", "Deferred"),
            ("Escalate", "Deferred"),
        ]
        for column, (button_label, decision) in zip(decision_buttons, decisions):
            if column.button(button_label, key=f"{button_label}-{selected_id}"):
                record_decision(
                    output_dir,
                    order,
                    action,
                    decision,
                    action["Action owner"],
                    pd.Timestamp(action["Decision deadline"]),
                    "",
                    "Escalated from manager cockpit" if button_label == "Escalate" else "",
                )
                st.success(f"{button_label} decision recorded.")
    with entity_tab:
        controls = st.columns(2)
        with controls[0]:
            entity_type = st.selectbox(
                "Future at-risk entity",
                [
                    "Vendors",
                    "Distribution centres",
                    "Lanes",
                    "SKUs",
                    "Customers",
                    "Carriers",
                ],
            )
        with controls[1]:
            top_n = st.selectbox("Show entities", [5, 10, 20, 50], index=0)
        table, _, _, entity_label = entity_manager_table(rollups, entity_type)
        table = table.head(top_n).copy()
        table.insert(0, "Rank", range(1, len(table) + 1))
        st.markdown(f"**Top future at-risk {entity_type.lower()}**")
        chart_table = table.copy()
        display_table = table.copy()
        display_table["Value at risk"] = display_table["Value at risk"].map(
            compact_currency
        )
        display_table["Risk intensity"] = display_table["Risk intensity"].map(
            lambda value: f"{value:.0%}"
        )
        display_table["Risky quantity"] = display_table["Risky quantity"].map(
            lambda value: f"{value:,.0f}"
        )
        st.table(display_table)
        if not table.empty:
            chart = (
                alt.Chart(chart_table)
                .mark_circle(opacity=.75)
                .encode(
                    x=alt.X("Risk intensity:Q", title="Risk intensity"),
                    y=alt.Y("Value at risk:Q", title="Value at risk"),
                    size=alt.Size("Risky quantity:Q", legend=None),
                    color=alt.Color("Dominant issue:N", legend=None),
                    tooltip=list(table.columns),
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)
            selected_entity = st.selectbox(
                f"Selected {entity_label.lower()}",
                display_table["Entity"],
            )
            selected = display_table[
                display_table["Entity"].eq(selected_entity)
            ].iloc[0]
            st.markdown(
                wrapping_cards(
                    [
                        ("Selected entity", str(selected_entity)),
                        ("Value at risk", str(selected["Value at risk"])),
                        (
                            "Recommended response",
                            str(selected["Recommended response"]),
                        ),
                    ],
                    columns=3,
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "Entity rankings use Shapley-attributed risk from open orders. "
                "Bayesian likelihood explains mechanism, not responsibility share."
            )


def render_trust(
    models: dict,
    data_dir: Path,
) -> None:
    st.subheader("Model trust & assumptions")
    metrics = st.columns(6)
    metrics[0].metric(
        "Time recall", f"{models['metrics']['time_failure_recall']:.0%}"
    )
    metrics[1].metric(
        "Time precision", f"{models['metrics']['time_failure_precision']:.0%}"
    )
    metrics[2].metric(
        "Full recall", f"{models['metrics']['full_failure_recall']:.0%}"
    )
    metrics[3].metric(
        "Full precision", f"{models['metrics']['full_failure_precision']:.0%}"
    )
    metrics[4].metric(
        "Overall Brier", f"{models['metrics']['overall_failure_brier']:.3f}"
    )
    metrics[5].metric(
        "Model disagreement", f"{models['bayesian_disagreement_rate']:.1%}"
    )
    validation, bayesian, audit, history = st.tabs(
        ["Validation", "Bayesian", "Audit & leakage", "History & assumptions"]
    )
    with validation:
        st.dataframe(models["validation"], hide_index=True, width="stretch")
        st.dataframe(
            models["confusion_matrices"], hide_index=True, width="stretch"
        )
        st.dataframe(
            models["threshold_capacity"], hide_index=True, width="stretch"
        )
    with bayesian:
        st.dataframe(
            models["bayesian_validation"], hide_index=True, width="stretch"
        )
        st.dataframe(
            models["bayesian_calibration"], hide_index=True, width="stretch"
        )
    with audit:
        audit_path = data_dir / "data_quality_audit.csv"
        data_audit = (
            pd.read_csv(audit_path)
            if audit_path.exists()
            else pd.DataFrame()
        )
        audit_results = pd.concat(
            [data_audit, run_model_audit(models)],
            ignore_index=True,
        )
        counts = audit_results["Status"].value_counts()
        cards = st.columns(3)
        cards[0].metric("Passed checks", f"{counts.get('PASS', 0):,}")
        cards[1].metric("Warnings", f"{counts.get('WARNING', 0):,}")
        cards[2].metric("Failed checks", f"{counts.get('FAIL', 0):,}")
        st.dataframe(audit_results, hide_index=True, width="stretch")
        st.markdown("**Temporal feature drift**")
        st.dataframe(models["feature_drift"], hide_index=True, width="stretch")
    with history:
        scoring_path = data_dir / "outputs" / "scoring_runs.csv"
        if scoring_path.exists():
            st.dataframe(
                pd.read_csv(scoring_path), hide_index=True, width="stretch"
            )
        else:
            st.info("No scoring history has been persisted yet.")
        assumptions = pd.DataFrame(
            [
                ["Financial impact", "21% conversion-loss; 5% pilot penalty"],
                ["Criticality", "Not supplied; priority-weighted impact omitted"],
                ["Inventory", "Current snapshot is a live overlay only"],
                ["Vendor linkage", "SKU + DC + timing + dependency quantity"],
                ["Order capture", "Declared future data extension"],
                ["Scheduling", "Target cadence only; no production scheduler"],
                ["Realized uplift", "Blank until actions and outcomes exist"],
            ],
            columns=["Topic", "Current treatment"],
        )
        st.dataframe(assumptions, hide_index=True, width="stretch")


def render_dashboard(data_dir: Path | None = None) -> None:
    data_dir = data_dir or Path(__file__).parent
    st.set_page_config(
        page_title="OTIF Manager Pilot Dashboard",
        page_icon="◉",
        layout="wide",
    )
    st.markdown(manager_css(), unsafe_allow_html=True)
    portfolio = prepare_manager_portfolio(data_dir)
    orders = portfolio["orders"]
    dcs = portfolio["dcs"]
    models = portfolio["models"]
    as_of = portfolio["as_of"]
    active = portfolio["active"]
    delivered = portfolio["delivered"]
    with st.sidebar:
        st.markdown("### Search order or entity")
        search = st.text_input(
            "Search",
            placeholder="Order, vendor, SKU...",
            label_visibility="collapsed",
        )
        dc_options = {"All DCs": None}
        dc_options.update(
            {
                f"{row.dc_id} · {row.dc_name}": row.dc_id
                for row in dcs.itertuples()
            }
        )
        st.markdown("### Distribution centre")
        dc_label = st.selectbox(
            "Distribution centre",
            list(dc_options),
            label_visibility="collapsed",
        )
        st.markdown("### Planning horizon")
        horizon = st.selectbox(
            "Planning horizon",
            [
                "All dates",
                "Next 24 hours",
                "Next 3 days",
                "Next 7 days",
                "Next 30 days",
            ],
            index=2,
            label_visibility="collapsed",
        )
        if st.button("Reset filters", width="stretch"):
            st.session_state.clear()
            st.rerun()
        with st.expander("More filters"):
            presentation_mode = st.checkbox("Presentation mode")
        st.caption(
            "Only four controls remain visible. Page-specific choices appear "
            "beside each result table."
        )
    if presentation_mode:
        st.markdown(
            """
            <style>
            [data-testid="stSidebar"] {display:none;}
            [data-testid="stToolbar"], footer {display:none;}
            .block-container {max-width:1500px; padding-top:1rem;}
            </style>
            """,
            unsafe_allow_html=True,
        )
    active, delivered = apply_global_scope(
        orders,
        active,
        delivered,
        search,
        dc_options[dc_label],
        horizon,
        as_of,
    )
    if active.empty:
        st.warning("No active orders match the current scope.")
    st.title("OTIF Manager Pilot Dashboard")
    header_left, header_right = st.columns([5, 1])
    with header_left:
        st.caption(
            f"Managerial decision-support pilot · Data as of "
            f"{as_of:%d %b %Y, %H:%M}"
        )
        st.markdown(
            '<span class="pill">Synthetic pilot data</span>'
            '<span class="pill">Daily scoring</span>'
            '<span class="pill">Human-approved actions</span>',
            unsafe_allow_html=True,
        )
    with header_right:
        st.caption(f"Model {models['model_version']}")
    executive, diagnose, prevent, trust = st.tabs(
        [
            "Executive overview",
            "Diagnose past",
            "Prevent future",
            "Model trust",
        ]
    )
    with executive:
        render_executive(active, delivered, models, as_of)
    with diagnose:
        render_diagnose(delivered, models)
    with prevent:
        render_prevent(
            active,
            models,
            portfolio["purchase_orders"],
            portfolio["vendors"],
            as_of,
            data_dir / "outputs",
        )
    with trust:
        render_trust(models, data_dir)
